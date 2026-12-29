#!/usr/bin/env python3
"""Blind, leak-free final evaluation of the single pre-committed winner_config.json
on all 6,873 gujarati-asr-bench utterances.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

import nemo.collections.asr as nemo_asr  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import torch  # noqa: E402

DATASET_ORDER = ("fleurs", "indicvoices", "kathbath")
DEFAULT_MODEL_NAME = "sravaani-run4-wiseft-bpe8"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blind, leak-free evaluation of a pre-committed winner_config.json on gujarati-asr-bench"
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--winner-config", type=Path, default=None)
    parser.add_argument("--bench-manifest", type=Path, default=None)
    parser.add_argument("--bench-root", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--out-timing", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    return parser.parse_args()


def _resolve_path(repo_root: Path, override: Path | None, default_rel: str) -> Path:
    if override is None:
        return repo_root / default_rel
    return override if override.is_absolute() else repo_root / override


def load_bench_manifest(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {d: [] for d in DATASET_ORDER}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                grouped[row["dataset"]].append(row)
    for d in DATASET_ORDER:
        grouped[d].sort(key=lambda r: r["row_index"])
    return grouped


def transcribe_batch_with_oom_fallback(model, paths: list[str]) -> tuple[list[str], int]:
    """Transcribe paths with exact decoding strategy; only split batch size on CUDA OOM."""
    try:
        hyps = model.transcribe(
            paths,
            batch_size=len(paths),
            return_hypotheses=True,
            verbose=False,
        )
        return [str(getattr(h, "text", h)).strip() for h in hyps], len(paths)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(paths) == 1:
            raise
        mid = len(paths) // 2
        print(f"  [OOM fallback] splitting batch {len(paths)} -> {mid} + {len(paths) - mid}", flush=True)
        left, l_bs = transcribe_batch_with_oom_fallback(model, paths[:mid])
        right, r_bs = transcribe_batch_with_oom_fallback(model, paths[mid:])
        return left + right, min(l_bs, r_bs)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    bench_root = _resolve_path(repo_root, args.bench_root, "bench_eval/gujarati-asr-bench")
    if str(bench_root) not in sys.path:
        sys.path.insert(0, str(bench_root))
    import gu_normalizer  # noqa: E402

    winner_cfg_path = _resolve_path(repo_root, args.winner_config, "runs/run4_ngpu_lm/winner_config.json")
    bench_manifest = _resolve_path(repo_root, args.bench_manifest, "bench_eval/data/bench_manifest.jsonl")
    out_csv = _resolve_path(repo_root, args.out_csv, "runs/run4_ngpu_lm/blind_bench/sravaani_run4_wiseft_bpe8.csv")
    out_timing = _resolve_path(repo_root, args.out_timing, "runs/run4_ngpu_lm/blind_bench/timing.json")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    winner = json.loads(winner_cfg_path.read_text(encoding="utf-8"))
    ckpt_path = Path(winner["checkpoint"])
    if not ckpt_path.is_absolute():
        ckpt_path = repo_root / ckpt_path
    lm_path = Path(winner["lm_path"])
    if not lm_path.is_absolute():
        lm_path = repo_root / lm_path
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    assert lm_path.exists(), f"Missing LM: {lm_path}"

    # Build exact OmegaConf decoding_cfg verbatim from winner_config.json (resolve relative LM path)
    dec_dict = json.loads(json.dumps(winner["decoding_cfg"]))
    dec_dict["beam"]["ngram_lm_model"] = str(lm_path)
    dec_cfg = OmegaConf.create(dec_dict)

    print("=== WINNER CONFIG (VERBATIM) ===", flush=True)
    print(f"Checkpoint : {ckpt_path}", flush=True)
    print(f"LM path    : {lm_path}", flush=True)
    print(f"TRITON_CACHE_DIR : {os.environ.get('TRITON_CACHE_DIR')}", flush=True)
    print(OmegaConf.to_yaml(dec_cfg), flush=True)

    grouped = load_bench_manifest(bench_manifest)
    counts = {d: len(grouped[d]) for d in DATASET_ORDER}
    print(f"Loaded benchmark manifest: {counts} (total={sum(counts.values())})", flush=True)
    assert counts == {"fleurs": 1000, "indicvoices": 2968, "kathbath": 2905}

    t_load0 = time.perf_counter()
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(ckpt_path), map_location="cpu"
    )
    model = model.to("cuda").eval()
    gc.collect()
    torch.cuda.empty_cache()

    model.change_decoding_strategy(dec_cfg)
    print("=== RESOLVED model.cfg.decoding ===", flush=True)
    print(OmegaConf.to_yaml(model.cfg.decoding), flush=True)
    print(f"Model load + decoding setup time: {time.perf_counter() - t_load0:.2f}s", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.cuda.reset_peak_memory_stats()

    # Exact batch_size=8 matching winner validation; length-bucketed within each dataset
    batch_size = args.batch_size
    all_output_rows: list[dict] = []
    timing: dict[str, dict] = {}
    total_decode_s = 0.0
    total_audio_s = 0.0
    oom_splits = 0

    for ds_key in DATASET_ORDER:
        rows = grouped[ds_key]
        # Length-sort within dataset to prevent padding OOM on 8GB VRAM while keeping exact batch_size=8
        ordered = sorted(rows, key=lambda r: (r["audio_duration_s"], r["row_index"]))
        ds_audio_s = sum(float(r["audio_duration_s"]) for r in ordered)

        # Warm up first? No, measure honest wall-clock decode time cleanly (CUDA sync before/after dataset).
        ds_preds: dict[str, tuple[str, float, float]] = {}
        torch.cuda.synchronize()
        t_ds0 = time.perf_counter()
        done = 0
        for offset in range(0, len(ordered), batch_size):
            batch = ordered[offset:offset + batch_size]
            paths = [r["wav_path"] for r in batch]
            batch_dur_s = sum(float(r["audio_duration_s"]) for r in batch)
            torch.cuda.synchronize()
            tb0 = time.perf_counter()
            texts, used_bs = transcribe_batch_with_oom_fallback(model, paths)
            torch.cuda.synchronize()
            tb_elapsed = time.perf_counter() - tb0
            if used_bs < len(batch):
                oom_splits += 1
            per_item_lat = tb_elapsed / max(len(batch), 1)
            batch_rtf = tb_elapsed / max(batch_dur_s, 1e-6)
            for r, hyp in zip(batch, texts):
                ds_preds[r["sample_id"]] = (hyp, per_item_lat, batch_rtf)
            done += len(batch)
            if done % 400 == 0 or done == len(ordered):
                elapsed_so_far = time.perf_counter() - t_ds0
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"  [{ds_key}] {done}/{len(ordered)} | elapsed={elapsed_so_far:.2f}s | "
                    f"peak_vram={peak_gb:.2f}GB | last_bs={used_bs}",
                    flush=True,
                )
        torch.cuda.synchronize()
        ds_decode_s = time.perf_counter() - t_ds0
        ds_rtf = ds_decode_s / max(ds_audio_s, 1e-6)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        timing[ds_key] = {
            "n": len(ordered),
            "audio_s": round(ds_audio_s, 2),
            "decode_s": round(ds_decode_s, 3),
            "rtf": round(ds_rtf, 5),
            "utt_per_s": round(len(ordered) / max(ds_decode_s, 1e-9), 3),
            "peak_vram_gb": round(peak_gb, 3),
        }
        total_decode_s += ds_decode_s
        total_audio_s += ds_audio_s
        print(
            f"[{ds_key}] DONE: n={len(ordered)}, audio={ds_audio_s:.1f}s, "
            f"decode={ds_decode_s:.2f}s, RTF={ds_rtf:.5f}, peak_vram={peak_gb:.2f}GB",
            flush=True,
        )

        # Emit in original row_index order
        for r in rows:
            hyp_raw, lat_s, b_rtf = ds_preds[r["sample_id"]]
            m = gu_normalizer.compute_utterance_metrics(r["reference_raw"], hyp_raw)
            all_output_rows.append({
                "dataset": r["dataset"],
                "split": r["split"],
                "sample_id": r["sample_id"],
                "row_index": r["row_index"],
                "audio_duration_s": r["audio_duration_s"],
                "latency_s": round(lat_s, 4),
                "reference_raw": r["reference_raw"],
                "hypothesis_raw": hyp_raw,
                "reference_norm": m["ref_norm"],
                "hypothesis_norm": m["hyp_norm"],
                "wer": m["wer"],
                "cer": m["cer"],
                "capped_cer": m["capped_cer"],
                "script_drift": m["script_drift"],
                "loop_flag": m["loop_flag"],
                "failure_tag": "",
                "drift_ratio": m["drift_ratio"],
                "rtf": round(b_rtf, 5),
                "model_name": args.model_name,
            })

    fieldnames = [
        "dataset", "split", "sample_id", "row_index", "audio_duration_s", "latency_s",
        "reference_raw", "hypothesis_raw", "reference_norm", "hypothesis_norm",
        "wer", "cer", "capped_cer", "script_drift", "loop_flag", "failure_tag",
        "drift_ratio", "rtf", "model_name",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_output_rows)

    timing_summary = {
        "model_name": args.model_name,
        "checkpoint": str(ckpt_path),
        "lm_path": str(lm_path),
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": batch_size,
        "bucketing": "sorted by audio_duration_s within each dataset",
        "oom_splits": oom_splits,
        "total_n": len(all_output_rows),
        "total_audio_s": round(total_audio_s, 2),
        "total_decode_s": round(total_decode_s, 3),
        "overall_rtf": round(total_decode_s / max(total_audio_s, 1e-6), 5),
        "per_dataset": timing,
    }
    out_timing.write_text(json.dumps(timing_summary, indent=2), encoding="utf-8")
    print(f"\nSaved {len(all_output_rows)} predictions to {out_csv}", flush=True)
    print(f"Saved timing summary to {out_timing}", flush=True)
    print(f"OVERALL: audio={total_audio_s:.1f}s, decode={total_decode_s:.2f}s, "
          f"RTF={timing_summary['overall_rtf']:.5f}, oom_splits={oom_splits}", flush=True)


if __name__ == "__main__":
    main()
