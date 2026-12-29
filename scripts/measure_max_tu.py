#!/usr/bin/env python3
"""Measure exact clip counts, durations, encoder frames (T), and BPE token counts (U).

Reads clean training and dev manifests, extracts the SentencePiece tokenizer directly
from a .nemo archive (fast, CPU-only, no model weights loaded), computes exact
T = Conformer dw_striding(factor=8) frame count and U = SentencePiece token count,
and compares duration <= 25.0s against duration <= 12.0s.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
import sentencepiece as spm
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_DIR = REPO_ROOT / "data/full_manifest/manifests"
DEFAULT_NEMO_MODEL = REPO_ROOT / "runs/run3_clean_top8/best.nemo"
DEFAULT_OUT_JSON = REPO_ROOT / "runs/run5_prep/max_tu_report.json"

TRAIN_FILES = (
    "train_fleurs_clean.jsonl",
    "train_kathbath_clean.jsonl",
    "train_indicvoices_clean.jsonl",
)
DEV_FILES = (
    "dev_fleurs.jsonl",
    "dev_indicvoices.jsonl",
    "dev_kathbath.jsonl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure exact T, U, and worst T*U clips across Gujarati manifests"
    )
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--nemo-model", type=Path, default=DEFAULT_NEMO_MODEL)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument(
        "--duration-caps",
        type=float,
        nargs="+",
        default=[25.0, 12.0],
        help="Duration caps (seconds) to compare.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def load_tokenizer_and_encoder_cfg(
    nemo_path: Path,
) -> tuple[spm.SentencePieceProcessor, dict[str, Any]]:
    """Extract SentencePiece model bytes and preprocessor/encoder config from .nemo tar."""
    if not nemo_path.exists():
        raise FileNotFoundError(f"NeMo checkpoint not found: {nemo_path}")

    cfg: dict[str, Any] | None = None
    sp_bytes: bytes | None = None
    with tarfile.open(nemo_path, mode="r:*") as archive:
        members = archive.getmembers()
        for member in members:
            name = Path(member.name).name
            if name == "model_config.yaml":
                extracted = archive.extractfile(member)
                if extracted is not None:
                    cfg = yaml.safe_load(extracted.read().decode("utf-8"))
            elif name.endswith("tokenizer.model"):
                extracted = archive.extractfile(member)
                if extracted is not None:
                    sp_bytes = extracted.read()

    if cfg is None:
        raise ValueError(f"model_config.yaml not found inside {nemo_path}")
    if sp_bytes is None:
        raise ValueError(f"*tokenizer.model not found inside {nemo_path}")

    sp = spm.SentencePieceProcessor()
    sp.load_from_serialized_proto(sp_bytes)

    pre = cfg.get("preprocessor", {})
    enc = cfg.get("encoder", {})
    enc_info = {
        "sample_rate": int(pre.get("sample_rate", 16000)),
        "window_stride": float(pre.get("window_stride", 0.01)),
        "subsampling": str(enc.get("subsampling", "dw_striding")),
        "subsampling_factor": int(enc.get("subsampling_factor", 8)),
        "n_layers": int(enc.get("n_layers", 17)),
        "n_fft": int(pre.get("n_fft", 512)),
    }
    return sp, enc_info


def compute_encoder_frames(duration_s: float, enc_info: dict[str, Any]) -> int:
    """Compute exact Conformer subsampled time steps T for dw_striding/striding.

    NeMo AudioToMelSpectrogramPreprocessor uses center=True STFT with hop_length
    = int(sample_rate * window_stride), giving mel_len = floor(num_samples / hop) + 1
    (roughly ceil(duration * 100)). Each stride-2 conv2d layer with kernel=3, pad=1
    maps L -> floor((L - 1) / 2) + 1 (i.e. ceil(L / 2)).
    For subsampling_factor=8 (3 stride-2 layers), ceil(mel_len / 8) matches NeMo
    calc_length up to +/- 1 frame; we compute the exact 3-stage conv formula when
    subsampling_factor is a power of 2, plus ceil(duration * 100 / factor) for parity.
    """
    sample_rate = enc_info["sample_rate"]
    hop_length = round(sample_rate * enc_info["window_stride"])
    factor = enc_info["subsampling_factor"]
    num_samples = round(duration_s * sample_rate)
    # NeMo FilterbankFeatures get_seq_len with center=True STFT (pad=n_fft//2):
    # frames = floor(num_samples / hop_length) + 1
    mel_frames = (num_samples // hop_length) + 1
    if enc_info["subsampling"] == "dw_striding" and factor > 1 and (factor & (factor - 1)) == 0:
        frames = mel_frames
        stages = int(round(math.log2(factor)))
        for _ in range(stages):
            # Conv2d(kernel=3, stride=2, padding=1): floor((L + 2*1 - 3)/2) + 1 = floor((L - 1)/2) + 1
            frames = ((frames - 1) // 2) + 1
        return max(1, frames)
    return max(1, math.ceil((duration_s * (sample_rate / hop_length)) / factor))


def load_manifest_records(
    manifest_path: Path,
    sp: spm.SentencePieceProcessor,
    enc_info: dict[str, Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    hop_fps = enc_info["sample_rate"] / round(enc_info["sample_rate"] * enc_info["window_stride"])
    factor = enc_info["subsampling_factor"]
    with manifest_path.open(encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            duration_s = float(row["duration"])
            text = str(row.get("text", "") or "")
            token_ids = sp.encode_as_ids(text)
            u_tokens = len(token_ids)
            t_frames = compute_encoder_frames(duration_s, enc_info)
            t_ceil = max(1, math.ceil(duration_s * hop_fps / factor))
            records.append(
                {
                    "manifest": manifest_path.name,
                    "line": line_num,
                    "audio_filepath": row.get("audio_filepath", ""),
                    "source": row.get("source", manifest_path.stem),
                    "duration_s": round(duration_s, 4),
                    "T_frames": t_frames,
                    "T_ceil_100_div_8": t_ceil,
                    "U_tokens": u_tokens,
                    "T_times_U": t_frames * u_tokens,
                    "text_chars": len(text),
                    "text_preview": text[:90],
                }
            )
    return records


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"clip_count": 0, "total_hours": 0.0}
    durations = np.array([r["duration_s"] for r in records], dtype=np.float64)
    t_vals = np.array([r["T_frames"] for r in records], dtype=np.int64)
    t_ceil_vals = np.array([r["T_ceil_100_div_8"] for r in records], dtype=np.int64)
    u_vals = np.array([r["U_tokens"] for r in records], dtype=np.int64)
    tu_vals = np.array([r["T_times_U"] for r in records], dtype=np.int64)

    return {
        "clip_count": len(records),
        "total_hours": round(float(durations.sum() / 3600.0), 4),
        "duration_s": {
            "min": round(float(durations.min()), 4),
            "p50": round(float(np.percentile(durations, 50)), 4),
            "p95": round(float(np.percentile(durations, 95)), 4),
            "p99": round(float(np.percentile(durations, 99)), 4),
            "max": round(float(durations.max()), 4),
        },
        "max_T": int(t_vals.max()),
        "max_T_ceil_100_div_8": int(t_ceil_vals.max()),
        "p99_T": int(np.percentile(t_vals, 99)),
        "max_U": int(u_vals.max()),
        "p95_U": int(np.percentile(u_vals, 95)),
        "p99_U": int(np.percentile(u_vals, 99)),
        "max_T_times_U": int(tu_vals.max()),
        "p99_T_times_U": int(np.percentile(tu_vals, 99)),
    }


def print_summary_line(label: str, stats: dict[str, Any]) -> None:
    if stats["clip_count"] == 0:
        print(f"{label:32s} | n=0", flush=True)
        return
    d = stats["duration_s"]
    print(
        f"{label:32s} | n={stats['clip_count']:6d} | hrs={stats['total_hours']:6.2f} | "
        f"dur p50/p95/p99/max={d['p50']:5.2f}/{d['p95']:5.2f}/{d['p99']:5.2f}/{d['max']:5.2f}s | "
        f"max_T={stats['max_T']:3d} (ceil={stats['max_T_ceil_100_div_8']:3d}) | "
        f"max_U={stats['max_U']:3d} | max_TU={stats['max_T_times_U']:6d}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    sp, enc_info = load_tokenizer_and_encoder_cfg(args.nemo_model)
    print("---- TOKENIZER & ENCODER ----", flush=True)
    print(f"NeMo archive     : {args.nemo_model}", flush=True)
    print(f"Vocab size (SPE) : {sp.get_piece_size()}", flush=True)
    print(f"Encoder config   : {enc_info}", flush=True)

    all_records_by_file: dict[str, list[dict[str, Any]]] = {}
    for filename in (*TRAIN_FILES, *DEV_FILES):
        manifest_path = args.manifest_dir / filename
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        all_records_by_file[filename] = load_manifest_records(manifest_path, sp, enc_info)

    caps = sorted(args.duration_caps, reverse=True)
    report: dict[str, Any] = {
        "nemo_model": str(args.nemo_model),
        "manifest_dir": str(args.manifest_dir),
        "vocab_size": sp.get_piece_size(),
        "encoder_info": enc_info,
        "duration_caps": {},
    }

    # Uncapped reference summary
    print("\n---- MANIFEST STATS (UNCAPPED) ----", flush=True)
    uncapped: dict[str, Any] = {}
    train_all: list[dict[str, Any]] = []
    dev_all: list[dict[str, Any]] = []
    for filename in (*TRAIN_FILES, *DEV_FILES):
        recs = all_records_by_file[filename]
        stats = summarize_records(recs)
        uncapped[filename] = stats
        print_summary_line(filename, stats)
        if filename in TRAIN_FILES:
            train_all.extend(recs)
        else:
            dev_all.extend(recs)
    uncapped["ALL_TRAIN"] = summarize_records(train_all)
    uncapped["ALL_DEV"] = summarize_records(dev_all)
    print_summary_line("ALL_TRAIN", uncapped["ALL_TRAIN"])
    print_summary_line("ALL_DEV", uncapped["ALL_DEV"])
    report["uncapped"] = uncapped

    for cap in caps:
        cap_key = f"le_{cap:.1f}s"
        print(f"\n---- DURATION <= {cap:.1f}s ----", flush=True)
        cap_summary: dict[str, Any] = {"per_manifest": {}}
        train_kept: list[dict[str, Any]] = []
        dev_kept: list[dict[str, Any]] = []
        for filename in (*TRAIN_FILES, *DEV_FILES):
            kept = [r for r in all_records_by_file[filename] if r["duration_s"] <= cap]
            dropped = len(all_records_by_file[filename]) - len(kept)
            stats = summarize_records(kept)
            stats["dropped_over_cap"] = dropped
            cap_summary["per_manifest"][filename] = stats
            print_summary_line(f"{filename} (drop={dropped})", stats)
            if filename in TRAIN_FILES:
                train_kept.extend(kept)
            else:
                dev_kept.extend(kept)

        train_stats = summarize_records(train_kept)
        dev_stats = summarize_records(dev_kept)
        combined_stats = summarize_records(train_kept + dev_kept)
        cap_summary["ALL_TRAIN"] = train_stats
        cap_summary["ALL_DEV"] = dev_stats
        cap_summary["ALL_COMBINED"] = combined_stats
        print_summary_line("ALL_TRAIN", train_stats)
        print_summary_line("ALL_DEV", dev_stats)
        print_summary_line("ALL_COMBINED", combined_stats)

        worst_tu = sorted(train_kept + dev_kept, key=lambda r: r["T_times_U"], reverse=True)[: args.top_k]
        cap_summary["top_worst_tu_clips"] = worst_tu
        print(f"\n---- TOP {args.top_k} WORST T*U CLIPS (<= {cap:.1f}s) ----", flush=True)
        for rank, clip in enumerate(worst_tu, start=1):
            print(
                f"#{rank:2d} TU={clip['T_times_U']:6d} | T={clip['T_frames']:3d} "
                f"(ceil={clip['T_ceil_100_div_8']:3d}) | U={clip['U_tokens']:3d} | "
                f"dur={clip['duration_s']:6.3f}s | {clip['manifest']}:{clip['line']} | "
                f"{Path(clip['audio_filepath']).name}",
                flush=True,
            )

        report["duration_caps"][cap_key] = cap_summary

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
