from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import time

import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf
import torch

from guj_asr.diagnostics import corpus_cer, detect_scripts, strip_matras
from guj_asr.hygiene import clean_text


def load_dev_rows(manifest_paths: list[Path]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for manifest_path in manifest_paths:
        with manifest_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    grouped[row["source"]].append(row)
    return dict(grouped)


def load_train_texts(manifest_paths: list[Path]) -> set[str]:
    texts: set[str] = set()
    for path in manifest_paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    texts.add(clean_text(json.loads(line)["text"]))
    return texts


def make_decoding_cfg(
    base_durations: list[int],
    strategy: str,
    lm_path: Path | None,
    alpha: float,
    beam_size: int = 4,
    blank_lm_score_mode: str = "lm_weighted_full",
    max_symbols: int = 10,
    allow_cuda_graphs: bool = True,
):
    use_lm = lm_path is not None and alpha > 0.0
    if strategy == "greedy_batch":
        return OmegaConf.create(
            {
                "strategy": "greedy_batch",
                "model_type": "tdt",
                "durations": list(base_durations),
                "greedy": {
                    "max_symbols": max_symbols,
                    "loop_labels": True,
                    "use_cuda_graph_decoder": allow_cuda_graphs,
                    "ngram_lm_model": str(lm_path) if use_lm else None,
                    "ngram_lm_alpha": float(alpha) if use_lm else 0.0,
                },
            }
        )
    if strategy == "malsd_batch":
        return OmegaConf.create(
            {
                "strategy": "malsd_batch",
                "model_type": "tdt",
                "durations": list(base_durations),
                "beam": {
                    "beam_size": beam_size,
                    "max_symbols": max_symbols,
                    "score_norm": True,
                    "return_best_hypothesis": True,
                    "ngram_lm_model": str(lm_path) if use_lm else None,
                    "ngram_lm_alpha": float(alpha) if use_lm else 0.0,
                    "blank_lm_score_mode": blank_lm_score_mode,
                    "pruning_mode": "late",
                    "allow_cuda_graphs": allow_cuda_graphs,
                },
            }
        )
    raise ValueError(f"Unsupported strategy: {strategy}")


def eval_all_sources(
    model,
    grouped: dict[str, list[dict]],
    train_texts: set[str],
    batch_size: int,
) -> dict:
    per_source: dict[str, dict] = {}
    cer_values: list[float] = []
    strict_cer_values: list[float] = []
    total_drift = 0
    total_matra = 0
    total_space = 0
    total_imperfect = 0
    total_decode = 0.0
    total_audio = 0.0

    for source in sorted(grouped):
        rows = grouped[source]
        audio_paths = [row["audio_filepath"] for row in rows]
        references = [clean_text(row["text"]) for row in rows]
        audio_sec = sum(float(row["duration"]) for row in rows)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hypotheses = model.transcribe(
            audio_paths,
            batch_size=batch_size,
            return_hypotheses=True,
            verbose=False,
        )
        torch.cuda.synchronize()
        decode_sec = time.perf_counter() - t0

        raw_preds = [hyp.text for hyp in hypotheses]
        clean_preds = [clean_text(text) for text in raw_preds]
        cer_pct = corpus_cer(references, clean_preds)

        # Strict subset excluding >=3-word exact text matches in train_clean
        strict_refs = []
        strict_preds = []
        for ref, pred in zip(references, clean_preds):
            if not (len(ref.split()) >= 3 and ref in train_texts):
                strict_refs.append(ref)
                strict_preds.append(pred)
        strict_cer = corpus_cer(strict_refs, strict_preds)

        drift_count = 0
        wrong_scripts: Counter[str] = Counter()
        imperfect = 0
        space_only = 0
        matra_only = 0
        for ref, pred, raw in zip(references, clean_preds, raw_preds):
            non_guj = detect_scripts(raw)
            if non_guj:
                drift_count += 1
                wrong_scripts[non_guj.most_common(1)[0][0]] += 1
            if ref != pred:
                imperfect += 1
                if ref.replace(" ", "") == pred.replace(" ", ""):
                    space_only += 1
                if strip_matras(ref) == strip_matras(pred):
                    matra_only += 1

        rtf = decode_sec / max(audio_sec, 1e-6)
        per_source[source] = {
            "n": len(rows),
            "cer_pct": round(cer_pct, 4),
            "strict_n": len(strict_refs),
            "strict_cer_pct": round(strict_cer, 4),
            "drift_count": drift_count,
            "drift_pct": round(100.0 * drift_count / max(len(rows), 1), 4),
            "wrong_scripts": dict(wrong_scripts),
            "imperfect": imperfect,
            "space_only": space_only,
            "matra_only": matra_only,
            "decode_sec": round(decode_sec, 2),
            "rtf": round(rtf, 5),
        }
        cer_values.append(cer_pct)
        strict_cer_values.append(strict_cer)
        total_drift += drift_count
        total_matra += matra_only
        total_space += space_only
        total_imperfect += imperfect
        total_decode += decode_sec
        total_audio += audio_sec

    return {
        "macro_cer_pct": round(sum(cer_values) / max(len(cer_values), 1), 4),
        "strict_macro_cer_pct": round(sum(strict_cer_values) / max(len(strict_cer_values), 1), 4),
        "total_drift": total_drift,
        "total_matra_only": total_matra,
        "total_space_only": total_space,
        "total_imperfect": total_imperfect,
        "avg_rtf": round(total_decode / max(total_audio, 1e-6), 5),
        "sources": per_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep NGPU-LM shallow fusion on greedy_batch and malsd_batch")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lm-path", type=Path, required=True)
    parser.add_argument("--tag", type=str, default="lm")
    parser.add_argument(
        "--dev-manifest",
        nargs="+",
        type=Path,
        default=[
            Path("data/full_manifest/manifests/dev_fleurs.jsonl"),
            Path("data/full_manifest/manifests/dev_indicvoices.jsonl"),
            Path("data/full_manifest/manifests/dev_kathbath.jsonl"),
        ],
    )
    parser.add_argument(
        "--train-manifest",
        nargs="+",
        type=Path,
        default=[
            Path("data/full_manifest/manifests/train_fleurs_clean.jsonl"),
            Path("data/full_manifest/manifests/train_kathbath_clean.jsonl"),
            Path("data/full_manifest/manifests/train_indicvoices_clean.jsonl"),
        ],
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40])
    parser.add_argument("--beam-sizes", nargs="+", type=int, default=[4])
    parser.add_argument("--blank-mode", type=str, default="lm_weighted_full")
    parser.add_argument("--skip-greedy", action="store_true")
    parser.add_argument("--skip-beam", action="store_true")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    args = parser.parse_args()

    grouped = load_dev_rows(args.dev_manifest)
    train_texts = load_train_texts(args.train_manifest)
    print(f"Checkpoint : {args.checkpoint}", flush=True)
    print(f"LM path    : {args.lm_path}", flush=True)
    print(f"Dev sets   : { {k: len(v) for k, v in grouped.items()} }", flush=True)

    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(args.checkpoint), map_location="cpu"
    )
    durations = list(model.cfg.decoding.durations)
    model = model.to("cuda").eval()
    gc.collect()
    torch.cuda.empty_cache()

    configs: list[tuple[str, int, float]] = []
    if not args.skip_greedy:
        for alpha in args.alphas:
            configs.append(("greedy_batch", 1, alpha))
    if not args.skip_beam:
        for beam_size in args.beam_sizes:
            for alpha in args.alphas:
                configs.append(("malsd_batch", beam_size, alpha))

    results: list[dict] = []
    print(f"\n---- NGPU-LM SWEEP ({args.tag}) ----", flush=True)
    for strategy, beam_size, alpha in configs:
        dec_cfg = make_decoding_cfg(
            base_durations=durations,
            strategy=strategy,
            lm_path=args.lm_path,
            alpha=alpha,
            beam_size=beam_size,
            blank_lm_score_mode=args.blank_mode,
            allow_cuda_graphs=not args.no_cuda_graphs,
        )
        model.change_decoding_strategy(dec_cfg)
        metrics = eval_all_sources(model, grouped, train_texts, batch_size=args.batch_size)
        entry = {
            "tag": args.tag,
            "strategy": strategy,
            "beam_size": beam_size,
            "alpha": alpha,
            "blank_mode": args.blank_mode if strategy == "malsd_batch" else "n/a",
            **metrics,
        }
        results.append(entry)

        f = metrics["sources"]["fleurs"]
        iv = metrics["sources"]["indicvoices"]
        kb = metrics["sources"]["kathbath"]
        print(
            f"{strategy:12s} b={beam_size} a={alpha:.2f} | "
            f"F={f['cer_pct']:.2f}% | "
            f"IV={iv['cer_pct']:.2f}% (strict={iv['strict_cer_pct']:.2f}%) | "
            f"KB={kb['cer_pct']:.2f}% | "
            f"MACRO={metrics['macro_cer_pct']:.3f}% (strict={metrics['strict_macro_cer_pct']:.3f}%) | "
            f"d={metrics['total_drift']} matra={metrics['total_matra_only']} space={metrics['total_space_only']} | "
            f"RTF={metrics['avg_rtf']:.4f}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
