from __future__ import annotations

import argparse
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path
import time

import nemo.collections.asr as nemo_asr
import torch

from guj_asr.diagnostics import corpus_cer, detect_scripts, strip_matras
from guj_asr.hygiene import clean_text

TOP8_PREFIXES = tuple(f"encoder.layers.{idx}." for idx in range(9, 17))
HEAD_PREFIXES = ("decoder.", "joint.", "ctc_decoder.")


def load_dev_rows(manifest_paths: list[Path]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for manifest_path in manifest_paths:
        with manifest_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    grouped[row["source"]].append(row)
    return dict(grouped)


def is_in_scope(param_name: str, scope: str) -> bool:
    """Return True if parameter belongs to the WiSE-FT blend scope.

    Scopes:
      - "top8":   encoder.layers[9..16] only (keeps heads untouched).
      - "full":   encoder.layers[9..16] + heads (decoder, joint, ctc_decoder).
      - "full17": entire encoder (pre_encode, pos_enc, all 17 layers) + heads.
    """
    if scope == "top8":
        return param_name.startswith(TOP8_PREFIXES)
    if scope == "full":
        return param_name.startswith(TOP8_PREFIXES) or param_name.startswith(HEAD_PREFIXES)
    if scope == "full17":
        return param_name.startswith("encoder.") or param_name.startswith(HEAD_PREFIXES)
    raise ValueError(f"Unsupported WiSE-FT scope: {scope}")


def apply_soup(
    model,
    base_state: dict[str, torch.Tensor],
    ft_state: dict[str, torch.Tensor],
    scope: str,
    alpha: float,
) -> None:
    """Blend base * (1 - alpha) + ft * alpha for parameters in scope; restore ft elsewhere."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in ft_state:
                continue
            ft_tensor = ft_state[name]
            if is_in_scope(name, scope):
                base_tensor = base_state[name]
                blended = base_tensor.float() * (1.0 - alpha) + ft_tensor.float() * alpha
                param.copy_(blended.to(dtype=param.dtype, device=param.device))
            else:
                param.copy_(ft_tensor.to(dtype=param.dtype, device=param.device))
    model.eval()


def eval_all_sources(model, grouped: dict[str, list[dict]], batch_size: int) -> dict:
    per_source: dict[str, dict] = {}
    cer_values: list[float] = []
    total_drift = 0
    total_utts = 0

    for source in sorted(grouped):
        rows = grouped[source]
        audio_paths = [row["audio_filepath"] for row in rows]
        references = [clean_text(row["text"]) for row in rows]

        hypotheses = model.transcribe(
            audio_paths,
            batch_size=batch_size,
            return_hypotheses=True,
            verbose=False,
        )
        raw_preds = [hyp.text for hyp in hypotheses]
        clean_preds = [clean_text(text) for text in raw_preds]

        cer_pct = corpus_cer(references, clean_preds)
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

        drift_pct = 100.0 * drift_count / max(len(rows), 1)
        per_source[source] = {
            "n": len(rows),
            "cer_pct": round(cer_pct, 4),
            "drift_count": drift_count,
            "drift_pct": round(drift_pct, 4),
            "wrong_scripts": dict(wrong_scripts),
            "imperfect": imperfect,
            "space_only": space_only,
            "matra_only": matra_only,
        }
        cer_values.append(cer_pct)
        total_drift += drift_count
        total_utts += len(rows)

    macro_cer = sum(cer_values) / max(len(cer_values), 1)
    return {
        "macro_cer_pct": round(macro_cer, 4),
        "total_drift": total_drift,
        "total_utts": total_utts,
        "sources": per_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="In-memory WiSE-FT weight soup sweep")
    parser.add_argument("--ft-ckpt", type=Path, default=Path("runs/run3_clean_top8/best.nemo"))
    parser.add_argument("--r1-ckpt", type=Path, default=Path("runs/run1_frozen/ep0_half.nemo"))
    parser.add_argument("--r0-ckpt", type=Path, default=Path("checkpoints/SraVaani-nemo-checkpoint.nemo"))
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
    parser.add_argument("--out-dir", type=Path, default=Path("runs/run3_wiseft"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    grouped = load_dev_rows(args.dev_manifest)
    print("Loaded dev sets:", {k: len(v) for k, v in grouped.items()}, flush=True)

    print("Loading Run 3 (GPU), Run 1 (CPU state), Run 0 (CPU state)...", flush=True)
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(args.ft_ckpt), map_location="cpu"
    )
    ft_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    model = model.to("cuda").eval()
    gc.collect()
    torch.cuda.empty_cache()

    r1_model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(args.r1_ckpt), map_location="cpu"
    )
    r1_state = {k: v.detach().cpu().clone() for k, v in r1_model.named_parameters()}
    del r1_model
    gc.collect()

    r0_model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(args.r0_ckpt), map_location="cpu"
    )
    r0_state = {k: v.detach().cpu().clone() for k, v in r0_model.named_parameters()}
    del r0_model
    gc.collect()

    # Sweep grid:
    # 1) top8 encoder-only (Run 1 encoder == Run 0 encoder; keeps Run 3 heads intact)
    # 2) full_vs_r1 (both endpoints have 0.00% drift heads)
    # 3) full_vs_r0 (control test of raw Run 0 heads — check if drift returns!)
    grid: list[tuple[str, str, float]] = [
        ("top8_vs_r1", "top8", 1.00),
        ("top8_vs_r1", "top8", 0.95),
        ("top8_vs_r1", "top8", 0.90),
        ("top8_vs_r1", "top8", 0.85),
        ("top8_vs_r1", "top8", 0.75),
        ("top8_vs_r1", "top8", 0.50),
        ("top8_vs_r1", "top8", 0.00),
        ("full_vs_r1", "full", 0.90),
        ("full_vs_r1", "full", 0.85),
        ("full_vs_r1", "full", 0.75),
        ("full_vs_r0", "full", 0.90),
        ("full_vs_r0", "full", 0.85),
        ("full_vs_r0", "full", 0.75),
    ]

    results: list[dict] = []
    baseline_macro = None
    best_zero_drift: dict | None = None

    print("\n---- WISE-FT SWEEP ----", flush=True)
    for label, scope, alpha in grid:
        t0 = time.perf_counter()
        base_state = r0_state if label == "full_vs_r0" else r1_state
        apply_soup(model, base_state, ft_state, scope=scope, alpha=alpha)
        metrics = eval_all_sources(model, grouped, batch_size=args.batch_size)
        elapsed = time.perf_counter() - t0
        entry = {"label": label, "scope": scope, "alpha": alpha, "elapsed_s": round(elapsed, 1), **metrics}
        results.append(entry)

        f = metrics["sources"]["fleurs"]
        iv = metrics["sources"]["indicvoices"]
        kb = metrics["sources"]["kathbath"]
        print(
            f"{label:10s} alpha={alpha:.2f} | "
            f"F={f['cer_pct']:.2f}% (d={f['drift_count']}) | "
            f"IV={iv['cer_pct']:.2f}% (d={iv['drift_count']}) | "
            f"KB={kb['cer_pct']:.2f}% (d={kb['drift_count']}) | "
            f"MACRO={metrics['macro_cer_pct']:.3f}% | "
            f"drift={metrics['total_drift']} | {elapsed:.1f}s",
            flush=True,
        )

        if label == "top8_vs_r1" and alpha == 1.00:
            baseline_macro = metrics["macro_cer_pct"]
        if metrics["total_drift"] == 0:
            if best_zero_drift is None or metrics["macro_cer_pct"] < best_zero_drift["macro_cer_pct"]:
                best_zero_drift = entry

    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved sweep table to {out_json}", flush=True)

    print("\n---- SUMMARY ----", flush=True)
    print(f"Run 3 anchor (alpha=1.00) Macro CER : {baseline_macro:.3f}%", flush=True)
    if best_zero_drift is not None:
        print(
            f"Best 0-drift config                 : {best_zero_drift['label']} "
            f"alpha={best_zero_drift['alpha']:.2f} -> {best_zero_drift['macro_cer_pct']:.3f}%",
            flush=True,
        )
        if baseline_macro is not None and best_zero_drift["macro_cer_pct"] < baseline_macro - 1e-6:
            base_state = r0_state if best_zero_drift["label"] == "full_vs_r0" else r1_state
            apply_soup(model, base_state, ft_state, scope=best_zero_drift["scope"], alpha=best_zero_drift["alpha"])
            out_nemo = args.out_dir / "best_wiseft.nemo"
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            model.save_to(str(out_nemo))
            print(f"Saved winning WiSE-FT model to {out_nemo}", flush=True)
        else:
            print("No WiSE-FT point strictly beat Run 3 (alpha=1.00) at 0 drift — keeping Run 3.", flush=True)


if __name__ == "__main__":
    main()
