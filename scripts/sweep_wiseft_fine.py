from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import nemo.collections.asr as nemo_asr
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sweep_wiseft import apply_soup, eval_all_sources, load_dev_rows  # noqa: E402

DEFAULT_REPO_ROOT = SCRIPT_DIR.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-grid WiSE-FT weight soup & drift-cliff sweep")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--ft-ckpt", type=Path, default=None)
    parser.add_argument("--r1-ckpt", type=Path, default=None)
    parser.add_argument("--r0-ckpt", type=Path, default=None)
    parser.add_argument("--dev-manifest", nargs="+", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def _resolve_path(repo_root: Path, override: Path | None, default_rel: str) -> Path:
    if override is None:
        return repo_root / default_rel
    return override if override.is_absolute() else repo_root / override


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    ft_ckpt = _resolve_path(repo_root, args.ft_ckpt, "runs/run3_clean_top8/best.nemo")
    r1_ckpt = _resolve_path(repo_root, args.r1_ckpt, "runs/run1_frozen/ep0_half.nemo")
    r0_ckpt = _resolve_path(repo_root, args.r0_ckpt, "checkpoints/SraVaani-nemo-checkpoint.nemo")
    if args.dev_manifest is None:
        dev_paths = [
            repo_root / "data/full_manifest/manifests/dev_fleurs.jsonl",
            repo_root / "data/full_manifest/manifests/dev_indicvoices.jsonl",
            repo_root / "data/full_manifest/manifests/dev_kathbath.jsonl",
        ]
    else:
        dev_paths = [path if path.is_absolute() else repo_root / path for path in args.dev_manifest]
    out_dir = _resolve_path(repo_root, args.out_dir, "runs/run3_wiseft")
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = load_dev_rows(dev_paths)
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(ft_ckpt), map_location="cpu"
    )
    ft_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    model = model.to("cuda").eval()
    gc.collect()
    torch.cuda.empty_cache()

    r1_model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(r1_ckpt), map_location="cpu"
    )
    r1_state = {k: v.detach().cpu().clone() for k, v in r1_model.named_parameters()}
    del r1_model
    gc.collect()

    r0_model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(r0_ckpt), map_location="cpu"
    )
    r0_state = {k: v.detach().cpu().clone() for k, v in r0_model.named_parameters()}
    del r0_model
    gc.collect()

    grid = [
        ("top8_vs_r1", "top8", 0.80),
        ("top8_vs_r1", "top8", 0.70),
        ("top8_vs_r1", "top8", 0.65),
        ("top8_vs_r1", "top8", 0.60),
        ("full_vs_r0", "full", 0.70),
        ("full_vs_r0", "full", 0.65),
        ("full_vs_r0", "full", 0.60),
        ("full_vs_r0", "full", 0.50),
        ("full_vs_r0", "full", 0.40),
        ("full_vs_r0", "full", 0.30),
    ]
    extra: list[dict] = []
    print("---- WISE-FT FINE GRID & DRIFT CLIFF ----", flush=True)
    for label, scope, alpha in grid:
        t0 = time.perf_counter()
        base = r0_state if label == "full_vs_r0" else r1_state
        apply_soup(model, base, ft_state, scope=scope, alpha=alpha)
        metrics = eval_all_sources(model, grouped, batch_size=args.batch_size)
        elapsed = time.perf_counter() - t0
        extra.append({"label": label, "scope": scope, "alpha": alpha, "elapsed_s": round(elapsed, 1), **metrics})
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

    out_json = out_dir / "results_fine.json"
    out_json.write_text(json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved fine grid to {out_json}", flush=True)


if __name__ == "__main__":
    main()
