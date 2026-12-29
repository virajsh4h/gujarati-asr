from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import nemo.collections.asr as nemo_asr
import torch

from sweep_wiseft import apply_soup, eval_all_sources, load_dev_rows


def main() -> None:
    dev_paths = [
        Path("data/full_manifest/manifests/dev_fleurs.jsonl"),
        Path("data/full_manifest/manifests/dev_indicvoices.jsonl"),
        Path("data/full_manifest/manifests/dev_kathbath.jsonl"),
    ]
    grouped = load_dev_rows(dev_paths)
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        "runs/run3_clean_top8/best.nemo", map_location="cpu"
    )
    ft_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    model = model.to("cuda").eval()
    gc.collect()
    torch.cuda.empty_cache()

    r1_m = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        "runs/run1_frozen/ep0_half.nemo", map_location="cpu"
    )
    r1_state = {k: v.detach().cpu().clone() for k, v in r1_m.named_parameters()}
    del r1_m
    gc.collect()

    r0_m = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        "checkpoints/SraVaani-nemo-checkpoint.nemo", map_location="cpu"
    )
    r0_state = {k: v.detach().cpu().clone() for k, v in r0_m.named_parameters()}
    del r0_m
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
        metrics = eval_all_sources(model, grouped, batch_size=8)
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

    out_json = Path("runs/run3_wiseft/results_fine.json")
    out_json.write_text(json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved fine grid to {out_json}", flush=True)


if __name__ == "__main__":
    main()
