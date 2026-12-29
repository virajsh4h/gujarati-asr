#!/usr/bin/env python3
"""Download pinned gujarati-asr-bench splits and baseline CSVs into local bench_eval cache."""
from __future__ import annotations

import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import get_token, hf_hub_download
from datasets import load_dataset

OUT_DIR = Path("/home/meghm/guj-asr/bench_eval/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/home/meghm/guj-asr/bench_eval/hf_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

token = os.environ.get("HF_TOKEN") or get_token() or None
print(f"HF token present: {bool(token)}", flush=True)

# 1. Baseline prediction CSVs from virajsh4h/gujarati-asr-leaderboard
for fname in ("predictions/bodhan.csv", "predictions/sravaani.csv"):
    path = hf_hub_download(
        repo_id="virajsh4h/gujarati-asr-leaderboard",
        repo_type="dataset",
        filename=fname,
        token=token,
    )
    dst = OUT_DIR / Path(fname).name
    dst.write_bytes(Path(path).read_bytes())
    print(f"Saved {dst} ({dst.stat().st_size} bytes)", flush=True)

# 2. Pinned FLEURS gu_in test (+ train/validation parquet for exact prompt-ID leakage audit)
fleurs_rev = "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6"
for split_name in ("test", "train", "validation"):
    pq = hf_hub_download(
        repo_id="google/fleurs",
        repo_type="dataset",
        filename=f"gu_in/{split_name}-00000-of-00001.parquet",
        revision=fleurs_rev,
        cache_dir=str(CACHE_DIR),
        token=token,
    )
    ds_f = load_dataset("parquet", data_files={split_name: pq}, split=split_name, cache_dir=str(CACHE_DIR))
    print(f"FLEURS {split_name} rows: {len(ds_f)}, cols: {ds_f.column_names}", flush=True)

# 3. Pinned IndicVoices gujarati valid
ds_iv = load_dataset(
    "ai4bharat/IndicVoices",
    "gujarati",
    split="valid",
    revision="c96f9088f138cf89d419da7e8e643e1f05c00a87",
    cache_dir=str(CACHE_DIR),
    token=token,
)
print(f"IndicVoices valid rows: {len(ds_iv)}, cols: {ds_iv.column_names}", flush=True)

# 4. Pinned Kathbath gujarati valid
ds_kb = load_dataset(
    "ai4bharat/Kathbath",
    "gujarati",
    split="valid",
    revision="5b9e92849222026d9141acba4e8434fe816396bf",
    cache_dir=str(CACHE_DIR),
    token=token,
)
print(f"Kathbath valid rows: {len(ds_kb)}, cols: {ds_kb.column_names}", flush=True)
print("ALL DOWNLOADS COMPLETE.", flush=True)
