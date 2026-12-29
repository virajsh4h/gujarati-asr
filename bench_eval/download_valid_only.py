#!/usr/bin/env python3
"""Download ONLY the pinned valid parquet files for IndicVoices & Kathbath (avoiding 30GB train shards)."""
from __future__ import annotations

import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import get_token, hf_hub_download, list_repo_files
from datasets import load_dataset

CACHE_DIR = Path("/home/meghm/guj-asr/bench_eval/hf_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
token = os.environ.get("HF_TOKEN") or get_token() or None

specs = [
    ("indicvoices", "ai4bharat/IndicVoices", "gujarati", "valid", "c96f9088f138cf89d419da7e8e643e1f05c00a87"),
    ("kathbath", "ai4bharat/Kathbath", "gujarati", "valid", "5b9e92849222026d9141acba4e8434fe816396bf"),
]

valid_files_manifest = {}
for key, repo, cfg, split, rev in specs:
    files = list_repo_files(repo, repo_type="dataset", revision=rev, token=token)
    matches = sorted(
        f for f in files
        if f.startswith(f"{cfg}/") and split in Path(f).name and f.endswith(".parquet")
    )
    print(f"[{key}] {repo}@{rev[:8]} matching {cfg}/*{split}*.parquet: {matches}", flush=True)
    if not matches:
        # fallback inspect
        print(f"[{key}] all {cfg}/ files: {[f for f in files if f.startswith(f'{cfg}/')][:30]}", flush=True)
        raise RuntimeError(f"No valid parquet files found for {key}")
    local_paths = []
    for fname in matches:
        lp = hf_hub_download(
            repo_id=repo, repo_type="dataset", filename=fname,
            revision=rev, cache_dir=str(CACHE_DIR), token=token,
        )
        local_paths.append(lp)
        print(f"  Downloaded {fname} -> {lp}", flush=True)
    ds = load_dataset("parquet", data_files={"valid": local_paths}, split="valid", cache_dir=str(CACHE_DIR))
    print(f"  Loaded {key}/valid: {len(ds)} rows, cols={ds.column_names}", flush=True)
    valid_files_manifest[key] = local_paths

import json
Path("/home/meghm/guj-asr/bench_eval/data/valid_parquets.json").write_text(
    json.dumps(valid_files_manifest, indent=2), encoding="utf-8"
)
print("DONE downloading valid parquets only!", flush=True)
