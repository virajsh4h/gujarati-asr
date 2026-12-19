from __future__ import annotations

import os
import time
from datetime import datetime
from datasets import load_dataset
from guj_asr.manifest import FLEURS_TRAIN_URL, TARGET_SAMPLE_RATE

# (name, loader, column_name, is_sample_count)
# fleurs has no duration col... it stores "num_samples" at 16 kHz.
TRAIN_SPLITS = [
    (
        "fleurs",
        lambda: load_dataset(
            "parquet", data_files={"train": FLEURS_TRAIN_URL}, split="train",
            streaming=True, columns=["num_samples"],
        ),
        "num_samples",
        True,
    ),
    (
        "kathbath",
        lambda: load_dataset(
            "ai4bharat/Kathbath", "gujarati", split="train",
            streaming=True, columns=["duration"],
        ),
        "duration",
        False,
    ),
    (
        "indicvoices",
        lambda: load_dataset(
            "ai4bharat/IndicVoices", "gujarati", split="train",
            streaming=True, columns=["duration"],
        ),
        "duration",
        False,
    ),
    (
        "shrutilipi",
        lambda: load_dataset(
            "ai4bharat/Shrutilipi", "gujarati", split="train",
            streaming=True, columns=["duration"],
        ),
        "duration",
        False,
    ),
]

def count_split(make_ds, col: str, is_samples: bool) -> tuple[int, int, float]:
    """Stream one metadata column and return (clip_count, missing_count, total_seconds)."""
    clips = 0
    missing = 0
    total_sec = 0.0

    for row in make_ds():
        clips += 1
        raw = row.get(col)
        if raw is None:
            missing += 1
        else:
            val = float(raw)
            total_sec += val / TARGET_SAMPLE_RATE if is_samples else val

        if clips % 5_000 == 0:
            timern = datetime.now().astimezone().isoformat(timespec="seconds")
            print(f"START: {timern}", flush=True)
            print(f"  ... {clips:,} rows ({total_sec / 3600:.2f} hrs so far)", flush=True)

    return clips, missing, total_sec


if __name__ == "__main__":
    grand_clips = 0
    grand_sec = 0.0

    for name, make_ds, col, is_samples in TRAIN_SPLITS:
        print("\n" + "=" * 50)
        print(f"Scanning {name} [train] ...", flush=True)
        currTime = datetime.now().astimezone().isoformat(timespec="seconds")
        print(f"START: {currTime}", flush=True)
        t0 = time.time()
        clips, missing, total_sec = count_split(make_ds, col, is_samples)
        elapsed = time.time() - t0
        hours = total_sec / 3600.0

        grand_clips += clips
        grand_sec += total_sec

        print(f"DATASET : {name}")
        print(f"  Clips       : {clips:,}")
        print(f"  Missing dur : {missing:,}")
        print(f"  Total hours : {hours:.2f} hrs")
        print(f"  Scan time   : {elapsed:.1f}s")
        print("-" * 50, flush=True)

    print("\n" + "=" * 50)
    print("GRAND TOTAL (all 4 train splits, pre-hygiene/firewall)")
    print(f"  Total clips : {grand_clips:,}")
    print(f"  Total hours : {grand_sec / 3600.0:.2f} hrs")
    print("=" * 50, flush=True)
    os._exit(0)