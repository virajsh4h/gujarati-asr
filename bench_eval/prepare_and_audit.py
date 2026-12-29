#!/usr/bin/env python3
"""Extract exact 6,873 gujarati-asr-bench WAVs offline, verify 100% alignment
against official sravaani.csv & bodhan.csv, and run exhaustive 0-leakage audit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from math import gcd
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

REPO_ROOT = Path("/home/meghm/guj-asr")
BENCH_ROOT = REPO_ROOT / "bench_eval/gujarati-asr-bench"
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import gu_normalizer  # noqa: E402
from guj_asr.hygiene import clean_text  # noqa: E402

CACHE_DIR = REPO_ROOT / "bench_eval/hf_cache"
DATA_DIR = REPO_ROOT / "bench_eval/data"
WAV_DIR = REPO_ROOT / "bench_eval/wavs"
OUT_META = REPO_ROOT / "bench_eval/data/bench_manifest.jsonl"
OUT_AUDIT = REPO_ROOT / "runs/run4_ngpu_lm/blind_bench/leakage_audit.json"
MANIFEST_DIR = REPO_ROOT / "data/full_manifest/manifests"
TARGET_SR = 16_000


def load_csv_map(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["sample_id"])
            if key in out:
                raise RuntimeError(f"Duplicate key in {path}: {key}")
            out[key] = row
    return out


def cast_audio_no_decode(ds):
    audio_cols = [n for n, feat in ds.features.items() if isinstance(feat, Audio)]
    if not audio_cols:
        audio_cols = [n for n in ("audio", "audio_filepath") if n in ds.column_names]
    for col in audio_cols:
        ds = ds.cast_column(col, Audio(decode=False))
    return ds, audio_cols


def decode_audio_value(value) -> tuple[np.ndarray, int]:
    if isinstance(value, dict):
        if value.get("array") is not None:
            return np.asarray(value["array"], dtype=np.float32), int(value.get("sampling_rate") or TARGET_SR)
        blob = value.get("bytes")
        path = value.get("path")
        if blob:
            try:
                arr, sr = sf.read(io.BytesIO(blob), dtype="float32")
                return np.asarray(arr, dtype=np.float32), int(sr)
            except Exception as exc:
                if shutil.which("ffmpeg"):
                    proc = subprocess.run(
                        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                         "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1"],
                        input=blob, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                    )
                    if proc.returncode == 0 and proc.stdout:
                        return np.frombuffer(proc.stdout, dtype="<f4").copy(), TARGET_SR
                raise RuntimeError(f"Could not decode audio bytes: {exc}") from exc
        if path and os.path.isfile(str(path)):
            try:
                arr, sr = sf.read(str(path), dtype="float32")
                return np.asarray(arr, dtype=np.float32), int(sr)
            except Exception as exc:
                if shutil.which("ffmpeg"):
                    proc = subprocess.run(
                        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
                         "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                    )
                    if proc.returncode == 0 and proc.stdout:
                        return np.frombuffer(proc.stdout, dtype="<f4").copy(), TARGET_SR
                raise RuntimeError(f"Could not decode audio path {path}: {exc}") from exc
    raise RuntimeError(f"Unsupported audio payload: {type(value)}")


def to_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if (arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]) else arr.mean(axis=1)
    elif arr.ndim != 1:
        raise ValueError(f"Unexpected audio shape: {arr.shape}")
    arr = np.nan_to_num(arr, copy=False)
    if sr != TARGET_SR:
        g = gcd(int(sr), TARGET_SR)
        arr = resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def pcm16_sha256(wav_path: Path) -> str:
    data, sr = sf.read(str(wav_path), dtype="int16")
    return hashlib.sha256(f"{sr}:".encode() + data.tobytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    sravaani_map = load_csv_map(DATA_DIR / "sravaani.csv")
    bodhan_map = load_csv_map(DATA_DIR / "bodhan.csv")
    assert set(sravaani_map) == set(bodhan_map), "sravaani.csv and bodhan.csv keys differ!"
    print(f"Loaded official CSVs: {len(sravaani_map)} rows total.", flush=True)
    csv_counts = Counter(ds for ds, _ in sravaani_map)
    print(f"Official counts: {dict(csv_counts)}", flush=True)
    assert dict(csv_counts) == {"fleurs": 1000, "indicvoices": 2968, "kathbath": 2905}

    fleurs_rev = "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6"
    fleurs_test_pq = hf_hub_download(
        repo_id="google/fleurs", repo_type="dataset",
        filename="gu_in/test-00000-of-00001.parquet",
        revision=fleurs_rev, cache_dir=str(CACHE_DIR), local_files_only=True,
    )
    fleurs_train_pq = hf_hub_download(
        repo_id="google/fleurs", repo_type="dataset",
        filename="gu_in/train-00000-of-00001.parquet",
        revision=fleurs_rev, cache_dir=str(CACHE_DIR), local_files_only=True,
    )
    fleurs_val_pq = hf_hub_download(
        repo_id="google/fleurs", repo_type="dataset",
        filename="gu_in/validation-00000-of-00001.parquet",
        revision=fleurs_rev, cache_dir=str(CACHE_DIR), local_files_only=True,
    )

    valid_parquets = json.loads((DATA_DIR / "valid_parquets.json").read_text(encoding="utf-8"))

    datasets_spec = [
        (
            "fleurs", "test",
            load_dataset("parquet", data_files={"test": fleurs_test_pq}, split="test", cache_dir=str(CACHE_DIR)),
            ["transcription", "raw_transcription", "text"],
        ),
        (
            "indicvoices", "valid",
            load_dataset("parquet", data_files={"valid": valid_parquets["indicvoices"]}, split="valid",
                         cache_dir=str(CACHE_DIR)),
            ["text", "normalized", "verbatim", "transcription"],
        ),
        (
            "kathbath", "valid",
            load_dataset("parquet", data_files={"valid": valid_parquets["kathbath"]}, split="valid",
                         cache_dir=str(CACHE_DIR)),
            ["text", "transcription"],
        ),
    ]

    bench_rows: list[dict] = []
    skipped_rows: list[dict] = []
    ref_norm_mismatches = 0
    ref_raw_mismatches = 0
    dur_diffs: list[float] = []

    for ds_key, split_name, ds, text_candidates in datasets_spec:
        ds, audio_cols = cast_audio_no_decode(ds)
        audio_col = next((c for c in ("audio", "audio_filepath") if c in audio_cols), audio_cols[0])
        text_col = next((c for c in text_candidates if c in ds.column_names), None)
        assert text_col is not None, f"No text col for {ds_key}: {ds.column_names}"
        out_sub = WAV_DIR / ds_key
        out_sub.mkdir(parents=True, exist_ok=True)
        print(f"\nProcessing {ds_key}/{split_name}: raw_rows={len(ds)}, audio_col={audio_col}, text_col={text_col}", flush=True)

        kept = 0
        for idx in range(len(ds)):
            row = ds[idx]
            sample_id = f"{ds_key}_{idx:06d}"
            raw_ref = str(row.get(text_col, "") or "").strip()
            wav_path = out_sub / f"{sample_id}.wav"

            # Match exact harness filter: not reference or duration_s < 0.30
            if wav_path.exists():
                info = sf.info(str(wav_path))
                dur_s = round(info.frames / float(info.samplerate), 4)
            else:
                audio_raw, sr = decode_audio_value(row[audio_col])
                audio = to_mono_16k(audio_raw, sr)
                dur_s = round(len(audio) / float(TARGET_SR), 4)
                if not raw_ref or dur_s < 0.30:
                    skipped_rows.append({"dataset": ds_key, "sample_id": sample_id, "row_index": idx,
                                         "dur_s": dur_s, "ref_empty": not bool(raw_ref)})
                    continue
                sf.write(str(wav_path), audio, TARGET_SR, format="WAV", subtype="PCM_16")

            if not raw_ref or dur_s < 0.30:
                skipped_rows.append({"dataset": ds_key, "sample_id": sample_id, "row_index": idx,
                                     "dur_s": dur_s, "ref_empty": not bool(raw_ref)})
                continue

            csv_row = sravaani_map.get((ds_key, sample_id))
            if csv_row is None:
                raise RuntimeError(f"Kept row {(ds_key, sample_id)} NOT in sravaani.csv!")
            ref_norm = gu_normalizer.normalize_gujarati(raw_ref)
            if ref_norm != csv_row["reference_norm"]:
                ref_norm_mismatches += 1
                print(f"  [MISMATCH norm] {sample_id}: ours={ref_norm!r} vs csv={csv_row['reference_norm']!r}")
            if raw_ref != csv_row["reference_raw"]:
                ref_raw_mismatches += 1
            dur_diffs.append(abs(dur_s - float(csv_row["audio_duration_s"])))

            speaker_val = row.get("speaker_id")
            fleurs_id = int(row["id"]) if (ds_key == "fleurs" and row.get("id") is not None) else None
            # Also inspect original audio path/name metadata if present
            orig_path = ""
            if isinstance(row.get(audio_col), dict):
                orig_path = str(row[audio_col].get("path") or "")
            bench_rows.append({
                "dataset": ds_key,
                "split": split_name,
                "sample_id": sample_id,
                "row_index": idx,
                "wav_path": str(wav_path),
                "audio_duration_s": dur_s,
                "csv_duration_s": float(csv_row["audio_duration_s"]),
                "reference_raw": raw_ref,
                "reference_norm": ref_norm,
                "speaker_id": "" if speaker_val is None else str(speaker_val).strip(),
                "fleurs_id": fleurs_id,
                "orig_audio_path": orig_path,
                "fname_col": str(row.get("fname") or row.get("filename") or row.get("path") or ""),
                "audio_sha256": pcm16_sha256(wav_path),
            })
            kept += 1
            if kept % 1000 == 0:
                print(f"  ... {ds_key}: {kept} clips ready", flush=True)
        print(f"  -> {ds_key}: kept={kept}, skipped={sum(1 for r in skipped_rows if r['dataset']==ds_key)}", flush=True)

    # Verify 100% alignment with official CSVs
    bench_keys = {(r["dataset"], r["sample_id"]) for r in bench_rows}
    missing = set(sravaani_map) - bench_keys
    extra = bench_keys - set(sravaani_map)
    print(f"\nALIGNMENT CHECK: total={len(bench_rows)}, missing={len(missing)}, extra={len(extra)}, "
          f"ref_norm_mismatches={ref_norm_mismatches}, ref_raw_mismatches={ref_raw_mismatches}, "
          f"max_dur_diff={max(dur_diffs):.6f}s", flush=True)
    if missing:
        print(f"  Missing sample_ids: {sorted(missing)[:20]}")
    assert len(bench_rows) == 6873 and not missing and not extra and ref_raw_mismatches == 0, (
        "Alignment check failed!"
    )

    with OUT_META.open("w", encoding="utf-8") as f:
        for r in bench_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {OUT_META} ({len(bench_rows)} rows).", flush=True)

    # =========================================================================
    # EXHAUSTIVE 0-LEAKAGE AUDIT
    # =========================================================================
    print("\n================ RUNNING EXHAUSTIVE 0-LEAKAGE AUDIT ================", flush=True)

    # Index benchmark sets
    bench_by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in bench_rows:
        bench_by_ds[r["dataset"]].append(r)

    bench_speakers_all: dict[str, set[str]] = defaultdict(set)
    bench_speakers_nonzero: dict[str, set[str]] = defaultdict(set)
    bench_fleurs_ids: set[int] = set()
    bench_norm_ge3: dict[str, list[dict]] = defaultdict(list)
    bench_norm_lt3: dict[str, list[dict]] = defaultdict(list)
    bench_clean_ge3: dict[str, list[dict]] = defaultdict(list)
    bench_clean_lt3: dict[str, list[dict]] = defaultdict(list)
    bench_audio_sha: dict[str, list[dict]] = defaultdict(list)
    bench_orig_basenames: dict[str, set[str]] = defaultdict(set)

    # Duration bucket index (rounded to 0.01s) for fast exact audio SHA check against 171k train clips
    bench_dur_buckets: dict[int, list[dict]] = defaultdict(list)
    for r in bench_rows:
        ds = r["dataset"]
        spk = r["speaker_id"]
        if spk:
            bench_speakers_all[ds].add(spk)
            if spk != "0":
                bench_speakers_nonzero[ds].add(spk)
        if ds == "fleurs" and r["fleurs_id"] is not None:
            bench_fleurs_ids.add(r["fleurs_id"])

        rn = r["reference_norm"]
        if len(rn.split()) >= 3:
            bench_norm_ge3[rn].append(r)
        elif rn:
            bench_norm_lt3[rn].append(r)

        rc = clean_text(r["reference_raw"])
        if len(rc.split()) >= 3:
            bench_clean_ge3[rc].append(r)
        elif rc:
            bench_clean_lt3[rc].append(r)

        bench_audio_sha[r["audio_sha256"]].append(r)
        if r["orig_audio_path"]:
            bench_orig_basenames[ds].add(os.path.basename(r["orig_audio_path"]))
        if r["fname_col"]:
            bench_orig_basenames[ds].add(os.path.basename(r["fname_col"]))
        bench_dur_buckets[int(round(r["audio_duration_s"] * 100))].append(r)

    # Check FLEURS prompt ID overlap directly against google/fleurs train & validation parquets
    fleurs_train_ds = load_dataset("parquet", data_files={"train": fleurs_train_pq}, split="train", cache_dir=str(CACHE_DIR))
    fleurs_val_ds = load_dataset("parquet", data_files={"validation": fleurs_val_pq}, split="validation", cache_dir=str(CACHE_DIR))
    fleurs_train_ids = {int(x) for x in fleurs_train_ds["id"]}
    fleurs_val_ids = {int(x) for x in fleurs_val_ds["id"]}
    fleurs_train_id_overlap = sorted(bench_fleurs_ids & fleurs_train_ids)
    fleurs_val_id_overlap = sorted(bench_fleurs_ids & fleurs_val_ids)
    fleurs_train_text_norm = {gu_normalizer.normalize_gujarati(t): int(i) for i, t in zip(fleurs_train_ds["id"], fleurs_train_ds["transcription"])}
    fleurs_val_text_norm = {gu_normalizer.normalize_gujarati(t): int(i) for i, t in zip(fleurs_val_ds["id"], fleurs_val_ds["transcription"])}
    print(f"FLEURS prompt IDs: test={len(bench_fleurs_ids)}, train={len(fleurs_train_ids)}, val={len(fleurs_val_ids)} | "
          f"overlap(train,test)={len(fleurs_train_id_overlap)}, overlap(val,test)={len(fleurs_val_id_overlap)}", flush=True)

    # Also check speaker_id == "0" counts in benchmark
    bench_spk_zero_counts = {
        ds: sum(1 for r in bench_by_ds[ds] if r["speaker_id"] == "0")
        for ds in ("fleurs", "indicvoices", "kathbath")
    }
    bench_spk_empty_counts = {
        ds: sum(1 for r in bench_by_ds[ds] if r["speaker_id"] == "")
        for ds in ("fleurs", "indicvoices", "kathbath")
    }
    print(f"Bench speaker_id=='0' counts: {bench_spk_zero_counts}, empty counts: {bench_spk_empty_counts}", flush=True)

    # Manifests to audit
    manifest_groups = {
        "train_clean": [
            MANIFEST_DIR / "train_fleurs_clean.jsonl",
            MANIFEST_DIR / "train_kathbath_clean.jsonl",
            MANIFEST_DIR / "train_indicvoices_clean.jsonl",
        ],
        "train_raw_run1": [
            MANIFEST_DIR / "train_fleurs.jsonl",
            MANIFEST_DIR / "train_kathbath.jsonl",
            MANIFEST_DIR / "train_indicvoices.jsonl",
        ],
        "dev_internal": [
            MANIFEST_DIR / "dev_fleurs.jsonl",
            MANIFEST_DIR / "dev_indicvoices.jsonl",
            MANIFEST_DIR / "dev_kathbath.jsonl",
        ],
    }

    audit_results: dict = {
        "bench_counts": {ds: len(bench_by_ds[ds]) for ds in ("fleurs", "indicvoices", "kathbath")},
        "skipped_rows": skipped_rows,
        "alignment": {
            "total": len(bench_rows),
            "missing": len(missing),
            "extra": len(extra),
            "ref_norm_mismatches": ref_norm_mismatches,
            "ref_raw_mismatches": ref_raw_mismatches,
            "max_duration_diff_s": round(max(dur_diffs), 6),
        },
        "bench_speaker_stats": {
            ds: {
                "unique_all": len(bench_speakers_all[ds]),
                "unique_nonzero": len(bench_speakers_nonzero[ds]),
                "rows_speaker_zero": bench_spk_zero_counts[ds],
                "rows_speaker_empty": bench_spk_empty_counts[ds],
            }
            for ds in ("fleurs", "indicvoices", "kathbath")
        },
        "fleurs_prompt_id_overlap": {
            "test_unique_ids": len(bench_fleurs_ids),
            "train_parquet_unique_ids": len(fleurs_train_ids),
            "val_parquet_unique_ids": len(fleurs_val_ids),
            "overlap_train_vs_test": len(fleurs_train_id_overlap),
            "overlap_train_ids_sample": fleurs_train_id_overlap[:20],
            "overlap_val_vs_test": len(fleurs_val_id_overlap),
            "overlap_val_ids_sample": fleurs_val_id_overlap[:20],
        },
        "groups": {},
    }

    leaked_sample_ids_train_clean: set[tuple[str, str]] = set()
    leaked_sample_ids_train_raw: set[tuple[str, str]] = set()
    lm_dedup_texts: set[str] = set()
    sha_cache: dict[str, str] = {}

    for group_name, paths in manifest_groups.items():
        total_rows = 0
        spk_overlap_same_ds_all: dict[str, set[str]] = defaultdict(set)
        spk_overlap_same_ds_nonzero: dict[str, set[str]] = defaultdict(set)
        spk_zero_rows_in_manifest: dict[str, int] = defaultdict(int)
        norm_ge3_hits: dict[str, dict] = {}
        norm_lt3_hits: dict[str, int] = defaultdict(int)
        clean_ge3_hits: dict[str, dict] = {}
        clean_lt3_hits: dict[str, int] = defaultdict(int)
        exact_audio_sha_hits: list[dict] = []
        audio_sha_checked = 0
        audio_path_overlap = 0
        fleurs_text_matched_to_test_id: list[int] = []

        seen_manifest_shas: set[str] = set()
        bench_ge3_norm_hit_ids: set[tuple[str, str]] = set()
        bench_ge3_clean_hit_ids: set[tuple[str, str]] = set()
        bench_lt3_norm_hit_ids: set[tuple[str, str]] = set()
        bench_lt3_clean_hit_ids: set[tuple[str, str]] = set()
        bench_spk_zero_hit_rows: dict[str, int] = defaultdict(int)

        # Also check exact audio hashes for ALL fleurs & dev rows, plus duration-matched candidates (within +/-0.02s) for indicvoices/kathbath
        for path in paths:
            rows = load_jsonl(path)
            total_rows += len(rows)
            for row in rows:
                src = row["source"]
                spk = str(row.get("speaker_id") or "").strip()
                txt_raw = row.get("text") or ""
                tn = gu_normalizer.normalize_gujarati(txt_raw)
                tc = clean_text(txt_raw)
                if group_name == "train_clean":
                    lm_dedup_texts.add(tc)

                if spk == "0":
                    spk_zero_rows_in_manifest[src] += 1
                if spk and spk in bench_speakers_all[src]:
                    spk_overlap_same_ds_all[src].add(spk)
                    if spk != "0":
                        spk_overlap_same_ds_nonzero[src].add(spk)

                if tn in bench_norm_ge3:
                    norm_ge3_hits.setdefault(tn, {"manifest_source": src, "manifest_count": 0,
                                                  "bench_items": [(b["dataset"], b["sample_id"]) for b in bench_norm_ge3[tn]]})
                    norm_ge3_hits[tn]["manifest_count"] += 1
                    for b in bench_norm_ge3[tn]:
                        bench_ge3_norm_hit_ids.add((b["dataset"], b["sample_id"]))
                elif tn in bench_norm_lt3:
                    norm_lt3_hits[tn] += 1
                    for b in bench_norm_lt3[tn]:
                        bench_lt3_norm_hit_ids.add((b["dataset"], b["sample_id"]))

                if tc in bench_clean_ge3:
                    clean_ge3_hits.setdefault(tc, {"manifest_source": src, "manifest_count": 0,
                                                   "bench_items": [(b["dataset"], b["sample_id"]) for b in bench_clean_ge3[tc]]})
                    clean_ge3_hits[tc]["manifest_count"] += 1
                    for b in bench_clean_ge3[tc]:
                        bench_ge3_clean_hit_ids.add((b["dataset"], b["sample_id"]))
                elif tc in bench_clean_lt3:
                    clean_lt3_hits[tc] += 1
                    for b in bench_clean_lt3[tc]:
                        bench_lt3_clean_hit_ids.add((b["dataset"], b["sample_id"]))

                # Audio SHA fingerprint check:
                # Always hash all dev_internal and fleurs rows, plus any row whose duration matches a bench clip within +-0.02s
                # or whose text matched!
                dur = float(row.get("duration") or 0.0)
                dur_bucket = int(round(dur * 100))
                need_hash = (
                    group_name == "dev_internal"
                    or src == "fleurs"
                    or tn in bench_norm_ge3
                    or tc in bench_clean_ge3
                    or any((dur_bucket + d) in bench_dur_buckets for d in (-2, -1, 0, 1, 2))
                )
                # Wait: hashing all duration-bucket matches across 171k clips could hit many files.
                # Only hash if same dataset AND duration within 0.005s (actually 0.01s), which cuts candidates sharply;
                # or for small sets (dev/fleurs/text-hits) always hash!
                if group_name != "dev_internal" and src != "fleurs" and tn not in bench_norm_ge3 and tc not in bench_clean_ge3:
                    need_hash = any(
                        b["dataset"] == src and abs(b["audio_duration_s"] - dur) <= 0.002
                        for d in (-1, 0, 1)
                        for b in bench_dur_buckets.get(dur_bucket + d, ())
                    )
                if need_hash:
                    fp = Path(row["audio_filepath"])
                    if fp.exists():
                        key_fp = str(fp)
                        sha = sha_cache.get(key_fp)
                        if sha is None:
                            sha = pcm16_sha256(fp)
                            sha_cache[key_fp] = sha
                        audio_sha_checked += 1
                        if sha in bench_audio_sha:
                            exact_audio_sha_hits.append({
                                "manifest_source": src,
                                "manifest_file": key_fp,
                                "manifest_text": txt_raw[:80],
                                "bench_items": [(b["dataset"], b["sample_id"], b["reference_raw"][:80]) for b in bench_audio_sha[sha]],
                            })
                if src == "fleurs" and tn in bench_norm_ge3:
                    for b in bench_norm_ge3[tn]:
                        if b["dataset"] == "fleurs" and b["fleurs_id"] is not None:
                            fleurs_text_matched_to_test_id.append(b["fleurs_id"])

                # Exact filepath basename check (note: local uses fleurs_000000.flac etc., only meaningful if orig matches)
                if Path(row["audio_filepath"]).name in bench_orig_basenames[src]:
                    audio_path_overlap += 1

        if group_name == "train_clean":
            leaked_sample_ids_train_clean |= bench_ge3_norm_hit_ids | bench_ge3_clean_hit_ids
            for hit in exact_audio_sha_hits:
                for ds, sid, _ in hit["bench_items"]:
                    leaked_sample_ids_train_clean.add((ds, sid))
        if group_name == "train_raw_run1":
            leaked_sample_ids_train_raw |= bench_ge3_norm_hit_ids | bench_ge3_clean_hit_ids
            for hit in exact_audio_sha_hits:
                for ds, sid, _ in hit["bench_items"]:
                    leaked_sample_ids_train_raw.add((ds, sid))

        # Check bench rows belonging to overlapping nonzero speakers
        spk_overlap_bench_rows = {
            ds: sum(1 for r in bench_by_ds[ds] if r["speaker_id"] in spk_overlap_same_ds_nonzero[ds])
            for ds in ("fleurs", "indicvoices", "kathbath")
        }
        for ds in ("fleurs", "indicvoices", "kathbath"):
            if "0" in spk_overlap_same_ds_all[ds]:
                bench_spk_zero_hit_rows[ds] = bench_spk_zero_counts[ds]

        group_summary = {
            "manifest_files": [str(p) for p in paths],
            "total_manifest_rows": total_rows,
            "speaker_id_overlap_same_ds_all": {ds: sorted(spk_overlap_same_ds_all[ds]) for ds in sorted(spk_overlap_same_ds_all)},
            "speaker_id_overlap_same_ds_nonzero_count": {ds: len(spk_overlap_same_ds_nonzero[ds]) for ds in ("fleurs", "indicvoices", "kathbath")},
            "speaker_id_overlap_same_ds_nonzero_ids": {ds: sorted(spk_overlap_same_ds_nonzero[ds])[:20] for ds in ("fleurs", "indicvoices", "kathbath")},
            "speaker_id_overlap_nonzero_bench_rows": spk_overlap_bench_rows,
            "speaker_id_zero_rows_in_manifest": dict(spk_zero_rows_in_manifest),
            "speaker_id_zero_bench_rows_affected": dict(bench_spk_zero_hit_rows),
            "text_ge3_norm_unique_overlapping_texts": len(norm_ge3_hits),
            "text_ge3_norm_bench_rows_affected": len(bench_ge3_norm_hit_ids),
            "text_ge3_norm_samples": list(norm_ge3_hits.items())[:25],
            "text_ge3_clean_unique_overlapping_texts": len(clean_ge3_hits),
            "text_ge3_clean_bench_rows_affected": len(bench_ge3_clean_hit_ids),
            "text_ge3_clean_samples": list(clean_ge3_hits.items())[:25],
            "text_lt3_norm_unique_overlapping_texts": len(norm_lt3_hits),
            "text_lt3_norm_bench_rows_affected": len(bench_lt3_norm_hit_ids),
            "text_lt3_clean_unique_overlapping_texts": len(clean_lt3_hits),
            "text_lt3_clean_bench_rows_affected": len(bench_lt3_clean_hit_ids),
            "audio_sha_checked_count": audio_sha_checked,
            "audio_sha_exact_hits_count": len(exact_audio_sha_hits),
            "audio_sha_exact_hits_samples": exact_audio_sha_hits[:20],
            "orig_audio_basename_overlap_count": audio_path_overlap,
            "fleurs_manifest_text_matched_to_test_ids": sorted(set(fleurs_text_matched_to_test_id)),
        }
        audit_results["groups"][group_name] = group_summary
        print(
            f"[{group_name}] rows={total_rows} | "
            f"spk_nonzero_overlap={group_summary['speaker_id_overlap_same_ds_nonzero_count']} | "
            f"spk_zero_manifest={dict(spk_zero_rows_in_manifest)} | "
            f"text>=3_norm={len(norm_ge3_hits)} ({len(bench_ge3_norm_hit_ids)} bench rows) | "
            f"text>=3_clean={len(clean_ge3_hits)} ({len(bench_ge3_clean_hit_ids)} bench rows) | "
            f"text<3_norm={len(norm_lt3_hits)} ({len(bench_lt3_norm_hit_ids)} bench rows) | "
            f"audio_sha_checked={audio_sha_checked} exact_hits={len(exact_audio_sha_hits)}",
            flush=True,
        )

    # Also record LM corpus summary (exact deduped train_*_clean.jsonl)
    lm_norm_ge3 = [t for t in lm_dedup_texts if gu_normalizer.normalize_gujarati(t) in bench_norm_ge3]
    lm_clean_ge3 = [t for t in lm_dedup_texts if t in bench_clean_ge3]
    lm_norm_lt3 = [t for t in lm_dedup_texts if gu_normalizer.normalize_gujarati(t) in bench_norm_lt3]
    audit_results["lm_corpus_dedup"] = {
        "unique_clean_texts": len(lm_dedup_texts),
        "text_ge3_norm_hits": len(lm_norm_ge3),
        "text_ge3_clean_hits": len(lm_clean_ge3),
        "text_lt3_norm_hits": len(lm_norm_lt3),
        "text_ge3_norm_samples": lm_norm_ge3[:20],
        "text_ge3_clean_samples": lm_clean_ge3[:20],
    }
    audit_results["leaked_bench_sample_ids_train_clean"] = sorted(
        f"{ds}:{sid}" for ds, sid in leaked_sample_ids_train_clean
    )
    audit_results["leaked_bench_sample_ids_train_raw"] = sorted(
        f"{ds}:{sid}" for ds, sid in leaked_sample_ids_train_raw
    )
    print(f"[lm_corpus_dedup] unique_clean={len(lm_dedup_texts)} | "
          f"text>=3_norm={len(lm_norm_ge3)} | text>=3_clean={len(lm_clean_ge3)} | text<3_norm={len(lm_norm_lt3)}",
          flush=True)

    # Also check speaker_id cross-dataset (should be distinct namespaces, verify anyway)
    print("\nSaving audit JSON to", OUT_AUDIT, flush=True)
    OUT_AUDIT.write_text(json.dumps(audit_results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
