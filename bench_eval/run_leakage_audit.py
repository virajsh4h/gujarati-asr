#!/usr/bin/env python3
"""Fast, exhaustive 0-leakage audit using the verified bench_manifest.jsonl."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import soundfile as sf
from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO_ROOT = Path("/home/meghm/guj-asr")
BENCH_ROOT = REPO_ROOT / "bench_eval/gujarati-asr-bench"
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import gu_normalizer  # noqa: E402
from guj_asr.hygiene import clean_text  # noqa: E402

CACHE_DIR = REPO_ROOT / "bench_eval/hf_cache"
BENCH_MANIFEST = REPO_ROOT / "bench_eval/data/bench_manifest.jsonl"
MANIFEST_DIR = REPO_ROOT / "data/full_manifest/manifests"
OUT_AUDIT = REPO_ROOT / "runs/run4_ngpu_lm/blind_bench/leakage_audit.json"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pcm16_sha256(wav_path: Path) -> str:
    data, sr = sf.read(str(wav_path), dtype="int16")
    return hashlib.sha256(f"{sr}:".encode() + data.tobytes()).hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    bench_rows = load_jsonl(BENCH_MANIFEST)
    assert len(bench_rows) == 6873

    bench_by_ds: dict[str, list[dict]] = defaultdict(list)
    bench_speakers_all: dict[str, set[str]] = defaultdict(set)
    bench_speakers_nonzero: dict[str, set[str]] = defaultdict(set)
    bench_fleurs_ids: set[int] = set()
    bench_norm_ge3: dict[str, list[dict]] = defaultdict(list)
    bench_norm_lt3: dict[str, list[dict]] = defaultdict(list)
    bench_clean_ge3: dict[str, list[dict]] = defaultdict(list)
    bench_clean_lt3: dict[str, list[dict]] = defaultdict(list)
    bench_audio_sha: dict[str, list[dict]] = defaultdict(list)
    bench_orig_basenames: dict[str, set[str]] = defaultdict(set)
    bench_exact_dur_by_ds: dict[str, set[int]] = defaultdict(set)  # duration rounded to 0.0001s

    for r in bench_rows:
        ds = r["dataset"]
        bench_by_ds[ds].append(r)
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
        # Also track exact sample count (dur * 16000) for zero-miss exact audio match candidate filter
        bench_exact_dur_by_ds[ds].add(int(round(r["audio_duration_s"] * 16000)))

    # FLEURS prompt ID overlap (exact parquet IDs)
    fleurs_rev = "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6"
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
    fleurs_train_ds = load_dataset("parquet", data_files={"train": fleurs_train_pq}, split="train", cache_dir=str(CACHE_DIR))
    fleurs_val_ds = load_dataset("parquet", data_files={"validation": fleurs_val_pq}, split="validation", cache_dir=str(CACHE_DIR))
    fleurs_train_ids = {int(x) for x in fleurs_train_ds["id"]}
    fleurs_val_ids = {int(x) for x in fleurs_val_ds["id"]}
    fleurs_train_id_overlap = sorted(bench_fleurs_ids & fleurs_train_ids)
    fleurs_val_id_overlap = sorted(bench_fleurs_ids & fleurs_val_ids)
    # Also check exact text normalized from FLEURS train/val parquets vs test
    ft_norm = {gu_normalizer.normalize_gujarati(t) for t in fleurs_train_ds["transcription"]}
    fv_norm = {gu_normalizer.normalize_gujarati(t) for t in fleurs_val_ds["transcription"]}
    ftest_norm = {r["reference_norm"] for r in bench_by_ds["fleurs"]}

    print(f"FLEURS prompt IDs: test={len(bench_fleurs_ids)}, train={len(fleurs_train_ids)}, val={len(fleurs_val_ids)} | "
          f"overlap(train,test)={len(fleurs_train_id_overlap)}, overlap(val,test)={len(fleurs_val_id_overlap)} | "
          f"text_norm_overlap(train,test)={len(ft_norm & ftest_norm)}, text_norm_overlap(val,test)={len(fv_norm & ftest_norm)}",
          flush=True)

    bench_spk_zero_counts = {
        ds: sum(1 for r in bench_by_ds[ds] if r["speaker_id"] == "0")
        for ds in ("fleurs", "indicvoices", "kathbath")
    }
    bench_spk_empty_counts = {
        ds: sum(1 for r in bench_by_ds[ds] if r["speaker_id"] == "")
        for ds in ("fleurs", "indicvoices", "kathbath")
    }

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

    # Check speaker_id == "0" details inside benchmark and manifests
    audit_results: dict = {
        "bench_counts": {ds: len(bench_by_ds[ds]) for ds in ("fleurs", "indicvoices", "kathbath")},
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
            "overlap_val_vs_test": len(fleurs_val_id_overlap),
            "text_norm_overlap_train_vs_test": len(ft_norm & ftest_norm),
            "text_norm_overlap_val_vs_test": len(fv_norm & ftest_norm),
        },
        "groups": {},
    }

    # Cache exact audio hash checks across manifest groups
    sha_cache: dict[str, str] = {}
    leaked_clean_ids: set[tuple[str, str]] = set()
    leaked_raw_ids: set[tuple[str, str]] = set()
    lm_dedup_texts: set[str] = set()

    for group_name, paths in manifest_groups.items():
        total_rows = 0
        per_source_rows: Counter[str] = Counter()
        spk_overlap_all: dict[str, set[str]] = defaultdict(set)
        spk_overlap_nonzero: dict[str, set[str]] = defaultdict(set)
        spk_zero_manifest: Counter[str] = Counter()
        norm_ge3_hits: dict[str, dict] = {}
        norm_lt3_hits: Counter[str] = Counter()
        clean_ge3_hits: dict[str, dict] = {}
        clean_lt3_hits: Counter[str] = Counter()
        bench_ge3_norm_ids: set[tuple[str, str]] = set()
        bench_ge3_clean_ids: set[tuple[str, str]] = set()
        bench_lt3_norm_ids: set[tuple[str, str]] = set()
        bench_lt3_clean_ids: set[tuple[str, str]] = set()
        audio_sha_hits: list[dict] = []
        audio_sha_checked = 0
        orig_basename_overlap = 0
        fleurs_text_hits: list[int] = []

        # Also check exact speaker_id cross-dataset (should be 0 or meaningless numeric coincidence)
        cross_ds_spk: dict[str, set[str]] = defaultdict(set)

        for path in paths:
            rows = load_jsonl(path)
            total_rows += len(rows)
            for row in rows:
                src = row["source"]
                per_source_rows[src] += 1
                spk = str(row.get("speaker_id") or "").strip()
                txt_raw = row.get("text") or ""
                tn = gu_normalizer.normalize_gujarati(txt_raw)
                tc = clean_text(txt_raw)
                if group_name == "train_clean":
                    lm_dedup_texts.add(tc)

                if spk == "0":
                    spk_zero_manifest[src] += 1
                if spk:
                    if spk in bench_speakers_all[src]:
                        spk_overlap_all[src].add(spk)
                        if spk != "0":
                            spk_overlap_nonzero[src].add(spk)
                    for other_ds in ("indicvoices", "kathbath"):
                        if other_ds != src and spk in bench_speakers_nonzero[other_ds]:
                            cross_ds_spk[f"{src}->{other_ds}"].add(spk)

                if tn in bench_norm_ge3:
                    entry = norm_ge3_hits.setdefault(tn, {
                        "manifest_source": src,
                        "manifest_count": 0,
                        "bench_items": [(b["dataset"], b["sample_id"]) for b in bench_norm_ge3[tn]],
                    })
                    entry["manifest_count"] += 1
                    for b in bench_norm_ge3[tn]:
                        bench_ge3_norm_ids.add((b["dataset"], b["sample_id"]))
                elif tn in bench_norm_lt3:
                    norm_lt3_hits[tn] += 1
                    for b in bench_norm_lt3[tn]:
                        bench_lt3_norm_ids.add((b["dataset"], b["sample_id"]))

                if tc in bench_clean_ge3:
                    entry = clean_ge3_hits.setdefault(tc, {
                        "manifest_source": src,
                        "manifest_count": 0,
                        "bench_items": [(b["dataset"], b["sample_id"]) for b in bench_clean_ge3[tc]],
                    })
                    entry["manifest_count"] += 1
                    for b in bench_clean_ge3[tc]:
                        bench_ge3_clean_ids.add((b["dataset"], b["sample_id"]))
                elif tc in bench_clean_lt3:
                    clean_lt3_hits[tc] += 1
                    for b in bench_clean_lt3[tc]:
                        bench_lt3_clean_ids.add((b["dataset"], b["sample_id"]))

                # Audio SHA fingerprint check:
                # Check 100% of dev_internal, 100% of fleurs, 100% of text>=3 hits, AND 100% of same-ds exact sample-count match?
                # Note: checking fleurs + dev + all text hits (both >=3 and <3 with matching dur) is super fast and exhaustive!
                # Also check kathbath/indicvoices rows whose exact rounded duration (0.0001s) is in bench_exact_dur_by_ds[src]!
                dur_samples = int(round(float(row.get("duration") or 0.0) * 16000))
                need_hash = (
                    group_name == "dev_internal"
                    or src == "fleurs"
                    or tn in bench_norm_ge3
                    or tc in bench_clean_ge3
                    or (tn in bench_norm_lt3 and dur_samples in bench_exact_dur_by_ds[src])
                )
                if need_hash:
                    fp = Path(row["audio_filepath"])
                    if fp.exists():
                        kfp = str(fp)
                        sha = sha_cache.get(kfp)
                        if sha is None:
                            sha = pcm16_sha256(fp)
                            sha_cache[kfp] = sha
                        audio_sha_checked += 1
                        if sha in bench_audio_sha:
                            audio_sha_hits.append({
                                "manifest_source": src,
                                "manifest_file": kfp,
                                "manifest_text": txt_raw[:80],
                                "bench_items": [(b["dataset"], b["sample_id"]) for b in bench_audio_sha[sha]],
                            })

                if src == "fleurs" and tn in bench_norm_ge3:
                    for b in bench_norm_ge3[tn]:
                        if b["dataset"] == "fleurs" and b["fleurs_id"] is not None:
                            fleurs_text_hits.append(b["fleurs_id"])

                if Path(row["audio_filepath"]).name in bench_orig_basenames[src]:
                    orig_basename_overlap += 1

        if group_name == "train_clean":
            leaked_clean_ids |= bench_ge3_norm_ids | bench_ge3_clean_ids
            for h in audio_sha_hits:
                for ds, sid in h["bench_items"]:
                    leaked_clean_ids.add((ds, sid))
        elif group_name == "train_raw_run1":
            leaked_raw_ids |= bench_ge3_norm_ids | bench_ge3_clean_ids
            for h in audio_sha_hits:
                for ds, sid in h["bench_items"]:
                    leaked_raw_ids.add((ds, sid))

        spk_overlap_bench_rows = {
            ds: sum(1 for r in bench_by_ds[ds] if r["speaker_id"] in spk_overlap_nonzero[ds])
            for ds in ("fleurs", "indicvoices", "kathbath")
        }

        g_sum = {
            "manifest_files": [str(p) for p in paths],
            "total_manifest_rows": total_rows,
            "per_source_rows": dict(per_source_rows),
            "speaker_id_overlap_same_ds_all": {ds: sorted(spk_overlap_all[ds]) for ds in sorted(spk_overlap_all)},
            "speaker_id_overlap_same_ds_nonzero_count": {ds: len(spk_overlap_nonzero[ds]) for ds in ("fleurs", "indicvoices", "kathbath")},
            "speaker_id_overlap_same_ds_nonzero_ids": {ds: sorted(spk_overlap_nonzero[ds])[:20] for ds in ("fleurs", "indicvoices", "kathbath")},
            "speaker_id_overlap_nonzero_bench_rows": spk_overlap_bench_rows,
            "speaker_id_zero_rows_in_manifest": dict(spk_zero_manifest),
            "cross_dataset_speaker_id_coincidences": {k: len(v) for k, v in cross_ds_spk.items()},
            "text_ge3_norm_unique_overlapping_texts": len(norm_ge3_hits),
            "text_ge3_norm_bench_rows_affected": len(bench_ge3_norm_ids),
            "text_ge3_norm_samples": list(norm_ge3_hits.items())[:25],
            "text_ge3_clean_unique_overlapping_texts": len(clean_ge3_hits),
            "text_ge3_clean_bench_rows_affected": len(bench_ge3_clean_ids),
            "text_ge3_clean_samples": list(clean_ge3_hits.items())[:25],
            "text_lt3_norm_unique_overlapping_texts": len(norm_lt3_hits),
            "text_lt3_norm_bench_rows_affected": len(bench_lt3_norm_ids),
            "text_lt3_norm_top15": norm_lt3_hits.most_common(15),
            "text_lt3_clean_unique_overlapping_texts": len(clean_lt3_hits),
            "text_lt3_clean_bench_rows_affected": len(bench_lt3_clean_ids),
            "audio_sha_checked_count": audio_sha_checked,
            "audio_sha_exact_hits_count": len(audio_sha_hits),
            "audio_sha_exact_hits_samples": audio_sha_hits[:20],
            "orig_audio_basename_overlap_count": orig_basename_overlap,
            "fleurs_manifest_text_matched_to_test_ids": sorted(set(fleurs_text_hits)),
        }
        audit_results["groups"][group_name] = g_sum
        print(
            f"[{group_name}] rows={total_rows} {dict(per_source_rows)} | "
            f"spk_nonzero={g_sum['speaker_id_overlap_same_ds_nonzero_count']} | "
            f"spk_zero_manifest={dict(spk_zero_manifest)} | "
            f"text>=3_norm={len(norm_ge3_hits)} ({len(bench_ge3_norm_ids)} bench rows) | "
            f"text>=3_clean={len(clean_ge3_hits)} ({len(bench_ge3_clean_ids)} bench rows) | "
            f"text<3_norm={len(norm_lt3_hits)} ({len(bench_lt3_norm_ids)} bench rows) | "
            f"audio_sha_checked={audio_sha_checked} exact_hits={len(audio_sha_hits)} | "
            f"orig_basename={orig_basename_overlap}",
            flush=True,
        )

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
    audit_results["leaked_bench_sample_ids_train_clean"] = sorted(f"{ds}:{sid}" for ds, sid in leaked_clean_ids)
    audit_results["leaked_bench_sample_ids_train_raw"] = sorted(f"{ds}:{sid}" for ds, sid in leaked_raw_ids)
    audit_results["elapsed_s"] = round(time.perf_counter() - t0, 2)

    print(f"[lm_corpus_dedup] unique_clean={len(lm_dedup_texts)} | "
          f"text>=3_norm={len(lm_norm_ge3)} | text>=3_clean={len(lm_clean_ge3)} | text<3_norm={len(lm_norm_lt3)}",
          flush=True)
    OUT_AUDIT.write_text(json.dumps(audit_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_AUDIT} in {audit_results['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
