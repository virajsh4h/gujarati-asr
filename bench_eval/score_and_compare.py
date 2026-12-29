#!/usr/bin/env python3
"""Official scoring, harness parity verification, drift breakdown, digit/latin/<unk>
diagnostic, leak-free subset check, and 10,000-resample paired bootstrap tests.
"""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

REPO_ROOT = Path("/home/meghm/guj-asr")
BENCH_ROOT = REPO_ROOT / "bench_eval/gujarati-asr-bench"
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import gu_normalizer  # noqa: E402
from gujasr import metrics as gm  # noqa: E402
from guj_asr.diagnostics import detect_scripts, strip_matras  # noqa: E402

DATA_DIR = REPO_ROOT / "bench_eval/data"
OUT_DIR = REPO_ROOT / "runs/run4_ngpu_lm/blind_bench"
BODHAN_CSV = DATA_DIR / "bodhan.csv"
SRAVAANI_CSV = DATA_DIR / "sravaani.csv"
RUN4_CSV = OUT_DIR / "sravaani_run4_wiseft_bpe8.csv"
AUDIT_JSON = OUT_DIR / "leakage_audit.json"
TIMING_JSON = OUT_DIR / "timing.json"
SUMMARY_JSON = OUT_DIR / "summary.json"
DATASET_ORDER = ("fleurs", "indicvoices", "kathbath")

ASCII_DIGIT_RE = re.compile(r"[0-9]")
GUJ_DIGIT_RE = re.compile(r"[\u0AE6-\u0AEF]")
LATIN_RE = re.compile(r"[A-Za-z]")
NON_GUJ_ALPHA_RE = re.compile(r"[^\u0A80-\u0AFF\s0-9]")


def load_and_rescore(path: Path) -> dict[str, list[dict]]:
    """Load CSV and recompute normalized refs/hyps and flags verbatim via gu_normalizer."""
    grouped: dict[str, list[dict]] = {d: [] for d in DATASET_ORDER}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            ref_raw = row["reference_raw"]
            hyp_raw = row["hypothesis_raw"]
            m = gu_normalizer.compute_utterance_metrics(ref_raw, hyp_raw)
            rec = {
                "dataset": ds,
                "sample_id": row["sample_id"],
                "row_index": int(row["row_index"]),
                "audio_duration_s": float(row["audio_duration_s"] or 0.0),
                "latency_s": float(row.get("latency_s") or 0.0),
                "reference_raw": ref_raw,
                "hypothesis_raw": hyp_raw,
                "reference_norm": m["ref_norm"],
                "hypothesis_norm": m["hyp_norm"],
                "stored_ref_norm": row["reference_norm"],
                "stored_hyp_norm": row["hypothesis_norm"],
                "stored_script_drift": int(row["script_drift"]),
                "stored_loop_flag": int(row["loop_flag"]),
                "script_drift": int(m["script_drift"]),
                "drift_ratio": float(m["drift_ratio"]),
                "loop_flag": int(m["loop_flag"]),
                "failure_tag": row.get("failure_tag", ""),
            }
            grouped[ds].append(rec)
    for ds in DATASET_ORDER:
        grouped[ds].sort(key=lambda r: r["sample_id"])
    return grouped


def wrong_script_breakdown(rows: list[dict]) -> dict[str, int]:
    c: Counter[str] = Counter()
    for r in rows:
        non_guj = detect_scripts(r["hypothesis_raw"])
        if non_guj:
            c[non_guj.most_common(1)[0][0]] += 1
    return dict(c.most_common())


def score_model(grouped: dict[str, list[dict]], reps_ci: int = 2000, seed_ci: int = 0) -> dict:
    per_ds = {}
    char_counts_list = []
    word_counts_list = []
    cers = []
    wers = []
    total_drift = 0
    total_loop = 0
    total_any_non_guj = 0
    for ds in DATASET_ORDER:
        rows = grouped[ds]
        refs = [r["reference_norm"] for r in rows]
        hyps = [r["hypothesis_norm"] for r in rows]
        c_cnt = gm.counts(refs, hyps, "char")
        w_cnt = gm.counts(refs, hyps, "word")
        c_lo, c_hi = gm.bootstrap_ci(c_cnt, reps=reps_ci, seed=seed_ci)
        w_lo, w_hi = gm.bootstrap_ci(w_cnt, reps=reps_ci, seed=seed_ci)
        dur_s = sum(r["audio_duration_s"] for r in rows)
        lat_s = sum(r["latency_s"] for r in rows)
        drift_n = sum(r["script_drift"] for r in rows)
        loop_n = sum(r["loop_flag"] for r in rows)
        any_non_guj_n = sum(1 for r in rows if detect_scripts(r["hypothesis_raw"]))
        per_ds[ds] = {
            "n": len(rows),
            "char_n": c_cnt.n,
            "word_n": w_cnt.n,
            "cer_pct": round(c_cnt.rate, 4),
            "cer_ci95": [round(c_lo, 4), round(c_hi, 4)],
            "wer_pct": round(w_cnt.rate, 4),
            "wer_ci95": [round(w_lo, 4), round(w_hi, 4)],
            "script_drift_count": drift_n,
            "script_drift_pct": round(100.0 * drift_n / len(rows), 3),
            "any_non_guj_script_count": any_non_guj_n,
            "any_non_guj_script_pct": round(100.0 * any_non_guj_n / len(rows), 3),
            "wrong_scripts_by_row": wrong_script_breakdown(rows),
            "loop_count": loop_n,
            "loop_pct": round(100.0 * loop_n / len(rows), 3),
            "audio_s": round(dur_s, 2),
            "latency_s": round(lat_s, 2),
            "rtf": round(lat_s / max(dur_s, 1e-6), 5),
        }
        char_counts_list.append(c_cnt)
        word_counts_list.append(w_cnt)
        cers.append(c_cnt.rate)
        wers.append(w_cnt.rate)
        total_drift += drift_n
        total_loop += loop_n
        total_any_non_guj += any_non_guj_n

    m_cer_lo, m_cer_hi = gm.bootstrap_macro(char_counts_list, reps=reps_ci, seed=seed_ci)
    m_wer_lo, m_wer_hi = gm.bootstrap_macro(word_counts_list, reps=reps_ci, seed=seed_ci)
    return {
        "total_n": sum(len(grouped[d]) for d in DATASET_ORDER),
        "macro_cer_pct": round(gm.macro(cers), 4),
        "macro_cer_ci95": [round(m_cer_lo, 4), round(m_cer_hi, 4)],
        "macro_wer_pct": round(gm.macro(wers), 4),
        "macro_wer_ci95": [round(m_wer_lo, 4), round(m_wer_hi, 4)],
        "total_script_drift_count": total_drift,
        "total_any_non_guj_script_count": total_any_non_guj,
        "total_loop_count": total_loop,
        "per_dataset": per_ds,
    }


def stratified_macro_paired_bootstrap(
    left_grouped: dict[str, list[dict]],
    right_grouped: dict[str, list[dict]],
    unit: str,
    reps: int = 10_000,
    seed: int = 42,
) -> dict:
    """Stratified paired bootstrap matching exact equal-3-dataset Macro CER/WER.
    delta = left - right (negative means left is BETTER than right).
    """
    rng = np.random.default_rng(seed)
    left_boot_rates = []
    right_boot_rates = []
    per_ds_results = {}
    point_left = []
    point_right = []

    for ds in DATASET_ORDER:
        l_rows = left_grouped[ds]
        r_rows = right_grouped[ds]
        assert [x["sample_id"] for x in l_rows] == [x["sample_id"] for x in r_rows], f"Misaligned {ds}"
        l_cnt = gm.counts([x["reference_norm"] for x in l_rows], [x["hypothesis_norm"] for x in l_rows], unit)
        r_cnt = gm.counts([x["reference_norm"] for x in r_rows], [x["hypothesis_norm"] for x in r_rows], unit)
        assert l_cnt.n == r_cnt.n and np.array_equal(l_cnt.lengths, r_cnt.lengths), f"Ref len mismatch {ds}/{unit}"

        idx = rng.integers(0, l_cnt.n, size=(reps, l_cnt.n))
        base = np.maximum(l_cnt.lengths[idx].sum(axis=1), 1)
        l_rates = 100.0 * l_cnt.edits[idx].sum(axis=1) / base
        r_rates = 100.0 * r_cnt.edits[idx].sum(axis=1) / base
        deltas = l_rates - r_rates
        lo, hi = np.quantile(deltas, [0.025, 0.975])
        below = float(np.mean(deltas <= 0))
        above = float(np.mean(deltas >= 0))
        p_val = min(1.0, 2.0 * min(below, above))
        per_ds_results[ds] = {
            "n": l_cnt.n,
            "left_rate": round(l_cnt.rate, 4),
            "right_rate": round(r_cnt.rate, 4),
            "delta": round(l_cnt.rate - r_cnt.rate, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_value": round(p_val, 6),
            "p_bound": f"<{2.0 / reps:.4f}" if p_val == 0.0 else f"{p_val:.6f}",
            "frac_left_better_or_equal": round(below, 5),
        }
        left_boot_rates.append(l_rates)
        right_boot_rates.append(r_rates)
        point_left.append(l_cnt.rate)
        point_right.append(r_cnt.rate)

    m_left = np.mean(np.vstack(left_boot_rates), axis=0)
    m_right = np.mean(np.vstack(right_boot_rates), axis=0)
    m_deltas = m_left - m_right
    m_lo, m_hi = np.quantile(m_deltas, [0.025, 0.975])
    m_below = float(np.mean(m_deltas <= 0))
    m_above = float(np.mean(m_deltas >= 0))
    m_p = min(1.0, 2.0 * min(m_below, m_above))

    return {
        "unit": unit,
        "reps": reps,
        "seed": seed,
        "sign_convention": "delta = run4 - baseline (negative means run4 is BETTER / lower error)",
        "macro": {
            "left_rate": round(gm.macro(point_left), 4),
            "right_rate": round(gm.macro(point_right), 4),
            "delta": round(gm.macro(point_left) - gm.macro(point_right), 4),
            "ci95": [round(float(m_lo), 4), round(float(m_hi), 4)],
            "p_value": round(m_p, 6),
            "p_bound": f"<{2.0 / reps:.4f}" if m_p == 0.0 else f"{m_p:.6f}",
            "frac_left_better_or_equal": round(m_below, 5),
        },
        "per_dataset": per_ds_results,
    }


def subset_rates(rows_map: dict[str, list[dict]], keep_ids: set[str], ds: str) -> dict:
    sub = [r for r in rows_map[ds] if r["sample_id"] in keep_ids]
    if not sub:
        return {"n": 0}
    refs = [r["reference_norm"] for r in sub]
    hyps = [r["hypothesis_norm"] for r in sub]
    c = gm.counts(refs, hyps, "char")
    w = gm.counts(refs, hyps, "word")
    drift_n = sum(r["script_drift"] for r in sub)
    any_non_guj = sum(1 for r in sub if detect_scripts(r["hypothesis_raw"]))
    imperfect = sum(1 for a, b in zip(refs, hyps) if a != b)
    matra_only = sum(1 for a, b in zip(refs, hyps) if a != b and strip_matras(a) == strip_matras(b))
    space_only = sum(1 for a, b in zip(refs, hyps) if a != b and a.replace(" ", "") == b.replace(" ", ""))
    return {
        "n": len(sub),
        "cer_pct": round(c.rate, 4),
        "wer_pct": round(w.rate, 4),
        "char_edits": int(c.edits.sum()),
        "char_total": int(c.lengths.sum()),
        "script_drift_count": drift_n,
        "script_drift_pct": round(100.0 * drift_n / len(sub), 3),
        "any_non_guj_script_count": any_non_guj,
        "imperfect": imperfect,
        "matra_only": matra_only,
        "space_only": space_only,
    }


def main() -> None:
    bodhan = load_and_rescore(BODHAN_CSV)
    sravaani = load_and_rescore(SRAVAANI_CSV)
    run4 = load_and_rescore(RUN4_CSV)

    # Check alignment across all 3 CSVs
    for ds in DATASET_ORDER:
        ids_b = [r["sample_id"] for r in bodhan[ds]]
        ids_s = [r["sample_id"] for r in sravaani[ds]]
        ids_4 = [r["sample_id"] for r in run4[ds]]
        assert ids_b == ids_s == ids_4, f"Sample ID misalignment on {ds}!"
        for rb, rs, r4 in zip(bodhan[ds], sravaani[ds], run4[ds]):
            assert rb["reference_norm"] == rs["reference_norm"] == r4["reference_norm"], (
                f"ref_norm mismatch at {rb['sample_id']}"
            )
    print("Alignment verified across bodhan, sravaani, run4: 6,873/6,873 identical reference_norm!", flush=True)

    # Check stored vs recomputed drift flags on official CSVs
    for name, g in (("bodhan", bodhan), ("sravaani", sravaani), ("run4", run4)):
        rn_diff = sum(1 for d in DATASET_ORDER for r in g[d] if r["reference_norm"] != r["stored_ref_norm"])
        hn_diff = sum(1 for d in DATASET_ORDER for r in g[d] if r["hypothesis_norm"] != r["stored_hyp_norm"])
        dr_diff = sum(1 for d in DATASET_ORDER for r in g[d] if r["script_drift"] != r["stored_script_drift"])
        print(f"Rescore consistency [{name}]: ref_norm_diff={rn_diff}, hyp_norm_diff={hn_diff}, drift_diff={dr_diff}", flush=True)

    # 1. Official harness parity (reps=2000, seed=0) + full scores
    scores_2k = {
        "bodhan": score_model(bodhan, reps_ci=2000, seed_ci=0),
        "sravaani": score_model(sravaani, reps_ci=2000, seed_ci=0),
        "run4_winner": score_model(run4, reps_ci=2000, seed_ci=0),
    }
    print("\n=== OFFICIAL HARNESS PARITY & LEADERBOARD (2000 resamples, seed=0) ===", flush=True)
    for k in ("bodhan", "sravaani", "run4_winner"):
        s = scores_2k[k]
        print(
            f"{k:12s} | MACRO CER={s['macro_cer_pct']:.4f}% (CI {s['macro_cer_ci95'][0]:.2f}-{s['macro_cer_ci95'][1]:.2f}) | "
            f"MACRO WER={s['macro_wer_pct']:.4f}% | "
            f"F={s['per_dataset']['fleurs']['cer_pct']:.2f}/{s['per_dataset']['fleurs']['wer_pct']:.2f} "
            f"IV={s['per_dataset']['indicvoices']['cer_pct']:.2f}/{s['per_dataset']['indicvoices']['wer_pct']:.2f} "
            f"KB={s['per_dataset']['kathbath']['cer_pct']:.2f}/{s['per_dataset']['kathbath']['wer_pct']:.2f} | "
            f"drift={s['total_script_drift_count']} loop={s['total_loop_count']}",
            flush=True,
        )

    # Check exact official parity against leaderboard.md (2 decimal places)
    # Also verify using CSV's stored reference_norm/hypothesis_norm (for the 9 rows where HF CSV differs from repo gu_normalizer.py)
    print("\n--- Checking official CSV stored-norm parity (should match leaderboard.md) ---", flush=True)
    for name, path in (("bodhan", BODHAN_CSV), ("sravaani", SRAVAANI_CSV)):
        st_g: dict[str, list[dict]] = {d: [] for d in DATASET_ORDER}
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                st_g[row["dataset"]].append(row)
        cers_s = [gm.counts([r["reference_norm"] for r in st_g[d]], [r["hypothesis_norm"] for r in st_g[d]], "char").rate for d in DATASET_ORDER]
        wers_s = [gm.counts([r["reference_norm"] for r in st_g[d]], [r["hypothesis_norm"] for r in st_g[d]], "word").rate for d in DATASET_ORDER]
        print(f"  stored-norm {name:8s} | MACRO CER={gm.macro(cers_s):.4f}% | MACRO WER={gm.macro(wers_s):.4f}% | "
              f"F={cers_s[0]:.4f} IV={cers_s[1]:.4f} KB={cers_s[2]:.4f}", flush=True)

    parity_checks = {
        "bodhan_macro_cer_pct": (scores_2k["bodhan"]["macro_cer_pct"], 4.26),
        "bodhan_macro_wer_pct": (scores_2k["bodhan"]["macro_wer_pct"], 14.58),
        "sravaani_macro_cer_pct": (scores_2k["sravaani"]["macro_cer_pct"], 5.12),
        "sravaani_macro_wer_pct": (scores_2k["sravaani"]["macro_wer_pct"], 17.01),
    }
    for k, (got, exp) in parity_checks.items():
        ok = round(got, 2) == exp
        print(f"  PARITY {k}: got={got:.4f} (round2={got:.2f}) expected={exp:.2f} -> {'PASS' if ok else 'DIFF!'}", flush=True)

    # Also compute 10,000-resample seed=42 CI for Run 4
    run4_ci_10k = score_model(run4, reps_ci=10_000, seed_ci=42)

    # 2. Paired Bootstrap Significance Tests (10,000 resamples, seed=42)
    boot = {
        "run4_vs_bodhan_cer": stratified_macro_paired_bootstrap(run4, bodhan, "char", reps=10_000, seed=42),
        "run4_vs_bodhan_wer": stratified_macro_paired_bootstrap(run4, bodhan, "word", reps=10_000, seed=42),
        "run4_vs_sravaani_cer": stratified_macro_paired_bootstrap(run4, sravaani, "char", reps=10_000, seed=42),
        "run4_vs_sravaani_wer": stratified_macro_paired_bootstrap(run4, sravaani, "word", reps=10_000, seed=42),
    }
    print("\n=== PAIRED BOOTSTRAP (10,000 resamples, seed=42; delta = run4 - baseline) ===", flush=True)
    for k, res in boot.items():
        m = res["macro"]
        print(f"{k:22s} | MACRO Δ={m['delta']:+.4f} pp | 95% CI [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] | p={m['p_bound']}", flush=True)
        for ds in DATASET_ORDER:
            d = res["per_dataset"][ds]
            print(f"    {ds:12s}: Δ={d['delta']:+.4f} pp | 95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | p={d['p_bound']}", flush=True)

    # 3. IndicVoices DRIFT vs NON-DRIFT breakdown (defined by sravaani.csv script_drift == 1)
    iv_drift_ids = {r["sample_id"] for r in sravaani["indicvoices"] if r["script_drift"] == 1}
    iv_nondrift_ids = {r["sample_id"] for r in sravaani["indicvoices"] if r["script_drift"] == 0}
    kb_drift_ids = {r["sample_id"] for r in sravaani["kathbath"] if r["script_drift"] == 1}
    drift_breakdown = {
        "indicvoices_sravaani_drift": {
            "count": len(iv_drift_ids),
            "sravaani": subset_rates(sravaani, iv_drift_ids, "indicvoices"),
            "bodhan": subset_rates(bodhan, iv_drift_ids, "indicvoices"),
            "run4_winner": subset_rates(run4, iv_drift_ids, "indicvoices"),
        },
        "indicvoices_sravaani_nondrift": {
            "count": len(iv_nondrift_ids),
            "sravaani": subset_rates(sravaani, iv_nondrift_ids, "indicvoices"),
            "bodhan": subset_rates(bodhan, iv_nondrift_ids, "indicvoices"),
            "run4_winner": subset_rates(run4, iv_nondrift_ids, "indicvoices"),
        },
        "kathbath_sravaani_drift": {
            "count": len(kb_drift_ids),
            "sravaani": subset_rates(sravaani, kb_drift_ids, "kathbath"),
            "bodhan": subset_rates(bodhan, kb_drift_ids, "kathbath"),
            "run4_winner": subset_rates(run4, kb_drift_ids, "kathbath"),
        },
    }
    print(f"\n=== DRIFT BREAKDOWN (IndicVoices: {len(iv_drift_ids)} drift / {len(iv_nondrift_ids)} non-drift; Kathbath: {len(kb_drift_ids)} drift) ===", flush=True)
    for grp_name, grp in drift_breakdown.items():
        print(f"  [{grp_name}] n={grp['count']}", flush=True)
        for m in ("sravaani", "bodhan", "run4_winner"):
            x = grp[m]
            print(f"    {m:12s}: CER={x.get('cer_pct')}% WER={x.get('wer_pct')}% drift={x.get('script_drift_count')} "
                  f"any_non_guj={x.get('any_non_guj_script_count')} matra_only={x.get('matra_only')} space_only={x.get('space_only')}", flush=True)

    # 4. Digits / Latin / Punctuation / <unk> diagnostic
    digit_diag = {}
    all_char_stats = {
        "refs_with_ascii_digits": 0,
        "refs_with_guj_digits": 0,
        "refs_with_any_digit": 0,
        "refs_with_latin": 0,
        "refs_with_other_non_guj": 0,
        "run4_hyps_with_unk": 0,
        "run4_hyps_empty": 0,
        "run4_hyps_with_digits": 0,
        "run4_hyps_with_latin": 0,
        "bodhan_hyps_with_digits": 0,
        "sravaani_hyps_with_digits": 0,
    }
    for ds in DATASET_ORDER:
        digit_ids = set()
        nodigit_ids = set()
        latin_ids = set()
        for r4, rb, rs in zip(run4[ds], bodhan[ds], sravaani[ds]):
            raw = r4["reference_raw"]
            has_a = bool(ASCII_DIGIT_RE.search(raw))
            has_g = bool(GUJ_DIGIT_RE.search(raw))
            has_d = has_a or has_g
            has_l = bool(LATIN_RE.search(raw))
            if has_a:
                all_char_stats["refs_with_ascii_digits"] += 1
            if has_g:
                all_char_stats["refs_with_guj_digits"] += 1
            if has_d:
                all_char_stats["refs_with_any_digit"] += 1
                digit_ids.add(r4["sample_id"])
            else:
                nodigit_ids.add(r4["sample_id"])
            if has_l:
                all_char_stats["refs_with_latin"] += 1
                latin_ids.add(r4["sample_id"])
            if detect_scripts(raw):
                all_char_stats["refs_with_other_non_guj"] += 1
            if "<unk>" in r4["hypothesis_raw"] or "\u2581" in r4["hypothesis_raw"] or "⁇" in r4["hypothesis_raw"]:
                all_char_stats["run4_hyps_with_unk"] += 1
            if not r4["hypothesis_raw"].strip():
                all_char_stats["run4_hyps_empty"] += 1
            if ASCII_DIGIT_RE.search(r4["hypothesis_raw"]) or GUJ_DIGIT_RE.search(r4["hypothesis_raw"]):
                all_char_stats["run4_hyps_with_digits"] += 1
            if LATIN_RE.search(r4["hypothesis_raw"]):
                all_char_stats["run4_hyps_with_latin"] += 1
            if ASCII_DIGIT_RE.search(rb["hypothesis_raw"]) or GUJ_DIGIT_RE.search(rb["hypothesis_raw"]):
                all_char_stats["bodhan_hyps_with_digits"] += 1
            if ASCII_DIGIT_RE.search(rs["hypothesis_raw"]) or GUJ_DIGIT_RE.search(rs["hypothesis_raw"]):
                all_char_stats["sravaani_hyps_with_digits"] += 1

        digit_diag[ds] = {
            "digit_rows": {
                "n": len(digit_ids),
                "run4_winner": subset_rates(run4, digit_ids, ds),
                "bodhan": subset_rates(bodhan, digit_ids, ds),
                "sravaani": subset_rates(sravaani, digit_ids, ds),
            },
            "digit_free_rows": {
                "n": len(nodigit_ids),
                "run4_winner": subset_rates(run4, nodigit_ids, ds),
                "bodhan": subset_rates(bodhan, nodigit_ids, ds),
                "sravaani": subset_rates(sravaani, nodigit_ids, ds),
            },
            "latin_rows": {
                "n": len(latin_ids),
                "run4_winner": subset_rates(run4, latin_ids, ds),
                "bodhan": subset_rates(bodhan, latin_ids, ds),
                "sravaani": subset_rates(sravaani, latin_ids, ds),
            },
        }
    print("\n=== DIGIT / LATIN / <unk> DIAGNOSTIC ===", flush=True)
    print(json.dumps(all_char_stats, indent=2), flush=True)
    for ds in DATASET_ORDER:
        dd = digit_diag[ds]
        print(f"  [{ds}] digit_n={dd['digit_rows']['n']} | "
              f"run4={dd['digit_rows']['run4_winner'].get('cer_pct')}% "
              f"bodhan={dd['digit_rows']['bodhan'].get('cer_pct')}% "
              f"sravaani={dd['digit_rows']['sravaani'].get('cer_pct')}% || "
              f"digit_free_n={dd['digit_free_rows']['n']} | "
              f"run4={dd['digit_free_rows']['run4_winner'].get('cer_pct')}% "
              f"bodhan={dd['digit_free_rows']['bodhan'].get('cer_pct')}% "
              f"sravaani={dd['digit_free_rows']['sravaani'].get('cer_pct')}%", flush=True)

    # 5. Strictly leak-free subset metrics (in case leakage_audit found ANY hit)
    leak_free_summary = {}
    if AUDIT_JSON.exists():
        audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        leaked_clean = set(audit.get("leaked_bench_sample_ids_train_clean", []))
        leaked_raw = set(audit.get("leaked_bench_sample_ids_train_raw", []))
        leaked_union = leaked_clean | leaked_raw
        if leaked_union:
            print(f"\n=== STRICTLY LEAK-FREE SUBSET (excluding {len(leaked_union)} union rows) ===", flush=True)
            lf_models = {}
            for m_name, g in (("bodhan", bodhan), ("sravaani", sravaani), ("run4_winner", run4)):
                sub_g = {
                    ds: [r for r in g[ds] if f"{ds}:{r['sample_id']}" not in leaked_union]
                    for ds in DATASET_ORDER
                }
                lf_models[m_name] = score_model(sub_g, reps_ci=2000, seed_ci=0)
                print(f"  {m_name:12s} | n={lf_models[m_name]['total_n']} | MACRO CER={lf_models[m_name]['macro_cer_pct']:.4f}% | "
                      f"MACRO WER={lf_models[m_name]['macro_wer_pct']:.4f}%", flush=True)
            leak_free_summary = {
                "excluded_union_count": len(leaked_union),
                "excluded_train_clean": sorted(leaked_clean),
                "excluded_train_raw": sorted(leaked_raw),
                "scores": lf_models,
            }
        else:
            leak_free_summary = {"excluded_union_count": 0, "note": "0 leaked rows found across train_clean and train_raw"}

    # Save exact error analysis summary for Run 4 (pure matra/space on non-drift, sample drift rows if any)
    run4_drift_examples = [
        {"dataset": ds, "sample_id": r["sample_id"], "ref": r["reference_raw"], "hyp": r["hypothesis_raw"],
         "drift_ratio": r["drift_ratio"], "non_guj_scripts": dict(detect_scripts(r["hypothesis_raw"]))}
        for ds in DATASET_ORDER for r in run4[ds] if r["script_drift"] == 1
    ]
    run4_loop_examples = [
        {"dataset": ds, "sample_id": r["sample_id"], "ref": r["reference_raw"], "hyp": r["hypothesis_raw"]}
        for ds in DATASET_ORDER for r in run4[ds] if r["loop_flag"] == 1
    ]

    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}

    summary = {
        "timing": timing,
        "harness_parity_checks": {
            k: {"got": round(got, 4), "expected": exp, "match_2dp": round(got, 2) == exp}
            for k, (got, exp) in parity_checks.items()
        },
        "scores_official_2000_seed0": scores_2k,
        "run4_ci_10000_seed42": run4_ci_10k,
        "paired_bootstrap_10000_seed42": boot,
        "drift_breakdown": drift_breakdown,
        "digit_latin_unk_diagnostic": {
            "counts": all_char_stats,
            "per_dataset": digit_diag,
        },
        "leak_free_subset": leak_free_summary,
        "run4_drift_examples": run4_drift_examples[:25],
        "run4_loop_examples": run4_loop_examples[:25],
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full summary to {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
