from __future__ import annotations

import csv
import difflib
import unicodedata
from collections import Counter
from huggingface_hub import hf_hub_download

REPO = "virajsh4h/gujarati-asr-leaderboard" # the gh repo ends with bench, while the hf dataset ends with the word 'leaderboard'

#guj dependedent matras
# MATRA_CHARS = set("\u0A81\u0A82\u0A83\u0ABC\u0ABE\u0ABF\u0AC0\u0AC1\u0AC2\u0AC3\u0AC4\u0AC5\u0AC7\u0AC8\u0AC9\u0ACB\u0ACC\u0ACD")

def strip_matras(text: str) -> str:
    # drop the unicode marks like matras, etc
    return "".join(ch for ch in text if not unicodedata.category(ch).startswith("M"))

def detect_scripts(text: str) -> Counter[str]:
    # count non-gujarati alphabetic scipts (languages) using official unicode names
    counts: Counter[str] = Counter()
    for ch in text:
        if ch.isalpha():
            script = unicodedata.name(ch, "UNKNOWN").split()[0]
            if script != "GUJARATI":
                counts[script] += 1
    return counts


def load_predictions(model_key: str) -> dict[tuple[str, str], dict]:
    path = hf_hub_download(REPO, f"predictions/{model_key}.csv", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return {(r["dataset"], r["sample_id"]): r for r in csv.DictReader(f)} 

def edit_distance(reference: str, hypothesis: str) -> int:
    prev_row = list(range(len(hypothesis) + 1))
    for ref_char in reference:
        curr_row = [prev_row[0] + 1]
        for j, hyp_char in enumerate(hypothesis):
            if ref_char == hyp_char:
                curr_row.append(prev_row[j])
            else:
                curr_row.append(1 + min(prev_row[j], prev_row[j + 1], curr_row[-1]))
        prev_row = curr_row
    return prev_row[-1]

def corpus_cer(refs: list[str], hyps: list[str]) -> float:
    total_chars = sum(len(r) for r in refs)
    if total_chars == 0:
        return 0.0
    total_edits = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    return 100.0 * total_edits / total_chars

def report_drift(sravaani_preds: dict, bodhan_preds: dict, dataset: str = "indicvoices") -> None:
    keys = [k for k in sravaani_preds if k[0] == dataset and sravaani_preds[k]["reference_norm"]]
    drift_keys = [k for k in keys if sravaani_preds[k]["script_drift"] == "1"]
    clean_keys = [k for k in keys if sravaani_preds[k]["script_drift"] == "0"]

    script_counts: Counter[str] = Counter()
    for k in drift_keys:
        # pick the script that occurs more often in the sample
        non_guj = detect_scripts(sravaani_preds[k]["hypothesis_raw"])
        top_script = non_guj.most_common(1)[0][0] if non_guj else "OTHER"
        script_counts[top_script] += 1

    print("\n" + "=" * 50)
    print(f"DATASET: {dataset} (total rows = {len(keys)})")
    print(f"Script drift rows : {len(drift_keys)} ({100 * len(drift_keys) / len(keys):.2f}%)")
    print(f"Wrong scripts     : {dict(script_counts)}")
    print("-" * 50)

    for label, subset in [("DRIFT ROWS", drift_keys), ("NON-DRIFT ROWS", clean_keys)]:
        refs = [sravaani_preds[k]["reference_norm"] for k in subset]
        sravaani_cer = corpus_cer(refs, [sravaani_preds[k]["hypothesis_norm"] for k in subset])
        bodhan_cer = corpus_cer(refs, [bodhan_preds[k]["hypothesis_norm"] for k in subset])
        print(f"[{label}] (N = {len(subset)})")
        print(f"  SraVaani CER : {sravaani_cer:.2f}%")
        print(f"  Bodhan CER   : {bodhan_cer:.2f}%")
        print("-" * 50)

def format_diff(reference: str, hypothesis: str) -> str:
    parts = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, reference, hypothesis).get_opcodes():
        if tag == "equal":
            parts.append(reference[i1:i2])
        elif tag == "replace":
            parts.append(f"[-{reference[i1:i2]}/+{hypothesis[j1:j2]}]")
        elif tag == "delete":
            parts.append(f"[-{reference[i1:i2]}]")
        elif tag == "insert":
            parts.append(f"[+{hypothesis[j1:j2]}]")
    return "".join(parts)


def report_non_drift_errors(sravaani_preds: dict, bodhan_preds: dict, dataset: str = "indicvoices") -> None:
    clean_keys = [
        k for k in sravaani_preds
        if k[0] == dataset and sravaani_preds[k]["script_drift"] == "0" and sravaani_preds[k]["reference_norm"]
    ]
    short_keys = [k for k in clean_keys if float(sravaani_preds[k]["audio_duration_s"]) < 1.5]
    long_keys = [k for k in clean_keys if float(sravaani_preds[k]["audio_duration_s"]) >= 1.5]

    print("\n" + "=" * 50)
    print(f"NON-DRIFT BREAKDOWN: {dataset}")
    print("-" * 50)

    for label, subset in [("Short clips (< 1.5s)", short_keys), ("Long clips (>= 1.5s)", long_keys)]:
        references = [sravaani_preds[k]["reference_norm"] for k in subset]
        sravaani_cer = corpus_cer(references, [sravaani_preds[k]["hypothesis_norm"] for k in subset])
        bodhan_cer = corpus_cer(references, [bodhan_preds[k]["hypothesis_norm"] for k in subset])
        print(f"{label} (N = {len(subset)})")
        print(f"  SraVaani CER : {sravaani_cer:.2f}%")
        print(f"  Bodhan CER   : {bodhan_cer:.2f}%")
        print("-" * 50)

    imperfect = [k for k in clean_keys if sravaani_preds[k]["reference_norm"] != sravaani_preds[k]["hypothesis_norm"]]
    space_only = sum(
        1 for k in imperfect
        if sravaani_preds[k]["reference_norm"].replace(" ", "") == sravaani_preds[k]["hypothesis_norm"].replace(" ", "")
    )
    matra_only = sum(
        1 for k in imperfect
        if strip_matras(sravaani_preds[k]["reference_norm"]) == strip_matras(sravaani_preds[k]["hypothesis_norm"])
    )
    print(f"Imperfect non-drift clips : {len(imperfect)}")
    print(f"  Pure space splits/merges: {space_only}")
    print(f"  Pure matra/nasal swaps  : {matra_only}")
    print("-" * 50)

    worst = sorted(
        clean_keys,
        key=lambda k: float(sravaani_preds[k]["cer"]) - float(bodhan_preds[k]["cer"]),
        reverse=True,
    )[:5]
    print("TOP 5 NON-DRIFT GAPS (SraVaani worse than Bodhan):")
    for k in worst:
        ref = sravaani_preds[k]["reference_norm"]
        hyp = sravaani_preds[k]["hypothesis_norm"]
        print("-" * 50)
        print(f"Sample   : {k[1]} ({sravaani_preds[k]['audio_duration_s']}s)")
        print(f"SraVaani : {sravaani_preds[k]['cer']}% CER")
        print(f"Bodhan   : {bodhan_preds[k]['cer']}% CER")
        print(f"Diff     : {format_diff(ref, hyp)}")
    print("=" * 50)

if __name__ == "__main__":
    sravaani_preds = load_predictions("sravaani")
    bodhan_preds = load_predictions("bodhan")
    for ds in ("indicvoices", "fleurs", "kathbath"):
        report_drift(sravaani_preds, bodhan_preds, ds)
    report_non_drift_errors(sravaani_preds, bodhan_preds, "indicvoices")