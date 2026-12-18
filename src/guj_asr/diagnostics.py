from __future__ import annotations

import csv
import difflib
from collections import Counter
from huggingface_hub import hf_hub_download

REPO = "virajsh4h/gujarati-asr-bench"
#guj dependedent matras
MATRA_CHARS = set("\u0A81\u0A82\u0A83\u0ABC\u0ABE\u0ABF\u0AC0\u0AC1\u0AC2\u0AC3\u0AC4\u0AC5\u0AC7\u0AC8\u0AC9\u0ACB\u0ACC\u0ACD")

def load_predictions(model_key: str) -> dict[tuple[str, str], dict]:
    path = hf_hub_download(REPO, f"predictions/{model_key}.csv", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return {(r["dataset"], r["sample_id"]): r for r in csv.DictReader(f)} 

def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for ca in a:
        ndp = [dp[0] + 1]
        for j, cb in enumerate(b):
            ndp.append(dp[j] if ca == cb else 1+ min(dp[j], dp[j+1], ndp[-1]))
            dp = ndp
    return dp[-1]

def corpus_cer(refs: list[str], hyps: list[str]) -> float:
    totals = sum(len(r) for r in refs)
    return 100.0 * sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / totals if totals else 0.0


def detect_script(text: str) -> str:
    if any("\u0900" <= c <= "\u087F" for c in text):
        return "devanagari"
    if any("a" <= c.lower() <= "z" for c in text):
        return "latin"
    if any(c.isalpha() and not ("\u0A80" <= c <= "\u0AFF") for c in text):
        return "other_indic"
    return "gujarati"

def report_drift(sravani_preds: dict, bodhan_preds: dict, dataset: str = "indicvoices") -> None: