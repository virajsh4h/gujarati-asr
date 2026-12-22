from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import time

import nemo.collections.asr as nemo_asr
import torch

from guj_asr.diagnostics import corpus_cer, detect_scripts
from guj_asr.hygiene import clean_text


def load_dev_rows(manifest_paths: list[Path]) -> dict[str, list[dict]]:
    """Read one or more dev JSONL manifests and group rows by source dataset."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for manifest_path in manifest_paths:
        with manifest_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    grouped[row["source"]].append(row)
    return dict(grouped)


def score_source(model, source: str, rows: list[dict], batch_size: int) -> tuple[float, float, float]:
    """Run greedy TDT transcription and return (cer_pct, drift_pct, rtf)."""
    audio_paths = [row["audio_filepath"] for row in rows]
    references = [clean_text(row["text"]) for row in rows]
    total_audio_sec = sum(float(row["duration"]) for row in rows)

    torch.cuda.synchronize()
    start_time = time.perf_counter()
    hypotheses = model.transcribe(
        audio_paths,
        batch_size=batch_size,
        return_hypotheses=True,
        verbose=False,
    )
    torch.cuda.synchronize()
    decode_sec = time.perf_counter() - start_time

    raw_predictions = [hyp.text for hyp in hypotheses]
    clean_predictions = [clean_text(text) for text in raw_predictions]

    cer_pct = corpus_cer(references, clean_predictions)
    drift_count = 0
    wrong_scripts: Counter[str] = Counter()
    for raw_pred in raw_predictions:
        non_gujarati = detect_scripts(raw_pred)
        if non_gujarati:
            drift_count += 1
            wrong_scripts[non_gujarati.most_common(1)[0][0]] += 1

    drift_pct = 100.0 * drift_count / max(len(rows), 1)
    rtf = decode_sec / max(total_audio_sec, 1e-6)

    print("---- " + source.upper() + f" (N={len(rows)}) ----")
    print(f"  CER          : {cer_pct:.2f}%")
    print(f"  Script drift : {drift_count}/{len(rows)} ({drift_pct:.2f}%)")
    if wrong_scripts:
        print(f"  Wrong scripts: {dict(wrong_scripts)}")
    print(f"  Decode / RTF : {decode_sec:.1f}s / {total_audio_sec:.1f}s audio (RTF={rtf:.4f})")
    return cer_pct, drift_pct, rtf


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a .nemo checkpoint on dev_*.jsonl manifests")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dev-manifest", nargs="+", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    grouped = load_dev_rows(args.dev_manifest)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Sources   : { {name: len(rows) for name, rows in grouped.items()} }")

    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(args.checkpoint), map_location="cpu"
    )
    model = model.to("cuda").eval()
    gc.collect()
    torch.cuda.empty_cache()

    cer_scores: list[float] = []
    print("\n" + "=" * 50)
    for source in sorted(grouped):
        cer_pct, _, _ = score_source(model, source, grouped[source], args.batch_size)
        cer_scores.append(cer_pct)

    macro_cer = sum(cer_scores) / max(len(cer_scores), 1)
    print("=" * 50)
    print(f"MACRO CER ({len(cer_scores)} datasets): {macro_cer:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    main()
