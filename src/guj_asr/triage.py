# tiny audio triage page generator 🎧

from __future__ import annotations

from dataclasses import dataclass
import html
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from guj_asr.diagnostics import load_predictions
from guj_asr.hygiene import clean_text, is_my_audio_sane, is_pair_sane
from guj_asr.manifest import decode_audio

OUT_DIR = Path("data/triage")
CLIPS_DIR = OUT_DIR / "clips"


@dataclass
class TriageItem:
    bucket: str
    rel_wav_path: str
    duration_sec: float
    tag: str
    reference: str
    hypothesis: str = ""


def save_wav(audio: np.ndarray, sample_rate: int, filename: str) -> str:
    """Save one clip as a 16-bit WAV inside data/triage/clips/ and return its relative path."""
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CLIPS_DIR / filename
    sf.write(str(out_path), audio, sample_rate, format="WAV", subtype="PCM_16")
    return f"clips/{filename}"


def collect_train_buckets(
    source: str,
    repo: str,
    config: str,
    tokenizer: Any,
    want_short_kept: int,
    want_dropped: int,
    max_scan: int = 1000,
) -> list[TriageItem]:
    from datasets import Audio, load_dataset

    ds = load_dataset(repo, config, split="train", streaming=True)
    audio_col = next(col for col, feat in ds.features.items() if isinstance(feat, Audio))
    ds = ds.cast_column(audio_col, Audio(decode=False))

    items: list[TriageItem] = []
    short_kept = dropped = 0

    for idx, row in enumerate(ds):
        if idx >= max_scan or (short_kept >= want_short_kept and dropped >= want_dropped):
            break

        raw_text = str(row.get("text") or "")
        cleaned = clean_text(raw_text)
        try:
            audio, sr = decode_audio(row[audio_col])
        except Exception:
            continue

        dur = len(audio) / float(sr)
        audio_ok, audio_reason = is_my_audio_sane(audio, sr)
        pair_ok, pair_reason = is_pair_sane(cleaned, dur, tokenizer) if audio_ok else (False, audio_reason)

        if audio_ok and pair_ok and dur < 1.5 and short_kept < want_short_kept:
            short_kept += 1
            rel = save_wav(audio, sr, f"{source}_short_{idx:05d}.wav")
            items.append(TriageItem("short_kept", rel, dur, f"{source} KEPT (<1.5s)", raw_text))
        elif (not audio_ok or not pair_ok) and dropped < want_dropped:
            dropped += 1
            reason = pair_reason if audio_ok else audio_reason
            rel = save_wav(audio, sr, f"{source}_drop_{idx:05d}.wav")
            items.append(TriageItem("dropped_hygiene", rel, dur, f"{source} DROP: {reason}", raw_text))

    return items



def collect_drift_bucket(want_count: int = 10) -> list[TriageItem]:
    from datasets import Audio, load_dataset

    sravaani_preds = load_predictions("sravaani")
    wanted_by_idx: dict[int, dict[str, str]] = {}
    for (dataset_name, _sample_id), pred in sravaani_preds.items():
        if dataset_name == "indicvoices" and pred["script_drift"] == "1":
            wanted_by_idx[int(pred["row_index"])] = pred
            if len(wanted_by_idx) >= want_count:
                break

    ds = load_dataset("ai4bharat/IndicVoices", "gujarati", split="valid", streaming=True)
    ds = ds.cast_column("audio_filepath", Audio(decode=False))

    items: list[TriageItem] = []
    max_needed_idx = max(wanted_by_idx)
    for idx, row in enumerate(ds):
        if idx > max_needed_idx:
            break
        if idx not in wanted_by_idx:
            continue

        pred = wanted_by_idx[idx]
        audio, sr = decode_audio(row["audio_filepath"])
        dur = len(audio) / float(sr)
        rel = save_wav(audio, sr, f"drift_iv_{idx:05d}.wav")
        tag = f"DRIFT | CER={pred['cer']}% | idx={idx}"
        items.append(TriageItem("drift_valid", rel, dur, tag, pred["reference_raw"], pred["hypothesis_raw"]))

    return items



def render_html(items: list[TriageItem], out_path: Path) -> None:
    sections: list[str] = []
    for bucket, title in [
        ("drift_valid", "1. SraVaani Script-Drift Clips (IndicVoices valid)"),
        ("short_kept", "2. Short Clips Kept by hygiene.py (< 1.5s)"),
        ("dropped_hygiene", "3. Clips Dropped by hygiene.py"),
    ]:
        bucket_items = [item for item in items if item.bucket == bucket]
        cards = []
        for item in bucket_items:
            hyp_html = (
                f"<div class='hyp'><b>SraVaani:</b> {html.escape(item.hypothesis)}</div>"
                if item.hypothesis else ""
            )
            cards.append(
                f"""
                <div class="card">
                  <div class="meta">{html.escape(item.tag)} · {item.duration_sec:.2f}s</div>
                  <audio controls preload="metadata" src="{html.escape(item.rel_wav_path)}"></audio>
                  <div><b>GT:</b> {html.escape(item.reference)}</div>
                  {hyp_html}
                </div>
                """
            )
        sections.append(f"<h2>{html.escape(title)} ({len(bucket_items)})</h2>" + "\n".join(cards))

    page = f"""<!doctype html>
<html lang="gu">
<head>
  <meta charset="utf-8" />
  <title>Gujarati ASR Audio Triage</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #111; color: #eee; max-width: 820px; margin: 24px auto; padding: 0 16px; }}
    .card {{ background: #1c1c1e; border: 1px solid #333; border-radius: 10px; padding: 12px 14px; margin: 10px 0; }}
    .meta {{ font-size: 13px; color: #9ad; margin-bottom: 6px; }}
    .hyp {{ color: #f8a; margin-top: 4px; }}
    audio {{ width: 100%; margin: 6px 0 8px; }}
  </style>
</head>
<body>
  <h1>Gujarati ASR Audio Triage</h1>
  {''.join(sections)}
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download
    import sentencepiece as spm

    tok_path = hf_hub_download("ARTPARK-IISc/SraVaani-1.0", "tokenizer.model")
    sp = spm.SentencePieceProcessor(model_file=tok_path)

    all_items: list[TriageItem] = []
    print("Collecting IndicVoices short kept + dropped clips ...", flush=True)
    all_items += collect_train_buckets("indicvoices", "ai4bharat/IndicVoices", "gujarati", sp, want_short_kept=10, want_dropped=5)

    print("Collecting Shrutilipi dropped clips ...", flush=True)
    all_items += collect_train_buckets("shrutilipi", "ai4bharat/Shrutilipi", "gujarati", sp, want_short_kept=0, want_dropped=5)

    print("Collecting SraVaani IndicVoices script-drift clips ...", flush=True)
    all_items += collect_drift_bucket(want_count=10)

    html_path = OUT_DIR / "triage.html"
    render_html(all_items, html_path)
    print(f"\nSaved {len(all_items)} clips -> {html_path.resolve()}", flush=True)
    os._exit(0)