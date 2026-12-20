from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Iterable

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from guj_asr.hygiene import clean_text, is_my_audio_sane, is_pair_sane

TARGET_SAMPLE_RATE = 16_000
GUJARATI_TO_ASCII_DIGITS = str.maketrans("૦૧૨૩૪૫૬૭૮૯", "0123456789")

FLEURS_REV = "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6"
FLEURS_TRAIN_URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_REV}/gu_in/train-00000-of-00001.parquet"
FLEURS_VAL_URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_REV}/gu_in/validation-00000-of-00001.parquet"
FLEURS_TEST_URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_REV}/gu_in/test-00000-of-00001.parquet"


def to_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert 1D/2D audio to clean mono float32 @ 16kHz clipped to [-1.0, 1.0]."""
    sample_rate = int(sample_rate)
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample rate provided -> {int(sample_rate)}, pls fix it 🤗")

    samples = np.asanyarray(audio, dtype=np.float32)
    if samples.ndim == 2:
        channel_axis = 0 if samples.shape[0] <= 8 and samples.shape[1] > samples.shape[0] else 1
        samples = samples.mean(axis=channel_axis)
    elif samples.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio, got something else of shape: {samples.shape}")

    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(sample_rate, TARGET_SAMPLE_RATE)
        samples = resample_poly(samples, TARGET_SAMPLE_RATE // divisor, sample_rate // divisor)

    return np.clip(np.ascontiguousarray(samples, dtype=np.float32), -1.0, 1.0)


def decode_with_ffmpeg(audio_bytes: bytes | None, file_path: str | None) -> np.ndarray:
    """Fallback decoder using a seekable temp file so MP4/.m4a moov atoms work."""
    # decoder for .m4a which is essentially the format for kathbath... using a temp file + "ffmpeg not found! cannot decode .m4a files like kathbath"
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found; required to decode .m4a audio")

    temp_file: str | None = None
    try:
        if audio_bytes:
            suffix = os.path.splitext(file_path or "")[1] or ".audio"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                handle.write(audio_bytes)
                temp_file = handle.name
            input_path = temp_file
        elif file_path and os.path.isfile(file_path):
            input_path = file_path
        else:
            raise RuntimeError("No usable audio bytes or existing file path available")

        commands = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-vn",
            "-i", input_path, "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "pipe:1",
        ]
        result = subprocess.run(commands, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if result.returncode != 0 or not result.stdout:
            raise RuntimeError(f"ffmpeg failed: {result.stderr.decode(errors='ignore')}")

        raw_audio = np.frombuffer(result.stdout, dtype="<f4").copy()
        return to_mono_16k(raw_audio, TARGET_SAMPLE_RATE)
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


def decode_audio(audio_dict: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Decode HF Audio(decode=False) payload to mono 16kHz float32."""
    audio_bytes = audio_dict.get("bytes")
    file_path = audio_dict.get("path")

    source: io.BytesIO | str | None = None
    if audio_bytes:
        source = io.BytesIO(audio_bytes)
    elif file_path and os.path.isfile(file_path):
        source = file_path

    if source is not None:
        try:
            samples, sample_rate = sf.read(source, dtype="float32")
        except Exception:
            samples = None
        if samples is not None:
            return to_mono_16k(samples, sample_rate), TARGET_SAMPLE_RATE

    return decode_with_ffmpeg(audio_bytes, file_path), TARGET_SAMPLE_RATE


def normalize_for_firewall(text: str | None) -> str:
    """Normalize text for eval overlap checks (mirrors gujarati-asr-bench)."""
    # also, we are doing .lower() even though it doesnt matter for gujuarti... 
    # because 1. the bench does it, and 2. there could be english in this mix as well...
    cleaned = clean_text(text)
    return cleaned.translate(GUJARATI_TO_ASCII_DIGITS).lower()


@dataclass
class EvalFirewall:
    blocked_speakers: set[str]
    blocked_fleurs_ids: set[int]
    blocked_texts_ge3: set[str]

    def is_leaked(
        self,
        source: str,
        text: str,
        speaker_id: str | int | None = None,
        fleurs_id: int | None = None,
    ) -> bool:
        if speaker_id is not None and str(speaker_id).strip():
            if f"{source}:{str(speaker_id).strip()}" in self.blocked_speakers:
                return True
        if source == "fleurs" and fleurs_id is not None and int(fleurs_id) in self.blocked_fleurs_ids:
            return True
        norm = normalize_for_firewall(text)
        if len(norm.split()) >= 3 and norm in self.blocked_texts_ge3:
            return True
        return False


def build_eval_firewall() -> EvalFirewall:
    """Scan all 3 gujarati-asr-bench eval splits (text/IDs only, no audio decoding)."""
    from datasets import load_dataset

    blocked_speakers: set[str] = set()
    blocked_fleurs_ids: set[int] = set()
    blocked_texts_ge3: set[str] = set()

    eval_sources = [
        ("fleurs", "transcription", lambda: load_dataset(
            "parquet", data_files={"test": FLEURS_TEST_URL}, split="test",
            streaming=True, columns=["id", "transcription"],
        )),
        ("indicvoices", "text", lambda: load_dataset(
            "ai4bharat/IndicVoices", "gujarati", split="valid",
            streaming=True, columns=["text", "speaker_id"],
        )),
        ("kathbath", "text", lambda: load_dataset(
            "ai4bharat/Kathbath", "gujarati", split="valid",
            streaming=True, columns=["text", "speaker_id"],
        )),
    ]

    for source, text_col, make_ds in eval_sources:
        print(f"Scanning eval firewall: {source} ...", flush=True)
        for row in make_ds():
            norm = normalize_for_firewall(row.get(text_col))
            if len(norm.split()) >= 3:
                blocked_texts_ge3.add(norm)
            speaker_val = row.get("speaker_id")
            if speaker_val is not None and str(speaker_val).strip():
                blocked_speakers.add(f"{source}:{str(speaker_val).strip()}")
            if source == "fleurs" and row.get("id") is not None:
                blocked_fleurs_ids.add(int(row["id"]))

    return EvalFirewall(blocked_speakers, blocked_fleurs_ids, blocked_texts_ge3)


def save_firewall(firewall: EvalFirewall, path: Path) -> None:
    """Save EvalFirewall to JSON so we only scan HF eval splits once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "blocked_speakers": sorted(firewall.blocked_speakers),
        "blocked_fleurs_ids": sorted(firewall.blocked_fleurs_ids),
        "blocked_texts_ge3": sorted(firewall.blocked_texts_ge3),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_firewall(path: Path) -> EvalFirewall:
    """Load a cached EvalFirewall from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return EvalFirewall(
        blocked_speakers=set(payload["blocked_speakers"]),
        blocked_fleurs_ids=set(payload["blocked_fleurs_ids"]),
        blocked_texts_ge3=set(payload["blocked_texts_ge3"]),
    )


class SpeakerSplitRouter:
    """Route clips to 'train', 'dev', or None with strict speaker disjointness and minimal waste."""

    def __init__(self, dev_cap: int = 600, dev_percent_by_source: dict[str, int] | None = None) -> None:
        self.dev_cap = dev_cap
        self.dev_percent_by_source = dev_percent_by_source or {
            "indicvoices": 2,
            "kathbath": 10,
        }
        self.dev_counts: Counter[str] = Counter()
        self.dev_speakers: set[str] = set()
        self.train_speakers: set[str] = set()

    def assign(self, source: str, speaker_id: str | int | None) -> str | None:
        if source in ("shrutilipi", "fleurs") or speaker_id is None or not str(speaker_id).strip():
            return "train"

        speaker_key = f"{source}:{str(speaker_id).strip()}"
        if speaker_key in self.dev_speakers:
            if self.dev_counts[source] < self.dev_cap:
                self.dev_counts[source] += 1
                return "dev"
            return None  # Dev cap hit; skip overflow from dev speakers instead of leaking to train
        if speaker_key in self.train_speakers:
            return "train"

        dev_percent = self.dev_percent_by_source.get(source, 2)
        digest = hashlib.sha256(speaker_key.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 100
        if self.dev_counts[source] < self.dev_cap and bucket < dev_percent:
            self.dev_speakers.add(speaker_key)
            self.dev_counts[source] += 1
            return "dev"

        self.train_speakers.add(speaker_key)
        return "train"


def write_audio_flac(
    audio: np.ndarray,
    sample_rate: int,
    output_root: Path,
    source: str,
    index: int,
) -> Path:
    """Write mono 16-bit PCM FLAC atomically into 1,000-file sharded subfolders."""
    shard_dir = output_root / "audio" / source / f"{index // 1000:04d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    final_path = shard_dir / f"{source}_{index:06d}.flac"
    tmp_path = shard_dir / f"{source}_{index:06d}.tmp.flac"
    sf.write(str(tmp_path), audio, sample_rate, format="FLAC", subtype="PCM_16")
    os.replace(tmp_path, final_path)
    return final_path


def make_manifest_record(
    audio_path: Path,
    duration_sec: float,
    cleaned_text: str,
    source: str,
    speaker_id: str | int | None = None,
) -> dict[str, Any]:
    """Build one NeMo-compatible JSONL manifest entry."""
    return {
        "audio_filepath": str(audio_path.resolve()),
        "duration": round(duration_sec, 4),
        "text": cleaned_text,
        "source": source,
        "speaker_id": "" if speaker_id is None else str(speaker_id),
    }


def export_rows(
    rows: Iterable[dict[str, Any]],
    source: str,
    audio_col: str,
    text_col: str,
    firewall: EvalFirewall,
    tokenizer: Any,
    output_root: Path,
    router: SpeakerSplitRouter,
    train_handle: Any,
    dev_handle: Any,
    forced_split: str | None = None,
    file_prefix: str | None = None,
    max_rows: int = 0,
    progress_every: int = 1000,
) -> Counter[str]:
    """Filter, decode, save FLAC, and append NeMo JSONL records for one dataset stream."""
    stats: Counter[str] = Counter()
    prefix = file_prefix or source

    for idx, row in enumerate(rows):
        if max_rows > 0 and idx >= max_rows:
            break


        if progress_every > 0 and (idx + 1) % progress_every == 0:
            print(
                f"  [{prefix}] seen={idx + 1:,} | train={stats['kept:train']:,}"
                f" | dev={stats['kept:dev']:,} | fw_drop={stats['drop:firewall']:,}",
                flush=True,
            )

        raw_text = row.get(text_col)
        speaker_id = row.get("speaker_id")
        fleurs_id = row.get("id") if source == "fleurs" else None

        if firewall.is_leaked(source, str(raw_text or ""), speaker_id=speaker_id, fleurs_id=fleurs_id):
            stats["drop:firewall"] += 1
            continue

        cleaned_text = clean_text(raw_text)
        if not cleaned_text:
            stats["drop:empty_text"] += 1
            continue

        try:
            audio, sample_rate = decode_audio(row[audio_col])
        except Exception:
            stats["drop:decode_error"] += 1
            continue

        audio_ok, audio_reason = is_my_audio_sane(audio, sample_rate)
        if not audio_ok:
            stats[f"drop:audio:{audio_reason}"] += 1
            continue

        duration_sec = len(audio) / float(sample_rate)
        pair_ok, pair_reason = is_pair_sane(cleaned_text, duration_sec, tokenizer)
        if not pair_ok:
            stats[f"drop:pair:{pair_reason}"] += 1
            continue

        split = forced_split if forced_split is not None else router.assign(source, speaker_id)
        if split is None:
            stats["skip:dev_overflow"] += 1
            continue

        flac_path = write_audio_flac(audio, sample_rate, output_root, prefix, idx)
        record = make_manifest_record(flac_path, duration_sec, cleaned_text, source, speaker_id)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        if split == "dev":
            dev_handle.write(line)
            stats["kept:dev"] += 1
        else:
            train_handle.write(line)
            stats["kept:train"] += 1

    return stats


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _open_hf_stream(source: str, split: str):
    from datasets import Audio, load_dataset

    if source == "fleurs":
        url = FLEURS_VAL_URL if split == "validation" else FLEURS_TRAIN_URL
        dataset = load_dataset("parquet", data_files={split: url}, split=split, streaming=True)
        text_col = "transcription"
    elif source == "kathbath":
        dataset = load_dataset("ai4bharat/Kathbath", "gujarati", split=split, streaming=True)
        text_col = "text"
    elif source == "indicvoices":
        dataset = load_dataset("ai4bharat/IndicVoices", "gujarati", split=split, streaming=True)
        text_col = "text"
    elif source == "shrutilipi":
        dataset = load_dataset("ai4bharat/Shrutilipi", "gujarati", split=split, streaming=True)
        text_col = "text"
    else:
        raise ValueError(f"Unknown dataset source: {source}")

    audio_col = next(col for col, feat in dataset.features.items() if isinstance(feat, Audio))
    dataset = dataset.cast_column(audio_col, Audio(decode=False))
    return dataset, audio_col, text_col


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean Gujarati NeMo JSONL manifests")
    parser.add_argument("--out-dir", type=Path, default=Path("data/mini_manifest"))
    parser.add_argument("--firewall-path", type=Path, default=Path("data/eval_firewall.json"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["kathbath", "indicvoices", "shrutilipi", "fleurs"],
        choices=["kathbath", "indicvoices", "shrutilipi", "fleurs"],
    )
    parser.add_argument("--max-per-dataset", type=int, default=10, help="0 = full dataset (use on A100)")
    parser.add_argument("--dev-cap", type=int, default=600)
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    import sentencepiece as spm

    if args.firewall_path.exists():
        firewall = load_firewall(args.firewall_path)
        print(f"Loaded cached firewall from {args.firewall_path}", flush=True)
    else:
        firewall = build_eval_firewall()
        save_firewall(firewall, args.firewall_path)
        print(f"Saved firewall to {args.firewall_path}", flush=True)

    tokenizer_path = hf_hub_download("ARTPARK-IISc/SraVaani-1.0", "tokenizer.model")
    tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)

    manifest_dir = args.out_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    train_path = manifest_dir / "train.jsonl"
    dev_path = manifest_dir / "dev.jsonl"

    router = SpeakerSplitRouter(dev_cap=args.dev_cap)

    for source in args.datasets:
        src_train = manifest_dir / f"train_{source}.jsonl"
        src_dev = manifest_dir / f"dev_{source}.jsonl"
        done_flag = manifest_dir / f".done_{source}"
        if done_flag.exists():
            print(f"\nSkipping {source} (already finished: {done_flag.name})", flush=True)
            continue

        tmp_train = manifest_dir / f"train_{source}.jsonl.tmp"
        tmp_dev = manifest_dir / f"dev_{source}.jsonl.tmp"
        with (
            tmp_train.open("w", encoding="utf-8") as train_handle,
            tmp_dev.open("w", encoding="utf-8") as dev_handle,
        ):
            print(f"\nExporting {source} [train] ...", flush=True)
            dataset, audio_col, text_col = _open_hf_stream(source, "train")
            stats = export_rows(
                rows=dataset,
                source=source,
                audio_col=audio_col,
                text_col=text_col,
                firewall=firewall,
                tokenizer=tokenizer,
                output_root=args.out_dir,
                router=router,
                train_handle=train_handle,
                dev_handle=dev_handle,
                max_rows=args.max_per_dataset,
            )
            print(f"  [{source}/train] {dict(stats)}", flush=True)

            if source == "fleurs":
                print("Exporting fleurs [validation -> dev] ...", flush=True)
                val_ds, val_audio_col, val_text_col = _open_hf_stream("fleurs", "validation")
                val_stats = export_rows(
                    rows=val_ds,
                    source="fleurs",
                    audio_col=val_audio_col,
                    text_col=val_text_col,
                    firewall=firewall,
                    tokenizer=tokenizer,
                    output_root=args.out_dir,
                    router=router,
                    train_handle=train_handle,
                    dev_handle=dev_handle,
                    forced_split="dev",
                    file_prefix="fleurs_val",
                    max_rows=args.max_per_dataset,
                )
                print(f"  [fleurs/validation] {dict(val_stats)}", flush=True)

        os.replace(tmp_train, src_train)
        os.replace(tmp_dev, src_dev)
        done_flag.write_text("ok\n", encoding="utf-8")

    # Merge all finished per-source manifests into train.jsonl and dev.jsonl
    for split_name, out_path in [("train", train_path), ("dev", dev_path)]:
        with out_path.open("w", encoding="utf-8") as merged:
            for part_path in sorted(manifest_dir.glob(f"{split_name}_*.jsonl")):
                merged.write(part_path.read_text(encoding="utf-8"))

    hash_text = f"train.jsonl {sha256_file(train_path)}\ndev.jsonl {sha256_file(dev_path)}\n"
    (args.out_dir / "MANIFEST_HASH").write_text(hash_text, encoding="utf-8")
    print(f"\nDone.\n{hash_text}", flush=True)

# testy time!!!!!!!!!!!!!!

if __name__ == "__main__":
    main()