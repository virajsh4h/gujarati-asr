from __future__ import annotations

import io
import os
import math
import shutil
import tempfile
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from typing import Any

from dataclasses import dataclass
import hashlib
from guj_asr.hygiene import clean_text

TARGET_SAMPLE_RATE = 16_000

def to_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    sample_rate = int(sample_rate)
    # convert any audio to a mono float 32 @ 16 khz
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

    return np.clip(samples.astype(np.float32), -1.0, 1.0)


def decode_with_ffmpeg(audio_bytes: bytes | None, file_path: str | None) -> np.ndarray:
    # decoder for .m4a which is essentially the format for kathbath... using a temp file
    # and ffmpeg for seek
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found! cannot decode .m4a files like kathbath")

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
            raise RuntimeError("No usable audio bytes or file path avlbl")

        commands = [ "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-vn",
                     "-i", input_path, "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "pipe:1"]
        result = subprocess.run(commands, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)

        if result.returncode != 0 or not result.stdout:
            raise RuntimeError(f"ffmpeg failed: {result.stderr.decode(errors='ignore')}")

        raw_audio = np.frombuffer(result.stdout, dtype="<f4").copy()
        return to_mono_16k(raw_audio, TARGET_SAMPLE_RATE)
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


def decode_audio(audio_dict: dict[str, Any]) -> tuple[np.ndarray, int]:
    # decode huggingface audio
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


GUJARATI_TO_ASCII_DIGITS = str.maketrans("૦૧૨૩૪૫૬૭૮૯", "0123456789")

def normalize_for_firewall(text: str | None) -> str:
    """normalize text for overlap checks (matches my gujarati-asr-bench normalizer)."""
    # also, we are doing .lower() even though it doesnt matter for gujuarti in and of itself
    # because 1. the bench does it, and 2. there could be english in this mix as well...
    cleaned = clean_text(text)
    return cleaned.translate(GUJARATI_TO_ASCII_DIGITS).lower()


@dataclass
class EvalFirewall:
    blocked_speakers: set[str]
    blocked_fleurs_ids: set[int]
    blocked_texts_ge3: set[str]

    def is_leaked(self, source: str, text: str, speaker_id: str | None = None, fleurs_id: int | None = None) -> bool:
        if speaker_id and f"{source}:{speaker_id}" in self.blocked_speakers:
            return True
        if source == "fleurs" and fleurs_id is not None and fleurs_id in self.blocked_fleurs_ids:
            return True
        norm = normalize_for_firewall(text)
        # block exact text matches of >=3 words so backchannels are not affected
        if len(norm.split()) >= 3 and norm in self.blocked_texts_ge3:
            return True
        return False

FLEURS_TEST_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6/gu_in/test-00000-of-00001.parquet"
)


def build_eval_firewall() -> EvalFirewall:
    """Scan all 3 gujarati-asr-bench eval splits (text/IDs only, no audio decoding)."""
    from datasets import Audio, load_dataset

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
            if row.get("speaker_id") is not None:
                blocked_speakers.add(f"{source}:{row['speaker_id']}")
            if source == "fleurs" and row.get("id") is not None:
                blocked_fleurs_ids.add(int(row["id"]))

    return EvalFirewall(blocked_speakers, blocked_fleurs_ids, blocked_texts_ge3)

# testy time!!!!!!!!!!!!!! 

if __name__ == "__main__":
    from datasets import Audio, load_dataset
    from guj_asr.hygiene import is_my_audio_sane

    fw = build_eval_firewall()
    print("Blocked speakers  :", len(fw.blocked_speakers))
    print("Blocked FLEURS ids:", len(fw.blocked_fleurs_ids))
    print("Blocked >=3w texts:", len(fw.blocked_texts_ge3))

    # for repo, config, audio_col in [
    #     ("ai4bharat/Kathbath", "gujarati", "audio_filepath"),
    #     ("ai4bharat/IndicVoices", "gujarati", "audio_filepath"),
    # ]:
    #     ds = load_dataset(repo, config, split="train", streaming=True).cast_column(audio_col, Audio(decode=False))
    #     row = next(iter(ds))
    #     audio, sr = decode_audio(row[audio_col])
    #     ok, reason = is_my_audio_sane(audio, sr)

    #     print(f"\n=== {repo} ===")
    #     print("suffix:", os.path.splitext(str(row[audio_col].get("path") or ""))[1] or "none")
    #     print("shape :", audio.shape, "| sr:", sr, "| min/max:", round(float(audio.min()), 3), round(float(audio.max()), 3))
    #     print("sane? :", ok, "|", reason)

