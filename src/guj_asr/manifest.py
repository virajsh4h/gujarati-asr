from __future__ import annotations

from aiofiles.ospath import sameopenfile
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




# testy time!!!!!!!!!!!!!! 

if __name__ == "__main__":
    from datasets import Audio, load_dataset
    from guj_asr.hygiene import is_my_audio_sane

    for repo, config, audio_col in [
        ("ai4bharat/Kathbath", "gujarati", "audio_filepath"),
        ("ai4bharat/IndicVoices", "gujarati", "audio_filepath"),
    ]:
        ds = load_dataset(repo, config, split="train", streaming=True).cast_column(audio_col, Audio(decode=False))
        row = next(iter(ds))
        audio, sr = decode_audio(row[audio_col])
        ok, reason = is_my_audio_sane(audio, sr)

        print(f"\n=== {repo} ===")
        print("suffix:", os.path.splitext(str(row[audio_col].get("path") or ""))[1] or "none")
        print("shape :", audio.shape, "| sr:", sr, "| min/max:", round(float(audio.min()), 3), round(float(audio.max()), 3))
        print("sane? :", ok, "|", reason)