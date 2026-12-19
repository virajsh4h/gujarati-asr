# testu time pt 2!! (manifest edition)

import io

import numpy as np
import soundfile as sf

from guj_asr.manifest import (
    EvalFirewall,
    SpeakerSplitRouter,
    TARGET_SAMPLE_RATE,
    decode_audio,
    export_rows,
    load_firewall,
    make_manifest_record,
    save_firewall,
    to_mono_16k,
    write_audio_flac,
)

class FakeSP:
    """Offline stand-in for SP (Sentence Peice): digits -> <unk> (0), everything else becomes 1."""
    def unk_id(self) -> int:
        return 0
    
    def encode_as_ids(self, text: str) -> list[int]:
        return [0 if c.isdigit() else 1 for c in text if not c.isspace()]

def _make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000, amplitude: float = 0.2) -> bytes:
    """Generate a fake sine wave encoded as EAV bytes and put it straight into RAM for quick tests on prem."""
    # we love local # we love speed
    t = np.linspace(
        0.0,
        duration_sec,
        int(duration_sec * sample_rate),
        endpoint=False,
        dtype=np.float32
    )
    # if you are going to reimplement this line, I recommend you to (yes you the reader) to break each internal
    # operation into a single line and store it to a temp variable and then do the final line using those variables 
    # ---- it will be so much easier for you to understand.
    wave = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()
