# testu time pt 2!! (manifest edition)

import io
from pathlib import Path
import json

import numpy as np
import soundfile as sf
import pytest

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

def test_to_mono_16k_resamples_clean_and_clips():
    stereo_48k = np.full((48_000, 2), 1.5, dtype=np.float32)
    stereo_48k[0,0] = np.nan
    out = to_mono_16k(stereo_48k, sample_rate=48_000)

    assert out.ndim == 1
    assert out.shape == (TARGET_SAMPLE_RATE,)
    assert out.dtype == np.float32
    assert not np.isnan(out).any()
    assert float(out.max()) <= 1.0 and float(out.min()) >= -1.0

    with pytest.raises(ValueError):
        to_mono_16k(np.zeros(100, dtype=np.float32), sample_rate=0)

    
def test_decode_audio_reads_wav_bytes():
    wav_bytes = _make_wav_bytes(duration_sec=0.5, sample_rate=32_000)
    audio, sample_rate = decode_audio({"bytes": wav_bytes})
    assert sample_rate == TARGET_SAMPLE_RATE
    assert audio.shape == (8_000,)

def test_eval_firewall_blocks_leaks_and_roundtrips_json(tmp_path: Path):
    fw = EvalFirewall(
        blocked_speakers={"indicvoices:0", "kathbath:spk_9"},
        blocked_fleurs_ids={42},
        blocked_texts_ge3={"વર્ષ 2026 માં સારું છે"},
    )

    # should block these
    assert fw.is_leaked("indicvoices", "હા", speaker_id=0)
    assert fw.is_leaked("fleurs", "અલગ વાક્ય છે", fleurs_id=42)
    assert fw.is_leaked("shrutilipi", "વર્ષ ૨૦૨૬ માં સારું છે!")

    # should keep these
    assert not fw.is_leaked("indicvoices", "હા", speaker_id="spk_new")
    assert not fw.is_leaked("shrutilipi", "નવું ગુજરાતી વાક્ય છે")

    cache_path = tmp_path / "eval_firewall.json"
    save_firewall(fw, cache_path)
    assert load_firewall(cache_path) == fw



def test_speaker_split_router_is_disjoint_and_avoids_waste():
    router = SpeakerSplitRouter(dev_cap=20, dev_percent_by_source={"indicvoices": 10})
    dev_speakers, train_speakers = set(), set()
    dev_total = train_total = 0

    for spk_idx in range(200):
        spk = f"spk_{spk_idx}"
        for _ in range(5):
            split = router.assign("indicvoices", spk)
            if split == "dev":
                dev_speakers.add(spk)
                dev_total += 1
            elif split == "train":
                train_speakers.add(spk)
                train_total += 1

    assert dev_speakers.isdisjoint(train_speakers)
    assert dev_total == 20
    assert train_total > 900
    assert router.assign("shrutilipi", None) == "train"
    assert router.assign("fleurs", None) == "train"


def test_write_audio_flac_and_manifest_record(tmp_path: Path):
    samples = np.full(TARGET_SAMPLE_RATE, 0.1, dtype=np.float32)
    flac_path = write_audio_flac(samples, TARGET_SAMPLE_RATE, tmp_path, "indicvoices", index=1234)

    assert flac_path == tmp_path / "audio" / "indicvoices" / "0001" / "indicvoices_001234.flac"
    assert flac_path.exists()
    assert not flac_path.with_suffix(".tmp.flac").exists()

    read_back, sr = sf.read(str(flac_path), dtype="float32")
    assert sr == TARGET_SAMPLE_RATE and len(read_back) == TARGET_SAMPLE_RATE

    rec = make_manifest_record(flac_path, 1.0, "હા બરાબર", "indicvoices", speaker_id="spk_1")
    assert rec["audio_filepath"] == str(flac_path.resolve())
    assert rec["duration"] == 1.0 and rec["text"] == "હા બરાબર"


def test_export_rows_end_to_end_offline(tmp_path: Path):
    fw = EvalFirewall(blocked_speakers={"indicvoices:leaked_spk"}, blocked_fleurs_ids=set(), blocked_texts_ge3=set())
    rows = [
        {"audio_filepath": {"bytes": _make_wav_bytes(1.0)}, "text": "હા બરાબર!", "speaker_id": "ok_1"},
        {"audio_filepath": {"bytes": _make_wav_bytes(1.0)}, "text": "નમસ્તે", "speaker_id": "leaked_spk"},
        {"audio_filepath": {"bytes": _make_wav_bytes(1.0, amplitude=0.0)}, "text": "હા", "speaker_id": "ok_2"},
        {"audio_filepath": {"bytes": _make_wav_bytes(2.0)}, "text": "વર્ષ 1998", "speaker_id": "ok_3"},
    ]

    train_path, dev_path = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    router = SpeakerSplitRouter(dev_cap=0)

    with train_path.open("w", encoding="utf-8") as tr_f, dev_path.open("w", encoding="utf-8") as dv_f:
        stats = export_rows(
            rows=rows, source="indicvoices", audio_col="audio_filepath", text_col="text",
            firewall=fw, tokenizer=FakeSP(), output_root=tmp_path, router=router,
            train_handle=tr_f, dev_handle=dv_f,
        )

    assert stats["kept:train"] == 1
    assert stats["drop:firewall"] == 1
    assert stats["drop:audio:too quiet // silent!"] == 1
    assert stats["drop:pair:unk_token"] == 1

    saved = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 1 and saved[0]["text"] == "હા બરાબર"
    assert Path(saved[0]["audio_filepath"]).exists()