# testu time!! 🤗

import numpy as np
from guj_asr.hygiene import clean_text, is_my_audio_sane, is_pair_sane

class FakeSP:
    # offline mock for Sentence Peice processor...
    # digits -> <unk> (0), and all others -> 1

    def unk_id(self) -> int:
        return 0

    def encode_as_ids(self, text: str) -> list[int]:
        return [0 if c.isdigit() else 1 for c in text if not c.isspace()]

    
def test_clean_text_strips_punct_and_invisible_chars():
    # \u200b (zero-width space) and punctuation must vanish; Gujarati stays intact
    assert clean_text("ક્રાઉન ઑફિસ, જે\u200b ફરિયાદ!") == "ક્રાઉન ઑફિસ જે ફરિયાદ"
    assert clean_text(None) == ""
    # Digits stay untouched so is_pair_sane catches them as <unk> instead of deleting numbers
    assert clean_text("વર્ષ 1998 માં") == "વર્ષ 1998 માં"


def test_audio_duration_and_silence_bounds():
    sr = 16000
    # Shrutilipi 0.04s junk -> drop
    ok, _ = is_my_audio_sane(np.ones(int(0.04 * sr)) * 0.1, sr)
    assert not ok

    # IndicVoices 0.21s backchannel -> keep!
    ok, _ = is_my_audio_sane(np.ones(int(0.21 * sr)) * 0.1, sr)
    assert ok

    # >25s clip -> drop
    ok, _ = is_my_audio_sane(np.ones(26 * sr) * 0.1, sr)
    assert not ok

    # Dead silence -> drop, quiet speech (rms=1e-3) -> keep
    assert not is_my_audio_sane(np.zeros(sr), sr)[0]
    assert is_my_audio_sane(np.ones(sr) * 1e-3, sr)[0]

def test_pair_sane_backchannel_unk_and_alignment():
    sp = FakeSP()

    # 1. Short <1.5s backchannel with low CPS (1 char in 0.8s -> cps=1.25 < 1.5) MUST survive
    ok, reason = is_pair_sane("હ", duration=0.8, sp=sp)
    assert ok and reason == "ok"

    # 2. Digits encode to <unk> -> must be caught and rejected
    ok, reason = is_pair_sane("વર્ષ 1998", duration=3.0, sp=sp)
    assert not ok and reason == "unk_token"

    # 3. Fast TDT speech (U > 12.5*dur, e.g. 14 tokens in 0.55s = 25.5 tok/s) -> MUST survive
    ok, reason = is_pair_sane("અ" * 14, duration=0.55, sp=sp)
    assert ok and reason == "ok"

    # 4. Extreme misalignment: 1.0s with 35 tokens (> 30 tok/s safety rail) -> drop
    ok, reason = is_pair_sane("અ" * 35, duration=1.0, sp=sp)
    assert not ok and reason == "align_u_gt_t"

    # 5. Long >=1.5s clip with nearly empty transcript (1 char in 10s -> cps=0.1) -> drop
    ok, reason = is_pair_sane("હ", duration=10.0, sp=sp)
    assert not ok and reason == "cps_too_low"