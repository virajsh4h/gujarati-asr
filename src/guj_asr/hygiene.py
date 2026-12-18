#hygiene.py

from __future__ import annotations

import re
import unicodedata
import numpy as np
import sentencepiece as spm

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
PUNCT_RE = re.compile(r"[^\w\s\u0A80-\u0AFF]", flags=re.UNICODE)
UNDERSCORE_RE = re.compile(r"_+")
MULTISPACE_RE = re.compile(r"\s+")

def clean_text(text: str | None) -> str:
    # apply nfc, remove 0-width chars, and replace all punctuation w/ spaces!
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = ZERO_WIDTH_RE.sub("", s) # all 0-width chars removed
    s = PUNCT_RE.sub(" ", s)
    s = UNDERSCORE_RE.sub(" ", s)
    return MULTISPACE_RE.sub(" ", s).strip()

    # tried to add .lower() here at first but then remember gujarati
    # has no upper or lower case 😭 -> fun blooper


def is_my_audio_sane(
    audio: np.ndarray,
    sample_rate: int, 
    min_dur: float = 0.2,
    max_dur: float = 25.0,
    min_rms = 1e-5,
) -> tuple[bool, str]:
    # reject empty, out of bounds, and audio that is almost silent.

    if sample_rate <= 0 or audio.size == 0:
        return False, "empty audio or invalid sample rate"

    duration = len(audio) / float(sample_rate)
    if duration < min_dur:
        return False, "too short!"
    if duration > max_dur:
        return False, "too long!"

    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms < min_rms:
        return False, "too quiet // silent!"

    return True, "ok, sound!"


# this one is super important -> char per second essentially removes all <1.5s clips in my case
# but from my tests, that is where training is needed most, and 91/100 failures on a dataset (idr which one exactly)
# are on suepr short clips.... but running a cps check on those clips (backchannels probably)
# will drop them, i dont want that, so we will exclude them from the cps clip (😄)

def is_pair_sane(
    cleaned_text: str,
    duration: float,
    sp: spm.SentencePieceProcessor,
    max_tokens_per_sec: float = 30.0,
    min_cps_long: float = 1.5,
    max_cps_long: float = 30.0,
) -> tuple[bool, str]:
    # Verify transcript has zero <unk> tokens and isn't forced-alignment garbage.
    # FastConformer emits 12.5 frames/s, but TDT allows U > T via duration=0 and
    # Gujarati BPE splits matras (~13-26 tok/s observed on valid IndicVoices speech).
    if not cleaned_text:
        return False, "empty_text"
    ids = sp.encode_as_ids(cleaned_text)
    if sp.unk_id() in ids:
        return False, "unk_token"
    if len(ids) > int(duration * max_tokens_per_sec):
        return False, "align_u_gt_t"
    if duration >= 1.5:
        cps = len(cleaned_text) / duration
        if cps < min_cps_long:
            return False, "cps_too_low"
        if cps > max_cps_long:
            return False, "cps_too_high"
    return True, "ok"