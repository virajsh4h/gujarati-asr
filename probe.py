# inspect sravaanis tokenizer and compare against the datasets.


import sentencepiece as spm
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download
from collections import Counter
from guj_asr.hygiene import clean_text, is_pair_sane

tokenizer_path = hf_hub_download("ARTPARK-IISc/SraVaani-1.0", "tokenizer.model")
sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
print(f"Vocabulary size: {sp.vocab_size()}, unk id: {sp.unk_id()}")

#unk means unknown, the unk ID in sentencepeice is 0. or zeroeth location 

def find_unk_chars(text: str) -> tuple[int, set[str]]:
    ids = sp.encode_as_ids(text)
    unk_count = ids.count(sp.unk_id())
    bad_chars = {
        ch for ch in text
        if(not ch.isspace() and sp.unk_id() in sp.encode_as_ids(ch))
    }
    return len(ids), unk_count, bad_chars

def audit_rows(rows: list[dict], text_col: str) -> None:
    durs, culprits, unk_examples = [], set(), []
    total_unks, short_clips, bad_align, digits_rows = 0, 0, 0, 0

    for r in rows:
        txt = str(r.get(text_col) or "")
        n_tokens, n_unk, bad = find_unk_chars(txt)
        total_unks += n_unk
        culprits |= bad
        if n_unk > 0 and len(unk_examples) < 3:
            unk_examples.append((sorted(bad), txt[:90]))
        if any(c.isdigit() for c in txt):
            digits_rows += 1

        dur = get_duration_sec(r)
        if dur is not None:
            durs.append(dur)
            if dur < 1.5:
                short_clips += 1
            if n_tokens > int(dur * 12.5):
                bad_align += 1

    
    dur_str = f"dur=[{min(durs):.2f}s..{max(durs):.2f}s] short(<1.5s)={short_clips}" if durs else "no duration"
    print(f"  [{text_col}] {dur_str} | digits_rows={digits_rows} | U>T_fails={bad_align} | total_unks={total_unks} | unk_chars={sorted(culprits)}", flush=True)
    for bad, ex in unk_examples:
        print(f"    unk example: chars={bad} text={ex!r}", flush=True)

def get_duration_sec(row: dict) -> float | None:
    # return duration for all datasets except fleurs
    if row.get("duration") is not None:
        return float(row["duration"])

    # return num samples divided by frequency in Hz for fleurs
    if row.get("num_samples") is not None:
        return float(row["num_samples"])/16000

    return None

FLEURS_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6/gu_in/train-00000-of-00001.parquet"
)

DATASETS = [
    ("kathbath", 500, lambda: load_dataset("ai4bharat/Kathbath", "gujarati", split="train", streaming=True)),
    ("indicvoices", 500, lambda: load_dataset("ai4bharat/IndicVoices", "gujarati", split="train", streaming=True)),
    ("shrutilipi", 500, lambda: load_dataset("ai4bharat/Shrutilipi", "gujarati", split="train", streaming=True)),
    ("fleurs", 5, lambda: load_dataset("parquet", data_files={"train": FLEURS_URL}, split="train", streaming=True)),
]

TEXT_CANDIDATES = ("text", "normalized", "verbatim", "transcription", "raw_transcription")

for name, n_rows, make_datasets in DATASETS:
    ds = make_datasets()
    for column, feature in ds.features.items():
        if isinstance(feature, Audio):
            ds = ds.cast_column(column, Audio(decode=False))

    rows = list(ds.take(n_rows))
    print(f"\n==== {name} (sampled {len(rows)} rows) ===", flush=True)
    print("columns:", list(rows[0].keys()), flush=True)

    main_col = "transcription" if "transcription" in rows[0] else "text"
    audit_rows(rows, main_col)

    if name == "indicvoices":
        diffs = [r for r in rows if r["text"] != r["normalized"] or r["text"] != r["verbatim"]]
        print(f"  IndicVoices text/normalized/verbatim diffs in {len(rows)} rows: {len(diffs)}")
        for r in diffs[:3]:
            print(f"    text={r['text']!r} | norm={r['normalized']!r} | verb={r['verbatim']!r}", flush=True)

def audit_hygiene(rows: list[dict], text_col: str) -> None:
    counts = Counter()
    examples = {}
    for r in rows:
        dur = get_duration_sec(r)
        raw = str(r.get(text_col) or "")
        cleaned = clean_text(raw)
        if dur is None:
            counts["missing_dur"] += 1
            continue
        ok, reason = is_pair_sane(cleaned, dur, sp)
        counts[reason] += 1
        if not ok and reason not in examples:
            examples[reason] = (dur, raw[:70], cleaned[:70])

    print("  hygiene:", dict(counts), flush=True)
    for reason, (dur, raw, cleaned) in examples.items():
        print(f"    drop[{reason}] ({dur:.2f}s) raw={raw!r} -> clean={cleaned!r}", flush=True)