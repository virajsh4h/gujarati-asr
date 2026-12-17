# inspect sravaanis tokenizer and compare against the datasets.


import sentencepiece as spm
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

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
    return unk_count, bad_chars

FLEURS_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6/gu_in/train-00000-of-00001.parquet"
)

DATASETS = [
    ("kathbath",    lambda: load_dataset("ai4bharat/Kathbath", "gujarati", split="train", streaming=True)),
    ("indicvoices", lambda: load_dataset("ai4bharat/IndicVoices", "gujarati", split="train", streaming=True)),
    ("shrutilipi",  lambda: load_dataset("ai4bharat/Shrutilipi", "gujarati", split="train", streaming=True)),
    ("fleurs",      lambda: load_dataset("parquet", data_files={"train": FLEURS_URL}, split="train", streaming=True)),
]

TEXT_CANDIDATES = ("text", "normalized", "verbatim", "transcription", "raw_transcription")


for name, make_datasets in DATASETS:
    ds = make_datasets()
    for column, feature in ds.features.items():
        if isinstance(feature, Audio):
            ds = ds.cast_column(column, Audio(decode=False))

    rows = list(ds.take(50))    
    print(f"\n==== {name} (sampled {len(rows)} rows) ===", flush=True)
    print("columns: ", list(rows[0].keys()), flush=True)

    for column in TEXT_CANDIDATES:
        if column not in rows[0]:
            continue
        total_unks = 0
        culprits = set() #create and store all the bad ids or culprits
        
        for r in rows:
            n_unk, bad = find_unk_chars(str(r[column] or ""))
            total_unks += n_unk
            culprits |= bad

        print(f" [{column}] sample={rows[0][column]!r}")
        print(f"total_unks={total_unks} | unk_chars={sorted(culprits)}", flush=True)
