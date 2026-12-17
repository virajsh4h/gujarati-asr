# import io, soundfile as sf
# from datasets import load_dataset, Audio

# url = (
#     "https://huggingface.co/datasets/google/fleurs/resolve/"
#     "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6/gu_in/train-00000-of-00001.parquet"
# )
# ds = load_dataset("parquet", data_files={"train": url}, split="train", streaming=True)
# ds = ds.cast_column("audio", Audio(decode=False))

# for i, row in enumerate(ds.take(3)):
#     audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
#     print(f"[{i}] {len(audio)/sr:.2f}s @ {sr}Hz | {row['transcription']}")
#     break

from datasets import Audio, load_dataset
import urllib.request

for repo, cfg in [
    ("ai4bharat/Kathbath",     "gujarati"),
    ("ai4bharat/IndicVoices",  "gujarati"),
    ("ai4bharat/Shrutilipi",   "gujarati"),
]:
    try:
        ds = load_dataset(repo, cfg, split="train", streaming=True)
        for col, feat in ds.features.items():
            if isinstance(feat, Audio):
                ds = ds.cast_column(col, Audio(decode=False))
        row = next(iter(ds))
        print(f"\n[{repo}] columns: {list(row.keys())}")
        for k in row:
            v = row[k]
            if isinstance(v, dict):
                print(f"  {k}: dict keys={list(v.keys())}")
            elif isinstance(v, str) and len(v) > 80:
                print(f"  {k}: {v[:80]!r}...")
            else:
                print(f"  {k}: {v!r}")
    except Exception as e:
        print(f"\n[{repo}] ERROR: {type(e).__name__}: {e}")

