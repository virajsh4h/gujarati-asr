import json
import nemo.collections.asr as nemo_asr

with open("data/mini_manifest/manifests/train.jsonl", encoding="utf-8") as handle:
    rows = [json.loads(line) for line in handle][:5]


model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from("checkpoints/SraVaani-nemo-checkpoint.nemo", map_location="cpu").to("cuda").eval()

paths = [row["audio_filepath"] for row in rows]
predictions = model.transcribe(paths, batch_size=2, return_hypotheses=True, verbose=False)

for row, predictions in zip(rows, predictions):
    print(" =========== ", row['source'], " | ", row["duration"], "s =============================")

    print("TRUE:", row["text"])
    print("PRED:", predictions.text)