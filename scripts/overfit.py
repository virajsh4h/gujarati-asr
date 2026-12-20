import json, torch, soundfile as sf
import nemo.collections.asr as nemo_asr


model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from("checkpoints/SraVaani-nemo-checkpoint.nemo", map_location="cpu").to("cuda").eval()

with open("data/mini_manifest/manifests/train.jsonl", encoding="utf-8") as handle:
    row = json.loads(handle.readline())


audio, _ = sf.read(row["audio_filepath"], dtype="float32")
signal = torch.from_numpy(audio).unsqueeze(0).cuda()

signal_length = torch.tensor([len(audio)], device="cuda")
ids = model.tokenizer.text_to_ids(row["text"])
transcript = torch.tensor([ids], dtype=torch.long, device="cuda")
transcript_len = torch.tensor([len(ids)], device="cuda")

# let us train!

model.train()
model.encoder.freeze()
model.spec_augmentation = None

trainable_params = [param for param in model.parameters() if param.requires_grad]

print("trainiable params: ", round(sum(p.numel() for p in trainable_params) /1e6, 2), "M")

optim = torch.optim.AdamW(trainable_params, lr = 1e-4) # keeping lr high (1 clip overfitting so its chill)

for step in range(1, 31):
    optim.zero_grad()
    encoded, encoded_length = model.forward(input_signal=signal, input_signal_length = signal_length)

    decoder_out, _, _ = model.decoder(targets = transcript, target_length = transcript_len)

    tdt_loss, _, _, _ = model.joint(
        encoder_outputs = encoded, decoder_outputs=decoder_out,
        encoder_lengths = encoded_length, transcripts = transcript,
        transcript_lengths = transcript_len, compute_wer=False,
    )

    ctc_log_probabilites = model.ctc_decoder(encoder_output = encoded)
    ctc_loss = model.ctc_loss(
        log_probs = ctc_log_probabilites,
        targets = transcript, 
        input_lengths=encoded_length, 
        target_lengths=transcript_len,
    )

    total_loss = (1- model.ctc_loss_weight) * tdt_loss + model.ctc_loss_weight * ctc_loss


    total_loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
    optim.step()
    if (step + 1) or step % 5 == 0:
        print(f"step {step:02d}")
        print(f" | tdt= {tdt_loss.item():4f}")
        print(f" | ctc= {ctc_loss.item():4f}")
        print(f" | total loss= {total_loss.item():4f}")
        print(f" | grad= {grad_norm.item():.2f}")


print("peak vram:", round(torch.cuda.max_memory_allocated() /1e9, 2), "GB")