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

with torch.no_grad():   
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




print("----- SHAPES & STEP 0 LOSS -----")
print("audio samples: ", signal.shape, ", duration: ", round(len(audio)/16000, 2), "s")

print("encoded (T) : ", encoded.shape, ", frames/sec: ", round(encoded.shape[-1] / (len(audio) / 16000), 2))

print("tokens (U) / transcript shape: ", transcript.shape)

print("TDT loss :", round(tdt_loss.item(), 4))
print("CTC loss :", round(ctc_loss.item(), 4))
print("Total loss :", round(total_loss.item(), 4))