import torch
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf

checkpoint_path = "checkpoints/SraVaani-nemo-checkpoint.nemo"
model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
    checkpoint_path, map_location="cuda"
)
model.eval()

def count_millions(module):
    total_params = sum(param.numel() for param in module.parameters())
    return total_params / 1e6

print("---- MODEL ANATOMY ----")
print("Class     :", type(model).__name__)
print(f"Total     : {count_millions(model):.2f}M params")
print(f"Encoder   : {count_millions(model.encoder):.2f}M params ({type(model.encoder).__name__})")
print(f"Decoder   : {count_millions(model.decoder):.2f}M params ({type(model.decoder).__name__})")
print(f"Joint     : {count_millions(model.joint):.2f}M params ({type(model.joint).__name__})")
print(f"Aux CTC   : {count_millions(model.ctc_decoder):.2f}M params ({type(model.ctc_decoder).__name__})")
print("VRAM used :", round(torch.cuda.memory_allocated() / 1e9, 2), "GB")

print("---- MODEL DEFAULTS & LOSS ----")
print(OmegaConf.to_yaml(model.cfg.model_defaults))
print("loss:")
print(OmegaConf.to_yaml(model.cfg.loss))

print("---- AUX CTC ----")
print(OmegaConf.to_yaml(model.cfg.aux_ctc))

print("---- TOKENIZER & TDT JOINT OUTPUTS ----")
print("vocab_size            :", model.tokenizer.vocab_size)
print("joint total outputs   :", model.joint.num_classes_with_blank)
print("joint duration outputs:", model.joint.num_extra_outputs)
print("implied blank_idx     :", model.joint.num_classes_with_blank - model.joint.num_extra_outputs - 1)
sample_text = "હા બરાબર 123"
print("sample text           :", sample_text)
print("sample ids            :", model.tokenizer.text_to_ids(sample_text))
print("sample pieces         :", model.tokenizer.text_to_tokens(sample_text))