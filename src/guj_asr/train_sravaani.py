from __future__ import annotations

import argparse
import gc
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
import nemo.collections.asr as nemo_asr
from nemo.core.config.optimizers import AdamWParams
from nemo.core.optim.optimizers import AVAILABLE_OPTIMIZERS, register_optimizer
from omegaconf import OmegaConf, open_dict
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SraVaani-1.0 on clean Gujarati manifests")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/SraVaani-nemo-checkpoint.nemo"))
    parser.add_argument("--train-manifest", nargs="+", required=True)
    parser.add_argument("--dev-manifest", nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/run1_frozen"))
    parser.add_argument("--mode", choices=["frozen", "top8"], default="frozen")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--fused-batch-size", type=int, default=1)
    parser.add_argument("--max-duration", type=float, default=18.0)
    parser.add_argument("--overfit-batches", type=int, default=0)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    return parser.parse_args()
    

def load_model(checkpoint_path: Path):
    """Load .nemo checkpoint on cpu to prevent lag spike."""

    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(checkpoint_path), map_location="cpu"
    )

    gc.collect()
    return model

def apply_train_mode(model, mode: str) -> None:
    """ freeze all encoder layers OR keep only the last 8 layers"""

    model.encoder.freeze()

    if mode == "top8":
        for layer in model.encoder.layers[-8:]:
            for param in layer.parameters():
                param.requires_grad = True

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    
    print(f"Train mode: {mode} | trainable: {trainable / 1e6:.2f}M / {total / 1e6:.2f}M")



def setup_data(
    model,
    train_manifests: list[str],
    dev_manifests: list[str],
    batch_size: int,
    max_duration: float = 18.0,
) -> None:
    """Point SraVaani's native AudioToBPEDataset at our clean local manifests."""
    train_cfg = {
        "manifest_filepath": train_manifests,
        "sample_rate": 16000,
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": 4,
        "pin_memory": True,
        "max_duration": max_duration,
        "min_duration": 0.2,
        "is_tarred": False,
        "shuffle_n": 2048,  # ignored when is_tarred=False (kept for config parity)
        "bucketing_strategy": "synced_randomized",  # ignored when is_tarred=False
    }
    dev_cfg = {
        "manifest_filepath": dev_manifests,
        "sample_rate": 16000,
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": 4,
        "pin_memory": True,
        "max_duration": 25.0,
        "min_duration": 0.2,
    }
    model.setup_training_data(train_cfg)
    model.setup_validation_data(dev_cfg)


def configure_optim(model, mode: str, lr: float) -> None:
    """Replace baked-in flat NoamAnnealing (1e-5) with CosineAnnealing."""
    optim_name = "adamw"
    if mode == "top8":
        from bitsandbytes.optim import AdamW8bit
        if "adamw_8bit" not in AVAILABLE_OPTIMIZERS:
            register_optimizer("adamw_8bit", AdamW8bit, AdamWParams)
        optim_name = "adamw_8bit"

    optim_cfg = {
        "name": optim_name,
        "lr": lr,
        "betas": [0.9, 0.98],
        "weight_decay": 0.001,
        "sched": {
            "name": "CosineAnnealing",
            "warmup_ratio": 0.05,
            "min_lr": min(lr * 0.05, 1e-6),
        },
    }
    with open_dict(model.cfg):
        model.cfg.optim = OmegaConf.create(optim_cfg)


class KeepFrozenEvalCallback(pl.Callback):
    """Stop Lightning from flipping frozen encoder BatchNorm/dropout back to train()."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._logged_bn = False
        self._loss_sum = 0.0
        self._loss_count = 0

    def _lock(self, pl_module) -> None:
        if self.mode == "frozen":
            pl_module.encoder.eval()
        elif self.mode == "top8":
            pl_module.encoder.pre_encode.eval()
            if hasattr(pl_module.encoder, "pos_enc") and pl_module.encoder.pos_enc is not None:
                pl_module.encoder.pos_enc.eval()
            for layer in pl_module.encoder.layers[:-8]:
                layer.eval()
            # Keep dropout active in trainable top8 layers, while locking BatchNorm
            # running stats to 31k-hr pretrained values for bs=2 stability.
            bn_locked = 0
            for layer in pl_module.encoder.layers[-8:]:
                layer.train()
                for module in layer.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()
                        bn_locked += 1
            if not self._logged_bn:
                print(f"Locked {bn_locked} BatchNorm layers in top8 to eval()", flush=True)
                self._logged_bn = True

    def on_train_start(self, trainer, pl_module) -> None:
        self._lock(pl_module)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._lock(pl_module)

    def on_validation_end(self, trainer, pl_module) -> None:
        self._lock(pl_module)
        gc.collect()
        torch.cuda.empty_cache()  # hand unused reserved VRAM back to CUDA/Numba

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx: int) -> None:
        if isinstance(outputs, dict) and "loss" in outputs:
            self._loss_sum += float(outputs["loss"].detach())
            self._loss_count += 1
        if (batch_idx + 1) % 1000 == 0 and self._loss_count > 0:
            avg_loss = self._loss_sum / self._loss_count
            print(f"\n[avg loss last {self._loss_count} batches @ {batch_idx + 1}] {avg_loss:.3f}", flush=True)
            self._loss_sum = 0.0
            self._loss_count = 0
        # Every speech clip has a unique (T, U) shape; without this PyTorch caches
        # 14+ GB of sub_joint blocks on WSL2 WDDM, causing PCIe paging & Numba OOM.
        torch.cuda.empty_cache()


def main() -> None:
    torch.set_float32_matmul_precision("high")
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.checkpoint)
    model.joint.set_fused_batch_size(args.fused_batch_size)
    print(f"Joint fused_batch_size: {model.joint.fused_batch_size}")
    apply_train_mode(model, args.mode)
    setup_data(model, args.train_manifest, args.dev_manifest, args.batch_size, args.max_duration)
    configure_optim(model, args.mode, args.lr)

    callbacks: list[pl.Callback] = [KeepFrozenEvalCallback(args.mode)]
    trainer_kwargs = {
        "accelerator": "gpu",
        "devices": 1,
        "precision": "bf16-mixed",
        "max_epochs": args.epochs,
        "accumulate_grad_batches": args.grad_accum,
        "gradient_clip_val": 1.0,
        "log_every_n_steps": 100,
        "default_root_dir": str(args.out_dir),
        "num_sanity_val_steps": 0,
    }

    if args.overfit_batches > 0:
        model.spec_augmentation = None  # no audio dropout during overfit check
        trainer_kwargs["overfit_batches"] = args.overfit_batches
        trainer_kwargs["accumulate_grad_batches"] = 1
        trainer_kwargs["log_every_n_steps"] = 1
    else:
        ckpt_cb = ModelCheckpoint(
            dirpath=str(args.out_dir),
            monitor="val_wer",
            mode="min",
            save_top_k=2,
            save_last=True,
            filename="sravaani-{epoch:02d}-{val_wer:.4f}",
        )
        callbacks.append(ckpt_cb)
        trainer_kwargs["val_check_interval"] = 0.25

    trainer = pl.Trainer(callbacks=callbacks, **trainer_kwargs)
    model.set_trainer(trainer)
    resume_path = None
    if args.resume_ckpt is not None:
        if not args.resume_ckpt.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_ckpt}")
        resume_path = str(args.resume_ckpt)
        print(f"Resuming training from: {resume_path}", flush=True)
    trainer.fit(model, ckpt_path=resume_path)

    if args.overfit_batches == 0:
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        if ckpt_cb.best_model_path:
            best_state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
            model.load_state_dict(best_state["state_dict"])
            print(
                f"Loaded best checkpoint: {ckpt_cb.best_model_path}"
                f" (val_wer={float(ckpt_cb.best_model_score):.4f})",
                flush=True,
            )
        best_nemo_path = args.out_dir / "best.nemo"
        model.save_to(str(best_nemo_path))
        print(f"Saved best portable checkpoint to {best_nemo_path}", flush=True)


if __name__ == "__main__":
    main()