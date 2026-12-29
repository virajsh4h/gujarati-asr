from __future__ import annotations

import os

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

import argparse
import gc
import math
from pathlib import Path
import types
from typing import Any

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
import nemo.collections.asr as nemo_asr
from nemo.core.config.optimizers import AdamWParams
from nemo.core.optim.lr_scheduler import compute_max_steps
from nemo.core.optim.optimizers import AVAILABLE_OPTIMIZERS, get_optimizer, register_optimizer
from omegaconf import OmegaConf, open_dict
import torch
from torch.optim.lr_scheduler import LRScheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SraVaani-1.0 on clean Gujarati manifests")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/SraVaani-nemo-checkpoint.nemo"))
    parser.add_argument("--train-manifest", nargs="+", required=True)
    parser.add_argument("--dev-manifest", nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/run1_frozen"))
    parser.add_argument("--mode", choices=["frozen", "top8", "full17"], default="frozen")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--low-lr-mult",
        type=float,
        default=0.25,
        help="LR multiplier for pre_encode, pos_enc, and encoder.layers[:9] in full17 mode.",
    )
    parser.add_argument(
        "--optimizer",
        choices=["auto", "adamw_8bit", "adamw"],
        default="auto",
        help="Optimizer choice ('auto' picks adamw_8bit for top8/full17, adamw for frozen).",
    )
    parser.add_argument(
        "--lock-bn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Lock all encoder _BatchNorm layers to eval() while keeping trainable Dropout active.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--fused-batch-size", type=int, default=1)
    parser.add_argument("--max-duration", type=float, default=18.0)
    parser.add_argument("--val-check-interval", type=float, default=0.5)
    parser.add_argument("--save-top-k", type=int, default=-1)
    parser.add_argument(
        "--every-n-train-steps",
        type=int,
        default=0,
        help="Optional periodic step-backup checkpoint interval (0 disables).",
    )
    parser.add_argument(
        "--empty-cache-every",
        type=int,
        default=0,
        help="Call torch.cuda.empty_cache() every N training batches (0 disables; val end always clears).",
    )
    parser.add_argument("--overfit-batches", type=int, default=0)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    return parser.parse_args()


def resolve_optimizer_name(mode: str, optimizer_arg: str) -> str:
    if optimizer_arg != "auto":
        return optimizer_arg
    return "adamw_8bit" if mode in {"top8", "full17"} else "adamw"


def load_model(checkpoint_path: Path):
    """Load .nemo checkpoint on CPU to prevent GPU lag spike."""
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        str(checkpoint_path), map_location="cpu"
    )
    gc.collect()
    return model


def sync_fused_batch_size(model, fused_batch_size: int) -> None:
    """Keep runtime joint.fused_batch_size and model.cfg.joint.fused_batch_size in lockstep."""
    model.joint.set_fused_batch_size(fused_batch_size)
    if getattr(model, "cfg", None) is not None and "joint" in model.cfg:
        with open_dict(model.cfg):
            model.cfg.joint.fused_batch_size = int(fused_batch_size)
    print(
        f"Joint fused_batch_size: runtime={model.joint.fused_batch_size} "
        f"| cfg={model.cfg.joint.fused_batch_size}",
        flush=True,
    )


def apply_train_mode(model, mode: str) -> None:
    """Freeze/unfreeze encoder layers according to training mode."""
    if mode == "frozen":
        model.encoder.freeze()
    elif mode == "top8":
        model.encoder.freeze()
        for layer in model.encoder.layers[-8:]:
            for param in layer.parameters():
                param.requires_grad = True
    elif mode == "full17":
        # Unfreeze all encoder components: pre_encode, pos_enc, all 17 layers, and heads.
        for param in model.encoder.parameters():
            param.requires_grad = True
        for head_name in ("decoder", "joint", "ctc_decoder"):
            head = getattr(model, head_name, None)
            if head is not None:
                for param in head.parameters():
                    param.requires_grad = True
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    print(f"Train mode: {mode} | trainable: {trainable / 1e6:.2f}M / {total / 1e6:.2f}M", flush=True)


def lock_encoder_bn_and_keep_dropout(
    model,
    mode: str,
    lock_bn: bool = True,
) -> dict[str, int]:
    """Lock encoder BatchNorm running stats to eval() while keeping trainable Dropout ON.

    Works around Lightning 2.4.0 PR #18951 where validation toggles submodules back
    to train() on epoch/val boundaries.
    """
    encoder = model.encoder
    if mode == "frozen":
        encoder.eval()
    elif mode == "top8":
        if hasattr(encoder, "pre_encode") and encoder.pre_encode is not None:
            encoder.pre_encode.eval()
        if hasattr(encoder, "pos_enc") and encoder.pos_enc is not None:
            encoder.pos_enc.eval()
        for layer in encoder.layers[:-8]:
            layer.eval()
        for layer in encoder.layers[-8:]:
            layer.train()
    elif mode == "full17":
        encoder.train()
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    bn_total = 0
    bn_locked = 0
    bn_pre_encode_total = 0
    bn_pre_encode_locked = 0

    pre_encode = getattr(encoder, "pre_encode", None)
    pre_encode_ids = {id(mod) for mod in pre_encode.modules()} if pre_encode is not None else set()

    for module in encoder.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            bn_total += 1
            in_pre = id(module) in pre_encode_ids
            if in_pre:
                bn_pre_encode_total += 1
            if lock_bn:
                module.eval()
            if not module.training:
                bn_locked += 1
                if in_pre:
                    bn_pre_encode_locked += 1

    enc_dropout_total = 0
    enc_dropout_active = 0
    for module in encoder.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            enc_dropout_total += 1
            if module.training and float(getattr(module, "p", 0.0)) > 0.0:
                enc_dropout_active += 1

    model_dropout_total = 0
    model_dropout_active = 0
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            model_dropout_total += 1
            if module.training and float(getattr(module, "p", 0.0)) > 0.0:
                model_dropout_active += 1

    return {
        "bn_total": bn_total,
        "bn_locked": bn_locked,
        "bn_pre_encode_total": bn_pre_encode_total,
        "bn_pre_encode_locked": bn_pre_encode_locked,
        "enc_dropout_total": enc_dropout_total,
        "enc_dropout_active": enc_dropout_active,
        "model_dropout_total": model_dropout_total,
        "model_dropout_active": model_dropout_active,
    }


def setup_data(
    model,
    train_manifests: list[str],
    dev_manifests: list[str],
    batch_size: int,
    max_duration: float = 18.0,
    num_workers: int = 4,
) -> None:
    """Point SraVaani's native AudioToBPEDataset at our clean local manifests."""
    train_cfg = {
        "manifest_filepath": train_manifests,
        "sample_rate": 16000,
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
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
        "num_workers": num_workers,
        "pin_memory": True,
        "max_duration": 25.0,
        "min_duration": 0.2,
    }
    model.setup_training_data(train_cfg)
    model.setup_validation_data(dev_cfg)


def build_optimizer_param_groups(
    model,
    mode: str,
    lr: float,
    low_lr_mult: float = 0.25,
) -> list[dict[str, Any]]:
    """Create optimizer parameter groups, splitting full17 into low-LR and high-LR groups.

    In full17 mode:
      - low-LR  (lr * low_lr_mult): encoder.pre_encode, encoder.pos_enc, encoder.layers[:9]
                                    (and any other encoder params outside layers[9:])
      - high-LR (lr):               encoder.layers[9:], decoder, joint, ctc_decoder
                                    (and any remaining trainable non-encoder params)
    """
    if mode != "full17":
        trainable = [param for param in model.parameters() if param.requires_grad]
        return [{"name": "trainable", "params": trainable, "lr": float(lr)}]

    if low_lr_mult <= 0.0:
        raise ValueError(f"low_lr_mult must be > 0, got {low_lr_mult}")

    low_params: list[torch.nn.Parameter] = []
    high_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()

    def _add(target: list[torch.nn.Parameter], param: torch.nn.Parameter) -> None:
        pid = id(param)
        if pid in seen_ids or not param.requires_grad:
            return
        seen_ids.add(pid)
        target.append(param)

    encoder = model.encoder
    for attr in ("pre_encode", "pos_enc"):
        submodule = getattr(encoder, attr, None)
        if submodule is not None:
            for param in submodule.parameters():
                _add(low_params, param)

    for layer in encoder.layers[:9]:
        for param in layer.parameters():
            _add(low_params, param)

    # Catch any extra encoder parameters not in layers[9:]
    high_encoder_layer_ids = {
        id(param) for layer in encoder.layers[9:] for param in layer.parameters()
    }
    for param in encoder.parameters():
        if id(param) not in high_encoder_layer_ids:
            _add(low_params, param)

    for layer in encoder.layers[9:]:
        for param in layer.parameters():
            _add(high_params, param)

    for head_name in ("decoder", "joint", "ctc_decoder"):
        head = getattr(model, head_name, None)
        if head is not None:
            for param in head.parameters():
                _add(high_params, param)

    # Safety sweep for any other trainable non-encoder parameters.
    for param in model.parameters():
        _add(high_params, param)

    return [
        {"name": "low_lr_enc_0_8", "params": low_params, "lr": float(lr) * float(low_lr_mult)},
        {"name": "high_lr_enc_9_16_heads", "params": high_params, "lr": float(lr)},
    ]


class RatioPreservingCosineAnnealing(LRScheduler):
    """Cosine decay with linear warmup that preserves per-group base_lr ratios.

    NeMo's built-in CosineAnnealing applies a single scalar `min_lr` to every
    param group, which collapses differential LR ratios during decay and after
    max_steps. Scaling every group's `base_lr` by the same factor keeps
    group_lr[0] / group_lr[1] == low_lr_mult identically at every step.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_steps: int,
        warmup_ratio: float = 0.05,
        min_lr_ratio: float = 0.05,
        last_epoch: int = -1,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.warmup_ratio = float(warmup_ratio)
        self.warmup_steps = int(self.warmup_ratio * self.max_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        super().__init__(optimizer, last_epoch)

    def lr_scale_at(self, step: int) -> float:
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return (step + 1) / (self.warmup_steps + 1)
        if step > self.max_steps or self.max_steps <= self.warmup_steps:
            return self.min_lr_ratio
        progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def get_lr(self) -> list[float]:
        scale = self.lr_scale_at(self.last_epoch)
        return [base_lr * scale for base_lr in self.base_lrs]


def _estimate_max_steps(model) -> int:
    trainer = getattr(model, "_trainer", None)
    if trainer is None:
        return 1
    if getattr(trainer, "max_steps", -1) and trainer.max_steps > 0:
        return int(trainer.max_steps)
    overfit = getattr(trainer, "overfit_batches", 0)
    if isinstance(overfit, int) and overfit > 0:
        accum = max(1, int(getattr(trainer, "accumulate_grad_batches", 1)))
        epochs = max(1, int(getattr(trainer, "max_epochs", 1)))
        return max(1, (epochs * overfit) // accum)
    train_dl = getattr(model, "_train_dl", None)
    if train_dl is None:
        return 1
    num_samples = len(train_dl.dataset)
    batch_size = train_dl.batch_size
    if batch_size is None:
        batch_size = train_dl.batch_sampler.micro_batch_size
    return max(
        1,
        compute_max_steps(
            max_epochs=int(trainer.max_epochs),
            accumulate_grad_batches=int(trainer.accumulate_grad_batches),
            limit_train_batches=trainer.limit_train_batches,
            num_workers=max(1, int(trainer.num_devices) * int(trainer.num_nodes)),
            num_samples=num_samples,
            batch_size=int(batch_size),
            drop_last=bool(train_dl.drop_last),
        ),
    )


def configure_optim(
    model,
    mode: str,
    lr: float,
    low_lr_mult: float = 0.25,
    optimizer_arg: str = "auto",
) -> None:
    """Replace baked-in NoamAnnealing with group-ratio-preserving CosineAnnealing."""
    optim_name = resolve_optimizer_name(mode, optimizer_arg)
    if optim_name == "adamw_8bit":
        from bitsandbytes.optim import AdamW8bit

        if "adamw_8bit" not in AVAILABLE_OPTIMIZERS:
            register_optimizer("adamw_8bit", AdamW8bit, AdamWParams)

    min_lr_high = min(float(lr) * 0.05, 1e-6)
    min_lr_ratio = min_lr_high / float(lr)
    betas = [0.9, 0.98]
    weight_decay = 0.001
    warmup_ratio = 0.05

    optim_cfg = {
        "name": optim_name,
        "lr": float(lr),
        "betas": betas,
        "weight_decay": weight_decay,
        "low_lr_mult": float(low_lr_mult) if mode == "full17" else 1.0,
        "sched": {
            "name": "RatioPreservingCosineAnnealing",
            "warmup_ratio": warmup_ratio,
            "min_lr": min_lr_high,
            "min_lr_ratio": min_lr_ratio,
        },
    }
    with open_dict(model.cfg):
        model.cfg.optim = OmegaConf.create(optim_cfg)

    def _setup_param_groups(self) -> None:
        self._optimizer_param_groups = build_optimizer_param_groups(
            self, mode=mode, lr=lr, low_lr_mult=low_lr_mult
        )

    def _setup_optimization(self, optim_config=None, optim_kwargs=None):
        self.setup_optimizer_param_groups()
        opt_cls = get_optimizer(optim_name)
        optimizer = opt_cls(
            self._optimizer_param_groups,
            lr=float(lr),
            betas=tuple(betas),
            weight_decay=weight_decay,
        )
        max_steps = _estimate_max_steps(self)
        scheduler = RatioPreservingCosineAnnealing(
            optimizer,
            max_steps=max_steps,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        )
        self._optimizer = optimizer
        self._scheduler = {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
            "reduce_on_plateau": False,
        }
        print("---- OPTIMIZER & DIFFERENTIAL LR ----", flush=True)
        print(f"Optimizer     : {optim_name} | max_steps={max_steps} | warmup_steps={scheduler.warmup_steps}", flush=True)
        for idx, group in enumerate(optimizer.param_groups):
            n_params = sum(p.numel() for p in group["params"])
            print(
                f"  group[{idx}] {group.get('name', f'g{idx}'):24s} | "
                f"params={n_params / 1e6:6.2f}M | base_lr={group['lr']:.3e} | "
                f"min_lr={group['lr'] * min_lr_ratio:.3e}",
                flush=True,
            )
        return self._optimizer, self._scheduler

    model.setup_optimizer_param_groups = types.MethodType(_setup_param_groups, model)
    model.setup_optimization = types.MethodType(_setup_optimization, model)


class FullValModelCheckpoint(ModelCheckpoint):
    """Guard monitored checkpoints against partial validation loops (Lightning 2.4 resume bug)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._val_batches_seen = 0
        self.best_is_full_val = False
        self.full_val_passes = 0
        self.skipped_partial_vals = 0
        self.verified_full_val_ckpts: list[tuple[float, str]] = []

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._val_batches_seen = 0

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._val_batches_seen += 1

    def _expected_val_batches(self, trainer: pl.Trainer) -> int | None:
        num_val = getattr(trainer, "num_val_batches", None)
        if not num_val:
            return None
        if isinstance(num_val, (list, tuple)):
            total = 0
            for count in num_val:
                if isinstance(count, (int, float)) and not math.isinf(count):
                    total += int(count)
                else:
                    return None
            return total
        if isinstance(num_val, (int, float)) and not math.isinf(num_val):
            return int(num_val)
        return None

    def _is_full_val_pass(self, trainer: pl.Trainer) -> bool:
        expected = self._expected_val_batches(trainer)
        if expected is None or expected <= 0:
            return self._val_batches_seen > 0
        return self._val_batches_seen >= expected

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        if not self._is_full_val_pass(trainer):
            expected = self._expected_val_batches(trainer)
            self.skipped_partial_vals += 1
            print(
                f"[FullValModelCheckpoint] SKIPPING monitored save/best update: "
                f"partial validation ran {self._val_batches_seen}/{expected} batches "
                f"(resume artifact guard).",
                flush=True,
            )
            return

        self.full_val_passes += 1
        prev_best_path = self.best_model_path
        prev_best_score = self.best_model_score
        prev_models = dict(self.best_k_models)
        super().on_validation_end(trainer, pl_module)

        for ckpt_path, score_tensor in self.best_k_models.items():
            if ckpt_path not in prev_models or prev_models[ckpt_path] != score_tensor:
                self.verified_full_val_ckpts.append((float(score_tensor), ckpt_path))

        if self.best_model_path and (
            self.best_model_path != prev_best_path or self.best_model_score != prev_best_score
        ):
            self.best_is_full_val = True

    def best_verified_full_val_ckpt(self) -> tuple[float, str] | None:
        if not self.verified_full_val_ckpts:
            return None
        return min(self.verified_full_val_ckpts, key=lambda item: item[0])


class KeepFrozenEvalCallback(pl.Callback):
    """Lock encoder BatchNorm to eval(), keep trainable Dropout ON, and log LRs/loss."""

    def __init__(self, mode: str, lock_bn: bool = True, empty_cache_every: int = 0) -> None:
        self.mode = mode
        self.lock_bn = lock_bn
        self.empty_cache_every = max(0, int(empty_cache_every))
        self._logged_stats = False
        self._loss_sum = 0.0
        self._loss_count = 0
        self._nan_count = 0
        self._last_lr_logged_step = -1

    def _lock(self, pl_module) -> None:
        stats = lock_encoder_bn_and_keep_dropout(pl_module, mode=self.mode, lock_bn=self.lock_bn)
        if not self._logged_stats:
            print("---- BN / DROPOUT AUDIT ----", flush=True)
            print(
                f"mode={self.mode} | lock_bn={self.lock_bn} | "
                f"encoder BN locked: {stats['bn_locked']}/{stats['bn_total']} "
                f"(pre_encode: {stats['bn_pre_encode_locked']}/{stats['bn_pre_encode_total']}) | "
                f"active Dropout: enc={stats['enc_dropout_active']}/{stats['enc_dropout_total']}, "
                f"model={stats['model_dropout_active']}/{stats['model_dropout_total']}",
                flush=True,
            )
            self._logged_stats = True

    def _log_group_lrs(self, trainer, tag: str) -> None:
        optimizers = getattr(trainer, "optimizers", None) or []
        if not optimizers:
            return
        groups = optimizers[0].param_groups
        parts = [
            f"{g.get('name', f'g{i}')}={g['lr']:.6e}"
            for i, g in enumerate(groups)
        ]
        ratio_str = ""
        if len(groups) == 2 and groups[1]["lr"] > 0:
            ratio_str = f" | ratio={groups[0]['lr'] / groups[1]['lr']:.6f}"
        print(f"[LR {tag} @ step {trainer.global_step}] " + " | ".join(parts) + ratio_str, flush=True)

    def on_train_start(self, trainer, pl_module) -> None:
        self._lock(pl_module)
        self._log_group_lrs(trainer, "start")

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._lock(pl_module)

    def on_validation_end(self, trainer, pl_module) -> None:
        self._lock(pl_module)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx: int) -> None:
        if isinstance(outputs, dict) and "loss" in outputs:
            loss_val = float(outputs["loss"].detach())
            if math.isfinite(loss_val):
                self._loss_sum += loss_val
                self._loss_count += 1
            else:
                self._nan_count += 1
                print(
                    f"[WARNING] Non-finite loss={loss_val} at batch_idx={batch_idx}, "
                    f"global_step={trainer.global_step} (total={self._nan_count})",
                    flush=True,
                )

        step = int(trainer.global_step)
        if step != self._last_lr_logged_step and (step in {1, 50} or (step > 0 and step % 500 == 0)):
            self._log_group_lrs(trainer, "step")
            self._last_lr_logged_step = step

        if (batch_idx + 1) % 1000 == 0 and self._loss_count > 0:
            avg_loss = self._loss_sum / self._loss_count
            print(f"\n[avg loss last {self._loss_count} batches @ {batch_idx + 1}] {avg_loss:.3f}", flush=True)
            self._loss_sum = 0.0
            self._loss_count = 0

        # Every speech clip has a unique (T, U) shape; on 8 GB WSL2 WDDM pass
        # --empty-cache-every 1 to return sub_joint blocks promptly, or 0 on 32 GB Vast.ai.
        if self.empty_cache_every > 0 and (batch_idx + 1) % self.empty_cache_every == 0:
            torch.cuda.empty_cache()

    def on_train_end(self, trainer, pl_module) -> None:
        self._log_group_lrs(trainer, "end")
        if self._nan_count > 0:
            print(f"[WARNING] Total non-finite losses seen: {self._nan_count}", flush=True)
        else:
            print("Loss finiteness check: 0 NaNs/infs observed.", flush=True)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.checkpoint)
    sync_fused_batch_size(model, args.fused_batch_size)
    apply_train_mode(model, args.mode)
    setup_data(
        model,
        args.train_manifest,
        args.dev_manifest,
        batch_size=args.batch_size,
        max_duration=args.max_duration,
        num_workers=args.num_workers,
    )
    configure_optim(
        model,
        mode=args.mode,
        lr=args.lr,
        low_lr_mult=args.low_lr_mult,
        optimizer_arg=args.optimizer,
    )

    callbacks: list[pl.Callback] = [
        KeepFrozenEvalCallback(
            mode=args.mode,
            lock_bn=args.lock_bn,
            empty_cache_every=args.empty_cache_every,
        )
    ]
    trainer_kwargs: dict[str, Any] = {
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

    ckpt_cb: FullValModelCheckpoint | None = None
    if args.overfit_batches > 0:
        model.spec_augmentation = None  # no audio dropout during overfit check
        trainer_kwargs["overfit_batches"] = args.overfit_batches
        trainer_kwargs["accumulate_grad_batches"] = 1
        trainer_kwargs["log_every_n_steps"] = 1
    else:
        ckpt_cb = FullValModelCheckpoint(
            dirpath=str(args.out_dir),
            monitor="val_wer",
            mode="min",
            save_top_k=args.save_top_k,
            save_last=True,
            filename="sravaani-{epoch:02d}-{step:07d}-{val_wer:.4f}",
        )
        callbacks.append(ckpt_cb)
        if args.every_n_train_steps > 0:
            step_ckpt_cb = ModelCheckpoint(
                dirpath=str(args.out_dir),
                every_n_train_steps=args.every_n_train_steps,
                save_top_k=-1,
                save_on_train_epoch_end=False,
                filename="step-backup-{epoch:02d}-{step:07d}",
            )
            callbacks.append(step_ckpt_cb)
        trainer_kwargs["val_check_interval"] = args.val_check_interval

    trainer = pl.Trainer(callbacks=callbacks, **trainer_kwargs)
    model.set_trainer(trainer)
    resume_path = None
    if args.resume_ckpt is not None:
        if not args.resume_ckpt.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_ckpt}")
        resume_path = str(args.resume_ckpt)
        print(f"Resuming training from: {resume_path}", flush=True)
    trainer.fit(model, ckpt_path=resume_path)

    if args.overfit_batches == 0 and ckpt_cb is not None:
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()

        if args.resume_ckpt is not None:
            verified = ckpt_cb.best_verified_full_val_ckpt()
            print(
                "[WARNING] Resumed run detected: refusing to blindly auto-export "
                "ckpt_cb.best_model_path (could inherit a partial-val artifact).",
                flush=True,
            )
            if verified is not None:
                best_score, best_path = verified
                best_state = torch.load(best_path, map_location="cpu", weights_only=False)
                model.load_state_dict(best_state["state_dict"])
                out_nemo = args.out_dir / "best_full_val.nemo"
                model.save_to(str(out_nemo))
                print(
                    f"Exported verified full-val checkpoint: {best_path} "
                    f"(val_wer={best_score:.4f}) -> {out_nemo}",
                    flush=True,
                )
            else:
                print(
                    "[WARNING] No verified full-validation checkpoint was recorded in this resumed session; "
                    "skipping best_full_val.nemo export.",
                    flush=True,
                )
        elif ckpt_cb.best_model_path and ckpt_cb.best_is_full_val:
            best_state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
            model.load_state_dict(best_state["state_dict"])
            print(
                f"Loaded best full-val checkpoint: {ckpt_cb.best_model_path} "
                f"(val_wer={float(ckpt_cb.best_model_score):.4f})",
                flush=True,
            )
            best_nemo_path = args.out_dir / "best.nemo"
            model.save_to(str(best_nemo_path))
            print(f"Saved best portable checkpoint to {best_nemo_path}", flush=True)
        else:
            print(
                "[WARNING] No verified full-validation best checkpoint available; "
                "skipping best.nemo export.",
                flush=True,
            )


if __name__ == "__main__":
    main()
