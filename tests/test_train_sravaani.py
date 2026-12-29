"""Unit tests for src/guj_asr/train_sravaani.py (fast, CPU-only, offline)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from omegaconf import OmegaConf
import pytest
import torch
import torch.nn as nn

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from sweep_wiseft import is_in_scope  # noqa: E402
from guj_asr.train_sravaani import (
    FullValModelCheckpoint,
    RatioPreservingCosineAnnealing,
    apply_train_mode,
    build_optimizer_param_groups,
    lock_encoder_bn_and_keep_dropout,
    resolve_optimizer_name,
    sync_fused_batch_size,
)


class _DummyBlock(nn.Module):
    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.bn = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(p=0.1)


class _DummyEncoder(nn.Module):
    def __init__(self, num_layers: int = 17, dim: int = 4) -> None:
        super().__init__()
        self.pre_encode = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.BatchNorm1d(dim),
            nn.Dropout(p=0.1),
        )
        self.pos_enc = nn.Module()  # zero-param positional encoding stub
        self.layers = nn.ModuleList([_DummyBlock(dim) for _ in range(num_layers)])

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False


class _DummyJoint(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.fused_batch_size = 4

    def set_fused_batch_size(self, value: int) -> None:
        self.fused_batch_size = value


class _DummyASRModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _DummyEncoder(num_layers=17, dim=4)
        self.decoder = nn.Linear(4, 4)
        self.joint = _DummyJoint()
        self.ctc_decoder = nn.Sequential(nn.Dropout(p=0.1), nn.Linear(4, 4))
        self.cfg = OmegaConf.create({"joint": {"fused_batch_size": 4}})


def test_apply_train_mode_full17_and_differential_param_groups():
    model = _DummyASRModel()
    model.encoder.freeze()
    for p in model.decoder.parameters():
        p.requires_grad = False

    apply_train_mode(model, "full17")
    assert all(p.requires_grad for p in model.parameters())

    base_lr = 1.5e-5
    low_mult = 0.25
    groups = build_optimizer_param_groups(model, mode="full17", lr=base_lr, low_lr_mult=low_mult)
    assert len(groups) == 2
    assert groups[0]["name"] == "low_lr_enc_0_8"
    assert groups[1]["name"] == "high_lr_enc_9_16_heads"
    assert math.isclose(groups[0]["lr"], base_lr * low_mult, rel_tol=1e-12)
    assert math.isclose(groups[1]["lr"], base_lr, rel_tol=1e-12)

    low_ids = {id(p) for p in groups[0]["params"]}
    high_ids = {id(p) for p in groups[1]["params"]}
    assert low_ids.isdisjoint(high_ids)

    expected_low = (
        {id(p) for p in model.encoder.pre_encode.parameters()}
        | {id(p) for layer in model.encoder.layers[:9] for p in layer.parameters()}
    )
    expected_high = (
        {id(p) for layer in model.encoder.layers[9:] for p in layer.parameters()}
        | {id(p) for p in model.decoder.parameters()}
        | {id(p) for p in model.joint.parameters()}
        | {id(p) for p in model.ctc_decoder.parameters()}
    )
    assert low_ids == expected_low
    assert high_ids == expected_high


def test_ratio_preserving_cosine_scheduler_keeps_025x_across_all_phases():
    model = _DummyASRModel()
    apply_train_mode(model, "full17")
    base_lr = 1.5e-5
    low_mult = 0.25
    min_lr_ratio = min(base_lr * 0.05, 1e-6) / base_lr  # 0.05
    groups = build_optimizer_param_groups(model, mode="full17", lr=base_lr, low_lr_mult=low_mult)
    optimizer = torch.optim.AdamW(groups, lr=base_lr)
    scheduler = RatioPreservingCosineAnnealing(
        optimizer, max_steps=100, warmup_ratio=0.10, min_lr_ratio=min_lr_ratio
    )

    # Check warmup (steps 0..10), mid decay (step 55), end (step 100), and post-max (step 120)
    seen: dict[int, list[float]] = {}
    for step in range(125):
        lrs = [g["lr"] for g in optimizer.param_groups]
        seen[step] = lrs
        assert math.isclose(lrs[0] / lrs[1], low_mult, rel_tol=1e-12), (
            f"Ratio drifted at step {step}: {lrs[0]} / {lrs[1]}"
        )
        optimizer.step()
        scheduler.step()

    # Warmup grows linearly
    assert seen[0][1] < seen[5][1] < seen[10][1]
    assert math.isclose(seen[10][1], base_lr, rel_tol=1e-12)
    # Decay reaches exact per-group min_lr at max_steps and stays constant past max_steps
    assert math.isclose(seen[100][1], base_lr * min_lr_ratio, rel_tol=1e-12)
    assert math.isclose(seen[100][0], base_lr * low_mult * min_lr_ratio, rel_tol=1e-12)
    assert math.isclose(seen[120][0], base_lr * low_mult * min_lr_ratio, rel_tol=1e-12)


def test_lock_encoder_bn_and_keep_dropout_full17_and_top8():
    model = _DummyASRModel()
    model.train()  # simulate Lightning toggling everything back to train()
    stats = lock_encoder_bn_and_keep_dropout(model, mode="full17", lock_bn=True)

    # 1 BN in pre_encode + 17 BNs in layers = 18 total, all locked eval()
    assert stats["bn_total"] == 18
    assert stats["bn_locked"] == 18
    assert stats["bn_pre_encode_total"] == 1
    assert stats["bn_pre_encode_locked"] == 1
    # All encoder Dropout (1 in pre_encode + 17 in layers) + 1 in ctc_decoder stay ON
    assert stats["enc_dropout_active"] == 18
    assert stats["model_dropout_active"] == 19
    for mod in model.encoder.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            assert not mod.training
        elif isinstance(mod, nn.modules.dropout._DropoutNd):
            assert mod.training

    # Opt-out (--no-lock-bn) keeps BN trainable in full17
    stats_unlocked = lock_encoder_bn_and_keep_dropout(model, mode="full17", lock_bn=False)
    assert stats_unlocked["bn_locked"] == 0

    # top8 keeps pre_encode + layers[:9] eval() (including Dropout off), layers[9:] Dropout ON, all BN eval()
    model.train()
    stats_top8 = lock_encoder_bn_and_keep_dropout(model, mode="top8", lock_bn=True)
    assert stats_top8["bn_locked"] == 18
    assert stats_top8["enc_dropout_active"] == 8
    assert not model.encoder.pre_encode.training
    assert not model.encoder.layers[8].drop.training
    assert model.encoder.layers[9].drop.training
    assert not model.encoder.layers[9].bn.training


def test_sync_fused_batch_size_updates_runtime_and_cfg():
    model = _DummyASRModel()
    sync_fused_batch_size(model, 1)
    assert model.joint.fused_batch_size == 1
    assert model.cfg.joint.fused_batch_size == 1


def test_resolve_optimizer_name():
    assert resolve_optimizer_name("frozen", "auto") == "adamw"
    assert resolve_optimizer_name("top8", "auto") == "adamw_8bit"
    assert resolve_optimizer_name("full17", "auto") == "adamw_8bit"
    assert resolve_optimizer_name("full17", "adamw") == "adamw"


def test_full_val_model_checkpoint_blocks_partial_and_allows_full(tmp_path: Path):
    cb = FullValModelCheckpoint(
        dirpath=str(tmp_path),
        monitor="val_wer",
        mode="min",
        save_top_k=-1,
        save_last=True,
        filename="sravaani-{epoch:02d}-{val_wer:.4f}",
    )
    trainer = SimpleNamespace(
        sanity_checking=False,
        num_val_batches=[10],
        global_step=50,
    )

    with patch("lightning.pytorch.callbacks.ModelCheckpoint.on_validation_end") as mock_super:
        # Partial validation: only 2 of 10 batches ran -> must SKIP!
        cb.on_validation_start(trainer, None)
        for i in range(2):
            cb.on_validation_batch_end(trainer, None, None, None, i)
        cb.on_validation_end(trainer, None)
        assert mock_super.call_count == 0
        assert cb.skipped_partial_vals == 1
        assert cb.full_val_passes == 0
        assert not cb.best_is_full_val

        # Simulate poisoned best_model_path carried over from resume
        cb.best_model_path = str(tmp_path / "poisoned_val_wer=0.1000.ckpt")
        cb.best_model_score = torch.tensor(0.1000)

        def _fake_save(tr, pl_mod):
            new_ckpt = str(tmp_path / "sravaani-epoch=00-val_wer=0.1300.ckpt")
            cb.best_k_models[new_ckpt] = torch.tensor(0.1300)

        mock_super.side_effect = _fake_save

        # Full validation: all 10 of 10 batches ran -> must ALLOW and record verified ckpt!
        cb.on_validation_start(trainer, None)
        for i in range(10):
            cb.on_validation_batch_end(trainer, None, None, None, i)
        cb.on_validation_end(trainer, None)
        assert mock_super.call_count == 1
        assert cb.full_val_passes == 1
        # Poisoned 0.1000 was NOT promoted as best_is_full_val, while verified 0.1300 IS recorded!
        assert not cb.best_is_full_val
        assert cb.best_verified_full_val_ckpt() == (
            pytest.approx(0.1300),
            str(tmp_path / "sravaani-epoch=00-val_wer=0.1300.ckpt"),
        )


def test_full_val_model_checkpoint_handles_sanity_check(tmp_path: Path):
    cb = FullValModelCheckpoint(dirpath=str(tmp_path), monitor="val_wer", mode="min")
    trainer = SimpleNamespace(sanity_checking=True, num_val_batches=[2])
    with patch("lightning.pytorch.callbacks.ModelCheckpoint.on_validation_end") as mock_super:
        cb.on_validation_start(trainer, None)
        cb.on_validation_batch_end(trainer, None, None, None, 0)
        cb.on_validation_end(trainer, None)
        assert mock_super.call_count == 0
        assert cb.skipped_partial_vals == 0


def test_ratio_preserving_cosine_state_dict_resume_and_zero_warmup():
    # Case 1: resume mid-decay via state_dict / load_state_dict reproduces identical LR trajectory
    def _make_opt_sched():
        p_low = nn.Parameter(torch.zeros(2))
        p_high = nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW(
            [{"params": [p_low], "lr": 3.75e-6}, {"params": [p_high], "lr": 1.5e-5}]
        )
        sched = RatioPreservingCosineAnnealing(opt, max_steps=40, warmup_ratio=0.1, min_lr_ratio=0.05)
        return opt, sched

    opt_a, sched_a = _make_opt_sched()
    for _ in range(17):
        opt_a.step()
        sched_a.step()
    opt_state = opt_a.state_dict()
    sched_state = sched_a.state_dict()

    opt_b, sched_b = _make_opt_sched()
    opt_b.load_state_dict(opt_state)
    sched_b.load_state_dict(sched_state)

    for step in range(17, 45):
        lrs_a = [g["lr"] for g in opt_a.param_groups]
        lrs_b = [g["lr"] for g in opt_b.param_groups]
        assert lrs_a == pytest.approx(lrs_b, rel=1e-12)
        assert math.isclose(lrs_b[0] / lrs_b[1], 0.25, rel_tol=1e-12), f"step {step}"
        opt_a.step(); sched_a.step()
        opt_b.step(); sched_b.step()

    # Case 2: warmup_steps=0 (short dry-run shape: max_steps=4, warmup_ratio=0.05)
    p0, p1 = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
    opt_s = torch.optim.AdamW([{"params": [p0], "lr": 3.75e-6}, {"params": [p1], "lr": 1.5e-5}])
    sched_s = RatioPreservingCosineAnnealing(opt_s, max_steps=4, warmup_ratio=0.05, min_lr_ratio=0.05)
    assert sched_s.warmup_steps == 0
    assert math.isclose(opt_s.param_groups[1]["lr"], 1.5e-5, rel_tol=1e-12)
    for _ in range(4):
        opt_s.step()
        sched_s.step()
        assert math.isclose(
            opt_s.param_groups[0]["lr"] / opt_s.param_groups[1]["lr"], 0.25, rel_tol=1e-12
        )
    assert math.isclose(opt_s.param_groups[1]["lr"], 1.5e-5 * 0.05, rel_tol=1e-12)


def test_sweep_wiseft_is_in_scope_full17_full_top8():
    assert is_in_scope("encoder.pre_encode.conv.weight", "full17")
    assert is_in_scope("encoder.layers.0.norm.weight", "full17")
    assert is_in_scope("encoder.layers.12.norm.weight", "full17")
    assert is_in_scope("decoder.prediction.weight", "full17")
    assert is_in_scope("joint.joint_net.0.weight", "full17")
    assert is_in_scope("ctc_decoder.decoder_layers.0.weight", "full17")

    assert not is_in_scope("encoder.pre_encode.conv.weight", "full")
    assert not is_in_scope("encoder.layers.8.norm.weight", "full")
    assert is_in_scope("encoder.layers.9.norm.weight", "full")
    assert is_in_scope("decoder.prediction.weight", "full")

    assert not is_in_scope("encoder.layers.8.norm.weight", "top8")
    assert is_in_scope("encoder.layers.9.norm.weight", "top8")
    assert not is_in_scope("decoder.prediction.weight", "top8")

    with pytest.raises(ValueError):
        is_in_scope("encoder.layers.0.norm.weight", "bogus")
