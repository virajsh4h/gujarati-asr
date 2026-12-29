#!/usr/bin/env python3
"""Synthetic worst-case VRAM gate for SraVaani-1.0 TDT+CTC fine-tuning.

Runs 3 stress steps in bf16-mixed with encoder BatchNorm locked to eval():
  1) (max_duration, max_U), compute_wer=False
  2) (max_duration, max_U), compute_wer=True
  3) (0.85 * max_duration, 0.85 * max_U), compute_wer=False  (fragmentation probe)

Gates on peak_reserved <= --max-peak-gb (exits 0 on PASS, 2 on FAIL/OOM).
"""
from __future__ import annotations

import os

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

import argparse
import gc
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
from nemo.core.config.optimizers import AdamWParams  # noqa: E402
from nemo.core.optim.optimizers import AVAILABLE_OPTIMIZERS, get_optimizer, register_optimizer  # noqa: E402

from guj_asr.train_sravaani import (  # noqa: E402
    apply_train_mode,
    build_optimizer_param_groups,
    load_model,
    lock_encoder_bn_and_keep_dropout,
    sync_fused_batch_size,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Worst-case synthetic VRAM gate for Run 5")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "runs/run3_clean_top8/best.nemo")
    parser.add_argument("--mode", choices=["full17", "top8"], default="full17")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-duration", type=float, default=25.0)
    parser.add_argument("--max-u", type=int, default=None, help="Exact max BPE token count U.")
    parser.add_argument(
        "--report-json",
        type=Path,
        default=REPO_ROOT / "runs/run5_prep/max_tu_report.json",
        help="Fallback JSON from measure_max_tu.py when --max-u is omitted.",
    )
    parser.add_argument("--fused-batch-size", type=int, default=1)
    parser.add_argument("--optimizer", choices=["adamw_8bit", "adamw"], default="adamw_8bit")
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--low-lr-mult", type=float, default=0.25)
    parser.add_argument(
        "--max-peak-gb",
        type=float,
        default=None,
        help="Max allowed peak_reserved VRAM in GiB (default: GPU total - 3.5 GiB margin).",
    )
    parser.add_argument("--steps", type=int, default=3)
    return parser.parse_args()


def resolve_max_u(args: argparse.Namespace) -> int:
    if args.max_u is not None:
        return int(args.max_u)
    if args.report_json.exists():
        data = json.loads(args.report_json.read_text(encoding="utf-8"))
        cap_key = f"le_{args.max_duration:.1f}s"
        val = (
            data.get("duration_caps", {})
            .get(cap_key, {})
            .get("ALL_COMBINED", {})
            .get("max_U")
        )
        if val is None:
            val = data.get("uncapped", {}).get("ALL_TRAIN", {}).get("max_U")
        if val is not None:
            print(f"Loaded max_U={int(val)} from {args.report_json}", flush=True)
            return int(val)
    raise ValueError("Provide --max-u or a valid --report-json containing max_U.")


def build_synthetic_batch(
    model,
    batch_size: int,
    audio_len: int,
    max_u: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab_size = int(getattr(model.decoder, "vocab_size", 5000))
    high_token = max(2, min(vocab_size - 1, 4999))
    input_signal = torch.randn(batch_size, audio_len, device=device, dtype=torch.float32) * 0.05
    input_signal_length = torch.full((batch_size,), audio_len, device=device, dtype=torch.long)
    transcript = torch.randint(1, high_token, (batch_size, max_u), device=device, dtype=torch.long)
    transcript_length = torch.full((batch_size,), max_u, device=device, dtype=torch.long)
    return input_signal, input_signal_length, transcript, transcript_length


def compute_step_loss(
    model,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    compute_wer: bool = False,
) -> torch.Tensor:
    """Mirror EncDecHybridRNNTCTCBPEModel.training_step without requiring a Lightning Trainer."""
    signal, signal_len, transcript, transcript_len = batch
    encoded, encoded_len = model.forward(input_signal=signal, input_signal_length=signal_len)
    del signal

    decoder, target_length, _ = model.decoder(targets=transcript, target_length=transcript_len)
    if model.joint.fuse_loss_wer:
        loss_value, _, _, _ = model.joint(
            encoder_outputs=encoded,
            decoder_outputs=decoder,
            encoder_lengths=encoded_len,
            transcripts=transcript,
            transcript_lengths=transcript_len,
            compute_wer=compute_wer,
        )
    else:
        joint = model.joint(encoder_outputs=encoded, decoder_outputs=decoder)
        loss_value = model.loss(
            log_probs=joint,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=target_length,
        )
        if compute_wer:
            model.wer.update(
                predictions=encoded,
                predictions_lengths=encoded_len,
                targets=transcript,
                targets_lengths=transcript_len,
            )
            model.wer.compute()
            model.wer.reset()

    loss_value = model.add_auxiliary_losses(loss_value)
    if model.ctc_loss_weight > 0:
        log_probs = model.ctc_decoder(encoder_output=encoded)
        ctc_loss = model.ctc_loss(
            log_probs=log_probs,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=transcript_len,
        )
        loss_value = (1.0 - model.ctc_loss_weight) * loss_value + model.ctc_loss_weight * ctc_loss
        if compute_wer and hasattr(model, "ctc_wer"):
            model.ctc_wer.update(
                predictions=log_probs,
                targets=transcript,
                targets_lengths=transcript_len,
                predictions_lengths=encoded_len,
            )
            model.ctc_wer.compute()
            model.ctc_wer.reset()
    return loss_value


def build_step_schedule(max_duration: float, max_u: int, num_steps: int) -> list[tuple[str, int, int, bool]]:
    """Build stress schedule: max shape, max shape w/ compute_wer=True, and 0.85x fragmentation probe."""
    full_audio = round(max_duration * 16000)
    frag_audio = max(1600, round(max_duration * 0.85 * 16000))
    frag_u = max(1, int(max_u * 0.85))
    base_plan = [
        ("max_shape", full_audio, max_u, False),
        ("max_shape_wer", full_audio, max_u, True),
        ("frag_0.85x", frag_audio, frag_u, False),
    ]
    schedule: list[tuple[str, int, int, bool]] = []
    for idx in range(max(1, num_steps)):
        if idx < len(base_plan):
            schedule.append(base_plan[idx])
        else:
            schedule.append((f"extra_{idx + 1}", full_audio, max_u, False))
    return schedule


def main() -> None:
    torch.set_float32_matmul_precision("high")
    args = parse_args()
    max_u = resolve_max_u(args)

    device = torch.device("cuda")
    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    max_peak_gb = (
        float(args.max_peak_gb)
        if args.max_peak_gb is not None
        else max(4.0, round(total_vram_gb - 3.5, 2))
    )
    step_plan = build_step_schedule(args.max_duration, max_u, args.steps)

    print("---- VRAM GATE CONFIG ----", flush=True)
    print(f"gpu              : {torch.cuda.get_device_name(device)} ({total_vram_gb:.2f} GiB total)", flush=True)
    print(f"checkpoint       : {args.checkpoint}", flush=True)
    print(f"mode             : {args.mode} | optimizer={args.optimizer}", flush=True)
    print(f"batch_size       : {args.batch_size} | fused_batch_size={args.fused_batch_size}", flush=True)
    print(f"max_duration     : {args.max_duration:.2f}s (audio_len={round(args.max_duration * 16000)})", flush=True)
    print(f"max_U            : {max_u}", flush=True)
    print(f"gate metric      : peak_reserved <= {max_peak_gb:.2f} GiB | steps={len(step_plan)}", flush=True)
    print(f"TRITON_CACHE_DIR : {os.environ.get('TRITON_CACHE_DIR')}", flush=True)

    model = load_model(args.checkpoint)
    sync_fused_batch_size(model, args.fused_batch_size)
    apply_train_mode(model, args.mode)
    model = model.to(device)
    model.train()
    stats = lock_encoder_bn_and_keep_dropout(model, mode=args.mode, lock_bn=True)
    print(
        f"BN locked: {stats['bn_locked']}/{stats['bn_total']} | "
        f"enc Dropout active: {stats['enc_dropout_active']}/{stats['enc_dropout_total']}",
        flush=True,
    )

    if args.optimizer == "adamw_8bit":
        from bitsandbytes.optim import AdamW8bit

        if "adamw_8bit" not in AVAILABLE_OPTIMIZERS:
            register_optimizer("adamw_8bit", AdamW8bit, AdamWParams)

    param_groups = build_optimizer_param_groups(
        model, mode=args.mode, lr=args.lr, low_lr_mult=args.low_lr_mult
    )
    opt_cls = get_optimizer(args.optimizer)
    optimizer = opt_cls(param_groups, lr=args.lr, betas=(0.9, 0.98), weight_decay=0.001)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    overall_peak_alloc_gb = 0.0
    overall_peak_reserved_gb = 0.0
    print("\n---- SYNTHETIC WORST-CASE STEPS ----", flush=True)
    try:
        for step_idx, (label, audio_len, u_len, compute_wer) in enumerate(step_plan, start=1):
            batch = build_synthetic_batch(model, args.batch_size, audio_len, u_len, device)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = compute_step_loss(model, batch, compute_wer=compute_wer)

            loss_val = float(loss.detach())
            if not torch.isfinite(loss.detach()):
                raise RuntimeError(f"Non-finite loss at step {step_idx} ({label}): {loss_val}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], max_norm=1.0
            )
            optimizer.step()
            torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0

            alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
            reserved_gb = torch.cuda.memory_reserved(device) / (1024 ** 3)
            peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            peak_reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            overall_peak_alloc_gb = max(overall_peak_alloc_gb, peak_alloc_gb)
            overall_peak_reserved_gb = max(overall_peak_reserved_gb, peak_reserved_gb)

            print(
                f"step {step_idx}/{len(step_plan)} [{label:13s} dur={audio_len / 16000:.2f}s U={u_len} wer={compute_wer}] | "
                f"loss={loss_val:.3f} | time={elapsed_s:.2f}s | "
                f"alloc={alloc_gb:.2f}GiB | reserved={reserved_gb:.2f}GiB | "
                f"peak_alloc={peak_alloc_gb:.2f}GiB | peak_reserved={peak_reserved_gb:.2f}GiB",
                flush=True,
            )
    except torch.OutOfMemoryError as exc:
        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        peak_reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        print(
            f"FAIL: CUDA OOM at peak_alloc={peak_alloc_gb:.2f}GiB, "
            f"peak_reserved={peak_reserved_gb:.2f}GiB / {total_vram_gb:.2f}GiB ({exc})",
            flush=True,
        )
        sys.exit(2)

    headroom_total = total_vram_gb - overall_peak_reserved_gb
    headroom_limit = max_peak_gb - overall_peak_reserved_gb
    print("\n---- VRAM GATE RESULT ----", flush=True)
    print(
        f"peak_alloc={overall_peak_alloc_gb:.2f} GiB | "
        f"peak_reserved={overall_peak_reserved_gb:.2f} GiB | "
        f"gpu_total={total_vram_gb:.2f} GiB | "
        f"headroom_vs_total={headroom_total:.2f} GiB | "
        f"headroom_vs_limit={headroom_limit:.2f} GiB",
        flush=True,
    )
    if overall_peak_reserved_gb <= max_peak_gb:
        print(
            f"PASS: peak_reserved={overall_peak_reserved_gb:.2f} GiB <= limit={max_peak_gb:.2f} GiB",
            flush=True,
        )
        sys.exit(0)
    else:
        print(
            f"FAIL: peak_reserved={overall_peak_reserved_gb:.2f} GiB > limit={max_peak_gb:.2f} GiB",
            flush=True,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
