#!/usr/bin/env python3
"""Main training loop for Phase-Modulated Attention.

Usage:
    python training/train.py --config 130m --data data/corpus.jsonl
    python training/train.py --config 130m --smoke-test  # 100 steps on synthetic data
"""

import argparse
import gc
import json
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path

# MPS memory: let PyTorch allocate beyond the default watermark
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pma.config import PMAConfig, TrainConfig, create_130m_config, create_350m_config
from pma.model import PhaseModulatedAttentionLM
from data.dataset import Tokenizer, MemmapDataset, SyntheticDataset
from training.losses import pma_loss, chunked_pma_loss
from training.scheduler import cosine_warmup_scheduler
from training.checkpoint import CheckpointManager


def clear_mps_cache():
    """Aggressively clear MPS memory."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()


def train_step(model, batch, optimizer, scaler=None, grad_accum=1):
    """Single training step with gradient accumulation.

    Uses chunked cross-entropy: model returns hidden states instead of
    logits, then we compute CE in chunks to avoid materializing the full
    [B*T, vocab_size] tensor.
    """
    x, y = batch

    hidden, metrics = model(x, return_metrics=True, return_hidden=True)
    total_loss, ce_loss, div_loss = chunked_pma_loss(
        hidden, model.lm_head.weight, y,
        entropy_weight=0.01,
    )

    loss = total_loss / grad_accum
    loss.backward()

    return {
        "total_loss": total_loss.item(),
        "ce_loss": ce_loss.item(),
        "div_loss": div_loss.item(),
        "R_mean": metrics["R_mean"] if metrics else 0.0,
    }


@torch.no_grad()
def evaluate(model, dataloader, device, max_batches=50):
    """Validation loop."""
    model.eval()
    total_loss = 0.0
    total_ce = 0.0
    n = 0

    for i, (x, y) in enumerate(dataloader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        _, ce, _ = pma_loss(logits, y)
        total_ce += ce.item()
        n += 1

    model.train()
    avg_ce = total_ce / max(n, 1)
    ppl = min(torch.exp(torch.tensor(avg_ce)).item(), 1e6)
    return {"val_loss": avg_ce, "val_ppl": ppl}


def main():
    parser = argparse.ArgumentParser(description="Train PMA")
    parser.add_argument("--config", choices=["130m", "350m"], default="130m")
    parser.add_argument("--data", type=str, default="data/corpus.jsonl")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    args = parser.parse_args()

    # Configs
    if args.config == "130m":
        model_config = create_130m_config()
    else:
        model_config = create_350m_config()

    train_config = TrainConfig()

    if args.max_steps:
        train_config.max_steps = args.max_steps
    if args.output_dir:
        train_config.output_dir = args.output_dir
    if args.batch_size:
        train_config.batch_size = args.batch_size
    if args.grad_accum:
        train_config.gradient_accumulation = args.grad_accum
    if args.seq_len:
        train_config.seq_length = args.seq_len
        model_config = PMAConfig(**{
            **{k: v for k, v in model_config.__dict__.items()
               if not k.startswith('_')},
            'max_seq_len': args.seq_len,
        })

    # Device
    device = torch.device(train_config.device if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Smoke test overrides
    if args.smoke_test:
        model_config = PMAConfig(
            vocab_size=256,
            hidden_dim=64,
            n_ssm_layers=2,
            n_pma_layers=2,
            n_heads=4,
            n_oscillators=8,
            ssm_state_dim=4,
            ssm_expand=2,
            max_seq_len=64,
        )
        train_config.max_steps = 100
        train_config.batch_size = 4
        train_config.gradient_accumulation = 1
        train_config.eval_interval = 25
        train_config.log_interval = 5
        train_config.output_dir = "results/smoke_test"

    # Model
    model = PhaseModulatedAttentionLM(model_config).to(device)
    n_params = model.count_parameters()
    print(f"Model: {n_params:,} parameters")

    # Data
    if args.smoke_test:
        train_ds = SyntheticDataset(
            vocab_size=model_config.vocab_size,
            seq_length=model_config.max_seq_len,
            n_samples=500,
        )
        val_ds = SyntheticDataset(
            vocab_size=model_config.vocab_size,
            seq_length=model_config.max_seq_len,
            n_samples=100,
        )
    else:
        tokenizer = Tokenizer()
        model_config = PMAConfig(vocab_size=tokenizer.vocab_size, **{
            k: v for k, v in asdict(model_config).items() if k != "vocab_size"
        })
        model = PhaseModulatedAttentionLM(model_config).to(device)

        train_ds = MemmapDataset(
            args.data, tokenizer, model_config.max_seq_len, split="train"
        )
        val_ds = MemmapDataset(
            args.data, tokenizer, model_config.max_seq_len, split="val"
        )

    train_loader = DataLoader(
        train_ds, batch_size=train_config.batch_size,
        shuffle=True, num_workers=train_config.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_config.batch_size,
        shuffle=False, num_workers=train_config.num_workers,
        drop_last=True,
    )

    # Optimizer + scheduler
    adamw_kwargs = dict(
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=(0.9, 0.95),
    )
    try:
        optimizer = torch.optim.AdamW(model.parameters(), fused=True, **adamw_kwargs)
        print("Using fused AdamW")
    except RuntimeError:
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
    scheduler = cosine_warmup_scheduler(
        optimizer, train_config.warmup_steps, train_config.max_steps,
        min_lr_ratio=train_config.min_lr / train_config.learning_rate,
    )

    # Checkpoint manager
    ckpt_mgr = CheckpointManager(train_config.output_dir)
    start_step = 0
    if args.resume:
        start_step = ckpt_mgr.load_checkpoint(model, optimizer, scheduler)

    # Graceful interrupt
    interrupted = False
    def signal_handler(sig, frame):
        nonlocal interrupted
        print("\nInterrupted! Saving checkpoint...")
        interrupted = True
    signal.signal(signal.SIGINT, signal_handler)

    # Training loop
    print(f"\nTraining for {train_config.max_steps} steps "
          f"(batch={train_config.batch_size}, accum={train_config.gradient_accumulation})")
    print("=" * 70)

    model.train()
    step = start_step
    data_iter = iter(train_loader)
    accum_metrics = {"total_loss": 0, "ce_loss": 0, "div_loss": 0, "R_mean": 0}
    t0 = time.time()

    while step < train_config.max_steps and not interrupted:
        optimizer.zero_grad()

        for accum_step in range(train_config.gradient_accumulation):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            x, y = batch[0].to(device), batch[1].to(device)
            step_metrics = train_step(
                model, (x, y), optimizer,
                grad_accum=train_config.gradient_accumulation,
            )

            for k in accum_metrics:
                accum_metrics[k] += step_metrics[k] / train_config.gradient_accumulation

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1

        # Log
        if step % train_config.log_interval == 0:
            dt = time.time() - t0
            lr = scheduler.get_last_lr()[0]
            print(
                f"step {step:>6d} | "
                f"loss {accum_metrics['ce_loss']:.4f} | "
                f"R {accum_metrics['R_mean']:.4f} | "
                f"lr {lr:.2e} | "
                f"{dt:.1f}s"
            )
            t0 = time.time()

        # Reset accumulators
        for k in accum_metrics:
            accum_metrics[k] = 0

        # Eval
        if step % train_config.eval_interval == 0:
            val_metrics = evaluate(model, val_loader, device)
            print(
                f"  [eval] val_loss={val_metrics['val_loss']:.4f} "
                f"ppl={val_metrics['val_ppl']:.1f}"
            )

        # Save
        if step % train_config.save_interval == 0:
            ckpt_mgr.save_checkpoint(
                model, optimizer, scheduler, step,
                config=asdict(model_config),
            )

        # MPS memory management
        if step % 50 == 0:
            clear_mps_cache()

    # Final save
    if not interrupted or step > start_step:
        ckpt_mgr.save_checkpoint(
            model, optimizer, scheduler, step,
            config=asdict(model_config),
        )

    print(f"\nTraining complete. Final step: {step}")


if __name__ == "__main__":
    main()
