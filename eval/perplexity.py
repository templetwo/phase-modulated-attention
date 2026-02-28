#!/usr/bin/env python3
"""Perplexity evaluation for PMA models.

Usage:
    python eval/perplexity.py --checkpoint results/pma/checkpoint_10000.pt --data data/corpus.jsonl
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from pma.config import PMAConfig
from pma.model import PhaseModulatedAttentionLM
from data.dataset import Tokenizer, MemmapDataset
from training.checkpoint import CheckpointManager


def evaluate_perplexity(model, dataloader, device, max_batches=200):
    """Compute perplexity over a dataset.

    Returns:
        dict with ppl, avg_loss, n_tokens, R_mean
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_R = 0.0
    n_batches = 0

    with torch.no_grad():
        for i, (x, y) in enumerate(dataloader):
            if i >= max_batches:
                break

            x, y = x.to(device), y.to(device)
            logits, metrics = model(x, return_metrics=True)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )
            n_tok = y.numel()

            total_loss += loss.item()
            total_tokens += n_tok
            total_R += metrics["R_mean"] if metrics else 0.0
            n_batches += 1

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = min(torch.exp(torch.tensor(avg_loss)).item(), 1e6)

    return {
        "perplexity": ppl,
        "avg_loss": avg_loss,
        "n_tokens": total_tokens,
        "R_mean": total_R / max(n_batches, 1),
        "n_batches": n_batches,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate perplexity")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, default="data/corpus.jsonl")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=200)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = PMAConfig(**ckpt["config"])
    model = PhaseModulatedAttentionLM(config).to(device)
    model.load_state_dict(ckpt["model_state"])

    step = ckpt.get("step", "?")
    print(f"Loaded checkpoint step {step} ({model.count_parameters():,} params)")

    # Dataset
    tokenizer = Tokenizer()
    val_ds = MemmapDataset(
        args.data, tokenizer, config.max_seq_len, split="val"
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=True
    )

    # Evaluate
    results = evaluate_perplexity(model, val_loader, device, args.max_batches)

    print(f"\nPerplexity Evaluation (step {step})")
    print("=" * 50)
    print(f"  Perplexity:  {results['perplexity']:.2f}")
    print(f"  Avg Loss:    {results['avg_loss']:.4f}")
    print(f"  R Mean:      {results['R_mean']:.4f}")
    print(f"  Tokens:      {results['n_tokens']:,}")
    print(f"  Batches:     {results['n_batches']}")


if __name__ == "__main__":
    main()
