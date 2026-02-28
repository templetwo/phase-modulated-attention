#!/usr/bin/env python3
"""5-Condition Ablation Suite for Phase-Modulated Attention.

Conditions:
    1. Full PMA (SSM + phase-modulated attention)
    2. SSM + standard attention (lambda=0, tau=1)
    3. Full PMA with K=0 (no oscillator coupling)
    4. Full PMA with lambda=1 (full phase modulation from init)
    5. SSM-only (no attention layers — requires separate config)

Metrics per condition:
    - Validation perplexity
    - R trajectory statistics
    - Entropy zone distribution
    - Distinct-4 on generated text

Usage:
    python experiments/ablation_suite.py --checkpoint results/pma/checkpoint_10000.pt
    python experiments/ablation_suite.py --train --config 130m  # Train all conditions
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from pma.config import PMAConfig, create_130m_config
from pma.model import PhaseModulatedAttentionLM
from pma.interventions import (
    set_coupling_override,
    set_lambda_override,
    set_tau_override,
    clear_overrides,
)
from pma.metrics import compute_distinct_n, compute_repetition_rate
from data.dataset import Tokenizer

TEST_PROMPTS = [
    "The nature of consciousness",
    "In the beginning there was",
    "She walked through the garden",
    "The scientist discovered that",
    "Philosophy teaches us about",
    "Love is a force that",
    "Time flows like a river",
    "Knowledge requires both",
    "The universe contains",
    "Music speaks to the soul",
]

CONDITIONS = {
    "full_pma": {
        "description": "Full PMA (natural oscillators + phase modulation)",
        "K_override": None,
        "lambda_override": None,
        "tau_override": None,
    },
    "standard_attn": {
        "description": "SSM + standard attention (lambda=0, tau=1)",
        "K_override": None,
        "lambda_override": 0.0,
        "tau_override": 1.0,
    },
    "no_coupling": {
        "description": "PMA with K=0 (uncoupled oscillators)",
        "K_override": 0.0,
        "lambda_override": None,
        "tau_override": None,
    },
    "full_phase": {
        "description": "PMA with lambda=1 (full phase modulation)",
        "K_override": None,
        "lambda_override": 1.0,
        "tau_override": None,
    },
    "high_coupling": {
        "description": "PMA with K=5 (forced high synchronization)",
        "K_override": 5.0,
        "lambda_override": None,
        "tau_override": None,
    },
}


def run_condition(model, tokenizer, condition_name, condition_cfg, device, n_samples=10):
    """Run a single ablation condition."""
    clear_overrides(model)

    # Apply overrides
    if condition_cfg["K_override"] is not None:
        set_coupling_override(model, condition_cfg["K_override"])
    if condition_cfg["lambda_override"] is not None:
        set_lambda_override(model, condition_cfg["lambda_override"])
    if condition_cfg["tau_override"] is not None:
        set_tau_override(model, condition_cfg["tau_override"])

    results = []
    for i in range(n_samples):
        prompt = TEST_PROMPTS[i % len(TEST_PROMPTS)]
        tokens = tokenizer.encode(prompt)
        input_ids = torch.tensor([tokens], device=device)

        generated_ids, R_traj = model.generate(
            input_ids, max_new_tokens=100, temperature=0.7
        )

        new_ids = generated_ids[0].tolist()[len(tokens):]
        text = tokenizer.decode(new_ids)

        results.append({
            "prompt": prompt,
            "text": text[:200],
            "R_mean": float(np.mean(R_traj)) if R_traj else 0.0,
            "R_std": float(np.std(R_traj)) if R_traj else 0.0,
            "distinct_4": compute_distinct_n(new_ids, 4),
            "repetition_rate": compute_repetition_rate(new_ids),
            "length": len(new_ids),
        })

    clear_overrides(model)

    # Aggregate
    agg = {
        "condition": condition_name,
        "description": condition_cfg["description"],
        "R_mean": float(np.mean([r["R_mean"] for r in results])),
        "R_std": float(np.mean([r["R_std"] for r in results])),
        "distinct_4_mean": float(np.mean([r["distinct_4"] for r in results])),
        "distinct_4_std": float(np.std([r["distinct_4"] for r in results])),
        "rep_rate_mean": float(np.mean([r["repetition_rate"] for r in results])),
        "avg_length": float(np.mean([r["length"] for r in results])),
        "samples": results,
    }

    return agg


def main():
    parser = argparse.ArgumentParser(description="Ablation Suite")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--conditions", nargs="+", default=None,
                        choices=list(CONDITIONS.keys()))
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = Tokenizer()

    # Load model
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = PMAConfig(**ckpt["config"])
    model = PhaseModulatedAttentionLM(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    step = ckpt.get("step", "?")
    print(f"Model: step {step}, {model.count_parameters():,} params")

    conditions = args.conditions or list(CONDITIONS.keys())
    all_results = {}

    for cond_name in conditions:
        cond_cfg = CONDITIONS[cond_name]
        print(f"\n{'=' * 70}")
        print(f"Condition: {cond_name}")
        print(f"  {cond_cfg['description']}")
        print(f"{'=' * 70}")

        result = run_condition(
            model, tokenizer, cond_name, cond_cfg, device, args.n_samples
        )
        all_results[cond_name] = result

        print(f"  R: {result['R_mean']:.4f} +/- {result['R_std']:.4f}")
        print(f"  D4: {result['distinct_4_mean']:.4f} +/- {result['distinct_4_std']:.4f}")
        print(f"  Rep: {result['rep_rate_mean']:.4f}")
        print(f"  Len: {result['avg_length']:.0f}")

    # Summary table
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Condition':<20} {'R':>8} {'D4':>8} {'Rep':>8} {'Len':>6}")
    print("-" * 52)
    for name, r in all_results.items():
        print(f"{name:<20} {r['R_mean']:>8.4f} {r['distinct_4_mean']:>8.4f} "
              f"{r['rep_rate_mean']:>8.4f} {r['avg_length']:>6.0f}")

    # Save
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
