#!/usr/bin/env python3
"""R Causality Intervention Test — The Moment of Truth.

Tests whether R (Kuramoto order parameter) causally affects output,
or if it's epiphenomenal. This is the key experiment.

Method:
    1. Load trained checkpoint
    2. For each test prompt, generate with 3 conditions:
       - Baseline: Natural R
       - R_high: Perturb oscillators toward synchronization
       - R_low: Perturb oscillators toward disorder
    3. Measure quality: distinct-4, repetition rate, entropy distribution
    4. Statistical test: paired t-test on R_high vs R_low

If p < 0.01: R is causally linked (NOT epiphenomenal!)
If p > 0.05: R is epiphenomenal (correlation only)

Adapted from liminal-k-ssm/kssm/eval_r_intervention.py.

Usage:
    python eval/r_intervention.py --checkpoint results/pma/checkpoint_10000.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from pma.config import PMAConfig
from pma.model import PhaseModulatedAttentionLM
from pma.interventions import (
    perturb_oscillators_sync,
    perturb_oscillators_disorder,
    clear_overrides,
    set_coupling_override,
    set_lambda_override,
)
from pma.metrics import (
    compute_distinct_n,
    compute_repetition_rate,
    compute_batch_entropy,
)
from data.dataset import Tokenizer

TEST_PROMPTS = [
    "The nature of consciousness",
    "In the beginning",
    "She walked through the garden",
    "The king declared",
    "Philosophy teaches us",
    "The scientist discovered",
    "Love is",
    "War brings",
    "Time flows",
    "Knowledge requires",
]


def load_model(checkpoint_path, device):
    """Load PMA model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = PMAConfig(**ckpt["config"])
    model = PhaseModulatedAttentionLM(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    step = ckpt.get("step", "?")
    print(f"Loaded step {step} ({model.count_parameters():,} params)")
    return model, config


def generate_sample(model, tokenizer, prompt, max_length=100, device="mps"):
    """Generate text and return text + R value."""
    tokens = tokenizer.encode(prompt)
    input_ids = torch.tensor([tokens], device=device)

    generated_ids, R_traj = model.generate(
        input_ids, max_new_tokens=max_length, temperature=0.7
    )

    new_ids = generated_ids[0].tolist()[len(tokens):]
    text = tokenizer.decode(new_ids)
    R_mean = np.mean(R_traj) if R_traj else 0.0

    return text, R_mean, new_ids


def analyze_quality(token_ids):
    """Quality metrics for generated tokens."""
    return {
        "length": len(token_ids),
        "distinct_1": compute_distinct_n(token_ids, 1),
        "distinct_2": compute_distinct_n(token_ids, 2),
        "distinct_4": compute_distinct_n(token_ids, 4),
        "repetition_rate": compute_repetition_rate(token_ids),
    }


def run_intervention_test(checkpoint_path, num_trials=10, strength=0.5):
    """Run full R intervention experiment."""
    print("=" * 70)
    print("R CAUSALITY INTERVENTION TEST")
    print("Phase-Modulated Attention")
    print("=" * 70)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_orig, config = load_model(checkpoint_path, device)
    tokenizer = Tokenizer()

    results = {"baseline": [], "r_high": [], "r_low": []}

    print(f"\n{num_trials} trials x 3 conditions = {num_trials * 3} generations")
    print(f"Perturbation strength: {strength}")
    print()

    for trial in range(num_trials):
        prompt = TEST_PROMPTS[trial % len(TEST_PROMPTS)]

        # Reload fresh model for each trial
        model, _ = load_model(checkpoint_path, device)

        # Condition 1: Baseline
        text, r, ids = generate_sample(model, tokenizer, prompt, device=str(device))
        quality = analyze_quality(ids)
        quality["r"] = r
        quality["text_sample"] = text[:100]
        results["baseline"].append(quality)

        # Condition 2: R_high (sync perturbation)
        model, _ = load_model(checkpoint_path, device)
        perturb_oscillators_sync(model, strength=strength)
        text, r, ids = generate_sample(model, tokenizer, prompt, device=str(device))
        quality = analyze_quality(ids)
        quality["r"] = r
        quality["text_sample"] = text[:100]
        results["r_high"].append(quality)

        # Condition 3: R_low (disorder perturbation)
        model, _ = load_model(checkpoint_path, device)
        perturb_oscillators_disorder(model, strength=strength)
        text, r, ids = generate_sample(model, tokenizer, prompt, device=str(device))
        quality = analyze_quality(ids)
        quality["r"] = r
        quality["text_sample"] = text[:100]
        results["r_low"].append(quality)

        if (trial + 1) % 3 == 0:
            print(f"  Trial {trial + 1}/{num_trials}")

    # === Results ===
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)

    for condition in ["baseline", "r_high", "r_low"]:
        data = results[condition]
        print(f"\n{condition.upper()}:")
        print(f"  R:          {np.mean([d['r'] for d in data]):.4f} +/- {np.std([d['r'] for d in data]):.4f}")
        print(f"  Distinct-4: {np.mean([d['distinct_4'] for d in data]):.4f} +/- {np.std([d['distinct_4'] for d in data]):.4f}")
        print(f"  Rep Rate:   {np.mean([d['repetition_rate'] for d in data]):.4f} +/- {np.std([d['repetition_rate'] for d in data]):.4f}")
        print(f"  Length:     {np.mean([d['length'] for d in data]):.0f}")

    # === Statistical Tests ===
    print()
    print("=" * 70)
    print("CAUSALITY TEST")
    print("=" * 70)

    # Test 1: R_high vs R_low on distinct-4
    d4_high = [d["distinct_4"] for d in results["r_high"]]
    d4_low = [d["distinct_4"] for d in results["r_low"]]

    if len(set(d4_high)) > 1 or len(set(d4_low)) > 1:
        t_stat, p_value = stats.ttest_rel(d4_high, d4_low)
    else:
        t_stat, p_value = 0.0, 1.0

    print(f"\nDistinct-4 (R_high vs R_low):")
    print(f"  t = {t_stat:.3f}, p = {p_value:.4f}")

    # Test 2: R values actually differ
    r_high = [d["r"] for d in results["r_high"]]
    r_low = [d["r"] for d in results["r_low"]]
    r_diff = np.mean(r_high) - np.mean(r_low)
    print(f"\nR difference (high - low): {r_diff:.4f}")

    # Verdict
    print()
    if p_value < 0.01:
        print("RESULT: R is CAUSALLY linked to output quality (p < 0.01)")
        print("Phase-modulated attention is NOT epiphenomenal!")
        verdict = True
    elif p_value < 0.05:
        print("RESULT: Marginal evidence for R causality (p < 0.05)")
        verdict = False
    else:
        print("RESULT: R is NOT causally linked (p > 0.05)")
        print("Phase modulation may be epiphenomenal at this training stage.")
        verdict = False

    # Sample outputs
    print(f"\nSample Outputs:")
    print(f"  Baseline: {results['baseline'][0]['text_sample']}")
    print(f"  R_high:   {results['r_high'][0]['text_sample']}")
    print(f"  R_low:    {results['r_low'][0]['text_sample']}")

    return verdict


def run_lambda_ablation(checkpoint_path, lambdas=[0.0, 0.1, 0.5, 1.0]):
    """Ablation: how does lambda affect generation?"""
    print("=" * 70)
    print("LAMBDA ABLATION")
    print("=" * 70)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = Tokenizer()
    prompt = "The nature of consciousness"

    for lam in lambdas:
        model, _ = load_model(checkpoint_path, device)
        set_lambda_override(model, lam)

        text, r, ids = generate_sample(model, tokenizer, prompt, device=str(device))
        quality = analyze_quality(ids)
        clear_overrides(model)

        print(f"\nlambda={lam:.1f}: R={r:.4f} D4={quality['distinct_4']:.4f} "
              f"rep={quality['repetition_rate']:.4f}")
        print(f"  {text[:80]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="R Intervention Test")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--lambda-ablation", action="store_true")
    args = parser.parse_args()

    is_causal = run_intervention_test(
        args.checkpoint, num_trials=args.trials, strength=args.strength
    )

    if args.lambda_ablation:
        print("\n")
        run_lambda_ablation(args.checkpoint)

    sys.exit(0 if is_causal else 1)
