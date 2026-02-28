#!/usr/bin/env python3
"""Text generation with diagnostics.

Usage:
    python eval/generate.py --checkpoint results/pma/checkpoint_10000.pt --prompt "The nature of"
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from pma.config import PMAConfig
from pma.model import PhaseModulatedAttentionLM
from pma.metrics import (
    compute_token_entropy,
    compute_fisher_proxy,
    classify_zone,
)
from pma.interventions import (
    set_coupling_override,
    set_lambda_override,
    clear_overrides,
)
from data.dataset import Tokenizer


def generate_with_diagnostics(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 100,
    temperature: float = 0.7,
    top_p: float = 0.9,
    device: str = "mps",
):
    """Generate text and collect per-token diagnostics."""
    tokens = tokenizer.encode(prompt)
    input_ids = torch.tensor([tokens], device=device)

    generated_ids, R_traj = model.generate(
        input_ids,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    # Decode
    all_ids = generated_ids[0].tolist()
    new_ids = all_ids[len(tokens):]
    text = tokenizer.decode(new_ids)

    # Collect per-token entropy by re-running forward pass on generated sequence
    entropy_traj = []
    zone_traj = []
    model.eval()
    with torch.no_grad():
        logits, _ = model(generated_ids[:, :-1])
        for t in range(len(tokens) - 1, logits.shape[1]):
            h = compute_token_entropy(logits[0, t])
            entropy_traj.append(h)
            zone_traj.append(classify_zone(h))

    return {
        "prompt": prompt,
        "text": text,
        "full_text": prompt + text,
        "R_trajectory": R_traj,
        "entropy_trajectory": entropy_traj,
        "zone_trajectory": zone_traj,
        "n_tokens": len(new_ids),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate text with diagnostics")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="The nature of consciousness")
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--K-override", type=float, default=None)
    parser.add_argument("--lambda-override", type=float, default=None)
    parser.add_argument("--n-samples", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = PMAConfig(**ckpt["config"])
    model = PhaseModulatedAttentionLM(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    tokenizer = Tokenizer()

    step = ckpt.get("step", "?")
    print(f"Model: step {step}, {model.count_parameters():,} params")

    # Apply interventions
    if args.K_override is not None:
        set_coupling_override(model, args.K_override)
        print(f"K override: {args.K_override}")
    if args.lambda_override is not None:
        set_lambda_override(model, args.lambda_override)
        print(f"Lambda override: {args.lambda_override}")

    # Generate
    for i in range(args.n_samples):
        result = generate_with_diagnostics(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            device=str(device),
        )

        print(f"\n{'=' * 70}")
        if args.n_samples > 1:
            print(f"Sample {i + 1}/{args.n_samples}")
        print(f"{'=' * 70}")
        print(f"\n{result['full_text']}\n")

        R_traj = result["R_trajectory"]
        if R_traj:
            import numpy as np
            R_arr = np.array(R_traj)
            print(f"R: mean={R_arr.mean():.4f} std={R_arr.std():.4f} "
                  f"min={R_arr.min():.4f} max={R_arr.max():.4f}")

        H_traj = result["entropy_trajectory"]
        if H_traj:
            import numpy as np
            H_arr = np.array(H_traj)
            zones = result["zone_trajectory"]
            z_arr = np.array(zones)
            print(f"H: mean={H_arr.mean():.2f} std={H_arr.std():.2f}")
            for zone in ["LASER", "CAGE", "LANTERN", "CHAOS"]:
                pct = np.mean(z_arr == zone) * 100
                if pct > 0:
                    print(f"  {zone}: {pct:.1f}%")

    clear_overrides(model)


if __name__ == "__main__":
    main()
