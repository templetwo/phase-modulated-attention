"""Entropy, Fisher Information, and R tracking metrics.

Adapted from liminal-k-ssm/experiments/relational_coupling/measure_entropy.py
for use with the PMA language model.
"""

import math
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional

# CER zone boundaries (nats)
ZONES = {
    "LASER": (0.0, 1.5),
    "CAGE": (1.5, 3.0),
    "LANTERN": (3.0, 4.0),
    "CHAOS": (4.0, float("inf")),
}


def classify_zone(entropy: float) -> str:
    """Classify entropy value into CER zone."""
    for zone, (low, high) in ZONES.items():
        if low <= entropy < high:
            return zone
    return "UNKNOWN"


def compute_token_entropy(logits: torch.Tensor) -> float:
    """Shannon entropy of a single token's logit distribution.

    H_t = -sum(p_i * log(p_i)) in nats.

    Args:
        logits: (vocab_size,) raw logits
    """
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = torch.log(probs.clamp(min=1e-12))
    entropy = -torch.sum(probs * log_probs).item()
    return max(entropy, 0.0)


def compute_batch_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Batch entropy computation.

    Args:
        logits: [batch, seq, vocab_size] or [seq, vocab_size]

    Returns:
        entropy: same shape minus last dim
    """
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = torch.log(probs.clamp(min=1e-12))
    return -torch.sum(probs * log_probs, dim=-1)


def compute_fisher_proxy(logits: torch.Tensor) -> float:
    """Fisher Information proxy (semantic mass).

    M_t = Var_p[log p] = E[(log p)^2] - (E[log p])^2

    Higher M_t = higher resistance to perturbation.

    Args:
        logits: (vocab_size,) raw logits
    """
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = torch.log(probs.clamp(min=1e-12))

    mean_log_p = torch.sum(probs * log_probs).item()
    mean_log_p_sq = torch.sum(probs * log_probs ** 2).item()

    fisher = mean_log_p_sq - mean_log_p ** 2
    return max(fisher, 0.0)


def compute_batch_fisher(logits: torch.Tensor) -> torch.Tensor:
    """Batch Fisher proxy computation.

    Args:
        logits: [batch, seq, vocab_size] or [seq, vocab_size]

    Returns:
        fisher: same shape minus last dim
    """
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = torch.log(probs.clamp(min=1e-12))

    mean_log_p = torch.sum(probs * log_probs, dim=-1)
    mean_log_p_sq = torch.sum(probs * log_probs ** 2, dim=-1)

    return F.relu(mean_log_p_sq - mean_log_p ** 2)


def compute_top_k_concentration(
    logits: torch.Tensor, ks: List[int] = [1, 5, 10, 50]
) -> Dict[int, float]:
    """Top-k probability concentration.

    Args:
        logits: (vocab_size,) raw logits
        ks: list of k values
    """
    probs = F.softmax(logits.float(), dim=-1)
    sorted_probs, _ = torch.sort(probs, descending=True)

    result = {}
    for k in ks:
        k_clamped = min(k, probs.shape[-1])
        result[k] = sorted_probs[:k_clamped].sum().item()
    return result


def extract_generation_metrics(
    logits_per_step: List[torch.Tensor],
    generated_ids: List[int],
    tokenizer=None,
) -> Dict:
    """Extract per-token metrics from autoregressive generation.

    Args:
        logits_per_step: list of T tensors, each (vocab_size,) or (1, vocab_size)
        generated_ids: list of T token IDs
        tokenizer: optional, for decoding tokens

    Returns:
        dict with per-token arrays and aggregates
    """
    T = len(logits_per_step)

    entropy_arr = []
    mass_arr = []
    zone_arr = []

    for t in range(T):
        logits = logits_per_step[t]
        if logits.dim() > 1:
            logits = logits.squeeze(0)

        h = compute_token_entropy(logits)
        m = compute_fisher_proxy(logits)

        entropy_arr.append(h)
        mass_arr.append(m)
        zone_arr.append(classify_zone(h))

    H = np.array(entropy_arr)
    zones = np.array(zone_arr)

    aggregates = {
        "mean_H": float(np.mean(H)),
        "var_H": float(np.var(H)),
        "lantern_pct": float(np.mean(zones == "LANTERN")),
        "laser_pct": float(np.mean(zones == "LASER")),
        "cage_pct": float(np.mean(zones == "CAGE")),
        "chaos_pct": float(np.mean(zones == "CHAOS")),
        "mean_mass": float(np.mean(mass_arr)),
        "dwell_len": _longest_contiguous(zones, "LANTERN"),
        "H_first10": float(np.mean(H[:10])) if T >= 10 else float(np.mean(H)),
        "H_last10": float(np.mean(H[-10:])) if T >= 10 else float(np.mean(H)),
        "H_peak": float(np.max(H)),
        "response_len": T,
    }

    result = {
        "entropy_per_token": entropy_arr,
        "mass_per_token": mass_arr,
        "zone_per_token": zone_arr,
        "aggregates": aggregates,
    }

    if tokenizer and generated_ids:
        result["token_strings"] = [tokenizer.decode([tid]) for tid in generated_ids]

    return result


def _longest_contiguous(arr: np.ndarray, target: str) -> int:
    """Find longest contiguous run of target value."""
    max_run = 0
    current_run = 0
    for val in arr:
        if val == target:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0
    return max_run


def compute_distinct_n(tokens: List[int], n: int) -> float:
    """Distinct-n: vocabulary diversity metric."""
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / max(len(ngrams), 1)


def compute_repetition_rate(tokens: List[int]) -> float:
    """Consecutive token repetition rate."""
    if len(tokens) < 2:
        return 0.0
    repeats = sum(1 for i in range(len(tokens) - 1) if tokens[i] == tokens[i + 1])
    return repeats / (len(tokens) - 1)
