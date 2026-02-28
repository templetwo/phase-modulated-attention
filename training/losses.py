"""Loss functions for PMA training.

L = L_CE + weight * L_entropy_diversity

L_entropy_diversity encourages the model to explore different entropy
regimes rather than collapsing to low-entropy deterministic output.
"""

import torch
import torch.nn.functional as F


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Standard next-token prediction loss.

    Args:
        logits: [batch, seq, vocab_size]
        targets: [batch, seq]
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )


def entropy_diversity_loss(logits: torch.Tensor) -> torch.Tensor:
    """Encourage entropy diversity across the sequence.

    L_div = -Var(H_t) across tokens

    Penalizes uniform entropy — we want the model to have
    both high-entropy (exploratory) and low-entropy (certain) tokens.
    """
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = torch.log(probs.clamp(min=1e-12))
    H = -torch.sum(probs * log_probs, dim=-1)  # [batch, seq]

    # Negative variance: minimize this to maximize diversity
    return -H.var(dim=-1).mean()


def pma_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    entropy_weight: float = 0.01,
) -> tuple:
    """Combined PMA training loss.

    Returns:
        total_loss: L_CE + weight * L_div
        ce_loss: Cross-entropy component (for logging)
        div_loss: Entropy diversity component (for logging)
    """
    ce = cross_entropy_loss(logits, targets)
    div = entropy_diversity_loss(logits)
    total = ce + entropy_weight * div
    return total, ce, div
