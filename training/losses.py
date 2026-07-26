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


def chunked_pma_loss(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
    entropy_weight: float = 0.01,
    ignore_index: int = -100,
) -> tuple:
    """Chunked PMA loss: applies lm_head in slices over the token dimension.

    Instead of materializing the full [B*T, vocab_size] logits tensor in one
    allocation, computes cross-entropy and entropy in chunks of
    [chunk_size, vocab_size]. Numerically equivalent to
    ``pma_loss(lm_head(hidden), targets)`` — see EQUIVALENCE.md.

    Memory, measured — read before sizing a training config:
        Under ``torch.no_grad()`` the chunked path does hold peak logits to
        chunk_size * vocab_size * 4 bytes, since each chunk is freed as it goes.

        During TRAINING it does not. Autograd retains the saved tensors of
        every chunk until backward, so peak scales with total tokens, not
        chunk_size. Measured at 1024 tokens x 50k vocab, pre-backward:
        ~908 MB chunked vs ~1172 MB dense — a ~23% saving, not the order of
        magnitude the shape of the loop suggests. The entropy branch dominates
        the residual, because it stashes a float32 softmax per chunk in
        ``all_entropies`` and holds them all live until the final cat.

        If you need a real training-time reduction, this loop is not enough
        on its own; it needs gradient checkpointing or a custom autograd
        Function that recomputes logits in backward.

    Args:
        hidden: [batch, seq, hidden_dim] — final hidden states before lm_head
        lm_head_weight: [vocab_size, hidden_dim] — lm_head weight matrix
        targets: [batch, seq] — target token indices
        chunk_size: number of tokens to process at once
        entropy_weight: weight for entropy diversity term
        ignore_index: target value excluded from the CE average. Matches
            PyTorch's default. CE is normalized by the number of VALID
            targets, not B*T, so masked/padded batches scale correctly.

    Returns:
        total_loss, ce_loss, div_loss
    """
    B, T, D = hidden.shape
    hidden_flat = hidden.reshape(-1, D)
    targets_flat = targets.reshape(-1)
    N = B * T

    total_ce = 0.0
    all_entropies = []

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        logits_chunk = F.linear(hidden_flat[start:end], lm_head_weight)  # [chunk, V]

        total_ce = total_ce + F.cross_entropy(
            logits_chunk,
            targets_flat[start:end],
            reduction='sum',
            ignore_index=ignore_index,
        )

        if entropy_weight > 0:
            probs = F.softmax(logits_chunk.float(), dim=-1)
            H = -torch.sum(probs * torch.log(probs.clamp(min=1e-12)), dim=-1)
            all_entropies.append(H)

        del logits_chunk

    # Normalize by VALID targets, matching F.cross_entropy(reduction='mean').
    # Dividing by N would silently under-scale CE and its gradients by
    # (valid / N) the moment any batch carries padded or masked labels.
    n_valid = (targets_flat != ignore_index).sum()
    ce = total_ce / n_valid

    if entropy_weight > 0 and all_entropies:
        div = -torch.cat(all_entropies).reshape(B, T).var(dim=-1).mean()
    else:
        div = torch.tensor(0.0, device=hidden.device)

    total = ce + entropy_weight * div
    return total, ce, div
