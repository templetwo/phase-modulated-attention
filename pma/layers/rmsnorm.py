"""Root Mean Square Layer Normalization."""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm — simpler and faster than LayerNorm, no mean centering.

    Normalizes by the root mean square of the input rather than the standard
    deviation, eliminating the mean-centering step. This is sufficient for
    transformer representations where the mean is already near zero after
    residual connections, and reduces memory bandwidth by ~33% vs LayerNorm.

    Reference: Zhang & Sennrich, "Root Mean Square Layer Normalization" (2019).

    Args:
        dim: Feature dimension to normalize over (last dimension of input).
        eps: Small constant added before rsqrt for numerical stability.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm to the last dimension of x.

        Computation is performed in float32 for numerical stability and the
        result is cast back to the input dtype (e.g., bfloat16) before
        the learned weight rescaling.

        Args:
            x: Input tensor of shape (..., dim).

        Returns:
            Normalized tensor of the same shape and dtype as x.
        """
        # Promote to float32 to avoid underflow in pow/mean for bfloat16 inputs.
        # Cast both the normalized output AND the weight to the input dtype so
        # the return tensor always matches the caller's precision (e.g. bfloat16).
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight.type_as(x)
