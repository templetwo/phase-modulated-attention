"""SwiGLU Feed-Forward Network."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """SwiGLU FFN: gate = SiLU(W1 x), out = (gate * W3 x) @ W2.

    More expressive than GELU FFN because the gating signal is content-dependent
    rather than fixed. Standard in modern LLMs (LLaMA, Mistral, Gemma).

    The three-matrix factorization (W1, W3, W2) with a shared intermediate
    dimension means the effective parameter count is ~2/3 that of a two-matrix
    FFN with the same hidden-to-intermediate ratio — use ffn_mult = 8/3 to
    preserve parameter parity with a standard 4x FFN.

    Reference: Shazeer, "GLU Variants Improve Transformer" (2020).

    Args:
        hidden_dim: Input and output feature dimension.
        ffn_dim: Intermediate (gate + up projection) dimension.
            Should be a multiple of 64 for hardware alignment.
        dropout: Dropout probability applied after the down projection.
            Set to 0.0 to use an Identity (no overhead).
    """

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, ffn_dim, bias=False)  # Gate projection
        self.w3 = nn.Linear(hidden_dim, ffn_dim, bias=False)  # Up projection
        self.w2 = nn.Linear(ffn_dim, hidden_dim, bias=False)  # Down projection
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU transformation.

        Args:
            x: Input tensor of shape (batch, seq_len, hidden_dim).

        Returns:
            Output tensor of shape (batch, seq_len, hidden_dim).
        """
        # gate: element-wise gating signal via SiLU (smooth, non-saturating)
        # up:   unconstrained value projection
        # Their product performs soft feature selection before the down projection.
        gate = F.silu(self.w1(x))
        up = self.w3(x)
        return self.dropout(self.w2(gate * up))
