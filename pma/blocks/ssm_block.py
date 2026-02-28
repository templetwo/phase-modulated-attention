"""SSM Block: Selective SSM + SwiGLU FFN + RMSNorm.

The first N layers of the PMA architecture. Processes sequential
dynamics and produces hidden states that feed coupling K to PMA blocks.
"""

import torch
import torch.nn as nn
from typing import Tuple

from ..layers.selective_ssm import SSMWithHiddenState
from ..layers.ffn import SwiGLU
from ..layers.rmsnorm import RMSNorm


class SSMBlock(nn.Module):
    """Single SSM block with pre-norm residual connections.

    Architecture:
        x -> RMSNorm -> SSM -> + -> RMSNorm -> SwiGLU -> + -> out
             |                 ^    |                     ^
             +------ residual -+    +------ residual -----+

    Also returns SSM hidden state (pre-gate) for K derivation
    in downstream PMA blocks.
    """

    def __init__(
        self,
        hidden_dim: int,
        ssm_state_dim: int = 16,
        ssm_conv_width: int = 4,
        ssm_expand: int = 2,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.norm1 = RMSNorm(hidden_dim)
        self.ssm = SSMWithHiddenState(
            hidden_dim=hidden_dim,
            state_dim=ssm_state_dim,
            conv_width=ssm_conv_width,
            expand=ssm_expand,
            dropout=dropout,
        )

        self.norm2 = RMSNorm(hidden_dim)
        self.ffn = SwiGLU(hidden_dim, ffn_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq, hidden_dim]

        Returns:
            out: [batch, seq, hidden_dim]
            h_ssm: [batch, seq, inner_dim] — SSM hidden state for K derivation
        """
        # SSM block with residual
        ssm_out, h_ssm = self.ssm(self.norm1(x))
        x = x + ssm_out

        # FFN block with residual
        x = x + self.ffn(self.norm2(x))

        return x, h_ssm
