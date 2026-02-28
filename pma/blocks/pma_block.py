"""PMA Block: Phase-Modulated Attention + SwiGLU FFN + RMSNorm.

The last M layers of the PMA architecture. Phase coherence from
Kuramoto oscillators modulates attention weights, making information
routing context- and synchronization-dependent.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict

from ..layers.phase_modulated_attn import PhaseModulatedAttention
from ..layers.ffn import SwiGLU
from ..layers.rmsnorm import RMSNorm


class PMABlock(nn.Module):
    """Single Phase-Modulated Attention block with pre-norm residuals.

    Architecture:
        x -> RMSNorm -> PMA -> + -> RMSNorm -> SwiGLU -> + -> out
             |                 ^    |                     ^
             +---- residual ---+    +------ residual -----+
    """

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        n_oscillators: int = 64,
        base_coupling: float = 2.0,
        tau_base: float = 1.0,
        tau_alpha: float = 0.5,
        tau_beta: float = 0.3,
        lambda_init: float = 0.1,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
        max_seq_len: int = 1024,
    ):
        super().__init__()

        self.norm1 = RMSNorm(hidden_dim)
        self.attn = PhaseModulatedAttention(
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_oscillators=n_oscillators,
            base_coupling=base_coupling,
            tau_base=tau_base,
            tau_alpha=tau_alpha,
            tau_beta=tau_beta,
            lambda_init=lambda_init,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )

        self.norm2 = RMSNorm(hidden_dim)
        self.ffn = SwiGLU(hidden_dim, ffn_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        h_ssm: Optional[torch.Tensor] = None,
        return_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Args:
            x: [batch, seq, hidden_dim]
            h_ssm: SSM hidden state for coupling [batch, seq, ssm_inner_dim]
            return_metrics: Whether to return diagnostics

        Returns:
            out: [batch, seq, hidden_dim]
            metrics: dict or None
        """
        # PMA block with residual
        attn_out, metrics = self.attn(self.norm1(x), h_ssm=h_ssm, return_metrics=return_metrics)
        x = x + attn_out

        # FFN block with residual
        x = x + self.ffn(self.norm2(x))

        return x, metrics
