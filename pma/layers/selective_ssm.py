"""Pure-PyTorch Selective State Space Model (Mamba-style).

No dependency on mamba-ssm (CUDA-only). Implements sequential scan
for MPS compatibility. Trades throughput for portability.

Key features:
- Input-dependent B, C, delta (selectivity mechanism)
- 1D depthwise convolution for local context
- Gated output with SiLU activation
- float32 for all state computations (MPS precision)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class SelectiveSSM(nn.Module):
    """Selective State Space Model with input-dependent dynamics.

    Implements the core Mamba selectivity mechanism:
    - B(x), C(x), delta(x) are input-dependent (not fixed)
    - Delta controls how much each timestep updates the hidden state
    - Sequential scan: h[t] = A_bar * h[t-1] + B_bar * x[t]

    Architecture:
        x -> [1D Conv] -> [SiLU] -> [SSM scan] -> [Gate] -> out
                                                     ^
        x -> [Linear] -> [SiLU] ----------------------

    Args:
        hidden_dim: Input and output feature dimension.
        state_dim: Dimension of the SSM hidden state N. Larger values
            increase capacity but also sequential scan cost. Default 16.
        conv_width: Kernel size for the depthwise 1D convolution used for
            local context mixing before the SSM. Default 4.
        expand: Expansion factor for inner dimension relative to hidden_dim.
            inner_dim = hidden_dim * expand. Default 2.
        dropout: Dropout probability applied to the output projection.
            Set to 0.0 to use an Identity (no overhead).
    """

    def __init__(
        self,
        hidden_dim: int,
        state_dim: int = 16,
        conv_width: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.inner_dim = hidden_dim * expand

        # Input projection: hidden -> 2 * inner (for x and gate)
        self.in_proj = nn.Linear(hidden_dim, self.inner_dim * 2, bias=False)

        # 1D depthwise conv for local context
        self.conv1d = nn.Conv1d(
            self.inner_dim,
            self.inner_dim,
            kernel_size=conv_width,
            padding=conv_width - 1,
            groups=self.inner_dim,  # Depthwise: one filter per channel
            bias=True,
        )

        # SSM parameters (input-dependent)
        # x -> B, C, delta
        # Output size: state_dim (B) + state_dim (C) + 1 (delta scalar)
        self.x_proj = nn.Linear(self.inner_dim, state_dim * 2 + 1, bias=False)

        # A is not input-dependent; parameterized as log for stability.
        # A = -exp(log_A), ensuring A is strictly negative (stable dynamics).
        # Initialized so eigenvalues are spread across [1, state_dim] range.
        # Shape: [inner_dim, state_dim]
        log_A_init = torch.log(
            torch.arange(1, state_dim + 1, dtype=torch.float32)
        )
        self.log_A = nn.Parameter(
            log_A_init.unsqueeze(0).expand(self.inner_dim, -1).clone()
        )

        # D: skip connection (residual) parameter, one per inner channel
        self.D = nn.Parameter(torch.ones(self.inner_dim))

        # Output projection
        self.out_proj = nn.Linear(self.inner_dim, hidden_dim, bias=False)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply selective SSM to the input sequence.

        Args:
            x: Input tensor of shape (batch, seq_len, hidden_dim).

        Returns:
            Output tensor of shape (batch, seq_len, hidden_dim).
        """
        batch, seq, _ = x.shape

        # Project input to inner dim (x_inner and gate)
        xz = self.in_proj(x)  # [batch, seq, 2 * inner_dim]
        x_inner, z = xz.chunk(2, dim=-1)  # Each: [batch, seq, inner_dim]

        # 1D conv for local context mixing (channels-first layout required)
        x_conv = x_inner.transpose(1, 2)          # [batch, inner_dim, seq]
        x_conv = self.conv1d(x_conv)[:, :, :seq]  # Trim causal padding
        x_conv = x_conv.transpose(1, 2)           # [batch, seq, inner_dim]
        x_inner = F.silu(x_conv)

        # Input-dependent SSM parameters
        x_ssm = self.x_proj(x_inner)  # [batch, seq, state_dim*2 + 1]
        B = x_ssm[:, :, : self.state_dim]                          # [batch, seq, state_dim]
        C = x_ssm[:, :, self.state_dim : 2 * self.state_dim]       # [batch, seq, state_dim]
        delta = F.softplus(x_ssm[:, :, -1])                        # [batch, seq] (positive)

        # Build continuous A: shape [inner_dim, state_dim]
        # Negated exp of log_A ensures strictly negative eigenvalues (stability)
        A = -torch.exp(self.log_A.float())

        # Sequential scan in float32 for numerical precision on MPS
        y = self._sequential_scan(
            x_inner.float(), A, B.float(), C.float(), delta.float()
        )

        # Skip connection: D * x bypasses the SSM (residual path)
        y = y.to(x.dtype) + x_inner * self.D

        # Multiplicative gate: controls information flow from SSM output
        y = y * F.silu(z)

        # Project back to hidden_dim
        out = self.out_proj(y)
        return self.dropout(out)

    def _sequential_scan(
        self,
        x: torch.Tensor,      # [batch, seq, inner_dim]
        A: torch.Tensor,      # [inner_dim, state_dim]
        B: torch.Tensor,      # [batch, seq, state_dim]
        C: torch.Tensor,      # [batch, seq, state_dim]
        delta: torch.Tensor,  # [batch, seq]
    ) -> torch.Tensor:
        """Sequential SSM scan. Trades parallelism for MPS compatibility.

        At each timestep t:
            A_bar[t] = exp(delta[t] * A)         — discretized state matrix
            B_bar[t] = delta[t] * B[t]            — discretized input matrix
            h[t]     = A_bar[t] * h[t-1] + B_bar[t] * x[t]
            y[t]     = (C[t] * h[t]).sum(-1)      — output projection

        The discretization (ZOH) maps continuous-time dynamics to discrete
        steps parameterized by delta. Larger delta -> more update per step.

        Args:
            x:     Input sequence, shape (batch, seq, inner_dim).
            A:     Continuous state matrix, shape (inner_dim, state_dim).
                   Values are strictly negative for stability.
            B:     Input projection, shape (batch, seq, state_dim).
            C:     Output projection, shape (batch, seq, state_dim).
            delta: Time step sizes, shape (batch, seq). Always positive.

        Returns:
            y: Output sequence of shape (batch, seq, inner_dim).
        """
        batch, seq, inner_dim = x.shape

        # Initialize hidden state to zeros
        h = torch.zeros(batch, inner_dim, self.state_dim, device=x.device, dtype=x.dtype)

        ys: list[torch.Tensor] = []
        for t in range(seq):
            # delta at timestep t: [batch, 1, 1] for broadcasting
            dt = delta[:, t].unsqueeze(-1).unsqueeze(-1)  # [batch, 1, 1]

            # Discretize A and B for this timestep
            A_bar = torch.exp(dt * A)                          # [batch, inner_dim, state_dim]
            B_bar = dt * B[:, t, :].unsqueeze(1)               # [batch, 1, state_dim]

            # State update: elementwise multiply + additive input contribution
            x_t = x[:, t, :].unsqueeze(-1)                    # [batch, inner_dim, 1]
            h = A_bar * h + B_bar * x_t                       # [batch, inner_dim, state_dim]

            # Output: project hidden state through C[t]
            C_t = C[:, t, :].unsqueeze(1)                     # [batch, 1, state_dim]
            y_t = (h * C_t).sum(dim=-1)                       # [batch, inner_dim]
            ys.append(y_t)

        return torch.stack(ys, dim=1)  # [batch, seq, inner_dim]


class SSMWithHiddenState(SelectiveSSM):
    """SelectiveSSM variant that also returns hidden state for K derivation.

    Used in PMA architecture: SSM blocks feed hidden state to PMA blocks
    so oscillator coupling K = f(h_SSM). This allows the Kuramoto coupling
    strength to be context-dependent — the SSM encodes sequential dynamics
    and exposes them to the phase-modulated attention mechanism.

    Returns the same output as SelectiveSSM plus the pre-gate hidden state
    (after skip connection, before the multiplicative gate) so that it
    carries full inner_dim information for K computation.

    Args:
        Identical to SelectiveSSM. See parent class docstring.
    """

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply selective SSM and return both output and pre-gate hidden state.

        Args:
            x: Input tensor of shape (batch, seq_len, hidden_dim).

        Returns:
            out:   Output tensor of shape (batch, seq_len, hidden_dim).
            h_ssm: Pre-gate hidden state of shape (batch, seq_len, inner_dim).
                   inner_dim = hidden_dim * expand. Used by downstream PMA
                   blocks to derive input-dependent coupling strength K.
        """
        batch, seq, _ = x.shape

        # --- Input projection and gating split ---
        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)

        # --- Local context mixing via depthwise conv ---
        x_conv = x_inner.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :seq]
        x_conv = x_conv.transpose(1, 2)
        x_inner = F.silu(x_conv)

        # --- Input-dependent SSM parameters ---
        x_ssm = self.x_proj(x_inner)
        B = x_ssm[:, :, : self.state_dim]
        C = x_ssm[:, :, self.state_dim : 2 * self.state_dim]
        delta = F.softplus(x_ssm[:, :, -1])

        A = -torch.exp(self.log_A.float())
        y = self._sequential_scan(
            x_inner.float(), A, B.float(), C.float(), delta.float()
        )

        # Pre-gate hidden state: SSM output + skip connection.
        # This is what gets returned as h_ssm for K derivation.
        h_ssm = y.to(x.dtype) + x_inner * self.D  # [batch, seq, inner_dim]

        # Apply gate for the final output
        y_gated = h_ssm * F.silu(z)
        out = self.out_proj(y_gated)

        return self.dropout(out), h_ssm
