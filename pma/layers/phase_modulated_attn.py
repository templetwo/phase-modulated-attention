"""Phase-Modulated Attention: the core innovation.

Standard attention: A = softmax(QK^T / sqrt(d_k)) @ V

Phase-modulated attention:
    P[h,i,j] = cos(phi[h,i] - phi[h,j])         # From KuramotoOscillatorBank
    P_eff = lambda*P + (1-lambda)*ones            # Residual gate
    tau = tau_base * (1+beta*Var(P)) * (1+alpha*(1-R))  # From oscillator
    A[h] = softmax((QK^T / sqrt(d_k)) * P_eff / tau) @ V

At initialization (lambda~0.1), this behaves like standard attention.
During training, the model learns to use phase coherence — or not.

The residual gate uses logit parameterization:
    lambda = sigmoid(lambda_logit)
    lambda_logit initialized to log(0.1/0.9) ≈ -2.197
This ensures smooth gradient flow and prevents lambda from saturating.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

from .kuramoto import KuramotoOscillatorBank, OscillatorOutput


class PhaseModulatedAttention(nn.Module):
    """Multi-head attention with phase coherence modulation.

    The phase coherence matrix P from a Kuramoto oscillator bank
    multiplicatively modulates the attention logits before softmax.
    A residual gate (lambda) controls the strength of phase influence,
    initialized near zero so the model starts as standard attention
    and learns to use phase information during training.

    Args:
        hidden_dim:     Model hidden dimension. Must be divisible by n_heads.
        n_heads:        Number of attention heads.
        n_oscillators:  Number of Kuramoto oscillators per head per position.
        base_coupling:  Baseline coupling strength K for the oscillator bank.
        tau_base:       Baseline attention temperature before phase modulation.
        tau_alpha:      Sensitivity of temperature to desynchronization (1-R).
        tau_beta:       Sensitivity of temperature to phase variance Var(P).
        lambda_init:    Initial value of lambda (phase gate strength). Should be
                        small (0.1) so the layer starts close to standard attention.
        dropout:        Attention weight dropout probability.
        max_seq_len:    Maximum sequence length (used to pre-allocate causal mask).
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
        dropout: float = 0.0,
        max_seq_len: int = 1024,
    ):
        super().__init__()

        if hidden_dim % n_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads}). "
                f"Got remainder {hidden_dim % n_heads}."
            )
        if not (0.0 < lambda_init < 1.0):
            raise ValueError(
                f"lambda_init must be in (0, 1) for logit parameterization. "
                f"Got {lambda_init}."
            )

        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        # QKV projection — no bias, consistent with modern LLM conventions.
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)

        # Output projection.
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Oscillator bank: produces P (coherence matrix), R (order parameter),
        # tau (temperature), and raw phases.
        self.oscillators = KuramotoOscillatorBank(
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_oscillators=n_oscillators,
            base_coupling=base_coupling,
            tau_base=tau_base,
            tau_alpha=tau_alpha,
            tau_beta=tau_beta,
        )

        # Phase gate lambda = sigmoid(lambda_logit).
        # Shape [n_heads, 1, 1] so it broadcasts over [batch, seq, seq] in P_eff.
        # Initialized to lambda_init via inverse sigmoid (logit).
        lambda_logit_val = math.log(lambda_init / (1.0 - lambda_init))
        self.lambda_logit = nn.Parameter(
            torch.full((n_heads, 1, 1), lambda_logit_val)
        )

        # Causal mask buffer: created on demand and expanded as sequences grow.
        # persistent=False so it is not saved in state_dict (it is deterministic).
        self.register_buffer("causal_mask", None, persistent=False)

        self.attn_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # --- Intervention override hooks ---
        # These fields allow external code (e.g. ablation scripts, analysis
        # notebooks) to override specific quantities without modifying the module.
        # Set to None to use the learned/computed values.
        self._lambda_override: Optional[float] = None  # Force lambda to a fixed scalar
        self._K_override: Optional[float] = None       # Force oscillator coupling K
        self._tau_override: Optional[float] = None     # Force attention temperature tau
        self._phase_override: Optional[torch.Tensor] = None  # Replace P with custom matrix

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Return an upper-triangular causal mask of shape [seq_len, seq_len].

        Positions (i, j) with j > i are set to -inf so that softmax drives
        those attention weights to zero. The mask is cached and re-used or
        expanded if a longer sequence arrives.

        Args:
            seq_len: Target sequence length.
            device:  Device on which to create the mask if not yet cached.

        Returns:
            Causal mask tensor of shape [seq_len, seq_len] with -inf above
            the diagonal and 0 on and below the diagonal.
        """
        if self.causal_mask is None or self.causal_mask.shape[-1] < seq_len:
            mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=device),
                diagonal=1,
            )
            self.causal_mask = mask
        return self.causal_mask[:seq_len, :seq_len]

    @property
    def current_lambda(self) -> torch.Tensor:
        """Current effective lambda value (after sigmoid), as a scalar tensor.

        When ``_lambda_override`` is set, returns that scalar wrapped in a tensor.
        Otherwise returns sigmoid(lambda_logit) averaged over heads.
        """
        if self._lambda_override is not None:
            return torch.tensor(self._lambda_override, dtype=torch.float32)
        return torch.sigmoid(self.lambda_logit)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        h_ssm: Optional[torch.Tensor] = None,
        return_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Compute phase-modulated attention output.

        Steps:
          1. Project x into Q, K, V via a single fused linear.
          2. Compute standard scaled dot-product logits.
          3. Run the Kuramoto oscillator bank to get P, R, tau.
          4. Apply residual gate: P_eff = lambda*P + (1-lambda)*1.
          5. Modulate logits: logits * P_eff / tau.
          6. Apply causal mask, softmax, dropout, weighted sum.
          7. Project output back to hidden_dim.

        Args:
            x:              Input tensor of shape [batch, seq, hidden_dim].
            h_ssm:          Optional SSM hidden state of shape
                            [batch, seq, hidden_dim] used to modulate oscillator
                            coupling strength K. When None, x is used for coupling.
            return_metrics: If True, compute and return a dict of diagnostic
                            scalars/tensors. Adds minor overhead; disable for
                            production training.

        Returns:
            out:     Output tensor of shape [batch, seq, hidden_dim].
            metrics: Dict with keys {R_mean, R_per_head, lambda, tau_mean, P_var}
                     if return_metrics=True, else None.

        Raises:
            ValueError: If x does not have shape [batch, seq, hidden_dim].
        """
        if x.dim() != 3 or x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected x of shape [batch, seq, {self.hidden_dim}], "
                f"got {tuple(x.shape)}."
            )

        batch, seq, _ = x.shape

        # --- 1. QKV projection -------------------------------------------
        # qkv: [batch, seq, 3*hidden_dim] -> split into [3, batch, n_heads, seq, head_dim]
        qkv = self.qkv(x).reshape(batch, seq, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, n_heads, seq, head_dim]
        Q, K, V = qkv[0], qkv[1], qkv[2]

        # --- 2. Standard scaled dot-product attention logits --------------
        scale = 1.0 / math.sqrt(self.head_dim)
        # attn_logits: [batch, n_heads, seq, seq]
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) * scale

        # --- 3. Kuramoto oscillator bank ----------------------------------
        osc_out: OscillatorOutput = self.oscillators(
            x,
            h_ssm=h_ssm,
            K_override=self._K_override,
        )

        # --- 4. Residual phase gate: P_eff = lambda * P + (1 - lambda) * 1 --
        # When lambda=0: P_eff = ones -> no phase modulation.
        # When lambda=1: P_eff = P   -> full phase modulation.
        P = osc_out.P  # [batch, n_heads, seq, seq]

        # Apply phase override if set (e.g. for ablations with custom P).
        if self._phase_override is not None:
            P = self._phase_override.expand_as(P)

        if self._lambda_override is not None:
            # Use scalar directly; PyTorch broadcasts float against tensor.
            lam: float | torch.Tensor = self._lambda_override
        else:
            # lam: [n_heads, 1, 1] broadcasts over [batch, n_heads, seq, seq]
            lam = torch.sigmoid(self.lambda_logit)

        P_eff = lam * P + (1.0 - lam) * torch.ones_like(P)

        # --- 5. Modulate logits with phase coherence and temperature ------
        if self._tau_override is not None:
            tau: float | torch.Tensor = self._tau_override
        else:
            tau = osc_out.tau  # [batch, n_heads, 1, 1]

        # Element-wise multiply (coherence boost/suppression), then scale by tau.
        # High P_eff between i and j: attention boosted.
        # Low tau (synchronized, low-variance): attention sharpened.
        attn_logits = attn_logits * P_eff / tau

        # --- 6. Causal mask + softmax + dropout ---------------------------
        causal_mask = self._get_causal_mask(seq, x.device)
        attn_logits = attn_logits + causal_mask

        # Softmax over key dimension.
        attn_weights = F.softmax(attn_logits, dim=-1)  # [batch, n_heads, seq, seq]
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum over values.
        out = torch.matmul(attn_weights, V)  # [batch, n_heads, seq, head_dim]

        # --- 7. Reshape and output projection -----------------------------
        out = out.transpose(1, 2).reshape(batch, seq, self.hidden_dim)
        out = self.out_proj(out)

        # --- Metrics (optional) -------------------------------------------
        metrics = None
        if return_metrics:
            with torch.no_grad():
                metrics = {
                    # Scalar: global mean order parameter across batch, heads, positions.
                    "R_mean": osc_out.R.mean().item(),
                    # Per-head mean R, averaged over batch and positions: [n_heads]
                    "R_per_head": osc_out.R.mean(dim=(0, 2)).detach(),
                    # Lambda per head (after sigmoid): [n_heads, 1, 1]
                    "lambda": torch.sigmoid(self.lambda_logit).detach().clone(),
                    # Scalar: mean attention temperature.
                    "tau_mean": osc_out.tau.mean().item(),
                    # Scalar: variance of the coherence matrix P.
                    "P_var": P.var().item(),
                }

        return out, metrics


class StandardAttention(nn.Module):
    """Standard multi-head causal self-attention without phase modulation.

    Used as the ablation baseline. Structurally identical to
    PhaseModulatedAttention but without the oscillator bank — equivalent
    to forcing lambda=0 and tau=1 permanently.

    Args:
        hidden_dim:   Model hidden dimension. Must be divisible by n_heads.
        n_heads:      Number of attention heads.
        dropout:      Attention weight dropout probability.
        max_seq_len:  Maximum sequence length (reserved; mask is lazy).
    """

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        dropout: float = 0.0,
        max_seq_len: int = 1024,
    ):
        super().__init__()

        if hidden_dim % n_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads}). "
                f"Got remainder {hidden_dim % n_heads}."
            )

        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Causal mask, lazily created and cached.
        self.register_buffer("causal_mask", None, persistent=False)

        self.attn_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Return upper-triangular causal mask of shape [seq_len, seq_len].

        See PhaseModulatedAttention._get_causal_mask for full documentation.
        """
        if self.causal_mask is None or self.causal_mask.shape[-1] < seq_len:
            mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=device),
                diagonal=1,
            )
            self.causal_mask = mask
        return self.causal_mask[:seq_len, :seq_len]

    def forward(
        self,
        x: torch.Tensor,
        h_ssm: Optional[torch.Tensor] = None,
        return_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """Compute standard causal self-attention output.

        The h_ssm and return_metrics arguments are accepted but unused,
        providing a drop-in interface compatible with PhaseModulatedAttention.

        Args:
            x:              Input tensor of shape [batch, seq, hidden_dim].
            h_ssm:          Ignored. Accepted for interface compatibility.
            return_metrics: Ignored. Always returns None as second element.

        Returns:
            out:    Output tensor of shape [batch, seq, hidden_dim].
            None:   Placeholder for metrics (always None).
        """
        if x.dim() != 3 or x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected x of shape [batch, seq, {self.hidden_dim}], "
                f"got {tuple(x.shape)}."
            )

        batch, seq, _ = x.shape

        qkv = self.qkv(x).reshape(batch, seq, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, n_heads, seq, head_dim]
        Q, K, V = qkv[0], qkv[1], qkv[2]

        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) * scale

        attn_logits = attn_logits + self._get_causal_mask(seq, x.device)

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, V)  # [batch, n_heads, seq, head_dim]
        out = out.transpose(1, 2).reshape(batch, seq, self.hidden_dim)
        out = self.out_proj(out)

        return out, None
