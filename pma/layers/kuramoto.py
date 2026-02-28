"""Kuramoto Oscillator Bank for Phase-Modulated Attention.

Adapted from liminal-k-ssm/kssm/kssm_v2.py with key changes:
- Per-head operation (oscillators per attention head)
- Coupling K from external input (SSM hidden state)
- Output: phase coherence matrix P, order parameter R, temperature tau

Architecture role:
    This module sits between the SSM stack and the PMA attention blocks. For each
    attention head h and each pair of sequence positions (i, j), it produces a
    phase coherence value P[h,i,j] = cos(phi[h,i] - phi[h,j]) that modulates the
    attention logits. The order parameter R measures global synchrony per head
    per position, and the derived temperature tau creates a bistable scaling
    regime: incoherent heads (low R) attend softly, coherent heads attend sharply.

Design constraints (from CLAUDE.md):
    - MPS-safe: no complex numbers, no CUDA-only ops
    - float32 for all phase arithmetic (sin/cos lose precision in float16)
    - Intervention hooks built in: K_override, h_ssm override
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import NamedTuple, Optional


class OscillatorOutput(NamedTuple):
    """Structured output from the Kuramoto oscillator bank.

    Fields:
        P:      Phase coherence matrix. Shape [batch, n_heads, seq, seq].
                P[b,h,i,j] = cos(phi[b,h,i] - phi[b,h,j]). Symmetric,
                diagonal = 1. Values in [-1, 1].
        R:      Kuramoto order parameter. Shape [batch, n_heads, seq].
                R[b,h,i] = |mean(exp(i*theta))| over oscillators at position i
                for head h. 0 = incoherent (phases scattered), 1 = fully
                synchronized (all phases identical).
        tau:    Attention temperature. Shape [batch, n_heads, 1, 1].
                Derived from tau_base, Var(P), and mean(R). Broadcast-ready
                for division into attention logits.
        phases: Raw oscillator phases after coupling update.
                Shape [batch, n_heads, seq, n_oscillators].
    """

    P: torch.Tensor
    R: torch.Tensor
    tau: torch.Tensor
    phases: torch.Tensor


class KuramotoOscillatorBank(nn.Module):
    """Bank of coupled Kuramoto oscillators producing phase coherence matrices.

    Each attention head owns a set of n_oscillators oscillators. At each
    forward pass the oscillators receive:
      1. A content-dependent frequency perturbation from the token hidden states.
      2. A coupling strength K derived from the SSM hidden state (or the token
         hidden state when no SSM state is supplied).

    One step of mean-field Kuramoto dynamics is applied, then the circular mean
    phase phi[h,i] is extracted and used to build the coherence matrix P.

    Phase coherence matrix:
        phi[h,i]     = atan2(mean_sin(theta[h,i,:]), mean_cos(theta[h,i,:]))
        P[h,i,j]     = cos(phi[h,i] - phi[h,j])

    The matrix is symmetric and has ones on the diagonal because
    cos(x - x) = 1. This makes it a valid cosine-similarity kernel over
    the learned oscillator phase space.

    Temperature (bistability):
        tau = tau_base
              * (1 + tau_beta  * Var(P))        # high variance -> softer
              * (1 + tau_alpha * (1 - R_mean))  # low R        -> softer

    Args:
        hidden_dim:    Token embedding / SSM output dimension.
        n_heads:       Number of attention heads (one oscillator bank per head).
        n_oscillators: Number of oscillators per head position. Larger = richer
                       phase dynamics but more parameters in to_freq. 64 is the
                       default from the paper's 130M config.
        base_coupling: K_base. Effective K = base_coupling * softplus(MLP(h_ssm)).
                       Kept above zero by softplus; base_coupling sets the scale.
        tau_base:      Baseline attention temperature before phase modulation.
        tau_alpha:     Sensitivity of temperature to desynchronization (1 - R).
                       Higher = larger temperature spread between heads.
        tau_beta:      Sensitivity of temperature to phase variance. Higher =
                       more softening when the coherence pattern is diffuse.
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
    ) -> None:
        super().__init__()

        if hidden_dim % n_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads}). "
                f"Got remainder {hidden_dim % n_heads}."
            )
        if n_oscillators < 2:
            raise ValueError(
                f"n_oscillators must be >= 2 to compute a meaningful mean field. "
                f"Got {n_oscillators}."
            )

        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.n_oscillators = n_oscillators
        self.head_dim = hidden_dim // n_heads
        self.base_K = base_coupling
        self.tau_base = tau_base
        self.tau_alpha = tau_alpha
        self.tau_beta = tau_beta

        # Natural frequencies: learnable, per-head, initialized uniformly in
        # [-pi, pi]. Each head gets a distinct spread so heads start
        # differentially tuned. Shape: [n_heads, n_oscillators].
        self.omega = nn.Parameter(
            torch.stack([
                torch.linspace(-math.pi, math.pi, n_oscillators)
                for _ in range(n_heads)
            ])
        )

        # Content-dependent frequency perturbation.
        # Projects each token's hidden state to a per-head, per-oscillator
        # frequency offset. This allows the input sequence to steer which
        # oscillators resonate. Shape of output: [batch, seq, n_heads * n_osc].
        self.to_freq = nn.Linear(hidden_dim, n_heads * n_oscillators)

        # Coupling strength from external input.
        # K = base_K * softplus(MLP(h_SSM_mean))
        # The mean over the sequence gives a global coupling signal so all
        # positions in one forward pass share the same K. This is consistent
        # with the K-SSM design where K is a property of the context, not of
        # individual tokens.
        # Output shape: [batch, n_heads].
        self.coupling_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, n_heads),
        )

        # Vestigial positional phase anchor (unused in forward; retained for
        # future content-vs-position ablations). The actual coherence matrix
        # uses phi[h,i] vs phi[h,j] from oscillator states directly.
        self.phi_pos = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

    def forward(
        self,
        h: torch.Tensor,
        h_ssm: Optional[torch.Tensor] = None,
        K_override: Optional[float] = None,
    ) -> OscillatorOutput:
        """Run one step of mean-field Kuramoto dynamics and return coherence.

        Args:
            h:          Token hidden states. Shape [batch, seq, hidden_dim].
                        Used as the frequency perturbation source and, when
                        h_ssm is None, also as the coupling source.
            h_ssm:      SSM hidden states for coupling strength modulation.
                        Shape [batch, seq, hidden_dim]. If None, h is used
                        for both frequency perturbation and coupling.
            K_override: Scalar coupling override for interventions (e.g.
                        ablation experiments). When set, bypasses the learned
                        coupling MLP entirely. Useful for K=0 (no coupling)
                        or K=10 (forced synchrony) ablations.

        Returns:
            OscillatorOutput with fields P, R, tau, phases.
            All tensors are on the same device and dtype as h, except that
            internal phase math is performed in float32 for precision.
        """
        batch, seq, _ = h.shape

        # Determine which hidden state drives coupling.
        # h_ssm carries context about long-range sequential dynamics;
        # using it for K decouples "what tokens mean" from "how tightly
        # they couple to each other."
        coupling_input = h_ssm if h_ssm is not None else h

        # --- Coupling strength K -------------------------------------------
        if K_override is not None:
            # Broadcast scalar to [batch, n_heads, 1] for later multiplication.
            K = torch.full(
                (batch, self.n_heads, 1),
                K_override,
                device=h.device,
                dtype=h.dtype,
            )
        else:
            # Average over sequence first: global coupling per context window.
            # Shape: [batch, hidden_dim] -> [batch, n_heads]
            K_raw = self.coupling_mlp(coupling_input.mean(dim=1))
            # softplus keeps K positive; base_K sets the operational range.
            K = self.base_K * F.softplus(K_raw).unsqueeze(-1)  # [batch, n_heads, 1]

        # --- Frequency perturbation ----------------------------------------
        # Project token states to per-oscillator frequency offsets.
        # [batch, seq, n_heads * n_osc] -> [batch, n_heads, seq, n_osc]
        freq_perturb = self.to_freq(h)
        freq_perturb = freq_perturb.view(batch, seq, self.n_heads, self.n_oscillators)
        freq_perturb = freq_perturb.permute(0, 2, 1, 3)

        # Effective instantaneous frequency theta = omega + delta_omega.
        # omega: [n_heads, n_osc] broadcast to [batch, n_heads, seq, n_osc].
        theta = self.omega.unsqueeze(0).unsqueeze(2) + freq_perturb

        # --- Kuramoto mean-field update (float32) --------------------------
        # All trig in float32 to avoid precision loss in bfloat16/float16.
        theta_f = theta.float()

        sin_theta = torch.sin(theta_f)  # [batch, n_heads, seq, n_osc]
        cos_theta = torch.cos(theta_f)

        # Mean field per head per position.
        # mean_sin[b,h,i] = (1/N) sum_k sin(theta[b,h,i,k])
        mean_sin = sin_theta.mean(dim=-1, keepdim=True)  # [batch, n_heads, seq, 1]
        mean_cos = cos_theta.mean(dim=-1, keepdim=True)

        # Kuramoto coupling: d/dt theta_k = omega_k + K * sin(phi_mean - theta_k)
        # Expanded via angle subtraction: sin(A-B) = sinA*cosB - cosA*sinB
        # Here A = phi_mean (approximated by mean field), B = theta_k.
        # We use one Euler step of size 1 (absorbed into K).
        # [batch, n_heads, 1] unsqueeze(-1) for broadcasting over n_osc.
        coupling_effect = K.unsqueeze(-1) * (mean_sin * cos_theta - mean_cos * sin_theta)
        theta_f = theta_f + coupling_effect

        # --- Order parameter R (per head per position) ---------------------
        # R = |Z| where Z = (1/N) sum_k exp(i * theta_k)
        #   = sqrt( (mean cos)^2 + (mean sin)^2 )
        # Re-compute after coupling update.
        R_real = torch.cos(theta_f).mean(dim=-1)  # [batch, n_heads, seq]
        R_imag = torch.sin(theta_f).mean(dim=-1)
        # eps inside sqrt prevents zero-gradient at R=0.
        R = torch.sqrt(R_real ** 2 + R_imag ** 2 + 1e-8)  # [batch, n_heads, seq]

        # --- Circular mean phase -------------------------------------------
        # phi[b,h,i] = atan2(mean_sin, mean_cos) after update.
        phi = torch.atan2(R_imag, R_real)  # [batch, n_heads, seq]

        # --- Phase coherence matrix P --------------------------------------
        # P[b,h,i,j] = cos(phi[b,h,i] - phi[b,h,j])
        # Symmetric by construction; diagonal = cos(0) = 1.
        phi_i = phi.unsqueeze(-1)   # [batch, n_heads, seq, 1]
        phi_j = phi.unsqueeze(-2)   # [batch, n_heads, 1, seq]
        P = torch.cos(phi_i - phi_j)  # [batch, n_heads, seq, seq]

        # Cast P and R back to input dtype before temperature computation
        # so downstream matmul stays in the caller's precision.
        P = P.to(h.dtype)
        R = R.to(h.dtype)

        # --- Temperature tau -----------------------------------------------
        # P_var: variance of coherence values over (i,j) for each head.
        # High variance = mixed coherence pattern = attend softly.
        # Low R = desynchronized = attend softly.
        # Both effects compound multiplicatively.
        # unbiased=False avoids the NaN that Bessel's correction produces when
        # seq_len=1 (variance of a single element has 0 degrees of freedom with
        # the default unbiased=True estimator).
        P_var = P.var(dim=(-2, -1), keepdim=True, unbiased=False)   # [batch, n_heads, 1, 1]
        R_mean = R.mean(dim=-1, keepdim=True).unsqueeze(-1)  # [batch, n_heads, 1, 1]
        tau = (
            self.tau_base
            * (1.0 + self.tau_beta * P_var)
            * (1.0 + self.tau_alpha * (1.0 - R_mean))
        )

        return OscillatorOutput(
            P=P,
            R=R,
            tau=tau,
            phases=theta_f.to(h.dtype),
        )


def compute_multiscale_R(phases: torch.Tensor, max_n: int = 8) -> torch.Tensor:
    """Compute multi-scale (harmonic) order parameters from raw oscillator phases.

    For each harmonic n, the n-th order parameter Z_n is:
        Z_n = (1/N) sum_j exp(i * n * theta_j)

    Three features are extracted per harmonic: the real part (cos component),
    imaginary part (sin component), and the magnitude |Z_n|. This gives a
    rotation-invariant richness measure (magnitude) alongside the phase
    orientation information (cos/sin).

    Harmonics capture different periodicities:
      - n=1: fundamental synchrony (standard Kuramoto R)
      - n=2: period-doubling / clustering into two groups
      - n=k: k-cluster phase locking patterns

    Args:
        phases: Raw oscillator phases. Shape [batch, n_heads, seq, n_oscillators].
                Typically the ``phases`` field from OscillatorOutput.
        max_n:  Number of harmonics to compute (inclusive). The output
                feature dimension is max_n * 3.

    Returns:
        features: Tensor of shape [batch, n_heads, seq, max_n * 3].
                  For harmonic n (1-indexed), the three features occupy
                  indices [(n-1)*3, (n-1)*3+1, (n-1)*3+2] corresponding
                  to [cos_n, sin_n, magnitude_n]. Magnitudes are in [0, 1].
                  dtype matches phases.
    """
    if max_n < 1:
        raise ValueError(
            f"max_n must be >= 1 to produce at least one harmonic. Got {max_n}."
        )

    features = []
    # Promote to float32; trig on bfloat16/float16 loses precision.
    phases_f = phases.float()

    for n in range(1, max_n + 1):
        # Mean-field components for the n-th harmonic.
        cos_n = torch.cos(n * phases_f).mean(dim=-1)  # [batch, n_heads, seq]
        sin_n = torch.sin(n * phases_f).mean(dim=-1)
        # Magnitude: |Z_n| = sqrt(cos_n^2 + sin_n^2). Bounded in [0, 1].
        mag_n = torch.sqrt(cos_n ** 2 + sin_n ** 2 + 1e-8)
        features.extend([cos_n, sin_n, mag_n])

    # Stack along a new last dimension: [batch, n_heads, seq, max_n * 3].
    return torch.stack(features, dim=-1).to(phases.dtype)
