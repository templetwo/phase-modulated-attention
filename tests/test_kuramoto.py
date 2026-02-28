"""Tests for Kuramoto oscillator bank.

Coverage:
  - Output tensor shapes for all four fields (P, R, tau, phases)
  - Mathematical invariants: R in [0,1], P in [-1,1], P symmetric, P diagonal = 1
  - tau positivity
  - Behavioral contracts: K_override changes R, h_ssm modulates coupling
  - Gradient flow through the full computation graph
  - compute_multiscale_R shapes and magnitude bounds

Hardware: tests run on MPS when available, otherwise CPU.
"""

import pytest
import torch

from pma.layers.kuramoto import KuramotoOscillatorBank, compute_multiscale_R


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def device() -> torch.device:
    """Return MPS device if available, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture
def oscillator(device: torch.device) -> KuramotoOscillatorBank:
    """Small oscillator bank for fast unit tests."""
    osc = KuramotoOscillatorBank(
        hidden_dim=256,
        n_heads=4,
        n_oscillators=32,
        base_coupling=2.0,
        tau_base=1.0,
        tau_alpha=0.5,
        tau_beta=0.3,
    ).to(device)
    return osc


# ---------------------------------------------------------------------------
# KuramotoOscillatorBank tests
# ---------------------------------------------------------------------------


class TestKuramotoOscillatorBank:
    """Tests for KuramotoOscillatorBank shape, invariants, and behavior."""

    def test_output_shapes(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """All four output tensors must have the documented shapes."""
        batch, seq, hidden = 2, 16, 256
        h = torch.randn(batch, seq, hidden, device=device)

        out = oscillator(h)

        assert out.P.shape == (batch, 4, seq, seq), (
            f"P shape mismatch: expected ({batch}, 4, {seq}, {seq}), got {out.P.shape}"
        )
        assert out.R.shape == (batch, 4, seq), (
            f"R shape mismatch: expected ({batch}, 4, {seq}), got {out.R.shape}"
        )
        assert out.tau.shape == (batch, 4, 1, 1), (
            f"tau shape mismatch: expected ({batch}, 4, 1, 1), got {out.tau.shape}"
        )
        assert out.phases.shape == (batch, 4, seq, 32), (
            f"phases shape mismatch: expected ({batch}, 4, {seq}, 32), got {out.phases.shape}"
        )

    def test_R_in_valid_range(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """Order parameter R must lie in [0, 1].

        R = |Z| = |(1/N) sum exp(i theta)| where each exp has magnitude 1,
        so the magnitude of the mean cannot exceed 1 (triangle inequality)
        and cannot be negative (it is a magnitude).
        """
        h = torch.randn(2, 16, 256, device=device)
        out = oscillator(h)

        assert out.R.min() >= 0.0, f"R underflow: min = {out.R.min():.6f}"
        assert out.R.max() <= 1.0 + 1e-6, f"R overflow: max = {out.R.max():.6f}"

    def test_P_symmetry(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """Phase coherence matrix must be symmetric.

        P[b,h,i,j] = cos(phi_i - phi_j) = cos(phi_j - phi_i) = P[b,h,j,i].
        """
        h = torch.randn(2, 16, 256, device=device)
        out = oscillator(h)

        P_T = out.P.transpose(-2, -1)
        assert torch.allclose(out.P, P_T, atol=1e-5), (
            f"P not symmetric: max asymmetry = {(out.P - P_T).abs().max():.2e}"
        )

    def test_P_diagonal_ones(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """P[b,h,i,i] must equal 1 for all b, h, i.

        cos(phi_i - phi_i) = cos(0) = 1.
        """
        h = torch.randn(2, 16, 256, device=device)
        out = oscillator(h)

        diag = torch.diagonal(out.P, dim1=-2, dim2=-1)  # [batch, n_heads, seq]
        ones = torch.ones_like(diag)
        assert torch.allclose(diag, ones, atol=1e-5), (
            f"P diagonal not all ones: max deviation = {(diag - ones).abs().max():.2e}"
        )

    def test_P_in_valid_range(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """P values must be in [-1, 1] (cosine range)."""
        h = torch.randn(2, 16, 256, device=device)
        out = oscillator(h)

        assert out.P.min() >= -1.0 - 1e-6, (
            f"P underflow: min = {out.P.min():.6f}"
        )
        assert out.P.max() <= 1.0 + 1e-6, (
            f"P overflow: max = {out.P.max():.6f}"
        )

    def test_tau_positive(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """Temperature tau must be strictly positive for valid softmax scaling."""
        h = torch.randn(2, 16, 256, device=device)
        out = oscillator(h)

        assert out.tau.min() > 0.0, (
            f"tau not positive: min = {out.tau.min():.6f}"
        )

    def test_K_override(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """Different K_override values must produce different R values.

        K_override bypasses the learned coupling MLP, so two distinct values
        must produce different coupling effects and thus different phase
        trajectories.
        """
        h = torch.randn(2, 16, 256, device=device)

        out_low = oscillator(h, K_override=0.1)
        out_high = oscillator(h, K_override=5.0)

        # The coupling update is K * (sin(mean_field) * cos(theta) - ...),
        # so different K yields different theta_f and different R.
        assert not torch.allclose(out_low.R, out_high.R, atol=1e-3), (
            "K_override=0.1 and K_override=5.0 produced identical R values; "
            "coupling modulation is not reaching the phase update."
        )

    def test_h_ssm_input(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """Supplying h_ssm must change the coupling compared to using h alone.

        When h_ssm is provided, the coupling MLP processes h_ssm.mean(dim=1)
        instead of h.mean(dim=1). A random h_ssm should produce a different
        K and therefore different R.
        """
        h = torch.randn(2, 16, 256, device=device)
        h_ssm = torch.randn(2, 16, 256, device=device)

        out_self = oscillator(h)
        out_ssm = oscillator(h, h_ssm=h_ssm)

        assert not torch.allclose(out_self.R, out_ssm.R, atol=1e-3), (
            "h_ssm input had no effect on R; coupling MLP may not be "
            "routing h_ssm correctly."
        )

    def test_gradient_flow(
        self, oscillator: KuramotoOscillatorBank, device: torch.device
    ) -> None:
        """Gradients must flow back through P and R to h and all parameters.

        This confirms the full computation graph is differentiable: the phase
        arithmetic, coupling update, and all learned projections are connected.
        """
        h = torch.randn(2, 16, 256, device=device, requires_grad=True)
        out = oscillator(h)

        loss = out.P.sum() + out.R.sum()
        loss.backward()

        assert h.grad is not None, "No gradient reached input h."
        assert h.grad.abs().sum() > 0, "h.grad is all zeros — gradient vanished."
        assert oscillator.omega.grad is not None, (
            "No gradient reached omega (natural frequencies)."
        )


# ---------------------------------------------------------------------------
# compute_multiscale_R tests
# ---------------------------------------------------------------------------


class TestMultiscaleR:
    """Tests for the compute_multiscale_R utility function."""

    def test_output_shape(self, device: torch.device) -> None:
        """Output must have shape [batch, n_heads, seq, max_n * 3].

        Three features per harmonic: cos, sin, magnitude.
        """
        phases = torch.randn(2, 4, 16, 32, device=device)
        features = compute_multiscale_R(phases, max_n=8)

        expected = (2, 4, 16, 8 * 3)
        assert features.shape == expected, (
            f"Shape mismatch: expected {expected}, got {features.shape}"
        )

    def test_magnitudes_bounded(self, device: torch.device) -> None:
        """Magnitude features (every third, starting at index 2) must be in [0, 1].

        |Z_n| = |(1/N) sum exp(i n theta)| <= 1 by triangle inequality.
        The sqrt(...+ 1e-8) epsilon means max is sqrt(1 + 1e-8) ~ 1 + 5e-9,
        well within the 1e-6 tolerance.
        """
        phases = torch.randn(2, 4, 16, 32, device=device)
        features = compute_multiscale_R(phases, max_n=4)

        for i in range(4):
            # Magnitude is the third feature in each harmonic triple.
            mag = features[:, :, :, i * 3 + 2]
            assert mag.min() >= 0.0, (
                f"Harmonic {i+1} magnitude negative: min = {mag.min():.6f}"
            )
            assert mag.max() <= 1.0 + 1e-6, (
                f"Harmonic {i+1} magnitude > 1: max = {mag.max():.6f}"
            )

    def test_dtype_preserved(self, device: torch.device) -> None:
        """Output dtype must match input dtype."""
        phases = torch.randn(2, 4, 8, 16, device=device)
        features = compute_multiscale_R(phases, max_n=4)

        assert features.dtype == phases.dtype, (
            f"dtype mismatch: input {phases.dtype}, output {features.dtype}"
        )

    def test_max_n_one(self, device: torch.device) -> None:
        """max_n=1 should produce exactly 3 features (cos_1, sin_1, mag_1)."""
        phases = torch.randn(1, 2, 8, 16, device=device)
        features = compute_multiscale_R(phases, max_n=1)

        assert features.shape[-1] == 3, (
            f"max_n=1 should give 3 features, got {features.shape[-1]}"
        )

    def test_invalid_max_n(self, device: torch.device) -> None:
        """max_n < 1 should raise a ValueError with a descriptive message."""
        phases = torch.randn(1, 2, 8, 16, device=device)

        with pytest.raises(ValueError, match="max_n must be >= 1"):
            compute_multiscale_R(phases, max_n=0)
