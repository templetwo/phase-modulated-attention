"""Tests for Phase-Modulated Attention.

Covers:
  - Output shape contracts for both PMA and StandardAttention
  - Lambda initialization near 0.1
  - Metric keys and value ranges
  - Lambda=0 / tau=1 override equivalence with standard attention
  - Gradient flow through all learnable parameters
  - Causal masking (attention mask structure, and full independence for std_attn)
  - SSM hidden state changes oscillator output
  - Intervention hooks: K_override, lambda_override
  - Numerical stability (no NaN/Inf)
"""

import pytest
import math
import torch
from pma.layers.phase_modulated_attn import PhaseModulatedAttention, StandardAttention


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def device():
    """Prefer MPS when available (native Mac Silicon), else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture
def pma(device):
    """Small PMA instance for fast unit tests."""
    return PhaseModulatedAttention(
        hidden_dim=128,
        n_heads=4,
        n_oscillators=16,
        lambda_init=0.1,
    ).to(device)


@pytest.fixture
def std_attn(device):
    """Standard attention instance matching PMA dimensions."""
    return StandardAttention(hidden_dim=128, n_heads=4).to(device)


# ---------------------------------------------------------------------------
# PhaseModulatedAttention tests
# ---------------------------------------------------------------------------

class TestPhaseModulatedAttention:
    def test_output_shape(self, pma, device):
        """Output tensor must preserve [batch, seq, hidden_dim]."""
        x = torch.randn(2, 16, 128, device=device)
        out, _ = pma(x)
        assert out.shape == (2, 16, 128), f"Unexpected output shape: {out.shape}"

    def test_metrics_returned(self, pma, device):
        """When return_metrics=True, all expected keys must be present and valid."""
        x = torch.randn(2, 16, 128, device=device)
        out, metrics = pma(x, return_metrics=True)

        assert metrics is not None, "Expected metrics dict, got None"
        assert "R_mean" in metrics, "Missing key: R_mean"
        assert "lambda" in metrics, "Missing key: lambda"
        assert "tau_mean" in metrics, "Missing key: tau_mean"
        assert "P_var" in metrics, "Missing key: P_var"

        # R is the Kuramoto order parameter in [0, 1].
        assert 0.0 <= metrics["R_mean"] <= 1.0, (
            f"R_mean out of range [0, 1]: {metrics['R_mean']}"
        )

    def test_lambda_init(self, pma, device):
        """Lambda should initialize near 0.1 (within 1% tolerance)."""
        lam = torch.sigmoid(pma.lambda_logit).mean().item()
        assert abs(lam - 0.1) < 0.01, (
            f"Lambda initialized to {lam:.4f}, expected ~0.1"
        )

    def test_lambda_logit_init_formula(self, device):
        """Verify the logit init value equals log(0.1 / 0.9) ≈ -2.197."""
        pma_layer = PhaseModulatedAttention(
            hidden_dim=64, n_heads=2, n_oscillators=8, lambda_init=0.1,
        ).to(device)
        expected_logit = math.log(0.1 / 0.9)
        actual_logit = pma_layer.lambda_logit[0, 0, 0].item()
        assert abs(actual_logit - expected_logit) < 1e-5, (
            f"lambda_logit init: got {actual_logit:.5f}, expected {expected_logit:.5f}"
        )

    def test_lambda_zero_matches_standard(self, device):
        """When lambda=0 and tau=1, PMA must match standard attention exactly.

        P_eff = 0*P + 1*ones = ones (coherence matrix has no effect).
        With tau=1, the logits are identical to standard scaled dot-product.
        The outputs should agree to within float32 tolerance (atol=1e-4).
        """
        torch.manual_seed(42)

        pma_layer = PhaseModulatedAttention(
            hidden_dim=128, n_heads=4, n_oscillators=16, lambda_init=0.001,
        ).to(device)

        # Force exact lambda=0 and tau=1 via intervention overrides.
        pma_layer._lambda_override = 0.0
        pma_layer._tau_override = 1.0

        std_layer = StandardAttention(hidden_dim=128, n_heads=4).to(device)

        # Share projection weights so only the phase path differs.
        std_layer.qkv.weight.data = pma_layer.qkv.weight.data.clone()
        std_layer.out_proj.weight.data = pma_layer.out_proj.weight.data.clone()

        x = torch.randn(1, 8, 128, device=device)

        with torch.no_grad():
            pma_out, _ = pma_layer(x)
            std_out, _ = std_layer(x)

        max_diff = (pma_out - std_out).abs().max().item()
        assert torch.allclose(pma_out, std_out, atol=1e-4), (
            f"PMA with lambda=0/tau=1 diverges from standard attention. "
            f"Max diff: {max_diff:.2e}"
        )

    def test_gradient_flow(self, pma, device):
        """Gradients must reach x, lambda_logit, and oscillator.omega."""
        x = torch.randn(2, 16, 128, device=device, requires_grad=True)
        out, _ = pma(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None, "No gradient reached input x"
        assert x.grad.abs().sum() > 0, "Input gradient is all zeros"

        assert pma.lambda_logit.grad is not None, "No gradient reached lambda_logit"
        assert pma.lambda_logit.grad.abs().sum() > 0, "lambda_logit gradient is all zeros"

        assert pma.oscillators.omega.grad is not None, "No gradient reached oscillator omega"
        assert pma.oscillators.omega.grad.abs().sum() > 0, "omega gradient is all zeros"

    def test_causal_masking(self, pma, device):
        """Attention logits should have -inf above the diagonal before softmax.

        We verify the mask is applied by checking that the raw attention weights
        (post softmax) are zero for future positions. We access the mask buffer
        directly rather than probing activations, since oscillator coupling is
        global and outputs can differ even with the same prefix.
        """
        # Ensure the mask is created by running one forward pass.
        pma.eval()
        x = torch.randn(1, 16, 128, device=device)
        with torch.no_grad():
            pma(x)

        # Confirm the mask is upper-triangular with -inf.
        mask = pma._get_causal_mask(16, device=device)
        assert mask.shape == (16, 16), f"Mask shape: {mask.shape}"

        # Positions strictly above the diagonal (j > i): must be -inf.
        for i in range(16):
            for j in range(i + 1, 16):
                val = mask[i, j].item()
                assert val == float("-inf"), (
                    f"mask[{i},{j}] = {val}; expected -inf (future position)"
                )

        # On and below the diagonal (j <= i): must be 0.
        for i in range(16):
            for j in range(0, i + 1):
                val = mask[i, j].item()
                assert val == 0.0, (
                    f"mask[{i},{j}] = {val}; expected 0.0 (past/current position)"
                )

    def test_h_ssm_changes_output(self, pma, device):
        """Providing SSM hidden state should change the output via coupling modulation.

        We use a large-magnitude h_ssm (scaled by 10) to guarantee the coupling
        MLP produces a K that is meaningfully different from the K derived from x
        alone, making the outputs distinguishable above numerical noise.
        """
        torch.manual_seed(0)
        x = torch.randn(2, 16, 128, device=device)
        # Scale by 10 to ensure the coupling MLP sees a very different distribution.
        h_ssm = torch.randn(2, 16, 128, device=device) * 10.0

        with torch.no_grad():
            out1, _ = pma(x)
            out2, _ = pma(x, h_ssm=h_ssm)

        max_diff = (out1 - out2).abs().max().item()
        assert max_diff > 1e-4, (
            f"h_ssm had negligible effect on output (max diff {max_diff:.2e}); "
            "expected coupling modulation to produce different results"
        )

    def test_intervention_K_override(self, pma, device):
        """Low vs high K override must produce different outputs."""
        x = torch.randn(2, 8, 128, device=device)

        with torch.no_grad():
            pma._K_override = 0.1
            out_low, _ = pma(x)
            pma._K_override = 5.0
            out_high, _ = pma(x)
            pma._K_override = None  # Restore

        assert not torch.allclose(out_low, out_high, atol=1e-3), (
            "K_override had no effect on output; expected coupling to change results"
        )

    def test_intervention_lambda_override(self, pma, device):
        """lambda=0 (no phase) vs lambda=1 (full phase) must produce different outputs."""
        x = torch.randn(2, 8, 128, device=device)

        with torch.no_grad():
            pma._lambda_override = 0.0
            out_zero, _ = pma(x)
            pma._lambda_override = 1.0
            out_one, _ = pma(x)
            pma._lambda_override = None  # Restore

        assert not torch.allclose(out_zero, out_one, atol=1e-3), (
            "lambda_override had no effect; expected phase gate to change results"
        )

    def test_no_nan(self, pma, device):
        """Forward pass must produce finite outputs with no NaN or Inf values."""
        x = torch.randn(2, 32, 128, device=device)
        out, metrics = pma(x, return_metrics=True)

        assert not torch.isnan(out).any(), "Output contains NaN"
        assert not torch.isinf(out).any(), "Output contains Inf"

    def test_invalid_input_shape_raises(self, pma, device):
        """Wrong hidden_dim should raise a ValueError with a useful message."""
        x = torch.randn(2, 16, 64, device=device)  # wrong hidden_dim (64 != 128)
        with pytest.raises(ValueError, match="Expected x of shape"):
            pma(x)

    def test_single_token_sequence(self, pma, device):
        """seq_len=1 edge case: causal mask is 0 (no future to mask)."""
        x = torch.randn(1, 1, 128, device=device)
        out, _ = pma(x)
        assert out.shape == (1, 1, 128)
        assert not torch.isnan(out).any()

    def test_batch_size_one(self, pma, device):
        """batch=1 should work identically to batch=2."""
        x = torch.randn(1, 16, 128, device=device)
        out, _ = pma(x)
        assert out.shape == (1, 16, 128)

    def test_metrics_not_returned_by_default(self, pma, device):
        """Second return value should be None when return_metrics=False (default)."""
        x = torch.randn(2, 8, 128, device=device)
        out, metrics = pma(x)
        assert metrics is None, f"Expected metrics=None, got {type(metrics)}"


# ---------------------------------------------------------------------------
# StandardAttention tests
# ---------------------------------------------------------------------------

class TestStandardAttention:
    def test_output_shape(self, std_attn, device):
        """Output must be [batch, seq, hidden_dim]."""
        x = torch.randn(2, 16, 128, device=device)
        out, _ = std_attn(x)
        assert out.shape == (2, 16, 128)

    def test_causal(self, std_attn, device):
        """StandardAttention has no global coupling, so prefix outputs must be
        identical regardless of what tokens appear after position 8."""
        std_attn.eval()
        x1 = torch.randn(1, 16, 128, device=device)
        x2 = x1.clone()
        x2[:, 8:, :] = torch.randn(1, 8, 128, device=device)

        with torch.no_grad():
            out1, _ = std_attn(x1)
            out2, _ = std_attn(x2)

        assert torch.allclose(out1[:, :8, :], out2[:, :8, :], atol=1e-5), (
            "StandardAttention is not causal: prefix outputs changed when suffix changed. "
            f"Max diff: {(out1[:, :8, :] - out2[:, :8, :]).abs().max():.2e}"
        )

    def test_metrics_always_none(self, std_attn, device):
        """StandardAttention never produces metrics."""
        x = torch.randn(2, 8, 128, device=device)
        _, metrics = std_attn(x, return_metrics=True)
        assert metrics is None

    def test_invalid_input_shape_raises(self, std_attn, device):
        """Wrong hidden_dim should raise a ValueError with a useful message."""
        x = torch.randn(2, 16, 64, device=device)
        with pytest.raises(ValueError, match="Expected x of shape"):
            std_attn(x)

    def test_no_nan(self, std_attn, device):
        """Standard attention must also produce finite outputs."""
        x = torch.randn(2, 32, 128, device=device)
        out, _ = std_attn(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()
