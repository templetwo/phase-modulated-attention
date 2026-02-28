"""Tests for pure-PyTorch selective SSM.

Covers output shapes, gradient flow, causality, numerical stability,
and the hidden-state variant used for K derivation in PMA blocks.
"""

import pytest
import torch
from pma.layers.selective_ssm import SelectiveSSM, SSMWithHiddenState


@pytest.fixture
def device() -> torch.device:
    """Return MPS device if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TestSelectiveSSM:
    """Tests for the base SelectiveSSM layer."""

    def test_output_shape(self, device: torch.device) -> None:
        """Output shape must match input shape (batch, seq, hidden_dim)."""
        ssm = SelectiveSSM(hidden_dim=128, state_dim=16, expand=2).to(device)
        x = torch.randn(2, 32, 128, device=device)
        out = ssm(x)
        assert out.shape == (2, 32, 128)

    def test_gradient_flow(self, device: torch.device) -> None:
        """Gradients must flow back through the SSM to the input tensor."""
        ssm = SelectiveSSM(hidden_dim=128, state_dim=16, expand=2).to(device)
        x = torch.randn(2, 16, 128, device=device, requires_grad=True)
        out = ssm(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0

    def test_causal(self, device: torch.device) -> None:
        """SSM must be causal: modifying future tokens must not alter past outputs.

        The sequential scan processes tokens strictly left-to-right, so
        outputs at positions t < 8 must be identical regardless of what
        appears at positions t >= 8.
        """
        ssm = SelectiveSSM(hidden_dim=64, state_dim=8, expand=2).to(device)
        ssm.eval()

        x1 = torch.randn(1, 16, 64, device=device)
        x2 = x1.clone()
        x2[:, 8:, :] = torch.randn(1, 8, 64, device=device)  # Overwrite future

        with torch.no_grad():
            out1 = ssm(x1)
            out2 = ssm(x2)

        # Past outputs (t < 8) must be identical after future tokens change
        assert torch.allclose(out1[:, :8, :], out2[:, :8, :], atol=1e-5)

    def test_different_state_dims(self, device: torch.device) -> None:
        """SSM must work for a range of state dimensions."""
        for d in [4, 8, 16, 32]:
            ssm = SelectiveSSM(hidden_dim=64, state_dim=d, expand=2).to(device)
            x = torch.randn(1, 8, 64, device=device)
            out = ssm(x)
            assert out.shape == (1, 8, 64), f"Wrong shape for state_dim={d}"

    def test_no_nan(self, device: torch.device) -> None:
        """Output must be free of NaN and Inf under normal inputs."""
        ssm = SelectiveSSM(hidden_dim=128, state_dim=16, expand=2).to(device)
        x = torch.randn(2, 32, 128, device=device)
        out = ssm(x)
        assert not torch.isnan(out).any(), "NaN detected in SSM output"
        assert not torch.isinf(out).any(), "Inf detected in SSM output"

    def test_batch_size_one(self, device: torch.device) -> None:
        """SSM must handle batch size of 1 without errors."""
        ssm = SelectiveSSM(hidden_dim=64, state_dim=8, expand=2).to(device)
        x = torch.randn(1, 4, 64, device=device)
        out = ssm(x)
        assert out.shape == (1, 4, 64)

    def test_short_sequence(self, device: torch.device) -> None:
        """SSM must handle a sequence of length 1."""
        ssm = SelectiveSSM(hidden_dim=64, state_dim=8, expand=2).to(device)
        x = torch.randn(2, 1, 64, device=device)
        out = ssm(x)
        assert out.shape == (2, 1, 64)

    def test_expand_factor(self, device: torch.device) -> None:
        """Expand factor must not affect output shape."""
        for expand in [1, 2, 4]:
            ssm = SelectiveSSM(hidden_dim=64, state_dim=8, expand=expand).to(device)
            x = torch.randn(1, 8, 64, device=device)
            out = ssm(x)
            assert out.shape == (1, 8, 64), f"Wrong shape for expand={expand}"

    def test_dropout_zero_is_identity(self, device: torch.device) -> None:
        """With dropout=0, eval and train mode outputs must agree."""
        ssm = SelectiveSSM(hidden_dim=64, state_dim=8, expand=2, dropout=0.0).to(device)
        x = torch.randn(1, 8, 64, device=device)
        ssm.train()
        out_train = ssm(x)
        ssm.eval()
        out_eval = ssm(x)
        assert torch.allclose(out_train, out_eval, atol=1e-6)

    def test_parameter_count_reasonable(self, device: torch.device) -> None:
        """Parameter count should scale predictably with hidden/state dims."""
        ssm = SelectiveSSM(hidden_dim=128, state_dim=16, expand=2).to(device)
        n_params = sum(p.numel() for p in ssm.parameters())
        # Rough sanity check: should be in the tens-of-thousands range
        assert n_params > 10_000, f"Suspiciously few parameters: {n_params}"
        assert n_params < 10_000_000, f"Suspiciously many parameters: {n_params}"


class TestSSMWithHiddenState:
    """Tests for the SSMWithHiddenState variant used in K derivation."""

    def test_output_shapes(self, device: torch.device) -> None:
        """Both output tensors must have the expected shapes.

        out shape:   (batch, seq, hidden_dim)
        h_ssm shape: (batch, seq, inner_dim) where inner_dim = hidden_dim * expand
        """
        ssm = SSMWithHiddenState(hidden_dim=128, state_dim=16, expand=2).to(device)
        x = torch.randn(2, 32, 128, device=device)
        out, h_ssm = ssm(x)

        assert out.shape == (2, 32, 128), f"out shape wrong: {out.shape}"
        assert h_ssm.shape == (2, 32, 256), f"h_ssm shape wrong: {h_ssm.shape}"  # inner_dim = 128 * 2

    def test_h_ssm_gradient(self, device: torch.device) -> None:
        """Gradients must flow through h_ssm back to the input."""
        ssm = SSMWithHiddenState(hidden_dim=64, state_dim=8, expand=2).to(device)
        x = torch.randn(1, 8, 64, device=device, requires_grad=True)
        out, h_ssm = ssm(x)
        loss = h_ssm.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0

    def test_out_gradient(self, device: torch.device) -> None:
        """Gradients must also flow through the main output."""
        ssm = SSMWithHiddenState(hidden_dim=64, state_dim=8, expand=2).to(device)
        x = torch.randn(1, 8, 64, device=device, requires_grad=True)
        out, h_ssm = ssm(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0

    def test_h_ssm_no_nan(self, device: torch.device) -> None:
        """h_ssm must be free of NaN and Inf."""
        ssm = SSMWithHiddenState(hidden_dim=128, state_dim=16, expand=2).to(device)
        x = torch.randn(2, 32, 128, device=device)
        out, h_ssm = ssm(x)
        assert not torch.isnan(h_ssm).any(), "NaN in h_ssm"
        assert not torch.isinf(h_ssm).any(), "Inf in h_ssm"

    def test_h_ssm_inner_dim_varies_with_expand(self, device: torch.device) -> None:
        """inner_dim in h_ssm must track the expand factor."""
        for expand in [1, 2, 4]:
            ssm = SSMWithHiddenState(
                hidden_dim=64, state_dim=8, expand=expand
            ).to(device)
            x = torch.randn(1, 8, 64, device=device)
            out, h_ssm = ssm(x)
            expected_inner = 64 * expand
            assert h_ssm.shape == (1, 8, expected_inner), (
                f"h_ssm inner_dim wrong for expand={expand}: {h_ssm.shape}"
            )

    def test_joint_gradient(self, device: torch.device) -> None:
        """Combined loss on both outputs must produce valid gradients."""
        ssm = SSMWithHiddenState(hidden_dim=64, state_dim=8, expand=2).to(device)
        x = torch.randn(1, 8, 64, device=device, requires_grad=True)
        out, h_ssm = ssm(x)
        loss = out.sum() + h_ssm.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0
