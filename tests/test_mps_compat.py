"""MPS compatibility tests.

Ensures all layers work on Apple Silicon MPS backend:
- No complex numbers
- float32 for phase math
- Explicit sin/cos instead of torch.angle/torch.polar

These tests are skipped automatically on machines without MPS.
"""

import pytest
import torch


def get_device() -> torch.device:
    """Return MPS device or skip the test if MPS is not available."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    pytest.skip("MPS not available")


class TestMPSCompat:
    """Verify each layer runs end-to-end on Apple Silicon MPS."""

    def test_ssm_on_mps(self) -> None:
        """SelectiveSSM forward pass must run on MPS without NaN."""
        device = get_device()
        from pma.layers.selective_ssm import SelectiveSSM

        ssm = SelectiveSSM(hidden_dim=64, state_dim=8, expand=2).to(device)
        x = torch.randn(1, 8, 64, device=device)
        out = ssm(x)
        assert out.device.type == "mps", f"Output device: {out.device}"
        assert not torch.isnan(out).any(), "NaN in SSM output on MPS"

    def test_kuramoto_on_mps(self) -> None:
        """KuramotoOscillatorBank forward pass must run on MPS without NaN."""
        device = get_device()
        from pma.layers.kuramoto import KuramotoOscillatorBank

        osc = KuramotoOscillatorBank(
            hidden_dim=64, n_heads=4, n_oscillators=16
        ).to(device)
        h = torch.randn(1, 8, 64, device=device)
        out = osc(h)
        assert out.P.device.type == "mps", f"P device: {out.P.device}"
        assert not torch.isnan(out.P).any(), "NaN in P on MPS"
        assert not torch.isnan(out.R).any(), "NaN in R on MPS"

    def test_no_complex_numbers(self) -> None:
        """All Kuramoto parameters must be real-valued (MPS has no complex support)."""
        device = get_device()
        from pma.layers.kuramoto import KuramotoOscillatorBank

        osc = KuramotoOscillatorBank(
            hidden_dim=64, n_heads=4, n_oscillators=16
        ).to(device)

        for name, param in osc.named_parameters():
            assert not param.is_complex(), (
                f"Complex parameter found in KuramotoOscillatorBank: {name}. "
                "MPS does not support complex tensors."
            )

    def test_phase_math_float32(self) -> None:
        """Phase computations should use float32 internally.

        Output dtype must match input dtype regardless of internal precision
        promotion. The test verifies dtype round-tripping is correct.
        """
        device = get_device()
        from pma.layers.kuramoto import KuramotoOscillatorBank

        osc = KuramotoOscillatorBank(
            hidden_dim=64, n_heads=4, n_oscillators=16
        ).to(device)

        # float32 input -> float32 output
        h = torch.randn(1, 8, 64, device=device)
        out = osc(h)

        # Output dtype must match input dtype (internal float32 cast is transparent)
        assert out.R.dtype == h.dtype, (
            f"R dtype {out.R.dtype} does not match input dtype {h.dtype}. "
            "Output should be cast back to input precision."
        )

    def test_backward_on_mps(self) -> None:
        """Full backward pass through SSM + Kuramoto must succeed on MPS."""
        device = get_device()
        from pma.layers.selective_ssm import SelectiveSSM
        from pma.layers.kuramoto import KuramotoOscillatorBank

        ssm = SelectiveSSM(hidden_dim=64, state_dim=8, expand=2).to(device)
        osc = KuramotoOscillatorBank(
            hidden_dim=64, n_heads=4, n_oscillators=16
        ).to(device)

        x = torch.randn(1, 8, 64, device=device, requires_grad=True)

        ssm_out = ssm(x)
        osc_out = osc(ssm_out)

        loss = osc_out.P.sum() + osc_out.R.sum()
        loss.backward()

        assert x.grad is not None, "No gradient flowed back to x on MPS"
        assert not torch.isnan(x.grad).any(), "NaN in x.grad on MPS"

    def test_ssm_hidden_state_on_mps(self) -> None:
        """SSMWithHiddenState must run on MPS and return valid h_ssm."""
        device = get_device()
        from pma.layers.selective_ssm import SSMWithHiddenState

        ssm = SSMWithHiddenState(hidden_dim=64, state_dim=8, expand=2).to(device)
        x = torch.randn(1, 8, 64, device=device)
        out, h_ssm = ssm(x)

        assert out.device.type == "mps", f"out device: {out.device}"
        assert h_ssm.device.type == "mps", f"h_ssm device: {h_ssm.device}"
        assert not torch.isnan(out).any(), "NaN in out on MPS"
        assert not torch.isnan(h_ssm).any(), "NaN in h_ssm on MPS"
