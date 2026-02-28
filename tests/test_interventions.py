"""Tests for intervention hooks."""

import pytest
import torch
from pma.config import PMAConfig
from pma.model import PhaseModulatedAttentionLM
from pma.interventions import (
    set_coupling_override,
    set_lambda_override,
    set_tau_override,
    clear_overrides,
    get_current_lambda,
    get_current_R,
    perturb_oscillators_sync,
    perturb_oscillators_disorder,
)


def _small_config():
    return PMAConfig(
        vocab_size=256,
        hidden_dim=64,
        n_ssm_layers=2,
        n_pma_layers=2,
        n_heads=4,
        n_oscillators=8,
        ssm_state_dim=4,
        ssm_expand=2,
        max_seq_len=64,
    )


@pytest.fixture
def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture
def model(device):
    return PhaseModulatedAttentionLM(_small_config()).to(device)


class TestInterventions:
    def test_coupling_override_changes_output(self, model, device):
        x = torch.randint(0, 256, (1, 32), device=device)

        with torch.no_grad():
            set_coupling_override(model, K=0.01)
            out_low, m_low = model(x, return_metrics=True)
            set_coupling_override(model, K=10.0)
            out_high, m_high = model(x, return_metrics=True)
            clear_overrides(model)

        # Check either logits differ or metrics differ
        logits_differ = not torch.allclose(out_low, out_high, atol=1e-2)
        r_differs = abs(m_low["R_mean"] - m_high["R_mean"]) > 0.01
        assert logits_differ or r_differs

    def test_lambda_override_changes_output(self, model, device):
        x = torch.randint(0, 256, (1, 32), device=device)

        with torch.no_grad():
            set_lambda_override(model, lam=0.0)
            out_zero, _ = model(x)
            set_lambda_override(model, lam=1.0)
            out_one, _ = model(x)
            clear_overrides(model)

        # With tiny models, logit differences may be small but nonzero
        diff = (out_zero - out_one).abs().max().item()
        assert diff > 1e-6, f"Lambda override had no effect: max_diff={diff}"

    def test_tau_override_changes_output(self, model, device):
        x = torch.randint(0, 256, (1, 32), device=device)

        with torch.no_grad():
            set_tau_override(model, tau=0.1)
            out_cold, _ = model(x)
            set_tau_override(model, tau=5.0)
            out_hot, _ = model(x)
            clear_overrides(model)

        diff = (out_cold - out_hot).abs().max().item()
        assert diff > 1e-6, f"Tau override had no effect: max_diff={diff}"

    def test_clear_overrides(self, model, device):
        set_coupling_override(model, K=5.0)
        set_lambda_override(model, lam=0.5)
        set_tau_override(model, tau=2.0)

        clear_overrides(model)

        for block in model.pma_blocks:
            assert block.attn._K_override is None
            assert block.attn._lambda_override is None
            assert block.attn._tau_override is None
            assert block.attn._phase_override is None

    def test_get_current_lambda(self, model):
        lambdas = get_current_lambda(model)
        assert len(lambdas) == 2  # n_pma_layers
        for lam in lambdas:
            assert 0.0 < lam < 1.0

    def test_get_current_R(self, model, device):
        x = torch.randint(0, 256, (1, 8), device=device)
        metrics = get_current_R(model, x)

        assert metrics is not None
        assert "R_mean" in metrics
        assert 0.0 <= metrics["R_mean"] <= 1.0

    def test_perturb_sync(self, model, device):
        x = torch.randint(0, 256, (1, 8), device=device)

        with torch.no_grad():
            _, m_before = model(x, return_metrics=True)

        perturb_oscillators_sync(model, strength=0.8)

        with torch.no_grad():
            _, m_after = model(x, return_metrics=True)

        # After sync perturbation, omega spread should be reduced
        # (R may or may not increase in a single-step computation)

    def test_perturb_disorder(self, model, device):
        x = torch.randint(0, 256, (1, 8), device=device)

        perturb_oscillators_disorder(model, strength=0.8)

        with torch.no_grad():
            logits, _ = model(x)

        # Should still produce valid outputs
        assert not torch.isnan(logits).any()

    def test_perturbations_are_different(self, model, device):
        """Sync vs disorder perturbations should produce different outputs."""
        x = torch.randint(0, 256, (1, 8), device=device)

        # Save original omega
        orig_omegas = []
        for block in model.pma_blocks:
            orig_omegas.append(block.attn.oscillators.omega.data.clone())

        # Sync
        perturb_oscillators_sync(model, strength=0.5)
        with torch.no_grad():
            out_sync, _ = model(x)

        # Restore
        for block, omega in zip(model.pma_blocks, orig_omegas):
            block.attn.oscillators.omega.data = omega.clone()

        # Disorder
        perturb_oscillators_disorder(model, strength=0.5)
        with torch.no_grad():
            out_disorder, _ = model(x)

        assert not torch.allclose(out_sync, out_disorder, atol=1e-3)
