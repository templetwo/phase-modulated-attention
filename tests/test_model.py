"""Tests for the full PMA language model."""

import pytest
import torch
from pma.config import PMAConfig
from pma.model import PhaseModulatedAttentionLM


def _small_config(**overrides):
    """Tiny config for fast testing."""
    defaults = dict(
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
    defaults.update(overrides)
    return PMAConfig(**defaults)


@pytest.fixture
def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture
def model(device):
    config = _small_config()
    m = PhaseModulatedAttentionLM(config).to(device)
    return m


class TestModel:
    def test_output_shape(self, model, device):
        x = torch.randint(0, 256, (2, 16), device=device)
        logits, _ = model(x)
        assert logits.shape == (2, 16, 256)

    def test_metrics_returned(self, model, device):
        x = torch.randint(0, 256, (2, 16), device=device)
        logits, metrics = model(x, return_metrics=True)

        assert metrics is not None
        assert "R_mean" in metrics
        assert "R_per_layer" in metrics
        assert "lambda_per_layer" in metrics
        assert len(metrics["R_per_layer"]) == 2  # n_pma_layers

    def test_gradient_flow(self, model, device):
        x = torch.randint(0, 256, (2, 16), device=device)
        logits, _ = model(x)
        loss = logits.sum()
        loss.backward()

        # Check gradients flow to embeddings
        assert model.embed.weight.grad is not None
        # Check gradients flow to oscillators
        for block in model.pma_blocks:
            assert block.attn.oscillators.omega.grad is not None
            assert block.attn.lambda_logit.grad is not None

    def test_cross_entropy_loss(self, model, device):
        """Verify we can compute and backprop CE loss."""
        x = torch.randint(0, 256, (2, 16), device=device)
        logits, _ = model(x)

        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = x[:, 1:].contiguous()

        import torch.nn.functional as F
        loss = F.cross_entropy(
            shift_logits.view(-1, 256),
            shift_labels.view(-1),
        )

        assert loss.item() > 0
        loss.backward()

    def test_param_count(self, model):
        count = model.count_parameters()
        assert count > 0
        # Small model should be well under 1M params
        assert count < 5_000_000

    def test_generate(self, model, device):
        prompt = torch.randint(0, 256, (1, 4), device=device)
        generated, R_trajectory = model.generate(
            prompt, max_new_tokens=10, temperature=0.7
        )

        assert generated.shape[0] == 1
        assert generated.shape[1] == 14  # 4 prompt + 10 new
        assert len(R_trajectory) == 10

    def test_no_nan(self, model, device):
        x = torch.randint(0, 256, (2, 32), device=device)
        logits, metrics = model(x, return_metrics=True)

        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_weight_tying(self, model):
        """Embedding and LM head should share weights."""
        assert model.embed.weight is model.lm_head.weight

    def test_different_configs(self, device):
        """Different configs should create models with different param counts."""
        small = PhaseModulatedAttentionLM(_small_config()).to(device)
        bigger = PhaseModulatedAttentionLM(
            _small_config(hidden_dim=128, n_ssm_layers=4)
        ).to(device)

        assert bigger.count_parameters() > small.count_parameters()
