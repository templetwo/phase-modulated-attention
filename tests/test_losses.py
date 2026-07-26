"""CPU tests for dense and chunked PMA training-loss equivalence."""

import pytest
import torch
import torch.nn.functional as F

from pma.config import PMAConfig
from pma.model import PhaseModulatedAttentionLM
from training.losses import chunked_pma_loss, pma_loss


RTOL = 1e-5
ATOL = 1e-6


def _loss_pair(
    batch: int,
    seq: int,
    chunk_size: int,
    entropy_weight: float,
    *,
    seed: int = 1234,
    targets: torch.Tensor | None = None,
):
    """Build identical dense/chunked graphs with independent leaf tensors."""
    generator = torch.Generator().manual_seed(seed)
    hidden_base = torch.randn(batch, seq, 7, generator=generator)
    weight_base = torch.randn(11, 7, generator=generator)
    if targets is None:
        targets = torch.randint(0, 11, (batch, seq), generator=generator)

    hidden_dense = hidden_base.clone().requires_grad_()
    weight_dense = weight_base.clone().requires_grad_()
    hidden_chunked = hidden_base.clone().requires_grad_()
    weight_chunked = weight_base.clone().requires_grad_()

    dense = pma_loss(
        F.linear(hidden_dense, weight_dense),
        targets,
        entropy_weight=entropy_weight,
    )
    chunked = chunked_pma_loss(
        hidden_chunked,
        weight_chunked,
        targets,
        chunk_size=chunk_size,
        entropy_weight=entropy_weight,
    )
    return (
        dense,
        chunked,
        (hidden_dense, weight_dense),
        (hidden_chunked, weight_chunked),
    )


def _assert_component_and_gradients_close(
    dense,
    chunked,
    dense_inputs,
    chunked_inputs,
    component: int,
):
    torch.testing.assert_close(
        chunked[component], dense[component], rtol=RTOL, atol=ATOL
    )
    dense_grads = torch.autograd.grad(
        dense[component], dense_inputs, retain_graph=True
    )
    chunked_grads = torch.autograd.grad(
        chunked[component], chunked_inputs, retain_graph=True
    )
    for chunked_grad, dense_grad in zip(chunked_grads, dense_grads):
        torch.testing.assert_close(
            chunked_grad, dense_grad, rtol=RTOL, atol=ATOL
        )


@pytest.mark.parametrize(
    ("batch", "seq", "chunk_size"),
    [
        pytest.param(2, 5, 128, id="chunk-larger-than-token-count"),
        pytest.param(3, 4, 5, id="chunk-does-not-divide-token-count"),
        pytest.param(2, 3, 1, id="one-token-chunks"),
    ],
)
def test_positive_weight_components_and_gradients_are_equivalent(
    batch, seq, chunk_size
):
    """CE, diversity, total, and both hidden/weight gradients must match."""
    dense, chunked, dense_inputs, chunked_inputs = _loss_pair(
        batch, seq, chunk_size, entropy_weight=0.2
    )

    for component in range(3):  # total, CE, entropy diversity
        _assert_component_and_gradients_close(
            dense, chunked, dense_inputs, chunked_inputs, component
        )


def test_zero_entropy_weight_preserves_optimized_loss_but_not_div_return():
    """The optimization result matches, but the logged diversity contract does not."""
    dense, chunked, dense_inputs, chunked_inputs = _loss_pair(
        batch=2, seq=4, chunk_size=3, entropy_weight=0.0
    )

    for component in (0, 1):  # total and CE
        _assert_component_and_gradients_close(
            dense, chunked, dense_inputs, chunked_inputs, component
        )

    assert dense[2].requires_grad
    assert dense[2].abs() > 0
    assert not chunked[2].requires_grad
    torch.testing.assert_close(chunked[2], torch.tensor(0.0))


def test_seq_len_one_has_shared_nan_when_entropy_is_enabled():
    """Both implementations share the unbiased-variance failure at T=1."""
    with pytest.warns(UserWarning, match="degrees of freedom"):
        dense, chunked, dense_inputs, chunked_inputs = _loss_pair(
            batch=2, seq=1, chunk_size=4, entropy_weight=0.2
        )

    torch.testing.assert_close(chunked[1], dense[1], rtol=RTOL, atol=ATOL)
    assert torch.isnan(dense[0]) and torch.isnan(chunked[0])
    assert torch.isnan(dense[2]) and torch.isnan(chunked[2])

    dense_ce_grads = torch.autograd.grad(dense[1], dense_inputs, retain_graph=True)
    chunked_ce_grads = torch.autograd.grad(
        chunked[1], chunked_inputs, retain_graph=True
    )
    for chunked_grad, dense_grad in zip(chunked_ce_grads, dense_ce_grads):
        torch.testing.assert_close(
            chunked_grad, dense_grad, rtol=RTOL, atol=ATOL
        )

    dense_total_grads = torch.autograd.grad(
        dense[0], dense_inputs, retain_graph=True
    )
    chunked_total_grads = torch.autograd.grad(
        chunked[0], chunked_inputs, retain_graph=True
    )
    for chunked_grad, dense_grad in zip(chunked_total_grads, dense_total_grads):
        assert torch.isnan(dense_grad).any()
        torch.testing.assert_close(
            chunked_grad,
            dense_grad,
            rtol=RTOL,
            atol=ATOL,
            equal_nan=True,
        )


def test_seq_len_one_and_zero_weight_materially_diverge():
    """Skipping entropy makes chunked total finite while dense total stays NaN."""
    with pytest.warns(UserWarning, match="degrees of freedom"):
        dense, chunked, dense_inputs, chunked_inputs = _loss_pair(
            batch=2, seq=1, chunk_size=4, entropy_weight=0.0
        )

    assert torch.isnan(dense[0]) and torch.isnan(dense[2])
    assert torch.isfinite(chunked[0]) and torch.isfinite(chunked[1])
    torch.testing.assert_close(chunked[0], chunked[1], rtol=0, atol=0)
    torch.testing.assert_close(chunked[2], torch.tensor(0.0), rtol=0, atol=0)

    dense_grads = torch.autograd.grad(dense[0], dense_inputs)
    chunked_grads = torch.autograd.grad(chunked[0], chunked_inputs)
    assert any(torch.isnan(grad).any() for grad in dense_grads)
    assert all(torch.isfinite(grad).all() for grad in chunked_grads)


def test_ignored_targets_use_the_valid_count_denominator():
    """Masked labels must scale CE by valid targets, not B*T.

    Regression test. The chunked path previously summed CE over valid targets
    but divided by B*T, silently under-scaling loss AND gradients by
    (valid / B*T) for any padded or masked batch. Found by audit 2026-07-25;
    see EQUIVALENCE.md.
    """
    targets = torch.tensor([[1, 2, -100, 3], [4, 5, 6, 7]])
    dense, chunked, dense_inputs, chunked_inputs = _loss_pair(
        batch=2,
        seq=4,
        chunk_size=3,
        entropy_weight=0.2,
        targets=targets,
    )

    torch.testing.assert_close(chunked[1], dense[1], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(chunked[2], dense[2], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(chunked[0], dense[0], rtol=RTOL, atol=ATOL)

    dense_grads = torch.autograd.grad(dense[0], dense_inputs)
    chunked_grads = torch.autograd.grad(chunked[0], chunked_inputs)
    for chunked_grad, dense_grad in zip(chunked_grads, dense_grads):
        torch.testing.assert_close(chunked_grad, dense_grad, rtol=RTOL, atol=ATOL)


def test_all_ignored_targets_match_dense_nan():
    """With no valid labels both paths are NaN (0/0), rather than chunked reading 0."""
    targets = torch.full((2, 4), -100)
    dense, chunked, _, _ = _loss_pair(
        batch=2,
        seq=4,
        chunk_size=3,
        entropy_weight=0.2,
        targets=targets,
    )

    assert torch.isnan(dense[1]) and torch.isnan(dense[0])
    assert torch.isnan(chunked[1]) and torch.isnan(chunked[0])
    torch.testing.assert_close(chunked[2], dense[2], rtol=RTOL, atol=ATOL)


def test_negative_entropy_weight_is_treated_as_disabled_only_when_chunked():
    """The public float argument has no nonnegative check, so this is a divergence."""
    dense, chunked, dense_inputs, chunked_inputs = _loss_pair(
        batch=2, seq=4, chunk_size=3, entropy_weight=-0.2
    )

    torch.testing.assert_close(chunked[1], dense[1], rtol=RTOL, atol=ATOL)
    assert dense[2].abs() > 0
    torch.testing.assert_close(chunked[2], torch.tensor(0.0), rtol=0, atol=0)
    assert not torch.allclose(chunked[0], dense[0], rtol=RTOL, atol=ATOL)

    dense_grads = torch.autograd.grad(dense[0], dense_inputs)
    chunked_grads = torch.autograd.grad(chunked[0], chunked_inputs)
    assert any(
        not torch.allclose(chunked_grad, dense_grad, rtol=RTOL, atol=ATOL)
        for chunked_grad, dense_grad in zip(chunked_grads, dense_grads)
    )


def test_f_linear_matches_real_weight_tied_biasless_lm_head():
    """Prove the chunked head application and gradients match the real model head."""
    torch.manual_seed(7)
    model = PhaseModulatedAttentionLM(
        PMAConfig(
            vocab_size=19,
            hidden_dim=8,
            n_ssm_layers=0,
            n_pma_layers=0,
            n_heads=2,
            n_oscillators=4,
            ssm_state_dim=4,
            ssm_expand=1,
            max_seq_len=5,
            tie_weights=True,
        )
    ).cpu()
    input_ids = torch.randint(0, 19, (2, 5))
    targets = torch.randint(0, 19, (2, 5))

    hidden, _ = model(input_ids, return_hidden=True)
    module_logits = model.lm_head(hidden)
    linear_logits = F.linear(hidden, model.lm_head.weight)

    assert model.lm_head.bias is None
    assert model.lm_head.weight is model.embed.weight
    torch.testing.assert_close(linear_logits, module_logits, rtol=0, atol=0)

    dense = pma_loss(module_logits, targets, entropy_weight=0.2)
    chunked = chunked_pma_loss(
        hidden,
        model.lm_head.weight,
        targets,
        chunk_size=3,
        entropy_weight=0.2,
    )
    for component in range(3):
        torch.testing.assert_close(
            chunked[component], dense[component], rtol=RTOL, atol=ATOL
        )
        dense_grads = torch.autograd.grad(
            dense[component], (hidden, model.lm_head.weight), retain_graph=True
        )
        chunked_grads = torch.autograd.grad(
            chunked[component],
            (hidden, model.lm_head.weight),
            retain_graph=True,
        )
        for chunked_grad, dense_grad in zip(chunked_grads, dense_grads):
            torch.testing.assert_close(
                chunked_grad, dense_grad, rtol=RTOL, atol=ATOL
            )
