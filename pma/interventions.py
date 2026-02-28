"""Intervention hooks for Phase-Modulated Attention.

Provides functions to override R, K, tau, lambda, and phase values
in the model for causality testing and ablation studies.

Usage:
    from pma.interventions import set_coupling_override, clear_overrides

    set_coupling_override(model, K=3.0)   # Force high coupling
    logits, metrics = model(input_ids, return_metrics=True)
    clear_overrides(model)                 # Restore natural behavior
"""

import torch
import torch.nn as nn
from typing import Optional


def set_coupling_override(model: nn.Module, K: float) -> None:
    """Override oscillator coupling strength K in all PMA blocks.

    Higher K -> more synchronization -> higher R.
    K=0 disables coupling (oscillators run independently).
    """
    for block in model.pma_blocks:
        block.attn._K_override = K


def set_lambda_override(model: nn.Module, lam: float) -> None:
    """Override phase gate lambda in all PMA blocks.

    lambda=0: standard attention (no phase modulation)
    lambda=1: full phase modulation
    """
    for block in model.pma_blocks:
        block.attn._lambda_override = lam


def set_tau_override(model: nn.Module, tau: float) -> None:
    """Override temperature tau in all PMA blocks.

    tau < 1: sharper attention (less entropy)
    tau > 1: flatter attention (more entropy)
    """
    for block in model.pma_blocks:
        block.attn._tau_override = tau


def set_phase_override(model: nn.Module, phase: torch.Tensor) -> None:
    """Override phase coherence matrix P in all PMA blocks.

    phase: [seq, seq] or [n_heads, seq, seq] coherence matrix.
    Useful for testing specific synchronization patterns.
    """
    for block in model.pma_blocks:
        block.attn._phase_override = phase


def clear_overrides(model: nn.Module) -> None:
    """Clear all intervention overrides, restoring natural behavior."""
    for block in model.pma_blocks:
        block.attn._K_override = None
        block.attn._lambda_override = None
        block.attn._tau_override = None
        block.attn._phase_override = None


def get_current_lambda(model: nn.Module) -> list:
    """Get current lambda values per PMA layer."""
    lambdas = []
    for block in model.pma_blocks:
        lam = torch.sigmoid(block.attn.lambda_logit).mean().item()
        lambdas.append(lam)
    return lambdas


def get_current_R(model: nn.Module, input_ids: torch.Tensor) -> dict:
    """Run forward pass and return R diagnostics.

    Returns:
        dict with R_mean, R_per_layer, lambda_per_layer, tau_mean
    """
    with torch.no_grad():
        _, metrics = model(input_ids, return_metrics=True)
    return metrics


def perturb_oscillators_sync(model: nn.Module, strength: float = 0.5) -> None:
    """Perturb oscillator frequencies toward synchronization (increase R).

    Reduces spread of natural frequencies (pulls toward mean).
    """
    for block in model.pma_blocks:
        with torch.no_grad():
            omega = block.attn.oscillators.omega  # [n_heads, n_oscillators]
            mean_omega = omega.mean(dim=-1, keepdim=True)
            delta = mean_omega - omega
            block.attn.oscillators.omega.data = omega + strength * delta


def perturb_oscillators_disorder(model: nn.Module, strength: float = 0.5) -> None:
    """Perturb oscillator frequencies toward disorder (decrease R).

    Increases spread + adds noise.
    """
    for block in model.pma_blocks:
        with torch.no_grad():
            omega = block.attn.oscillators.omega
            mean_omega = omega.mean(dim=-1, keepdim=True)
            delta = omega - mean_omega
            noise = torch.randn_like(omega) * 0.2
            block.attn.oscillators.omega.data = omega + strength * delta + noise
