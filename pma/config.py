"""Model and training configurations."""

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PMAConfig:
    """Configuration for Phase-Modulated Attention language model.

    Architecture: Token -> Embedding -> N x [Mamba SSM Block] -> M x [PhaseModulatedAttention Block] -> LM Head

    The SSM layers handle local sequential context efficiently; the PMA layers
    apply Kuramoto-coupled phase modulation to attention temperatures, enabling
    global coherence signals to shape token probability distributions.
    """

    # Vocabulary
    vocab_size: int = 100277  # tiktoken cl100k_base

    # Model dimensions
    hidden_dim: int = 768

    # SSM blocks (first N layers)
    n_ssm_layers: int = 8
    ssm_state_dim: int = 16        # State expansion factor
    ssm_conv_width: int = 4        # 1D conv kernel size
    ssm_expand: int = 2            # Inner dim = hidden_dim * expand

    # PMA blocks (next M layers)
    n_pma_layers: int = 4
    n_heads: int = 8
    n_oscillators: int = 64        # Per-head oscillators
    base_coupling: float = 2.0     # K_base for Kuramoto
    tau_base: float = 1.0          # Base temperature
    tau_alpha: float = 0.5         # R-dependent temperature: tau * (1 + alpha*(1-R))
    tau_beta: float = 0.3          # Variance-dependent temperature: tau * (1 + beta*Var(P))
    lambda_init: float = 0.1       # Initial phase gate (P_eff = lambda*P + (1-lambda)*1)

    # FFN
    ffn_mult: float = 8 / 3        # SwiGLU: intermediate = hidden * mult * 2, so 8/3 gives ~2.67x

    # Sequence
    max_seq_len: int = 1024

    # Regularization
    dropout: float = 0.0

    # Weight tying
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        return self.hidden_dim // self.n_heads

    @property
    def ffn_dim(self) -> int:
        """SwiGLU intermediate dimension, rounded up to the nearest multiple of 64.

        Rounding to 64 aligns memory access patterns on modern hardware
        and avoids padding overhead in matmul kernels.
        """
        raw = int(self.hidden_dim * self.ffn_mult)
        return ((raw + 63) // 64) * 64


def create_130m_config(**overrides) -> PMAConfig:
    """Return a ~130M parameter PMAConfig for initial experiments.

    Args:
        **overrides: Keyword arguments that override any default field value.

    Returns:
        PMAConfig with 130M-scale defaults applied, then overrides merged.
    """
    defaults = dict(
        hidden_dim=768,
        n_ssm_layers=8,
        n_pma_layers=4,
        n_heads=12,
        n_oscillators=48,
        ssm_state_dim=16,
        max_seq_len=1024,
    )
    defaults.update(overrides)
    return PMAConfig(**defaults)


def create_350m_config(**overrides) -> PMAConfig:
    """Return a ~350M parameter PMAConfig for full training runs.

    Args:
        **overrides: Keyword arguments that override any default field value.

    Returns:
        PMAConfig with 350M-scale defaults applied, then overrides merged.
    """
    defaults = dict(
        hidden_dim=1024,
        n_ssm_layers=16,
        n_pma_layers=8,
        n_heads=16,
        n_oscillators=64,
        ssm_state_dim=16,
        max_seq_len=2048,
    )
    defaults.update(overrides)
    return PMAConfig(**defaults)


@dataclass
class TrainConfig:
    """Training configuration.

    Separates optimization hyperparameters, data pipeline settings, hardware
    selection, and output paths so each concern can be overridden independently
    without touching model architecture.
    """

    # Data
    data_dir: str = "data"
    seq_length: int = 1024

    # Training
    batch_size: int = 8
    gradient_accumulation: int = 8    # Effective batch = batch_size * gradient_accumulation = 64
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    max_steps: int = 50000
    warmup_steps: int = 2000

    # Eval
    eval_interval: int = 500
    eval_steps: int = 50
    save_interval: int = 1000
    log_interval: int = 10

    # Hardware
    device: str = "mps"
    num_workers: int = 0

    # Output
    output_dir: str = "results/pma"
    resume: bool = False

    # Entropy diversity loss
    # Total loss: L = L_CE + entropy_loss_weight * L_entropy_diversity
    # Encourages oscillator phases to spread rather than collapse to a single mode.
    entropy_loss_weight: float = 0.01
