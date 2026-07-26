"""Phase-Modulated Attention Language Model.

Full architecture:
    Token -> Embedding -> N x [SSM Block] -> M x [PMA Block] -> LM Head

SSM blocks handle sequential dynamics and produce hidden states.
PMA blocks use Kuramoto oscillators to modulate attention routing.
Oscillator coupling K is derived from SSM hidden state, making
synchronization context-dependent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List

from .config import PMAConfig
from .blocks.ssm_block import SSMBlock
from .blocks.pma_block import PMABlock
from .layers.rmsnorm import RMSNorm


class PhaseModulatedAttentionLM(nn.Module):
    """Phase-Modulated Attention language model."""

    def __init__(self, config: PMAConfig):
        super().__init__()
        self.config = config

        # Token embedding
        self.embed = nn.Embedding(config.vocab_size, config.hidden_dim)

        # Learnable position embedding
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.max_seq_len, config.hidden_dim) * 0.02
        )

        # SSM blocks (first N layers)
        self.ssm_blocks = nn.ModuleList([
            SSMBlock(
                hidden_dim=config.hidden_dim,
                ssm_state_dim=config.ssm_state_dim,
                ssm_conv_width=config.ssm_conv_width,
                ssm_expand=config.ssm_expand,
                ffn_dim=config.ffn_dim,
                dropout=config.dropout,
            )
            for _ in range(config.n_ssm_layers)
        ])

        # Projection from SSM inner_dim to hidden_dim for K derivation
        ssm_inner_dim = config.hidden_dim * config.ssm_expand
        self.ssm_proj = nn.Linear(ssm_inner_dim, config.hidden_dim, bias=False)

        # PMA blocks (next M layers)
        self.pma_blocks = nn.ModuleList([
            PMABlock(
                hidden_dim=config.hidden_dim,
                n_heads=config.n_heads,
                n_oscillators=config.n_oscillators,
                base_coupling=config.base_coupling,
                tau_base=config.tau_base,
                tau_alpha=config.tau_alpha,
                tau_beta=config.tau_beta,
                lambda_init=config.lambda_init,
                ffn_dim=config.ffn_dim,
                dropout=config.dropout,
                max_seq_len=config.max_seq_len,
            )
            for _ in range(config.n_pma_layers)
        ])

        # Final norm
        self.final_norm = RMSNorm(config.hidden_dim)

        # LM head
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        # Weight tying
        if config.tie_weights:
            self.lm_head.weight = self.embed.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights following GPT-2 / Llama conventions."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        return_metrics: bool = False,
        return_hidden: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, object]]]:
        """
        Args:
            input_ids: [batch, seq] token indices
            return_metrics: Whether to return diagnostic metrics
            return_hidden: If True, return hidden states [batch, seq, hidden_dim]
                          instead of logits. Caller is responsible for computing
                          logits via lm_head (enables chunked cross-entropy).

        Returns:
            If return_hidden=False: (logits [batch, seq, vocab_size], metrics)
            If return_hidden=True:  (hidden [batch, seq, hidden_dim], metrics)
        """
        batch, seq = input_ids.shape

        # Embed tokens + positions
        h = self.embed(input_ids) + self.pos_embed[:, :seq, :]

        # SSM blocks
        h_ssm_last = None
        for ssm_block in self.ssm_blocks:
            h, h_ssm_raw = ssm_block(h)
            h_ssm_last = h_ssm_raw

        # Project SSM hidden state for K derivation
        h_ssm = self.ssm_proj(h_ssm_last) if h_ssm_last is not None else None

        # PMA blocks
        all_metrics: List[Dict] = []
        for pma_block in self.pma_blocks:
            h, block_metrics = pma_block(h, h_ssm=h_ssm, return_metrics=return_metrics)
            if block_metrics is not None:
                all_metrics.append(block_metrics)

        # Final norm
        h = self.final_norm(h)

        # Skip lm_head when caller wants hidden states (chunked CE)
        if not return_hidden:
            h = self.lm_head(h)

        # Aggregate metrics
        metrics = None
        if return_metrics and all_metrics:
            metrics = {
                "R_mean": sum(m["R_mean"] for m in all_metrics) / len(all_metrics),
                "R_per_layer": [m["R_mean"] for m in all_metrics],
                "lambda_per_layer": [m["lambda"] for m in all_metrics],
                "tau_mean": sum(m["tau_mean"] for m in all_metrics) / len(all_metrics),
            }

        return h, metrics

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Autoregressive generation with R tracking.

        Args:
            input_ids: [1, seq] prompt tokens
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling

        Returns:
            generated_ids: [1, seq + new_tokens]
            R_trajectory: R value per generated token
        """
        self.eval()
        R_trajectory = []

        for _ in range(max_new_tokens):
            # Truncate to max_seq_len
            ids = input_ids[:, -self.config.max_seq_len:]

            logits, metrics = self(ids, return_metrics=True)
            next_logits = logits[:, -1, :]  # [1, vocab_size]

            if metrics:
                R_trajectory.append(metrics["R_mean"])

            # Temperature
            if temperature > 0:
                next_logits = next_logits / temperature

                # Top-k filtering
                if top_k > 0:
                    top_k_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < top_k_vals[:, -1:]] = float("-inf")

                # Top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
                    sorted_logits[mask] = float("-inf")
                    next_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids, R_trajectory
