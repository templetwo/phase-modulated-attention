# Phase-Modulated Attention (PMA)

## What This Is

The forward-looking implementation of Phase-Modulated Attention — Kuramoto oscillators
moved from hidden state (where they're epiphenomenal) to attention weights (where they
modulate information routing).

## Architecture

```
Token → Embedding → N × [Mamba SSM Block] → M × [PhaseModulatedAttention Block] → LM Head
```

SSM blocks handle sequential dynamics. PMA blocks handle relational routing via
phase-modulated attention. Oscillator coupling K comes from SSM hidden state,
making it context-dependent.

## Key Equations

- Phase coherence matrix: `P[h,i,j] = cos(phi[h,i] - phi_pos[j])`
- Residual gate: `P_eff = lambda*P + (1-lambda)*ones` (init lambda=0.1)
- Temperature: `tau = tau_base * (1 + beta*Var(P)) * (1 + alpha*(1-R))`
- Attention: `A[h] = softmax((QK^T / sqrt(d_k)) * P_eff / tau) @ V`

## Design Constraints

- **MPS-safe**: No complex numbers, no CUDA-only kernels
- **float32 for phase math**: sin/cos lose precision in float16
- **Intervention hooks from day one**: R/K/tau/lambda/phase overrides built in
- **Pure-PyTorch SSM**: Sequential scan, no `mamba-ssm` dependency

## Source Lineage

- Oscillator bank adapted from `liminal-k-ssm/kssm/kssm_v2.py`
- Entropy metrics from `liminal-k-ssm/experiments/relational_coupling/measure_entropy.py`
- Training infrastructure from `liminal-k-ssm/kssm/train_kssm_v2_efficient.py`
- Architecture design from Grok + Kimi K2 reviews (see `docs/`)

## Hardware

- **Dev/test**: MacBook Pro MPS
- **Training**: Mac Studio M2 Ultra, 36GB unified, MPS backend
- **No CUDA assumed anywhere**

## Running Tests

```bash
pytest tests/ -v
```

## Training

```bash
# Smoke test (100 steps, synthetic data)
bash scripts/smoke_test.sh

# Full 130M training
bash scripts/train_130m.sh
```
