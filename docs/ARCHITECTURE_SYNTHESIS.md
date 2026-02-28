# Phase-Modulated Attention — Synthesis of Grok + Kimi Reviews

**From:** Claude (Opus 4.6)
**For:** Anthony J Vasquez Sr
**Date:** 2026-02-28

---

## Verdict: Both reviewers independently validate the architecture.

Neither found a mathematical showstopper. Both recommend the same core design: SSM backbone + sparse phase-modulated attention, K derived from SSM state, context-conditioned entropy regularization. The convergence across two independent reviews is strong evidence that this is worth building.

---

## 1. Where Grok and Kimi Converge (High Confidence — Adopt These)

| Decision | Grok | Kimi | Confidence |
|----------|------|------|------------|
| **Architecture is sound** | Yes | Yes | Very high |
| **K from SSM recurrent state** (option d) | Recommended | Recommended | Very high |
| **Closed-form Kuramoto** (discrete Euler, no ODE) | Recommended | Used throughout | Very high |
| **Context-conditioned entropy regularizer** | Yes, not global | Yes, per-condition H_target | Very high |
| **350M feasible for mechanism validation** | <48h on Mac Studio | Two-phase strategy | High |
| **Over-synchronization is top risk** | 60% chance | Secondary risk | High |
| **Multiplicative phase modulation in softmax** | Yes | Yes | Very high |
| **Phase statefulness at inference** | Carry phase across tokens | Implied by dynamics | High |
| **P initialized near identity** | Start small | Init λ ≈ 0.1 | High |

**These are locked in.** Two independent reviewers reaching the same conclusions on core architecture means we should not second-guess these.

---

## 2. Where They Diverge (Requires Our Decision)

### 2.1 f(φ): Phase-to-Attention Mapping

**Grok:** Hybrid stack — RoPE extension + multiplicative gating + phase-variance temperature. Three mechanisms layered.

**Kimi:** Cleaner formulation — P_{h,ij} = cos(φ_{h,i} - φ_j) where φ_j is content-derived position phase. Plus variance-dependent temperature τ_h. Resolves per-head vs per-position mismatch elegantly.

**My recommendation: Start with Kimi's formulation.** It's cleaner, more interpretable, and solves the dimensional mismatch problem that Grok's approach sidesteps. The content-derived position phases (φ_j from token embeddings) are the key insight — they make the phase coherence matrix naturally position-aware without stacking mechanisms. If it fails, add Grok's RoPE extension. But don't stack three mechanisms on day one.

### 2.2 Primary Failure Mode

**Grok:** Over-synchronization (60% probability). Oscillators converge to R=0.99 and phase modulation becomes constant.

**Kimi:** Attention domination (primary). Phase dynamics override semantic content in attention computation. Over-synchronization is secondary.

**My assessment: Both are right, but they're describing different ends of the same problem.** Kimi's "attention domination" is what happens if P is too strong relative to QK^T — the model attends based on phase, not meaning. Grok's "over-synchronization" is what happens if K is too high — phases collapse to a single value and P becomes trivially uniform. Kimi's residual connection mitigation (λP + (1-λ)1, init λ ≈ 0.1) handles both: small λ prevents attention domination at the start, and the training dynamics determine how much phase influence to admit.

**Adopt Kimi's residual connection.** It's the single cleanest mitigation for both failure modes.

### 2.3 Bistability Formulation

**Grok:** Apply bistability constraint to the phase modulator, analogous to K-SSM's fold bifurcation boundary.

**Kimi:** Explicit formula — τ = τ_base · (1 + α · (1 - R)). Couples temperature directly to order parameter.

**Adopt Kimi's explicit formula.** It's concrete, implementable, and achieves the bistability property (two distinct modes accessible depending on R) without requiring abstract fold bifurcation analysis.

### 2.4 Training Objective Details

**Grok:** Context-conditioned entropy, D_KL formulation, but no specific target values.

**Kimi:** Per-condition H_target ranges with ReLU penalties. R+E+ → [H_high ± δ], R-E- → [H_low, H_mid]. λ starting at 0.1 · L_CE, annealing up.

**Adopt Kimi's formulation** but with a modification: don't hardcode H_target ranges from the RCT study. Instead, let the targets be learned from the condition encodings. The point is that the model should learn *that* different conditions produce different entropy, not *which specific* entropy level each condition should target. Hardcoding targets from frozen 7B models onto a 350M model being trained from scratch would be inappropriate — the absolute entropy values will differ.

---

## 3. Kimi's Unique Contributions (Not in Grok's Review)

### 3.1 Timescale Separation — ADOPT
Fast oscillators (ω ~ sequence length, token-level) + slow oscillators (ω ~ 1/10 sequence length, phrase-level). This addresses natural language's hierarchical structure. Add this to the architecture spec, but **implement in Phase 2** — get single-timescale working first.

### 3.2 Attention Head Specialization — ADOPT
Each head gets a learned natural frequency distribution. Some heads specialize in local binding, others in global coherence. This is free — just initialize ω_i differently per head and let training specialize them.

### 3.3 RoPE Ablation Study — ADOPT
Three conditions: (a) RoPE + phase, (b) oscillators replace RoPE, (c) no positional + phase. This is a clean experiment that should be part of Phase 1. **Run all three.**

### 3.4 Intervention Hooks as Architectural Requirement — CRITICAL, ADOPT
Direct R setting, per-head phase override, K manipulation, τ manipulation. Zero runtime cost. This is how we avoid the K-SSM mistake of not being able to diagnose epiphenomenality until too late. **Build these from day one.**

---

## 4. Grok's Unique Contributions (Not in Kimi's Review)

### 4.1 AKOrN Citation — CRITICAL CONTEXT
Grok cited AKOrN (Miyato et al., ICLR 2025 oral) — **confirmed real**. This is the closest prior work. Already in our paper's Related Work now.

### 4.2 Explicit Relational Injection via Special Tokens — DEFER
Learning [R] and [E] tokens for explicit injection during evaluation. Interesting but secondary. Save for Phase 2.

### 4.3 CAGE-Zone Evaluation Harness — ADOPT
Use the 1.5-3.0 nat CAGE zone from the RCT study as evaluation metric. We have the code. Free to add.

---

## 5. Citation Red Flag

Both Grok and Kimi reference **"Selective Synchronization Attention (SSA)"** — a Feb 2026 paper. I searched HuggingFace papers and arXiv and could NOT find this paper. It may be:
- A real paper too recent to index (Feb 2026 is weeks ago)
- A hallucination that both models converged on (possible if it appeared in training data as a preprint announcement)
- A conflation with AKOrN

**Do not cite SSA until we can produce an arXiv ID.** The specific formulas Kimi attributes to SSA (phase-locking condition |Δω_ij| ≤ KrJ_ij, square-root synchronization strength) are actually standard Kuramoto theory results, not novel to any specific paper. We can cite the original Kuramoto (1975) or Strogatz (2000) for these.

---

## 6. Final Architecture Spec — What We're Building

```
Token → Embedding → N × [Mamba SSM Block] → M × [PhaseModulatedAttention Block] → LM Head
```

### PhaseModulatedAttention Block:

```python
# Phase update (closed-form, per head)
phi[h] = phi[h] + omega[h] + (K/N) * sum_j(sin(phi[j] - phi[h]))

# Content-derived position phases
phi_pos[j] = MLP(token_embedding[j])  # learned projection to phase

# Phase coherence matrix (per head)
P[h, i, j] = cos(phi[h, i] - phi_pos[j])

# Variance-dependent temperature
tau[h] = tau_base * (1 + beta * Var_j(P[h, :, j]))

# Order-parameter coupling
R = |mean(exp(i * phi))|
tau = tau * (1 + alpha * (1 - R))  # bistability: low R → high τ → exploratory

# Context-dependent coupling from SSM state
K = softplus(MLP(h_ssm))

# Residual phase modulation (init λ ≈ 0.1)
P_effective = lambda * P + (1 - lambda) * ones

# Modulated attention
A[h] = softmax((Q[h] @ K[h].T / sqrt(d_k)) * P_effective / tau[h]) @ V[h]
```

### Training:
```
L = L_CE + lambda_ent * L_entropy_diversity
```
Where L_entropy_diversity penalizes entropy uniformity across context conditions.

### Diagnostics (built-in from day one):
- R intervention hook (force synchronization level)
- Per-head phase override
- K manipulation (coupling strength)
- τ manipulation (temperature)
- Phase state logging per token

### Ablations (Phase 1):
1. Mamba-only baseline (no attention)
2. Mamba + standard attention (no phase modulation)
3. Mamba + PMA with RoPE
4. Mamba + PMA, oscillators replace RoPE
5. Mamba + PMA, no positional encoding

### Success Criteria:
1. Coherent text (perplexity within 2× of ablation 2)
2. R intervention changes output (NOT epiphenomenal)
3. Different system prompts → different entropy distributions
4. [Stretch] Superadditive R×E interaction > 0.1

---

## 7. Implementation Order

1. **Mamba backbone** — get it generating coherent text at 130M
2. **Standard attention layers** — add sparse attention, verify no regression
3. **Phase modulation** — add Kuramoto dynamics with residual (λ=0.1)
4. **Intervention hooks** — build diagnostic capability
5. **K from SSM state** — add the SSM→attention coupling
6. **Entropy regularizer** — add context-conditioned loss term
7. **Ablation suite** — run all 5 conditions
8. **R intervention test** — the moment of truth

Each step produces a checkpoint that can be evaluated independently.

---

*Both reviewers validated the architecture. Zero mathematical showstoppers found. The primary risks (over-synchronization, attention domination) have concrete mitigations. AKOrN proves the mechanism is trainable. The question is no longer "does this make sense?" — it's "what breaks first when we build it?"*

*Let's build it.*
