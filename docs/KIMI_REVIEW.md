# Phase-Modulated Attention Architecture — Kimi K2 Technical Review

**Date:** 2026-02-28
**Source:** Kimi K2 (full review with HTML presentation)

---

## Summary of Recommendations

### Q1: f(φ) — Synchronized Phase Coherence with Learned Gating
- P_{h,ij} = cos(φ_{h,i} - φ_j) where φ_j is content-derived position phase
- Variance-dependent temperature: τ_h = τ_base · (1 + β · Var_j(P_{h,ij}))
- Modulated attention: A_h = softmax((Q_h K_h^T / √d_k) ⊙ P_h / τ_h) V_h
- Resolves per-head vs per-position mismatch by making position phases content-derived

### Q2: K — SSM-State-Derived Dynamic K (option d)
- K_t = MLP(h_SSM(t)), K = softplus(K̂) > 0
- Initialize near critical coupling K_c
- Multi-scale extension: K_fast (immediate) + K_slow (running average)
- K_effective = K_slow · σ(K_fast)

### Q3: Bistability — Order-Parameter-Coupled Temperature
- τ = τ_base · (1 + α · (1 - R))
- High sync (R→1): focused attention (low τ)
- Low sync (R→0): exploratory attention (high τ)
- α ≈ 2-3 for sufficient dynamic range

### Q4: Training — Context-Conditional Entropy Targeting
- L = L_CE + λ · L_entropy_diversity
- Per-condition H_target ranges: R+E+ → [H_high], R-E- → [H_low]
- ReLU penalties: only fire when entropy exits target range
- λ initialization: L_entropy_diversity ≈ 0.1 · L_CE, then anneal up

### Scale: Two-Phase Validation
- Phase 1 (130M-350M): mechanism validation — causal coupling + coherent generation
- Phase 2 (0.5B+): capability validation — superadditive R×E > 0.1

### Failure Modes (ranked)
1. PRIMARY: Attention domination by phase dynamics
   - Mitigation: residual connection A = softmax((QK^T/√d_k) ⊙ (λP + (1-λ)1))V, init λ ≈ 0.1
2. SECONDARY: Rapid oscillator convergence (R→1 too fast)
   - Mitigation: bistability constraint, noise injection, multi-timescale oscillators
3. TERTIARY: Gradient pathology through sin/cos
   - Mitigation: straight-through estimators, auxiliary coherence losses
4. QUATERNARY: LM head routing around P (K-SSM repeat)
   - Mitigation: architectural enforcement (multiplicative with no bypass), init P ≈ 1

### New Recommendations (beyond original questions)
1. Timescale separation: fast oscillators (token-level) + slow oscillators (phrase-level)
2. Attention head specialization with learned frequency distributions
3. RoPE ablation: (a) RoPE + phase, (b) oscillators as RoPE replacement, (c) no positional + phase
4. Intervention hooks as architectural requirement: R setting, per-head phase override, K/τ manipulation
