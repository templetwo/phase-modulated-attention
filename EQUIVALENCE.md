# Chunked PMA Loss Equivalence

## Conclusion

`chunked_pma_loss(hidden, model.lm_head.weight, targets)` is numerically equivalent to `pma_loss(model.lm_head(hidden), targets)` for the current training pipeline, subject to normal float32 accumulation tolerance, when all of the following hold:

- `B >= 1` and `T >= 2`;
- `chunk_size` is a positive integer;
- `entropy_weight > 0`;
- the LM head remains the current biasless `nn.Linear` and its actual weight is passed.

Masked/ignored (`-100`) targets were originally a divergence; that has since been
fixed and is now covered by a regression test. See "Resolved" below.

In that domain, the CE term, entropy-diversity term, total, `d(loss)/d(hidden)`, and `d(loss)/d(lm_head_weight)` match. This includes `chunk_size=1`, a chunk size larger than `B*T`, chunk sizes that do not divide `B*T`, and batch sizes greater than one.

The production call in `training/train.py` currently satisfies these conditions: it uses a positive entropy weight (`0.01`), positive default chunk size (`512`), ordinary token-ID targets, and sequences longer than one.

The audit itself changed no loss implementation; divergences were reported for an
explicit policy decision rather than silently repaired. Anthony then took that
decision (2026-07-26) and divergence 1 was fixed. Divergences 2-5 remain open and
are documented below as found.

## Verified head contract

The current `PhaseModulatedAttentionLM.lm_head` is `nn.Linear(..., bias=False)`, so `F.linear(hidden, model.lm_head.weight)` exactly reproduces `model.lm_head(hidden)`. With weight tying enabled, `model.lm_head.weight is model.embed.weight`; using that same parameter in `F.linear` preserves the shared parameter and its gradient path. The tests exercise the real model class and compare logits, all three loss components, hidden gradients, and tied-weight gradients.

This is fragile if the head ever gains a bias: the current `chunked_pma_loss` API accepts only a weight, so it cannot reproduce a biased head. Untying weights is safe as long as the actual `lm_head.weight` is still passed.

## Confirmed divergences

### 1. Ignored targets (`-100`) used the wrong CE denominator — RESOLVED 2026-07-26

**Fixed.** `chunked_pma_loss` now takes an explicit `ignore_index` (default `-100`),
passes it to `F.cross_entropy`, and normalizes by the count of VALID targets rather
than `B*T`. Masked CE, total, and both gradients now match the dense path; with all
labels ignored both paths are `NaN` consistently. Regression test:
`test_ignored_targets_use_the_valid_count_denominator`. The original finding is
preserved below as the record of what was wrong and why it mattered.

Both paths inherit PyTorch's default `ignore_index=-100`. Dense `F.cross_entropy(..., reduction="mean")` divides by the number of non-ignored targets. The chunked path computes summed chunk losses but then divides by `B*T`, including ignored positions.

With 1 of 8 labels ignored in a fixed probe, dense CE was `3.1500` while chunked CE was `2.7563`, exactly the `7/8` scaling expected from the denominator error. CE and total gradients with respect to both hidden states and head weights also differed. The diversity term still matched because neither implementation masks entropy by target validity.

If all labels are ignored, dense CE and total are `NaN`; chunked CE is zero and its total is just the weighted diversity term. Today's dataset appears not to emit ignored labels, but a future padded, masked, packed, or selective-supervision data pipeline commonly could. In that setting training would silently under-scale CE and its gradients.

### 2. `entropy_weight=0` changes the returned diversity contract

For `T >= 2`, CE, total, and their gradients match. Dense `pma_loss` still computes and returns the measured `-Var(H)` with a gradient, while the chunked path skips entropy work and returns a constant zero tensor without a gradient. This may be an intentional optimization, but callers logging or otherwise consuming `div_loss` receive different results.

### 3. `seq_len=1` makes unbiased entropy variance undefined

Both functions use the default unbiased variance over each sequence. With one token per sequence, the entropy-diversity term is `NaN`. For positive entropy weight, both paths therefore produce equivalent finite CE but `NaN` diversity, total, and diversity/total gradients.

The combination `seq_len=1, entropy_weight=0` diverges materially: dense total remains `NaN` because `0 * NaN` is `NaN`, while chunked skips entropy and returns finite CE as total plus a zero diversity value.

### 4. Negative entropy weights are accepted but interpreted differently

Neither function validates `entropy_weight`. Dense `pma_loss` applies a negative value as supplied. Chunked loss computes entropy only when `entropy_weight > 0`, so a negative value disables diversity and changes the total and gradients. A negative weight may be nonsensical for the intended objective, but that constraint is not part of the current argument contract.

### 5. Nonpositive chunk sizes are not validated

`chunk_size=0` raises an incidental `ValueError` from `range()`. A negative chunk size runs zero iterations and returns total/diversity zero tensors plus CE as the Python float `0.0`, with no training graph. This is not an equivalence issue for today's positive default, but it is a fragile failure mode for a public integer argument.

## Numerical observations and fragile-but-correct behavior

- Different CE reduction order introduces expected float32 roundoff. Across the required valid cases, observed forward differences were at most approximately `2.4e-7` and maximum elementwise hidden/weight gradient differences were below `9e-8`; tests use `rtol=1e-5, atol=1e-6`.
- Flattening `[B,T,D]` and rebuilding entropy as `[B,T]` preserves batch/sequence grouping, including at chunk boundaries and with a short final chunk.
- Both entropy paths explicitly cast logits to float32, so their entropy math agrees even if upstream tensors use another floating dtype.
- `del logits_chunk` removes the local Python reference, but autograd may retain tensors needed by every chunk until backward. The arithmetic audit proves correctness, not the claimed peak-memory reduction during training.
- The zero-weight fast path creates a new scalar on `hidden.device`; it intentionally has no connection to hidden or head weight and, as noted above, does not preserve the dense diversity return value.

## Verification limits

The tests run entirely on CPU as required. I did not run a full 130M/350M training job or profile production-size peak memory; those are unnecessary for the mathematical equivalence proof and exceed the scope of this audit. I also did not test a biased LM head because the published/current model has no bias and the chunked function has no bias argument. Hardware-specific MPS execution was not needed to verify this pure loss math.
