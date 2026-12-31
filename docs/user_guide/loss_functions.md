# Loss Functions

The training loss controls what the draft model is optimized for. Select it with `--loss-fn` in [`speculators train`](../cli/train.md), which accepts either a single loss name or a JSON dict for a weighted combination. It applies to Eagle-3, P-EAGLE, DFlash, DFlash2, and DSpark. DSpine uses its paper-specific unary/refinement CE-L1 objective plus layer-wise cosine supervision, and MTP uses its own multi-step cross-entropy loss; both ignore this flag.

The fused Triton implementation is the default. Use `--loss-implementation eager` for compatibility or numerical validation; eager losses may OOM with DFlash or DSpark. DFlash can also use `--loss-implementation fused_linear`, which never materializes the draft logits (see [Memory-Efficient DFlash Loss](#memory-efficient-dflash-loss)).

```bash
speculators train ... --loss-fn kl_div
```

## Available Losses

`p` is the target distribution, `q` the draft distribution, and `alpha = sum_v min(p_v, q_v)` the distributional overlap, which equals the acceptance rate of speculative decoding.

| Name         | Objective                                           | Notes                                                                          |
| ------------ | --------------------------------------------------- | ------------------------------------------------------------------------------ |
| `kl_div`     | Forward KL, target to draft                         | Default. Mass-covering: penalizes the draft for missing target mass.           |
| `rkl`        | Reverse KL, draft to target                         | Mode-seeking: the draft concentrates on the target's dominant modes.           |
| `jsd`        | Jensen-Shannon divergence                           | Symmetric, bounded by `log 2`. Balances forward and reverse KL.                |
| `ce`         | Cross-entropy against `argmax p`                    | Hard labels from the target. Required by `--per-position-loss-weight dpace`.   |
| `tv`         | Total variation, `1 - alpha`                        | Optimizes the acceptance rate directly. Gradients vanish when overlap is low.  |
| `nla`        | Negative log-acceptance, `-log(alpha)`              | TV's target with a `1 / alpha` gradient boost, so it trains from a cold start. |
| `lk_hybrid`  | Adaptive KL/TV blend                                | `lambda * KL + (1 - lambda) * TV` with `lambda = exp(-3 * alpha)`, detached.   |
| `renyi_half` | Renyi-1/2 divergence, `-2 log(sum_v sqrt(p_v q_v))` | Bounds `alpha` from both sides; its gradient vanishes at `q = p`.              |
| `dpal_nla`   | `-log(alpha)`, D-PAL's LA loss                      | `nla` with a `1e-7` floor on `alpha` instead of `1e-5`; no gradient below it.  |

All losses use the selected implementation; there is no automatic fallback.

## Choosing a Loss

- Start with `kl_div`. It is the default and the best-tested option.
- To optimize acceptance rate directly, use `lk_hybrid` or `nla`. Plain `tv` has the same objective but weak gradients early in training.
- Use `ce` when you want hard-label supervision or D-PACE position weighting.
- With D-PAL position weighting, use `renyi_half` (see [D-PAL](#d-pal)).

## Weighted Combinations

Pass a JSON dict to train on a weighted sum of several losses. Weights are used as provided and are not normalized. Each term is also logged separately as `{name}_loss`, before its weight is applied.

```bash
speculators train ... --loss-fn '{"ce": 0.1, "tv": 0.9}'
```

## D-PAL

[D-PAL](https://arxiv.org/abs/2610.28355) weights each position of a DFlash block by its contribution to the expected accepted length. It keeps D-PACE's weighting rule but uses the overlap `alpha` as the acceptance probability instead of the draft's confidence in one token. With `s = rho + (1 - rho) * alpha`, slot `t` gets the detached weight `sum_{k >= t} prod_{i <= k} s_i` over the valid slots of its block.

```bash
speculators train ... --speculator-type dflash \
    --per-position-loss-weight dpal --loss-fn renyi_half
```

`rho` is `--dpal-alpha` (default `0.3`). The weights do not depend on the loss, so any `--loss-fn` works. The paper's variants are:

| Variant | `--loss-fn`                |
| ------- | -------------------------- |
| Renyi   | `renyi_half` (recommended) |
| KL      | `kl_div`                   |
| LA      | `dpal_nla`                 |
| KL+TV   | `lk_hybrid`                |
| CE+TV   | `{"ce": 0.1, "tv": 0.9}`   |

Set `--loss-fn` explicitly: DFlash defaults to `ce`. Avoid `tv` alone, which collapses in the paper's experiments. D-PAL needs the full verifier vocabulary and is limited to DFlash, because its weights assume that the positions of a block do not condition on each other. As with the other weightings, the weighted loss is divided by the number of supervised tokens; the paper averages over blocks, then sequences.

## Memory-Efficient DFlash Loss

`--loss-implementation fused_linear` computes the loss from DFlash's final hidden states and its frozen `lm_head` in row chunks, so no `[N, V]` tensor exists (`N` loss rows, `V` vocabulary): not the draft logits, not their gradient and not the target logits, which each chunk recomputes from the verifier hidden states. It supports every loss above with the same per-row semantics, including D-PACE and weighted combinations. With up to two differentiated loss terms (every single loss, `lk_hybrid`, or two weighted losses such as `{"ce": 0.1, "tv": 0.9}`) the gradient is contracted in the forward pass, so backward runs no GEMM; with more terms, backward projects each chunk again instead. `--fused-linear-grad-mode deferred` or `recompute` overrides this choice. At 16k rows and a 152k vocabulary (bf16, KL, MI350P) the loss head's peak memory drops from 13.9 GB to 1.9 GB at about 5% more forward + backward time than `fused`.

With the full vocabulary, DFlash's `lm_head` is the verifier head, so with a distribution loss (KL, TV, ...) the draft logits are formed as the target logits plus `(h - h_verifier) @ W^T`. Their rounding then scales with the draft-target difference instead of the logits: at V = 152k and acceptance 0.88-0.98, the KL / TV gradient error vs fp64 drops from 16-87% to 2-9%.

Chunks are at most 2048 rows (the fastest size for both GEMMs on MI355X), smaller when their scratch would exceed `SPECULATORS_FUSED_LINEAR_BUDGET_MIB` (default 4096): the budget can only lower the chunk size. Only DFlash supports `fused_linear`; other models raise an error.

## References

- Lin, "Divergence measures based on the Shannon entropy" (1991) -- Jensen-Shannon divergence
- Samarin et al., ["LK Losses: Direct Acceptance Rate Optimization for Speculative Decoding"](https://arxiv.org/abs/2602.23881) -- `nla` and `lk_hybrid`
- Wu et al., ["Beyond the Point Mass: Acceptance-Derived Weights and Distributional Losses for Speculative Decoding"](https://arxiv.org/abs/2610.28355) -- D-PAL, `renyi_half` and `dpal_nla`
