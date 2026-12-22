# LiLiCorr

LiLiCorr extends [DFlash](dflash.md) with a transformer head that jointly scores each block's per-slot top-k candidates. A greedy walk through the resulting lattice selects a consistent token path.

The training objective adds teacher-forced lattice cross-entropy and a distractor penalty to the backbone loss:

```text
loss = dflash_loss + w_ce * lattice_ce + w_pen * distractor_penalty
```

Both weights default to 0.25 and can be set with `--lilicorr-w-ce` and `--lilicorr-w-pen`.

Lattice supervision uses the verifier's top-1 tokens and covers the contiguous unmasked prefix where those tokens remain in the candidate set. Transitions are teacher-forced on the preceding verifier token. Backbone CE uses the same verifier labels; distillation terms retain its full distribution.

Use `--speculator-type lilicorr` with the [training tutorial](../tutorials/train.md). The model uses the DFlash backbone and defaults to five draft layers, block size 8, and CE loss. It requires the full verifier vocabulary and anchor sampling disabled (the default). Use `--loss-implementation fused` or `eager`; `fused_linear` is unsupported.

Head geometry is stored in `LiLiCorrSpeculatorConfig`.
