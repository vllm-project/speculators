# LiLiCorr

LiLiCorr extends [DFlash](dflash.md) with a transformer head that jointly scores each block's per-slot top-k candidates. A greedy walk through the resulting lattice selects a consistent token path.

The training objective adds teacher-forced lattice cross-entropy and a distractor penalty to the backbone loss:

```text
loss = dflash_loss + 0.25 * lattice_ce + 0.25 * distractor_penalty
```

Lattice supervision covers the prefix whose observed tokens remain in the candidates. Both the lattice objective and backbone CE train against observed tokens by default; distillation terms retain the verifier's distribution.

Use `--speculator-type lilicorr` with the [training tutorial](../tutorials/train.md). The model uses the DFlash backbone and defaults to five draft layers, block size 16, and CE loss. It requires the full verifier vocabulary and `sample_from_anchor=False`.

`--loss-chunk-anchors` checkpoints head projections and losses over groups of anchor blocks to reduce memory use while preserving the loss and gradients. Head geometry is stored in `LiLiCorrSpeculatorConfig`.
