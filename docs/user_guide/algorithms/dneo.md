# DNeo

DNeo is a [DFlash](dflash.md)-family block drafter. It encodes the target's context from the target's own normalized attention inputs, drafts a block in one forward pass with prefix-only attention, and samples the block left to right through a cheap causal head. Optionally it trains with **rejection memory**: the next block also attends to the target's features at the previous block's rejected drafts. Serving uses vLLM's `dneo` method ([vllm-project/vllm#70113](https://github.com/vllm-project/vllm/pull/70113)).

## How It Works

### Feature Encoder

DNeo reads the input of each attention layer it taps (the residual after that layer's input norm) at the target's hidden size, and mixes those layers per token (a mixture of feature attention, MoFA) instead of projecting a concatenation. The drafter's hidden size must equal the target's. By default the protocol taps 7 layers: the first layer's input plus 6 from the second half of the target (`0 17 21 24 28 31 35` for Qwen3-4B); the extraction server must capture the same layers.

### Prefix-Only Attention

Draft positions attend to the context features and to their block's anchor slot, not to each other. In-block dependencies come from 2-tap local dynamic convolutions (from DFlash-2) and from the causal head.

### Causal Head

A low-rank head (`--causal-head-rank`, 256 by default) biases each draft position by the token sampled before it, combining a DSpark-style previous-token bias with a context-aware term in latent space. Drafts are sampled left to right through it; `--causal-head-rank 0` disables it.

### Rejection Memory

When the target rejects a block at position `fork`, the drafts it rejected are not discarded: the next block attends, keys and values only, to the target's features at those positions. They come at no extra target cost, since the verify forward already computed them.

`--simulated-memory` trains this on-policy:

1. For each batch, the current drafter drafts greedily, and each document's verify rounds are simulated along its rollout (drafts accepted while they match it).
2. Each rejecting round gives a branch, `committed[:fork] + rejected drafts`. The target's features at the branch tokens come from the same `extract_hidden_states` server that serves the context features, so the trainer holds no target weights.
3. The rows attach to the block anchored at the fork, at their original positions.

Branch features are extracted in one of two ways:

| Mode                       | Requests                                                                            | Targets                         | Server                               |
| -------------------------- | ----------------------------------------------------------------------------------- | ------------------------------- | ------------------------------------ |
| per branch (default)       | one per branch, `committed[:fork] + branch`, prefix-cached                          | any model vLLM serves           | default attention backend            |
| masked (`--memory-masked`) | one per document: the sequence then all its branches, each masked to its own prefix | Qwen3 (`Qwen3ForBranchPrefill`) | `--attention-backend FLEX_ATTENTION` |

Both save only the branch rows (the `kv_transfer_params.dump_from` field). Masked extraction makes branch extraction 2-4x cheaper; with `--memory-lookahead` (extract a batch's branches while the previous step trains) and the server on its own GPU, both are hidden behind training. Targets with recurrent layers (e.g. gated delta-net hybrids) are not yet supported in masked mode.

### Extraction Server

Serve with `scripts/launch_vllm.py`, which needs [`hs_connectors`](https://github.com/vllm-project/speculators/tree/main/hs_connectors) installed in vLLM's environment:

- The default `file` backend serves with `SuffixHiddenStatesConnector`, which honors `dump_from` (and otherwise saves the same files as vLLM's `ExampleHiddenStatesConnector`; `--stock-hidden-states-connector` selects the latter).
- `hs_connectors` registers `Qwen3ForBranchPrefill` with vLLM (a `vllm.general_plugins` entry point). For masked mode, pass it with `--hf-overrides '{"architectures": ["Qwen3ForBranchPrefill"]}' --attention-backend FLEX_ATTENTION` after `--`.
- Use `--block-size 16` so branch requests reuse the prefix cache at fine granularity.

## Key Parameters

| Parameter                 | Default | Description                                                                                |
| ------------------------- | ------- | ------------------------------------------------------------------------------------------ |
| `--causal-head-rank`      | 256     | Rank of the fused causal head (0 disables it)                                              |
| `--dneo-conv-kernel-size` | 2       | Local convolution taps                                                                     |
| `--dneo-conv-group-size`  | 16      | Channels sharing each dynamic kernel                                                       |
| `--num-target-layers`     | 7       | Layers the protocol taps when `--target-layer-ids` is unset                                |
| `--simulated-memory`      | off     | Train rejection memory on-policy (needs `--on-missing generate`)                           |
| `--memory-masked`         | off     | One masked extraction request per document                                                 |
| `--memory-lookahead`      | off     | Overlap a batch's extraction with the previous step's training                             |
| `--memory-branches`       | 64      | Rejected branches per document given memory                                                |
| `--memory-anchors`        | `walk`  | `walk`: simulate every round of each rollout; `sampled`: `--memory-branches` random rounds |
| `--max-memory-rows`       | 4096    | Memory rows per packed batch                                                               |

All DFlash parameters (`--block-size`, `--max-anchors`, ...) apply. DNeo is usually trained with `--loss-fn ce --per-position-loss-weight dpace` and a block size of 16.

## Serving

```bash
vllm serve Qwen/Qwen3-4B \
  --speculative-config '{"method": "dneo", "model": "<dneo checkpoint>", "num_speculative_tokens": 15}'
```

With vllm-project/vllm#70113, the checkpoint's `rejection_memory` field turns memory on; serve a drafter with it only if it was trained with it.

To train your own, see `examples/train/dneo_qwen3_4b_online.sh`.

## Research

DNeo: [arXiv:2611.21925](https://arxiv.org/abs/2611.21925). The rejection-memory trace contract and reference masked prefill follow [seongyun1104/dneo-rejection-memory](https://github.com/seongyun1104/dneo-rejection-memory).

## See Also

- [DFlash](dflash.md) -- the base algorithm
- [DSpark](dspark.md) -- the previous-token bias DNeo's causal head builds on
- [Train a Speculator](../tutorials/train.md) -- step-by-step training guide
