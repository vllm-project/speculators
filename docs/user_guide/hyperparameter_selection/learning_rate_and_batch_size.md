# Learning Rate and Batch Size (Muon)

What to test for the learning rate when the batch changes, from DSpark and DFlash2 drafters trained with Muon (see [Limits](#limits)).

More evidence: [#1560](https://github.com/vllm-project/speculators/issues/1560#issuecomment-7983215944).

## Starting points

- **Retune when the batch or the update count changes.** Update count alone does not determine the best learning rate.
- **16× larger batch, fixed token budget.** Start by doubling `--lr` and `--muon-lr`, then test one step either side. At a 4× longer budget, test higher too.
- **Linear scaling.** Not recommended as a starting point.
- **Batch size.** If time allows, compare the smaller batch: learning-rate tuning did not recover what the larger batch lost.
- **`--total-seq-len`.** If you change it at a fixed global batch, compare served AL.
- **Selection.** Use served acceptance length, not validation loss, at your intended training horizon.

## Decision table

| Situation                                          | What to test (`--lr` and `--muon-lr` together)                  | What we saw                                                                                                                                                                                                                                                                               |
| -------------------------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 16× larger batch, same token budget                | 2× first, then ½× and 2× of that; at longer budgets, higher too | Seed 0: 2× within 0.03 AL of the best tested setting on four targets; seed 1: first among the repeated settings; linear lost 0.58 on one. At 4× budget (Qwen3-4B, one seed), `m=2` was the best tested setting, at the upper edge of the grid. DFlash2 (one seed): doubling gained 0.107. |
| 4× larger batch, same token budget                 | The same lr and 2×                                              | 16K→65K: unchanged on three of four targets. 65K→262K: doubled on Qwen3-4B and Gemma (one seed).                                                                                                                                                                                          |
| Same batch, many more updates                      | Include lower candidates                                        | Qwen3-4B, 16K: ½ at 2,048 to 8,192 updates; ¼ led at 32,768, within one-seed noise.                                                                                                                                                                                                       |
| Same batch, far fewer updates (smoke run)          | Include higher candidates                                       | Qwen3-4B: 1 at 512 updates (16K and 262K).                                                                                                                                                                                                                                                |
| Choosing a batch size                              | Compare the smaller batch if time allows                        | 16× batch: 9% less time on one GPU, 17% less AL (Qwen3-4B).                                                                                                                                                                                                                               |
| Changing `--total-seq-len` at a fixed global batch | Compare served AL                                               | Qwen3-4B, 16K × 4 vs 8K × 8: −0.155 AL (two seeds); cause not isolated.                                                                                                                                                                                                                   |
| Weight decay when the batch changes                | —                                                               | Insufficient evidence for a scaling rule.                                                                                                                                                                                                                                                 |
| Picking a checkpoint or lr                         | Served AL                                                       | Validation loss favoured higher lrs.                                                                                                                                                                                                                                                      |

## Example commands

These commands follow the [training tutorial](../tutorials/train.md). Run each block in the same shell, starting with the shared settings:

```bash
MODEL=Qwen/Qwen3-4B
DATA=./output/qwen3_4b_data          # --output of `speculators prepare-data` (tutorial Step 1)
OUT=./output/qwen3_4b_dspark
TARGET_LAYER_IDS="1 9 17 25 33"      # pass the same ids to vLLM and to training
VLLM_ENDPOINT=http://localhost:8000/v1
```

**Online training (the default).** Start vLLM on its own GPU and leave it running; training requests hidden states from it as it goes:

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/launch_vllm.py train "$MODEL" \
  --target-layer-ids $TARGET_LAYER_IDS \
  -- --port 8000 &
HS_ARGS=(--vllm-endpoint "$VLLM_ENDPOINT")
```

**Offline training.** With the same vLLM server running, write all hidden states to disk once, then stop the server. Training reads the cache and needs no vLLM. Use this instead of the `HS_ARGS` line above:

```bash
speculators generate-offline-data \
  --preprocessed-data "$DATA" \
  --endpoint "$VLLM_ENDPOINT" \
  --output ./output/hidden_states
HS_ARGS=(--hidden-states-path ./output/hidden_states --on-missing raise)
```

These are the study's settings (one GPU, 134M slots per arm). Only accumulation, `--max-steps` (the update count) and the two learning rates change.

```bash
# $1 = --lr, $2 = --muon-lr, $3 = save path; uses ACCUM and STEPS
train() {
  torchrun --standalone --nproc_per_node 1 -m speculators.train \
    --verifier-name-or-path "$MODEL" --speculator-type dspark \
    --data-path "$DATA" "${HS_ARGS[@]}" --save-path "$3" \
    --block-size 16 --max-anchors 1024 --num-layers 5 \
    --target-layer-ids $TARGET_LAYER_IDS \
    --markov-rank 256 --markov-head-type vanilla \
    --enable-confidence-head --confidence-head-with-markov \
    --loss-fn '{"ce": 0.1, "tv": 0.9}' --confidence-head-alpha 1.0 \
    --dflash-decay-gamma 7.0 \
    --loss-implementation fused --per-position-loss-weight fixed-exp-decay \
    --optimizer muon --lr "$1" --muon-lr "$2" \
    --weight-decay 0.0 --muon-weight-decay 0.1 \
    --scheduler-type cosine --scheduler-warmup-ratio 0.04 --epochs 1 \
    --total-seq-len 8192 \
    --seed 0 --gradient-accumulation-steps "$ACCUM" --max-steps "$STEPS" \
    --train-data-ratio 0.99
}

# 16K slots per update, 8,192 updates, m = 1/2
ACCUM=2; STEPS=8192
train 3e-4 1.5e-3 "$OUT/a2_m0.5"
```

To test one step either side of the doubled 262K setting (`m` = ½, 1, 2), then compare the checkpoints by served acceptance length:

```bash
ACCUM=32; STEPS=512
for M in 0.5 1 2; do
  LR=$(awk -v m="$M" 'BEGIN { print 6e-4 * m }')
  MUON_LR=$(awk -v m="$M" 'BEGIN { print 3e-3 * m }')
  train "$LR" "$MUON_LR" "$OUT/a32_m$M"
done
```

Set these flags explicitly: on main, `--lr` defaults to 1e-3, `--muon-lr` falls back to `--lr`, `--weight-decay` is 0.01, `--scheduler-type` is `linear` and `--max-anchors` is 512.

For DFlash2, start from `examples/train/dflash2_qwen3_8b_ultrachat_online_5k.sh`, add `--optimizer muon`, and vary the same four settings. Our grid kept DFlash2 defaults (block 8).

## Terms

"Batch size" can mean three different counts. They do not move together when `--total-seq-len` or `--max-anchors` changes.

| Quantity                             | What it measures | Per optimizer update                                                      |
| ------------------------------------ | ---------------- | ------------------------------------------------------------------------- |
| Packed token slots                   | Compute batch    | `--total-seq-len` × data-parallel GPUs × `--gradient-accumulation-steps`  |
| Non-padding tokens                   | Data exposure    | The real tokens inside those slots; about 77% to 78% of slots in our data |
| Supervised positions (DFlash family) | Supervision      | Selected anchors × predicted positions per block                          |

`--max-anchors` × GPUs × accumulation × positions per block is only an **upper bound** on supervised positions: a micro-batch with few loss positions selects fewer anchors. Accumulation and the GPU count set the batch; there is no batch-size flag.

In the main runs only accumulation changed (one GPU, `--total-seq-len 8192`, `--max-anchors 1024`):

| `--gradient-accumulation-steps`                         | 2     | 8     | 32     |
| ------------------------------------------------------- | ----- | ----- | ------ |
| Packed slots per update                                 | 16K   | 65K   | 262K   |
| Non-padding tokens per update (approx.)                 | 12.8K | 51K   | 205K   |
| Anchor cap per update                                   | 2,048 | 8,192 | 32,768 |
| Updates over 134M slots (about 105M non-padding tokens) | 8,192 | 2,048 | 512    |

## Evidence

**Setup.** DSpark (5 layers, block 16) from scratch. Targets: Qwen3-4B, Qwen3.5-4B, Gemma 4 E4B, gpt-oss-20b; checks on Qwen3-0.6B, 1.7B and 32B. Data: 50,000 Tulu 3 prompts with Qwen3-8B responses. `m` scales both rates: `--muon-lr 3e-3×m --lr 6e-4×m`. Score: served acceptance length (AL), greedy, vLLM, GSM8K / HumanEval / MT-Bench (80 requests each).

### Learning-rate transfer from 16K to 262K slots per update

AL shortfall against the best tested 262K rate, when it is set from the best 16K rate by each rule. Seed 0.

| Target      | Keep lr | ×2    | ×4 (square root) | ×16 (linear) | Base `m=1` |
| ----------- | ------- | ----- | ---------------- | ------------ | ---------- |
| Qwen3-4B    | 0.195   | 0     | 0.113            | not run      | 0          |
| Gemma 4 E4B | 0.079   | 0     | 0.393            | not run      | 0          |
| Qwen3.5-4B  | not run | 0.020 | 0                | 0.575        | 0.020      |
| gpt-oss-20b | 0       | 0.027 | not run          | not run      | 0          |

On seed 0, doubling both learning rates came within 0.03 AL of the best tested large-batch setting on all four targets. On seed 1, it ranked first among the configurations we repeated on each target. The base `m=1` did as well; it is the same setting on three targets. On Qwen3-0.6B, doubling from `m=½` fell 0.079 short; on Qwen3-1.7B both batches preferred `m=1` (two seeds each). The 2× rule was read off the grid it is scored on.

### Optimizer updates

On Qwen3-4B, 16K and 262K runs of 512 updates each both preferred `m=1`. At 2,048 updates they did not: 16K and 65K preferred `m=½`, while 262K (at 4× the budget) did best at the highest tested, `m=2`. Update count alone does not determine the learning rate.

### What a larger batch cost

At a fixed token budget, a 16× batch lost AL even at its best tested learning rate:

| Targets                | AL lost                   |
| ---------------------- | ------------------------- |
| Four main targets      | 0.49 to 0.63 (14% to 22%) |
| Qwen3-0.6B (two seeds) | 0.71                      |
| Qwen3-32B (one seed)   | 0.67                      |
| Qwen3-1.7B (two seeds) | 0.59                      |

The gap held on a second seed and under sampled decoding. On one GPU the 16× batch saved only 9% of training time (Qwen3-4B, H100).

### Global batch split

At 65,536 packed slots and 2,048 updates (Qwen3-4B, two seeds), 16K × accumulation 4 scored 0.155 below 8K × accumulation 8, with supervised positions within 1%. Packing, supervision density, data per update and context length still differ, so the cause is not isolated. Details: [#1560](https://github.com/vllm-project/speculators/issues/1560#issuecomment-7983215944).

### Accumulation ramps

Five schedules that grow accumulation during training (Qwen3-4B, one seed each, all switching within the first third) scored below constant 16K and constant 65K, and all five scored above constant 262K. The trainer has no such option today, and late switches are untested.

### Training horizon

About 105M tokens is short (the published Qwen3-4B DSpark drafter scores 5.76 AL here, these runs about 3.5). At 4× the budget (Qwen3-4B, one seed), the 16×-batch gap was 0.19 AL (4.440 vs 4.246), against 0.606 at 1×. At 262K, `m=2` was the best tested setting, at the upper edge of the grid, so 0.19 is an upper bound only if the small-batch reference holds.

### Evaluation and checkpoint selection

Use served AL ([Evaluating Performance](../tutorials/evaluating_performance.md)), not validation loss.

- Validation loss picked a higher learning rate than served AL in 8 of 12 grid columns, never a lower one.
- `--save-best` keeps the lowest validation loss. The trainer-logged acceptance length proposed for `--best-metric` ([#1599](https://github.com/vllm-project/speculators/pull/1599)) differed from served AL in 7 of 12 columns.
- Two identical runs differed by 0.042 AL; we treated single-run gaps under 0.06 as ties.

### Weight decay

Scaling Muon's weight decay with batch size changed acceptance length by at most approximately 0.04 tokens on Qwen3-4B in our completed experiments. We therefore find insufficient evidence to recommend a weight-decay scaling rule.

### Gradient clipping

The runs kept `--max-grad-norm 1.0`, the default. At 512 updates, turning clipping off lowered AL in every cell by 0.08 to 0.16.

### DFlash2

Qwen3-4B, 1× budget, one seed, DFlash2 defaults (including block 8):

| Slots per update | `m=½` | `m=1` |
| ---------------- | ----- | ----- |
| 16K              | 3.294 | 3.241 |
| 262K             | 2.824 | 2.931 |

At 16K, `m=½` led by 0.053 (within noise); at 262K, doubling gained 0.107; the large batch lost 0.36 AL. Same direction as DSpark. In our evaluation, DFlash2 proposes 7 speculative tokens per step and DSpark proposes 16, so their absolute acceptance lengths are not directly comparable.

## Limits

- One data mixture, one schedule (cosine, 4% warmup), ~105M tokens per run, one GPU; three of four main targets near 4B.
- Sparse seeds: seed-0 grid, selected cells on seed 1; DFlash2 one seed. Two seed-1 weight-decay runs were lost.
- Not tested: separate Muon and AdamW rates, multi-GPU throughput, batch ratios other than 4× and 16×.
