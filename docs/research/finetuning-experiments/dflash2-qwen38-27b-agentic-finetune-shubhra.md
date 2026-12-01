---
title: "RedHatAI/Qwen3.8-27B-speculator.dflash2 on agentic traces — learning rate, layout, and weight averaging (@shubhra)"
tags:
  - DFlash2
  - Qwen3
---

<div class="entry-byline" markdown>
[![shubhra](https://github.com/shubhra.png?size=64){ .entry-avatar }](https://github.com/shubhra)
**[@shubhra](https://github.com/shubhra)** posted on **2026-12-01**
</div>

# RedHatAI/Qwen3.8-27B-speculator.dflash2 on agentic traces — learning rate, layout, and weight averaging (@shubhra)

## At a glance

|                        |                                                                                                                                                                                        |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tuned model**        | Local finetune of [RedHatAI/Qwen3.8-27B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2). The tuned weights were not uploaded.                      |
| **Verifier**           | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)                                                                                                                            |
| **Training dataset**   | [Unpublished] agentic traces rendered for Qwen3.8-27B. Per-trace: about 9,875 rows, already cut at 16,384 tokens. Per-response: 130,806 rows, same cap. Token totals were not counted. |
| **Evaluation dataset** | speedbench qualitative, acceptance length, temperature 0, thinking on. This is the setting behind the published card's speedbench acceptance table.                                    |
| **What varied**        | Fine-tune learning rate, per-trace vs per-response rows, epoch count, warmup, and a final 0.6/0.4 weight average with the published checkpoint.                                        |

| Evaluation dataset                                    | Acceptance length before      | After                                                                           | Change |
| ----------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------- | ------ |
| speedbench qualitative, unweighted mean of 11 subsets | 4.15 (published card, 2 d.p.) | 4.01 after the best finetune (AdamW 3.75e-5 / Muon 1.875e-4, epoch 1/2, ckpt 0) | −3.4%  |
| same, 0.6 published + 0.4 that checkpoint             | 4.15                          | 4.11                                                                            | −1.1%  |

Acceptance length = `1 + accepted speculative tokens / draft iterations`; the verifier bonus token is included. "Before" is the published card, not a re-measurement in this run.

## Reproduction

### 1. Environment

Speculators `65167c0465a78f70b703ed6d84802087708623fd` (`0.9.0a68`). Training vLLM 0.33.0, torch 2.14.0, transformers 5.16.1. 4× H100 for the trainer and 4× H100 for the hidden-state server (one later run used 2× H100 for the server and 4× H100 for training). FSDP on, gradient checkpointing on at sequence length 16,384.

### 2. Data preparation

The corpus was already templated. `prepare-data` was a passthrough of speculator-format rows (`input_ids`, `loss_mask`), clipped to 16,384 from the left, so the assistant span at the end was kept. `prepare_data_agentic.sh` is a local wrapper and is not in this repository, so this step cannot be rerun from the checkout. Per-trace rows were already capped at 16,384. Per-response was re-prepared at 16,384 after an 8,192 window dropped 31,960 of 130,806 rows.

### 3. Render server

```bash
python scripts/launch_vllm.py Qwen/Qwen3.8-27B \
  --target-layer-ids 5 19 33 47 61 \
  --port 8400 \
  --hidden-states-path "$RUN_ROOT/hidden-states" \
  -- \
  --tensor-parallel-size 2 --data-parallel-size 2 \
  --max-model-len 20000 --gpu-memory-utilization 0.90
```

### 4. Fine-tune

The swept values are the placeholders. Every arm started from the published checkpoint. `--scheduler-warmup-ratio` was unset except on the warmup arms.

```bash
torchrun --nproc_per_node 4 --standalone -m speculators.train \
  --speculator-type dflash2 \
  --from-pretrained RedHatAI/Qwen3.8-27B-speculator.dflash2 \
  --verifier-name-or-path Qwen/Qwen3.8-27B \
  --target-layer-ids 5 19 33 47 61 \
  --data-path prepared_${LAYOUT} \
  --total-seq-len 16384 --train-data-ratio 0.99 --max-anchors 1536 \
  --vllm-endpoint http://localhost:8400/v1 \
  --hidden-states-backend file --hidden-states-path "$RUN_ROOT/hidden-states" \
  --loss-fn ce --per-position-loss-weight dpace --dpace-alpha 0.5 \
  --selector-miss-policy strict \
  --optimizer muon --lr <ADAMW_LR> --muon-lr <MUON_LR> \
  --scheduler-type cosine --scheduler-warmup-ratio <WARMUP_OR_UNSET> \
  --epochs <1_OR_2> --checkpoint-freq 0.5 \
  --gradient-checkpointing --fsdp-shard \
  --block-size 8 --seed 42
```

The weight-average arm is not a training command. It is `0.6 * published + 0.4 *` the epoch-1/2 checkpoint of the AdamW 3.75e-5 / Muon 1.875e-4 run (`checkpoints/0`, global step 1508).

### 5. Evaluation server

Acceptance was measured with the same speedbench qualitative harness used for the published card, not a new throughput sweep. The `launch_vllm.py eval` command and the evaluation server settings (port, parallel size, memory utilization) were not recorded. They are unknown, and the training server above should not be assumed.

### 6. Evaluate

The acceptance tables (`acceptance_length`, `acceptance_at_pos_0` … `acceptance_at_pos_6`) are the measurement. Provenance files from training (`train_command.txt`, speculators SHA) were kept on the checkpoint directories. Eval provenance was not copied into this note.

## Summary

A pure agentic finetune did not beat the published draft on speedbench. The closest gradient update, one epoch at 16× below the from-scratch AdamW rate (3.75e-5 vs 6e-4) and 16× below the from-scratch Muon rate (1.875e-4 vs 0.003), was still about 0.14 acceptance length under the card. Averaging that checkpoint back with the published weights at 0.6/0.4 recovered most of the drop.

## Results

Unweighted mean of the 11 speedbench qualitative subsets. Per-trace unless noted. "Before" is the published card (4.15).

| Arm                                                                  | Steps | Acceptance length | Change vs. before |
| -------------------------------------------------------------------- | ----- | ----------------- | ----------------- |
| before (published card)                                              | —     | 4.15              | —                 |
| AdamW 7.5e-5, Muon 3.75e-4, epoch 1/2, ckpt 0                        | ~1508 | 3.57              | −0.58             |
| AdamW 7.5e-5, Muon 3.75e-4, epoch 2/2, ckpt 1                        | ~3016 | 3.60              | −0.55             |
| AdamW 3.75e-5, Muon 1.875e-4, epoch 1/2, ckpt 0                      | 1508  | 4.01              | −0.14             |
| AdamW 3.75e-5, Muon 1.875e-4, epoch 2/2, ckpt 1                      | 3012  | 3.97              | −0.18             |
| AdamW 3.75e-5, Muon 1.88e-4, warmup 0.05, epoch 1/2                  | 1508  | 3.57              | −0.58             |
| AdamW 3.75e-5, Muon 1.88e-4, warmup 0.05, epoch 2/2                  | ~3016 | 3.61              | −0.54             |
| AdamW 7.5e-5, Muon 3.75e-4, warmup 0.05, epoch 1/2                   | 1508  | 3.49              | −0.66             |
| AdamW 7.5e-5, Muon 3.75e-4, warmup 0.05, epoch 2/2                   | ~3016 | 3.61              | −0.54             |
| AdamW 3.75e-5, Muon 1.88e-4, warmup 0.20, epoch 2/2, ckpt 1          | ~3016 | 3.97              | −0.18             |
| AdamW 1.87e-5, Muon **9.37e-4** (10× the intended 9.375e-5), 1 epoch | 1508  | 2.93              | −1.22             |
| per-response, seq 8192, AdamW 7.5e-5, Muon 3.75e-4, epoch 2/2        | ~33k  | 2.65              | −1.50             |
| per-response, seq 16384, AdamW 7.5e-5, Muon 3.75e-4, 1 epoch         | 14159 | 2.91              | −1.24             |
| 0.6 published + 0.4 of the 3.75e-5 epoch-1/2 checkpoint              | —     | 4.11              | −0.04             |

Per subset for the published card, the best finetune, and the average:

| Subset        | Published | Finetune epoch 1/2, ckpt 0 | 0.6 / 0.4 average |
| ------------- | --------- | -------------------------- | ----------------- |
| Coding        | 4.08      | 3.93                       | 4.06              |
| Humanities    | 4.19      | 4.09                       | 4.20              |
| Math          | 3.78      | 3.62                       | 3.75              |
| Multilingual  | 4.30      | 4.12                       | 4.27              |
| QA            | 4.47      | 4.21                       | 4.20              |
| RAG           | 4.73      | 4.61                       | 4.84              |
| Reasoning     | 4.14      | 4.04                       | 4.08              |
| Roleplay      | 3.85      | 3.78                       | 3.83              |
| STEM          | 3.92      | 3.78                       | 3.88              |
| Summarization | 4.51      | 4.37                       | 4.43              |
| Writing       | 3.71      | 3.61                       | 3.64              |

The average is the measured acceptance of the mixed weights, not the arithmetic mean of the two acceptance lengths. It sits above both parents on RAG (4.84 vs 4.73 and 4.61) and humanities (4.20 vs 4.19 and 4.09), and just under the finetune on QA (4.20 vs 4.21).

### Separate run ([Helen Zhao](https://github.com/shanjiaz))

Not part of the sweep above. This case fine-tuned a Qwen3.8-27B DFlash2 draft at AdamW 3e-6 and Muon 1.5e-5. On Terminal-Bench 2.1 (89 tasks, `reasoning_effort` xhigh), acceptance length went from 3.387 on the published checkpoint to 3.471 (+2.47%), with most of the gain in later draft positions. Temperature, top-p, and top-k for that eval were not recorded in this note, so the delta is the reported Terminal-Bench 2.1 result and not a confirmed matched comparison on sampling. Speedbench acceptance stayed about flat: overall 3.024 to 3.041 (+0.55%), up in most categories, down on summarization and roleplay. The reported data-preprocessing issue is that `reasoning_effort` was not replayed when the checkpoint was rendered. The fix is [speculators#1440](https://github.com/vllm-project/speculators/pull/1440).

In this case the speedbench baseline was measured at temperature 1, top-p 0.95, top-k 20, with thinking on. The tables above use temperature 0, also with thinking on. The same published checkpoint scores about 4.15 at temperature 0 and 3.024 at temperature 1, so the two baselines are not a matched comparison.

| Speedbench category | Original AL | Fine-tuned AL | Change |
| ------------------- | ----------- | ------------- | ------ |
| Coding              | 3.269       | 3.273         | +0.12% |
| Humanities          | 2.843       | 2.847         | +0.12% |
| Math                | 3.014       | 3.022         | +0.26% |
| QA                  | 2.982       | 3.017         | +1.18% |
| RAG                 | 3.714       | 3.854         | +3.77% |
| Reasoning           | 3.154       | 3.171         | +0.54% |
| STEM                | 2.861       | 2.881         | +0.71% |
| Writing             | 2.865       | 2.887         | +0.77% |
| Multilingual        | 3.436       | 3.463         | +0.77% |
| Summarization       | 3.875       | 3.817         | −1.49% |
| Roleplay            | 2.718       | 2.707         | −0.40% |
| Overall             | 3.024       | 3.041         | +0.55% |

| Draft position | Original | Fine-tuned | Change   |
| -------------- | -------- | ---------- | -------- |
| 1              | 71.22%   | 71.44%     | +0.22 pp |
| 2              | 50.99%   | 51.77%     | +0.79 pp |
| 3              | 37.34%   | 38.55%     | +1.21 pp |
| 4              | 27.96%   | 29.42%     | +1.46 pp |
| 5              | 21.41%   | 22.99%     | +1.58 pp |
| 6              | 16.69%   | 18.26%     | +1.57 pp |
| 7              | 13.12%   | 14.67%     | +1.54 pp |

## Observations

The from-scratch rates are AdamW 6e-4 and Muon 0.003. Eight times below that on AdamW, 7.5e-5, already cost about 0.5 acceptance length in one epoch of per-trace data. Halving again, to 3.75e-5 / 1.875e-4, was the only arm that stayed within about 0.2. A second epoch at that rate was slightly worse, not better. Warmup at 0.05 made both learning rates worse. Warmup at 0.20, scored at epoch 2/2, landed on the same 3.97 as the no-warmup second epoch.

Per-response rows are one assistant turn plus history, so an epoch is about 14,000 steps instead of about 1,500. At 7.5e-5 that overwrote the draft further. An 8,192-token window on that file was also the wrong cut: it kept the prefix and dropped the supervised span for 31,960 rows.

The 1.87e-5 arm did not test a lower rate. Its Muon learning rate was logged as 9.37e-4, ten times the 9.375e-5 that matches a 5× Muon ratio.

The separate run is the other point on the curve: two orders of magnitude below the from-scratch rate, speedbench did not move at temperature 1, and the agentic eval did. The gain showed up at later draft positions. That run still has the `reasoning_effort` rendering bug until #1440.

Not measured here: agentic acceptance of the 0.6/0.4 average, and epoch 1/2 of the 0.20-warmup run.

## Setup

- Starting checkpoint: [RedHatAI/Qwen3.8-27B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2). Verifier: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- Optimizer: Muon. AdamW learning rate and Muon learning rate are the swept pair. Weight decay stayed at the trainer default (0.01). Schedule: cosine. Warmup ratio unset, except 0.05 and 0.20 on the arms labeled as such.
- Loss: `ce`, fused. Per-position weight `dpace` with `dpace_alpha` 0.5. Selector loss weight 1.0, miss policy `strict`.
- Seed 42. Sequence length 16,384. Max anchors 1,536. Block size 8. Train split 0.99. World size 4, FSDP, gradient checkpointing. Target layers `5, 19, 33, 47, 61`.
- Corpus: [Unpublished] agentic traces. Per-trace is one row per task, about 9,875 rows. Per-response is one row per assistant turn, 130,806 rows. Both were already capped at 16,384.
- Speculators `65167c0465a78f70b703ed6d84802087708623fd`, version `0.9.0a68`.
- The separate arm differs in learning rate (AdamW 3e-6, Muon 1.5e-5) and in sampling: speedbench acceptance there is temperature 1, top-p 0.95, top-k 20, rather than temperature 0. It also includes the preprocessing bug above. It is not a matched arm of this sweep.
