---
title: "Qwen/Qwen3-8B speculator — verifier precision sweep BF16…NVFP4 (@shangrilar)"
tags:
  - DFlash2
  - Qwen3
  - Quantization
  - NVFP4
  - FP8
---

<div class="entry-byline" markdown>
[![shangrilar](https://github.com/shangrilar.png?size=64){ .entry-avatar }](https://github.com/shangrilar)
**[@shangrilar](https://github.com/shangrilar)** posted on **2026-12-09**
</div>

# Qwen/Qwen3-8B speculator — verifier precision sweep BF16…NVFP4 (@shangrilar)

## At a glance

|                         |                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Verifier**            | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (BF16), [RedHatAI/Qwen3-8B-FP8-dynamic](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic) (FP8), [RedHatAI/Qwen3-8B-NVFP4](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4) (NVFP4)                                                                                                                                                                                                                               |
| **Speculator**          | DFlash2, trained from scratch (5 draft layers, `block_size=8`, depth 7), plus 5,000-step `--from-pretrained` continued-adaptation arms                                                                                                                                                                                                                                                                                                                                     |
| **Training dataset**    | [inference-optimization/Qwen3-8B-Regenerated-Collection](https://huggingface.co/datasets/inference-optimization/Qwen3-8B-Regenerated-Collection) (8-file balanced mix), 30,000 train / 500 val rows (91,036,497 total tokens; 86,154,044 supervised)                                                                                                                                                                                                                       |
| **Evaluation dataset**  | [RedHatAI/speculator_benchmarks](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks), 9 subsets (924 prompts), greedy (`temperature=0.0`) and sampled (`temperature=0.6`, `top_p=0.95`, `top_k=20`), `max_tokens=128`                                                                                                                                                                                                                                          |
| **Knob swept**          | Online training verifier precision: BF16, FP8-dynamic, NVFP4 (plus BF16 → NVFP4 and BF16 → BF16 `+5,000`-step continued adaptation)                                                                                                                                                                                                                                                                                                                                        |
| **Values tried**        | 3 from-scratch arms at 13,851 steps (1 epoch) + 2 continued-adaptation arms at 18,851 total steps (`+5,000` steps at `lr=1e-4`), each evaluated on all 3 serving verifier precisions                                                                                                                                                                                                                                                                                       |
| **Recommended value**   | **FP8-dynamic** for single-stage from-scratch base training (matches BF16 acceptance across all 3 verifiers while training 5.9% faster with 8.45 GiB lower peak colocated VRAM); **BF16/FP8 → short NVFP4 adaptation** when continuing low-LR annealing for NVFP4 deployment (matches BF16 continuation under greedy decoding while running 18.2% faster with 8.97 GiB lower peak VRAM, and adds +0.0204 AL with a 44% smaller `NVFP4 - BF16` drop under `T=0.6` sampling) |
| **Other knobs held at** | `speculators@050f6a1c`, `vllm==0.35.0`, Muon (`lr=3e-4` base / `1e-4` continued, cosine, 5% warmup), `block_size=8`, `max_anchors=1024`, `total_seq_len=8192`, `seed=42`, `1× NVIDIA B200`                                                                                                                                                                                                                                                                                 |

| Training verifier arm                                 |          Steps | AL on BF16 (greedy / T=0.6) | AL on FP8 (greedy / T=0.6) | AL on NVFP4 (greedy / T=0.6) | Change vs. BF16 baseline (NVFP4 greedy) |
| ----------------------------------------------------- | -------------: | --------------------------: | -------------------------: | ---------------------------: | --------------------------------------: |
| `arm_a_bf16` (BF16 baseline)                          |         13,851 |             2.8891 / 2.8521 |            2.8924 / 2.8466 |              2.8550 / 2.8232 |                                       — |
| **`arm_b_fp8` (FP8-dynamic, recommended 1-stage)**    |     **13,851** |         **2.8980 / 2.8493** |        **2.9072 / 2.8489** |          **2.8565 / 2.8197** |                       **+0.0015 (tie)** |
| `arm_c_nvfp4` (NVFP4 from scratch)                    |         13,851 |             2.8656 / 2.8316 |            2.8683 / 2.8256 |              2.8531 / 2.8073 |                           -0.0019 (tie) |
| `arm_d_bf16_to_nvfp4` (Arm A → NVFP4, `lr=1e-4`)      | 18,851 (`+5k`) |             2.9952 / 2.9488 |            2.9927 / 2.9552 |              2.9557 / 2.9228 |            +0.1007 (-0.0026 vs. `A+5k`) |
| `arm_a_plus5k_bf16` (Arm A → BF16 control, `lr=1e-4`) | 18,851 (`+5k`) |             2.9927 / 2.9486 |            2.9978 / 2.9520 |              2.9583 / 2.9024 |          +0.1033 (matched-step control) |

Acceptance length = `1 + accepted speculative tokens / draft iterations`; the verifier bonus token is included (ceiling `8.0` at `num_speculative_tokens=7`). Measured across all 9 subsets (924 prompts) of `RedHatAI/speculator_benchmarks` at both greedy (`temperature=0.0`) and Qwen3 recommended sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20`).

## Reproduction

### 1. Environment

- Hardware: `1× NVIDIA B200` (`183,359 MiB` VRAM, NVIDIA driver `620.70.06`, CUDA driver `13.5` / runtime `13.2`).
- Software: `speculators` commit `050f6a1c75b6debd9ed6b18d751a3e04585a6337`, `vllm==0.35.0` (built on `vllm/vllm-openai:v0.35.0`), `torch==2.14.0+cu130` (CUDA `13.0`), `transformers==5.25.1`, `compressed-tensors==0.20.1`.
- Offline environments using `transformers==5.25.1` require `USE_HUB_KERNELS=0` when loading checkpoints via `--from-pretrained` so `from_pretrained()` does not attempt to fetch `kernels-community/liger-kernels` from the Hub.

### 2. Data preparation

We sampled a balanced 30,500-row Arrow dataset (30,000 train / 500 val; 3,750 train and 62–63 val rows per file) from the 8 regenerated Qwen3-8B files in [inference-optimization/Qwen3-8B-Regenerated-Collection](https://huggingface.co/datasets/inference-optimization/Qwen3-8B-Regenerated-Collection) (revision `1adb0312430e1dc6b04ff5f8b9a8a34c0a1f294f`), tokenized with `Qwen/Qwen3-8B` chat templates and assistant-only loss masks capped at `8192` tokens (`min_valid_tokens=8`). No response regeneration was run because the source collection is already regenerated by `Qwen/Qwen3-8B`. See `## Setup` for the exact 8 source JSONL filenames and row counts.

```bash
# Equivalent standard CLI flow for preparing raw JSONL conversations (requires a running render server):
speculators prepare-data \
  --model Qwen/Qwen3-8B \
  --data <mixture_jsonl_1> --data <mixture_jsonl_2> \
  --render-endpoint http://127.0.0.1:8000 \
  --output data/qwen3_8b_regen_30k \
  --seq-length 8192 \
  --minimum-valid-tokens 8 \
  --seed 42
```

### 3. Render server

Serves verifier hidden states during online training, colocated on the same `1× B200` as the trainer. Set `<VERIFIER>` to `Qwen/Qwen3-8B` (`--gpu-memory-utilization 0.30`), `RedHatAI/Qwen3-8B-FP8-dynamic` (`0.25`), or `RedHatAI/Qwen3-8B-NVFP4` (`0.25`). Note `--max-model-len 8256` (`seq_length + 64`) is required so full `8192`-token sequences do not trigger HTTP `400` (`max_tokens=0`). Passing `--target-layer-ids 2 18 33` resolves to `[2, 18, 33, 36]` because `launch_vllm.py` appends the final layer (`num_hidden_layers=36`) by default.

```bash
python scripts/launch_vllm.py train <VERIFIER> \
  --target-layer-ids 2 18 33 \
  --hidden-states-backend file \
  --hidden-states-path hidden_states \
  -- \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization <0.30_OR_0.25> \
  --max-model-len 8256 \
  --max-num-seqs 16
```

### 4. Train

For single-stage base training (`arm_a_bf16`, `arm_b_fp8`, `arm_c_nvfp4`), substitute `<VERIFIER>` with the matching verifier ID and set `--lr 3e-4 --max-steps 25000` (1 epoch of the 30,000 packed rows finishes at `13,851` optimizer steps before reaching the 25,000 cap).

```bash
USE_HUB_KERNELS=0 python -m torch.distributed.run --standalone --nproc_per_node 1 \
  -m speculators.train \
  --verifier-name-or-path <VERIFIER> \
  --data-path data/qwen3_8b_regen_30k \
  --vllm-endpoint http://127.0.0.1:8000/v1 \
  --hidden-states-backend file \
  --hidden-states-path hidden_states \
  --save-path runs/<ARM>/checkpoints \
  --log-dir runs/<ARM>/logs \
  --speculator-type dflash2 \
  --num-layers 5 \
  --block-size 8 \
  --max-anchors 1024 \
  --target-layer-ids 2 18 33 \
  --total-seq-len 8192 \
  --train-data-ratio 0.9836066 \
  --epochs 1 \
  --max-steps 25000 \
  --checkpoint-freq 0.1667 \
  --optimizer muon \
  --lr 3e-4 \
  --scheduler-type cosine \
  --scheduler-warmup-ratio 0.05 \
  --log-freq 25 \
  --seed 42 \
  --num-workers 4 \
  --prefetch-factor 2 \
  --on-missing generate \
  --no-resume-from-checkpoint
```

For the Stage 2 continued-adaptation arms (`arm_d_bf16_to_nvfp4` against `RedHatAI/Qwen3-8B-NVFP4` and the matched-step control `arm_a_plus5k_bf16` against `Qwen/Qwen3-8B`), omit `--num-layers 5`, add `--from-pretrained runs/arm_a_bf16/checkpoints/0`, and set `--lr 1e-4 --max-steps 5000 --checkpoint-freq 0.0833`.

### 5. Evaluation server

All drafters and the target-only baseline for a given serving verifier ran sequentially on the same physical `1× B200` GPU. For target-only baselines, omit `--speculative-config` and `--per-request-spec-decode-metrics`. In `vllm==0.35.0`, `DFlash2DraftModel` checkpoints are served with `"method":"dflash"`.

```bash
vllm serve <SERVING_VERIFIER> \
  --host 127.0.0.1 \
  --port 8001 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8448 \
  --max-num-seqs 64 \
  --speculative-config '{"model":"runs/<ARM>/checkpoints/0","num_speculative_tokens":7,"method":"dflash"}' \
  --per-request-spec-decode-metrics summary
```

### 6. Evaluate

After a 3-prompt warmup (`max_tokens=32`, greedy), we evaluated all 9 subsets (924 prompts) of [RedHatAI/speculator_benchmarks](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks) (revision `2ae86affa2cb97a972b7fc681dd51c04fbff083e`) via a custom async OpenAI client + vLLM Prometheus `/metrics` diff harness at `max_tokens=128` and concurrency `16` under both greedy (`temperature=0.0`, `top_p=1.0`, `top_k=-1`) and Qwen3 recommended sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20`), reading acceptance counters directly from vLLM Prometheus `/metrics` diffs around each subset. For end-to-end throughput and inter-token latency (ITL), we ran streaming greedy (`temperature=0.0`, `max_tokens=128`) sweeps at `C=1` (16 prompts), `C=8` (64 prompts), and `C=32` (64 prompts) drawn evenly from `HumanEval`, `math_reasoning`, and `writing`.

```bash
# Equivalent speculators AIPerf evaluation CLI (e.g., SPEED-Bench qualitative acceptance):
python scripts/evaluate/evaluate.py acceptance \
  --dataset qualitative \
  --model <SERVING_VERIFIER> \
  --url http://127.0.0.1:8001 \
  --output-artifact-dir results/<SERVING_VERIFIER>/<ARM> \
  --extra-inputs '{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_completion_tokens": 128}'
```

**Provenance artifacts:** These runs were executed via an automated experiment harness that did not pass `--provenance-dir` to `scripts/launch_vllm.py`, so `vllm_command.txt`, `vllm.patch`, `checkpoint_sha256.txt`, and `drafter_checkpoint_sha256.txt` were not generated. Likewise, `eval_command.txt` was not generated because `RedHatAI/speculator_benchmarks` was evaluated with a custom async OpenAI/Prometheus harness rather than `scripts/evaluate/evaluate.py`, and `speculators.patch` was not captured because `speculators` ran unpatched at `050f6a1c75b6debd9ed6b18d751a3e04585a6337`. Full model/dataset revision SHAs, `speculators` commit SHA, and unpatched package versions are pinned in `## Setup`.

## Summary

We evaluated how online verifier precision during DFlash2 base training (BF16 vs. FP8-dynamic vs. NVFP4) affects training cost and cross-precision serving transfer on `Qwen/Qwen3-8B` across all 9 subsets of `RedHatAI/speculator_benchmarks` (`29,304` completed evaluation requests, `0` errors). This entry leads with the 1-epoch base-training verifier precision sweep (Arms A/B/C) and also includes a `--from-pretrained` `+5,000`-step continued-adaptation comparison (`arm_d_bf16_to_nvfp4` vs. matched-step control `arm_a_plus5k_bf16`), spanning both base training and fine-tuning phases in one matrix.

Practical guidance from this single-seed `Qwen3-8B` study:

- **Deploying on BF16 or FP8:** Train directly against `RedHatAI/Qwen3-8B-FP8-dynamic` (`arm_b_fp8`). BF16 ↔ FP8 cross-precision transfer loss was under `0.01 AL` (within single-run noise) in both directions under both greedy and `T=0.6` sampling, while `arm_b_fp8` trained 5.9% faster with `8.45 GiB` lower peak colocated VRAM and matched or slightly exceeded `arm_a_bf16` on all three verifiers (`FP8` greedy AL `2.9072` vs. `2.8924`; `C=1` `799.2 tok/s`, `2.53×` over FP8 target-only).
- **Deploying on NVFP4 (single-stage):** From-scratch NVFP4 training (`arm_c_nvfp4`) ran 12.9% faster than BF16 and reduced the `NVFP4 - BF16` precision-shift gap from `-0.0341` to `-0.0125` greedy AL, gaining `+0.0789 AL` on NVFP4 `math_reasoning` (`4.1007` vs. `4.0218`). However, higher validation loss (`1.545` vs. `1.528`) offset that gain on other subsets, leaving aggregate NVFP4 AL tied with `arm_a_bf16` (`2.8531` vs. `2.8550` greedy; `2.8073` vs. `2.8232` at `T=0.6`).
- **Deploying on NVFP4 (two-stage adaptation):** Continuing `arm_a_bf16` for 5,000 steps (`27.6 min`) against the NVFP4 verifier at `lr=1e-4` (`arm_d_bf16_to_nvfp4`) vs. continuing for the same 5,000 steps against BF16 (`arm_a_plus5k_bf16`, `33.8 min`) separates low-LR annealing from precision alignment. Under greedy decoding (`T=0.0`), both `18,851`-step arms tie on all three verifiers (`BF16`: `2.9952` vs. `2.9927`; `FP8`: `2.9927` vs. `2.9978`; `NVFP4`: `2.9557` vs. `2.9583`) and on NVFP4 `math_reasoning` (`4.2349` vs. `4.2352`), showing that the `+0.10 AL` greedy jump over 1-epoch `arm_a_bf16` comes from low-LR annealing rather than precision alignment alone — while running that continuation against NVFP4 runs `18.2%` faster wall-clock (`0.2971` vs. `0.3592 s/step`) with `8.97 GiB` lower peak colocated VRAM (`79.55` vs. `88.52 GiB`). Under Qwen3 recommended sampling (`T=0.6, top_p=0.95, top_k=20`), both arms still tie on BF16 (`2.9488` vs. `2.9486`) and FP8 (`2.9552` vs. `2.9520`), but BF16-only continuation widens the `NVFP4 - BF16` sampling drop from `-0.0289` (`arm_a_bf16`) to `-0.0462` (`2.9486` → `2.9024`), whereas `arm_d_bf16_to_nvfp4` holds the drop at `-0.0260` (`44%` smaller) and outperforms `arm_a_plus5k_bf16` on NVFP4 sampling by `+0.0204 AL` (`2.9228` vs. `2.9024`, ahead on 7 of 9 subsets). Because these are single-seed runs without multi-seed variance, this `+0.0204 AL` sampling divergence is consistent with rejection-sampling sensitivity to calibrated target probabilities rather than standalone statistical proof.

## Results

All runs used `seed=42` on `1× NVIDIA B200` with zero NaN/Inf steps and zero HTTP errors during hidden-state extraction or evaluation. No multi-seed run-to-run variance was collected; based on subset-level jitter across decoding regimes, we treat aggregate differences smaller than `0.01 AL` as ties and do not rank arms within that band.

### Training efficiency and convergence

Stage 1 arms (`arm_a_bf16`, `arm_b_fp8`, `arm_c_nvfp4`) are matched at 1 full epoch (`13,851` packed optimizer steps, `lr=3e-4`). Stage 2 arms (`arm_d_bf16_to_nvfp4`, `arm_a_plus5k_bf16`) initialize from `arm_a_bf16` and run `+5,000` additional steps at `lr=1e-4` (`18,851` total steps).

| Arm                   | Online verifier            |             Steps | LR         |         Container wall time | Steady step time (tok/s) | Peak colocated VRAM (extractor / delta) | `val/loss` | `val/eal` | `val/pos1_acc` | `val/oracle_al@16` |
| --------------------- | -------------------------- | ----------------: | ---------- | --------------------------: | -----------------------: | --------------------------------------: | ---------: | --------: | -------------: | -----------------: |
| `arm_a_bf16`          | `Qwen3-8B` (BF16)          |            13,851 | `3e-4`     |            5,631.5s (93.9m) |       0.3758s (17,423.5) |              102.17 GiB (51.88 / 50.29) |      1.528 |     3.724 |          79.2% |              5.966 |
| **`arm_b_fp8`**       | **`Qwen3-8B-FP8-dynamic`** |        **13,851** | **`3e-4`** | **5,302.0s (88.4m, -5.9%)** |   **0.3466s (18,815.3)** |           **93.72 GiB (42.96 / 50.76)** |  **1.528** | **3.723** |      **79.3%** |          **5.968** |
| `arm_c_nvfp4`         | `Qwen3-8B-NVFP4`           |            13,851 | `3e-4`     |    4,906.1s (81.8m, -12.9%) |       0.3157s (20,605.0) |               93.80 GiB (43.29 / 50.51) |      1.545 |     3.673 |          78.6% |              5.916 |
| `arm_d_bf16_to_nvfp4` | `Arm A → NVFP4`            | `+5,000` (18,851) | `1e-4`     |    1,658.2s (27.6m, -18.2%) |       0.2971s (22,161.0) |               79.55 GiB (43.28 / 36.27) |      1.473 |     3.811 |          80.2% |              6.036 |
| `arm_a_plus5k_bf16`   | `Arm A → BF16`             | `+5,000` (18,851) | `1e-4`     |            2,026.8s (33.8m) |       0.3592s (18,467.8) |               88.52 GiB (51.88 / 36.64) |      1.456 |     3.858 |          80.6% |              6.077 |

*Note: Stage 1 wall-time deltas (`-5.9%`, `-12.9%`) are relative to `arm_a_bf16`; Stage 2 container wall-time delta (`-18.2%`, `1,658.23s` vs. `2,026.77s`; pure `train_wall_s` `-16.4%`, `1,612.8s` vs. `1,930.0s`) is `arm_d_bf16_to_nvfp4` relative to matched-step `arm_a_plus5k_bf16`. Validation metrics (`val/loss`, `val/eal`, `val/pos1_acc`, `val/oracle_al@16`) are measured against each arm's own online training verifier.*

### Cross-precision acceptance length matrix (3 verifiers × 5 drafters)

Weighted aggregate acceptance length across all 9 subsets (924 prompts, `max_tokens=128`, `AL = 1 + total_accepted_tokens / total_drafts`, bonus token included). Precision-shift rows report `AL(serving_v) - AL(serving_bf16)` for each fixed drafter.

#### Greedy decoding (`temperature=0.0`)

| Serving verifier \\ Drafter               | `arm_a_bf16` (13.85k) | **`arm_b_fp8` (13.85k)** | `arm_c_nvfp4` (13.85k) | `arm_d_bf16_to_nvfp4` (18.85k) | `arm_a_plus5k_bf16` (18.85k) |
| ----------------------------------------- | --------------------: | -----------------------: | ---------------------: | -----------------------------: | ---------------------------: |
| **BF16** (`Qwen/Qwen3-8B`)                |                2.8891 |               **2.8980** |                 2.8656 |                         2.9952 |                       2.9927 |
| **FP8** (`RedHatAI/Qwen3-8B-FP8-dynamic`) |                2.8924 |               **2.9072** |                 2.8683 |                         2.9927 |                       2.9978 |
| **NVFP4** (`RedHatAI/Qwen3-8B-NVFP4`)     |                2.8550 |               **2.8565** |                 2.8531 |                         2.9557 |                       2.9583 |
| *Precision shift `FP8 - BF16`*            |               +0.0033 |                  +0.0092 |                +0.0027 |                        -0.0025 |                      +0.0051 |
| *Precision shift `NVFP4 - BF16`*          |               -0.0341 |                  -0.0415 |                -0.0125 |                        -0.0395 |                      -0.0344 |

#### Qwen3 recommended sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20`)

| Serving verifier \\ Drafter               | `arm_a_bf16` (13.85k) | **`arm_b_fp8` (13.85k)** | `arm_c_nvfp4` (13.85k) | `arm_d_bf16_to_nvfp4` (18.85k) | `arm_a_plus5k_bf16` (18.85k) |
| ----------------------------------------- | --------------------: | -----------------------: | ---------------------: | -----------------------------: | ---------------------------: |
| **BF16** (`Qwen/Qwen3-8B`)                |                2.8521 |               **2.8493** |                 2.8316 |                         2.9488 |                       2.9486 |
| **FP8** (`RedHatAI/Qwen3-8B-FP8-dynamic`) |                2.8466 |               **2.8489** |                 2.8256 |                         2.9552 |                       2.9520 |
| **NVFP4** (`RedHatAI/Qwen3-8B-NVFP4`)     |                2.8232 |               **2.8197** |                 2.8073 |                         2.9228 |                       2.9024 |
| *Precision shift `FP8 - BF16`*            |               -0.0055 |                  -0.0004 |                -0.0060 |                        +0.0064 |                      +0.0034 |
| *Precision shift `NVFP4 - BF16`*          |               -0.0289 |                  -0.0296 |                -0.0243 |                        -0.0260 |                      -0.0462 |

### Precision-shift analysis and per-subset breakdown

#### Greedy decoding (`temperature=0.0`)

Aggregate NVFP4 acceptance hides a pronounced subset-level divergence. Under greedy decoding (`temperature=0.0`), moving `arm_a_bf16` from BF16 serving to NVFP4 serving drops `math_reasoning` by `-0.1570 AL` (`4.1788` → `4.0218`), more than `4.6×` larger than the aggregate shift (`-0.0341`). Training from scratch against NVFP4 (`arm_c_nvfp4`) recovers `+0.0789 AL` on NVFP4 `math_reasoning` (`4.1007` vs. `4.0218`), while trailing `arm_a_bf16` on `rag` (`-0.0403`), `HumanEval` (`-0.0268`), and `qa` (`-0.0195`). At `18,851` steps, `arm_d_bf16_to_nvfp4` and `arm_a_plus5k_bf16` tie closely across all 9 NVFP4 subsets under greedy decoding (`math_reasoning` `4.2349` vs. `4.2352`, `D - (A+5k)` within `-0.0134` to `+0.0058` on every subset).

| Subset           | Prompts | NVFP4: `A` | NVFP4: `B` | NVFP4: `C` | NVFP4: `D` | NVFP4: `A+5k` | `C - A` (NVFP4) | `D - A` (NVFP4) | `D - (A+5k)` (NVFP4) | BF16: `A` | `A` Shift (`NVFP4 - BF16`) |
| ---------------- | ------: | ---------: | ---------: | ---------: | ---------: | ------------: | --------------: | --------------: | -------------------: | --------: | -------------------------: |
| `math_reasoning` |      80 |     4.0218 |     4.0826 |     4.1007 |     4.2349 |        4.2352 |         +0.0789 |         +0.2131 |              -0.0003 |    4.1788 |                    -0.1570 |
| `HumanEval`      |     164 |     3.4689 |     3.4567 |     3.4421 |     3.5986 |        3.6034 |         -0.0268 |         +0.1297 |              -0.0048 |    3.4905 |                    -0.0216 |
| `question`       |      80 |     2.8298 |     2.8337 |     2.8416 |     2.9234 |        2.9368 |         +0.0118 |         +0.0936 |              -0.0134 |    2.8889 |                    -0.0591 |
| `writing`        |      80 |     2.8200 |     2.8316 |     2.8372 |     2.9270 |        2.9388 |         +0.0172 |         +0.1070 |              -0.0118 |    2.9081 |                    -0.0881 |
| `rag`            |      80 |     2.8100 |     2.7957 |     2.7697 |     2.9128 |        2.9087 |         -0.0403 |         +0.1028 |              +0.0041 |    2.8473 |                    -0.0373 |
| `tool_call`      |     200 |     2.7444 |     2.7556 |     2.7506 |     2.8393 |        2.8335 |         +0.0062 |         +0.0949 |              +0.0058 |    2.7615 |                    -0.0171 |
| `summarization`  |      80 |     2.4971 |     2.5059 |     2.4917 |     2.5745 |        2.5791 |         -0.0054 |         +0.0774 |              -0.0046 |    2.5432 |                    -0.0461 |
| `qa`             |      80 |     2.4456 |     2.4244 |     2.4261 |     2.4847 |        2.4904 |         -0.0195 |         +0.0391 |              -0.0057 |    2.4421 |                    +0.0035 |
| `translation`    |      80 |     2.3643 |     2.3573 |     2.3665 |     2.4707 |        2.4727 |         +0.0022 |         +0.1064 |              -0.0020 |    2.3643 |                     0.0000 |

#### Qwen3 recommended sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20`)

Under Qwen3 recommended sampling, `arm_a_bf16` still drops `-0.1013 AL` on `math_reasoning` when moving from BF16 (`4.1313`) to NVFP4 (`4.0300`). At matched `18,851` steps, continuing BF16-only annealing (`arm_a_plus5k_bf16`) widens the aggregate `NVFP4 - BF16` sampling drop to `-0.0462` (`math_reasoning` `-0.1241`, `HumanEval` `-0.0956`, `summarization` `-0.0816`). By contrast, `arm_d_bf16_to_nvfp4` holds the aggregate drop at `-0.0260` and leads `arm_a_plus5k_bf16` on NVFP4 by `+0.0204 AL` overall (`2.9228` vs. `2.9024`), winning 7 of 9 subsets (`summarization +0.0763`, `rag +0.0318`, `translation +0.0318`, `question +0.0274`, `HumanEval +0.0242`).

| Subset           | Prompts | NVFP4: `A` | NVFP4: `B` | NVFP4: `C` | NVFP4: `D` | NVFP4: `A+5k` | `D - (A+5k)` (NVFP4) | `D` Shift (`NVFP4 - BF16`) | `A+5k` Shift (`NVFP4 - BF16`) |
| ---------------- | ------: | ---------: | ---------: | ---------: | ---------: | ------------: | -------------------: | -------------------------: | ----------------------------: |
| `math_reasoning` |      80 |     4.0300 |     4.0258 |     4.0391 |     4.1651 |        4.1774 |              -0.0123 |                    -0.0469 |                       -0.1241 |
| `HumanEval`      |     164 |     3.4211 |     3.4114 |     3.3852 |     3.5628 |        3.5386 |              +0.0242 |                    -0.0044 |                       -0.0956 |
| `question`       |      80 |     2.8074 |     2.7665 |     2.7605 |     2.8788 |        2.8514 |              +0.0274 |                    -0.1099 |                       -0.0939 |
| `writing`        |      80 |     2.7950 |     2.8253 |     2.7737 |     2.8567 |        2.8658 |              -0.0091 |                    -0.0866 |                       -0.0640 |
| `rag`            |      80 |     2.8207 |     2.8230 |     2.7594 |     2.8967 |        2.8649 |              +0.0318 |                    +0.0121 |                       +0.0299 |
| `tool_call`      |     200 |     2.7331 |     2.7174 |     2.7135 |     2.8007 |        2.7960 |              +0.0047 |                    -0.0367 |                       -0.0405 |
| `summarization`  |      80 |     2.4139 |     2.4569 |     2.4349 |     2.5595 |        2.4832 |              +0.0763 |                    +0.0265 |                       -0.0816 |
| `qa`             |      80 |     2.3789 |     2.3587 |     2.3539 |     2.4309 |        2.4301 |              +0.0008 |                    -0.0123 |                       +0.0104 |
| `translation`    |      80 |     2.3393 |     2.3393 |     2.3772 |     2.4998 |        2.4680 |              +0.0318 |                    +0.0005 |                       -0.0066 |

### Per-position acceptance rates (`temperature=0.0`, greedy)

Aggregate per-position acceptance rate across all 924 prompts (`accepted_at_pos_i / total_drafts`) for the 7 speculative draft positions (`pos0` through `pos6`).

| Serving verifier | Drafter arm           | `pos0` | `pos1` | `pos2` | `pos3` | `pos4` | `pos5` | `pos6` |
| ---------------- | --------------------- | -----: | -----: | -----: | -----: | -----: | -----: | -----: |
| BF16             | `arm_a_bf16`          |  70.1% |  46.0% |  29.5% |  18.3% |  12.0% |   7.9% |   5.2% |
| BF16             | `arm_b_fp8`           |  70.2% |  46.2% |  29.9% |  18.6% |  12.1% |   7.8% |   5.0% |
| BF16             | `arm_c_nvfp4`         |  70.0% |  45.3% |  29.0% |  18.0% |  11.6% |   7.8% |   4.8% |
| BF16             | `arm_d_bf16_to_nvfp4` |  71.9% |  48.0% |  31.6% |  19.9% |  13.3% |   8.9% |   5.9% |
| BF16             | `arm_a_plus5k_bf16`   |  71.7% |  47.9% |  31.6% |  19.9% |  13.3% |   8.9% |   6.1% |
| FP8              | `arm_a_bf16`          |  70.6% |  46.0% |  29.5% |  18.3% |  11.9% |   7.9% |   5.1% |
| FP8              | `arm_b_fp8`           |  70.7% |  46.6% |  30.0% |  18.6% |  12.1% |   7.7% |   5.0% |
| FP8              | `arm_c_nvfp4`         |  70.2% |  45.5% |  29.0% |  17.9% |  11.7% |   7.7% |   4.8% |
| FP8              | `arm_d_bf16_to_nvfp4` |  72.0% |  48.0% |  31.4% |  19.9% |  13.3% |   8.8% |   5.8% |
| FP8              | `arm_a_plus5k_bf16`   |  71.9% |  47.9% |  31.5% |  20.1% |  13.4% |   9.0% |   6.0% |
| NVFP4            | `arm_a_bf16`          |  69.3% |  45.3% |  29.0% |  18.0% |  11.5% |   7.5% |   5.0% |
| NVFP4            | `arm_b_fp8`           |  69.5% |  45.2% |  29.0% |  18.1% |  11.6% |   7.4% |   4.9% |
| NVFP4            | `arm_c_nvfp4`         |  69.4% |  45.2% |  28.8% |  17.7% |  11.6% |   7.6% |   5.0% |
| NVFP4            | `arm_d_bf16_to_nvfp4` |  70.8% |  47.2% |  30.7% |  19.5% |  13.0% |   8.6% |   5.7% |
| NVFP4            | `arm_a_plus5k_bf16`   |  71.0% |  47.4% |  30.8% |  19.5% |  12.8% |   8.5% |   5.7% |

### End-to-end B200 serving throughput and inter-token latency (`C=1, 8, 32`)

Measured in streaming greedy mode (`temperature=0.0`, `max_tokens=128`) on `1× NVIDIA B200` after a 3-prompt warmup. Measurement window covers all completed requests per concurrency sweep (`16` requests at `C=1`, `64` requests at `C=8` and `C=32`; `0` errors), starting at first request dispatch and closing at final stream completion. Aggregate output throughput (`tok/s`) and per-request median inter-token latency (median ITL, `ms`) are reported separately, with speedups relative to each verifier's own target-only baseline.

| Serving verifier | Configuration           | Throughput-slice AL (C=1) | `C=1` Agg tok/s (Speedup) | `C=1` Med ITL (Speedup) | `C=8` Agg tok/s (Speedup) | `C=8` Med ITL (Speedup) | `C=32` Agg tok/s (Speedup) | `C=32` Med ITL (Speedup) |
| ---------------- | ----------------------- | ------------------------: | ------------------------: | ----------------------: | ------------------------: | ----------------------: | -------------------------: | -----------------------: |
| BF16             | `target_only`           |     N/A (by construction) |             303.5 (1.00×) |         3.17 ms (1.00×) |           1,914.9 (1.00×) |         3.91 ms (1.00×) |            6,724.6 (1.00×) |          3.93 ms (1.00×) |
| BF16             | `+ arm_a_bf16`          |                    3.7960 |             677.7 (2.23×) |         1.33 ms (2.38×) |           4,128.5 (2.16×) |         1.50 ms (2.61×) |            9,064.3 (1.35×) |          2.05 ms (1.92×) |
| BF16             | `+ arm_a_plus5k_bf16`   |                    3.8701 |             711.9 (2.35×) |         1.27 ms (2.50×) |           4,246.1 (2.22×) |         1.46 ms (2.68×) |            9,530.1 (1.42×) |          2.03 ms (1.94×) |
| FP8              | `target_only`           |     N/A (by construction) |             316.4 (1.00×) |         3.05 ms (1.00×) |           2,370.4 (1.00×) |         3.10 ms (1.00×) |            7,962.9 (1.00×) |          3.22 ms (1.00×) |
| FP8              | `+ arm_a_bf16`          |                    3.6750 |             785.3 (2.48×) |         1.16 ms (2.63×) |           4,563.1 (1.93×) |         1.31 ms (2.37×) |           10,699.0 (1.34×) |          1.72 ms (1.87×) |
| **FP8**          | **`+ arm_b_fp8`**       |                **3.7271** |         **799.2 (2.53×)** |     **1.12 ms (2.72×)** |       **4,698.6 (1.98×)** |     **1.28 ms (2.42×)** |       **10,683.5 (1.34×)** |      **1.79 ms (1.80×)** |
| NVFP4            | `target_only`           |     N/A (by construction) |             417.6 (1.00×) |         2.30 ms (1.00×) |           3,028.9 (1.00×) |         2.38 ms (1.00×) |            9,870.5 (1.00×) |          2.57 ms (1.00×) |
| NVFP4            | `+ arm_a_bf16`          |                    3.6942 |             928.9 (2.22×) |         0.94 ms (2.45×) |           5,095.2 (1.68×) |         1.17 ms (2.03×) |           12,605.8 (1.28×) |          1.55 ms (1.66×) |
| NVFP4            | `+ arm_c_nvfp4`         |                    3.6512 |             913.6 (2.19×) |         0.93 ms (2.47×) |           5,014.2 (1.66×) |         1.24 ms (1.92×) |           12,258.6 (1.24×) |          1.61 ms (1.60×) |
| NVFP4            | `+ arm_d_bf16_to_nvfp4` |                    3.7605 |             939.6 (2.25×) |         0.93 ms (2.47×) |           5,285.5 (1.75×) |         1.15 ms (2.07×) |           13,590.8 (1.38×) |          1.34 ms (1.92×) |
| NVFP4            | `+ arm_a_plus5k_bf16`   |                    3.7587 |             964.8 (2.31×) |         0.91 ms (2.53×) |           5,193.5 (1.71×) |         1.17 ms (2.03×) |           12,979.1 (1.31×) |          1.53 ms (1.68×) |

Relative to the BF16 target-only baseline (`303.5 tok/s`, `3.17 ms` median ITL at `C=1`; `6,724.6 tok/s` at `C=32`), combining NVFP4 quantization with `arm_d_bf16_to_nvfp4` reaches `939.6 tok/s` (`3.10×`) and `0.93 ms` median ITL (`3.41×`) at `C=1`, `5,285.5 tok/s` at `C=8`, and `13,590.8 tok/s` (`2.02×`) at `C=32`; matched-step `arm_a_plus5k_bf16` on NVFP4 reaches `964.8 tok/s` (`3.18×`) and `0.91 ms` median ITL (`3.48×`) at `C=1`, `5,193.5 tok/s` at `C=8`, and `12,979.1 tok/s` (`1.93×`) at `C=32` (both in greedy mode where their NVFP4 acceptance lengths tie).

## Observations

### 1. FP8 online verifier training matches BF16 at lower compute and memory cost

Across all 3 serving verifiers and both decoding regimes, `arm_b_fp8` and `arm_a_bf16` are within `0.015 AL` of one another (and within `0.004 AL` at `T=0.6`), while `arm_b_fp8` reduces container wall time by `5.9%` (`5,302.0s` vs. `5,631.5s`), steady step time by `7.8%` (`0.3466s` vs. `0.3758s`), and peak colocated VRAM by `8.45 GiB` (`93.72` vs. `102.17 GiB`, driven by the extractor dropping from `51.88` to `42.96 GiB`). On this single-seed `Qwen3-8B` run, FP8-dynamic hidden-state extraction shows no measurable distillation quality penalty relative to BF16.

### 2. From-scratch NVFP4 training shows a two-factor trade-off

Moving a BF16-trained drafter (`arm_a_bf16`) to NVFP4 serving incurs a consistent acceptance drop (`-0.0341` greedy, `-0.0289` at `T=0.6`), concentrated in deterministic multi-step reasoning (`math_reasoning` drops `-0.1570` greedy: `4.1788` → `4.0218`). Two opposing effects appear in `arm_c_nvfp4`:

1. **Smaller precision-shift gap:** `arm_c_nvfp4` cuts `NVFP4 - BF16` greedy shift from `-0.0341` to `-0.0125` and improves NVFP4 `math_reasoning` by `+0.0789 AL` (`4.1007` vs. `4.0218`), consistent with closer alignment to the NVFP4 verifier's hidden states and token distribution.
2. **Higher distillation noise:** `arm_c_nvfp4` converges to a higher validation loss (`1.545` vs. `1.528`), lower validation EAL (`3.673` vs. `3.724`), and lower BF16/FP8 serving AL (`-0.0235` / `-0.0241` greedy vs. `arm_a_bf16`), which offsets the precision-alignment gain on `rag`, `HumanEval`, and `qa`, leaving aggregate NVFP4 AL effectively tied with `arm_a_bf16` (`2.8531` vs. `2.8550` greedy).

### 3. Separating low-LR annealing from precision alignment (`arm_d_bf16_to_nvfp4` vs. `arm_a_plus5k_bf16`)

Comparing `arm_d_bf16_to_nvfp4` (`+5,000` steps from `arm_a_bf16` at `lr=1e-4` against NVFP4) directly against 1-epoch `arm_a_bf16` confounds two changes: 5,000 additional low-LR annealing steps (`18,851` vs. `13,851`) and switching the online verifier from BF16 to NVFP4. Running the matched-step control `arm_a_plus5k_bf16` (`+5,000` steps from `arm_a_bf16` at identical `lr=1e-4` cosine schedule against BF16) cleanly separates the two effects:

1. **Greedy decoding (`temperature=0.0`) ties across all verifiers, with NVFP4 adaptation costing less compute and VRAM:** `arm_d_bf16_to_nvfp4` and `arm_a_plus5k_bf16` tie on BF16 (`2.9952` vs. `2.9927`, `+0.0025`), FP8 (`2.9927` vs. `2.9978`, `-0.0051`), and NVFP4 (`2.9557` vs. `2.9583`, `-0.0026`), and remain within `-0.0134` to `+0.0058 AL` across all 9 NVFP4 subsets (`math_reasoning`: `4.2349` vs. `4.2352`). Thus the `+0.10 AL` greedy acceptance gain over 1-epoch `arm_a_bf16` is driven by the `+5,000` low-LR annealing steps rather than precision alignment alone. At matched greedy quality across all three serving verifiers, running the continuation against NVFP4 instead of BF16 reduced container wall time by `18.2%` (`1,658.2s` / `27.6m` vs. `2,026.8s` / `33.8m`; pure `train_wall_s` `-16.4%`, `1,612.8s` vs. `1,930.0s`), steady step time by `17.3%` (`0.2971s` vs. `0.3592s/step`; `22,161.0` vs. `18,467.8 tok/s`), and peak colocated VRAM by `8.97 GiB` (`79.55` vs. `88.52 GiB`), with no forgetting on BF16 or FP8.
2. **Qwen3 recommended sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20`) separates NVFP4 transfer:** Both arms still tie on BF16 (`2.9488` vs. `2.9486`) and FP8 (`2.9552` vs. `2.9520`). On NVFP4, however, continuing BF16-only annealing (`arm_a_plus5k_bf16`) widens the `NVFP4 - BF16` sampling drop from `-0.0289` (`arm_a_bf16`) to `-0.0462` (`2.9486` → `2.9024`). By contrast, `arm_d_bf16_to_nvfp4` holds the `NVFP4 - BF16` sampling drop at `-0.0260` (`44%` smaller) and outperforms `arm_a_plus5k_bf16` on NVFP4 sampling by `+0.0204 AL` (`2.9228` vs. `2.9024`), winning 7 of 9 subsets (`summarization +0.0763`, `rag +0.0318`, `translation +0.0318`, `question +0.0274`, `HumanEval +0.0242`). Because each arm was run with a single seed (`seed=42`) and no multi-seed variance bars were collected, we treat this `+0.0204 AL` sampling divergence conservatively: it is consistent with speculative rejection sampling (`min(1, p_target / p_draft)`) being sensitive to calibrated logit distributions rather than argmax alone, without claiming multi-seed statistical proof.
3. **Greedy serving throughput:** Consistent with their greedy AL tie, both `18,851`-step arms deliver similar greedy NVFP4 serving throughput (`arm_a_plus5k_bf16`: `964.8 tok/s` / `0.91 ms` ITL at `C=1`, `5,193.5 tok/s` at `C=8`, `12,979.1 tok/s` at `C=32`; `arm_d_bf16_to_nvfp4`: `939.6 tok/s` / `0.93 ms` ITL at `C=1`, `5,285.5 tok/s` at `C=8`, `13,590.8 tok/s` / `1.34 ms` ITL at `C=32`).

### 4. Practical engineering notes for `speculators` + `vllm`

- **`--max-anchors 1024` vs. `3072` (50-step pre-run probe on `1× B200`):** Reducing `--max-anchors` from `3072` to `1024` lowered steady-state DFlash2 step time by `1.84×` (`0.5712s` → `0.3102s/step`, `19,170 tok/s`) and peak colocated VRAM by `40.30 GiB` (`131.83` → `91.53 GiB`, trainer delta `48.25 GiB`; adding `--gradient-checkpointing` further reduced peak VRAM to `81.67 GiB` at `0.3236s/step`).
- **`--loss-implementation fused_linear`:** On `speculators@050f6a1c`, `fused_linear` raises `ValueError` in `resolve_loss_config` for `dflash2` because `CandidateSelector` requires materialized unary logits.
- **Extractor `--max-model-len` headroom:** Online hidden-state extraction requires `--max-model-len` strictly greater than packed `--total-seq-len` (we used `8256 = 8192 + 64`). At `--max-model-len 8192`, full-length `8192`-token sequences fail in vLLM with HTTP `400` (`max_tokens=0`).
- **vLLM `0.35.0` speculative method key:** `DFlash2DraftModel` checkpoints serve under `"method": "dflash"` in `--speculative-config`.
- **Offline `--from-pretrained` with `transformers==5.25.1`:** Set `USE_HUB_KERNELS=0` in air-gapped or offline environments to prevent `from_pretrained()` from querying `kernels-community/liger-kernels`, and omit `--num-layers` when `--from-pretrained` is passed.

### 5. Limitations and what was not tested

- **Single seed and no variance bars:** Each arm ran once at `seed=42`; no multi-seed standard deviations were collected.
- **Single model scale, architecture, and quantization family:** Results are conditional on `Qwen/Qwen3-8B` (dense 8B), `DFlash2` (5 layers, `block_size=8`), and RedHatAI `compressed-tensors` checkpoints that keep `lm_head`, `embed_tokens`, and final `model.norm` in BF16. We did not test MoE models, `DSpark`/`Eagle3`, W4A16/GPTQ, or verifiers with a quantized `lm_head`.
- **Throughput slice vs. full benchmark:** Throughput sweeps (`C=1, 8, 32`) ran in greedy mode on 16–64 prompts from `HumanEval`, `math_reasoning`, and `writing` (where acceptance length is `3.22–3.87`, higher than the 9-subset aggregate `2.85–3.00`); sampled throughput at `T=0.6` was not measured.
- **Unpublished draft checkpoints:** The trained draft checkpoints currently reside on private storage and are not yet uploaded to Hugging Face.

## Setup

- **Verifiers (all keep `model.embed_tokens.weight`, `lm_head.weight`, and `model.norm.weight` in BF16):**
  - BF16: [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), revision `b968826d9c46dd6066d109eabc6255188de91218`
  - FP8: [RedHatAI/Qwen3-8B-FP8-dynamic](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic), revision `890802947aff79ff55e36f966e60a332a61e52cb` (`compressed-tensors` FP8 dynamic)
  - NVFP4: [RedHatAI/Qwen3-8B-NVFP4](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4), revision `312e3de703471d60194c6a5cd513e06f4316ee28` (`compressed-tensors` NVFP4; startup kernel audit verified `FlashInferCuteDslNvFp4LinearKernel` across all 144 linear layers `model.layers.[0-35].{self_attn.{qkv_proj,o_proj},mlp.{gate_up_proj,down_proj}}` and `FLASHINFER` attention across all 36 layers)
- **Speculator architecture:** `DFlash2DraftModel`, 5 decoder layers, `block_size=8` (`num_speculative_tokens=7` at serving, ceiling AL `8.0`), `target_layer_ids` CLI `[2, 18, 33]` resolved by `launch_vllm.py` to `[2, 18, 33, 36]` (`[seq, 4, 4096]` BF16 hidden states; Gate-0 probe verified `0` NaN/Inf on NVFP4 extraction), DFlash2 defaults (`conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `selector_top_k=16`, `selector_loss_alpha=1.0`, `selector_miss_policy=replace`).
- **Shared training recipe (identical across arms except online verifier precision and Stage 2 `--from-pretrained` / `lr` / `max_steps`):**
  - Optimizer: `muon` (Muon on 2D weights: `muon_lr=lr`, `muon_momentum=0.95`, `muon_weight_decay=0.1`, `muon_ns_steps=5`, `muon_adjust_lr_fn=match_rms_adamw`; fused AdamW on remaining parameters: `weight_decay=0.01`).
  - Schedule: `cosine`, `scheduler_warmup_ratio=0.05`; Stage 1 `lr=3e-4`, `epochs=1` (`13,851` packed steps); Stage 2 `lr=1e-4`, `max_steps=5000` (`18,851` cumulative steps).
  - Loss: default DFlash2 non-fused loss with `per_position_loss_weight=fixed-exp-decay`, `dflash_decay_gamma=4.0`, `selector_loss_alpha=1.0`, `selector_miss_policy=replace`.
  - Sequence & parallelism: `total_seq_len=8192`, `max_anchors=1024`, `gradient_accumulation_steps=1`, `world_size=1` (`nproc_per_node=1`, single GPU colocated with vLLM render server), `num_workers=4`, `prefetch_factor=2`, `seed=42`.
- **Training corpus:** [inference-optimization/Qwen3-8B-Regenerated-Collection](https://huggingface.co/datasets/inference-optimization/Qwen3-8B-Regenerated-Collection), revision `1adb0312430e1dc6b04ff5f8b9a8a34c0a1f294f`, `30,000` train + `500` val rows (`30,500` total; `train_data_ratio=0.9836066`), `91,036,497` total tokens, `86,154,044` supervised assistant tokens (`mean_supervised_ratio=0.9464`), raw row length stats `min=58`, `p50=1983`, `mean=2984.8`, `max=8192`:
  - `metamathqa_train_Qwen3-8B.jsonl` (3,750 train / 63 val)
  - `ultrainteract_train_Qwen3-8B.jsonl` (3,750 train / 63 val)
  - `orca_math_train_Qwen3-8B.jsonl` (3,750 train / 63 val)
  - `ultrachat_output.jsonl` (3,750 train / 63 val)
  - `evol_codealpaca_train_Qwen3-8B.jsonl` (3,750 train / 62 val)
  - `autoif_train_Qwen3-8B.jsonl` (3,750 train / 62 val)
  - `lmsys_arena_train_Qwen3-8B.jsonl` (3,750 train / 62 val)
  - `ultrafeedback_train_sft_Qwen3-8B.jsonl` (3,750 train / 62 val)
- **Evaluation benchmark:** [RedHatAI/speculator_benchmarks](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks), revision `2ae86affa2cb97a972b7fc681dd51c04fbff083e`, 924 prompts across all 9 subsets (`HumanEval`: 164, `tool_call`: 200, `math_reasoning`: 80, `qa`: 80, `question`: 80, `rag`: 80, `summarization`: 80, `translation`: 80, `writing`: 80), `max_tokens=128`, evaluated at both greedy (`temperature=0.0`) and Qwen3 recommended sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20`).
- **Software:** `speculators` commit `050f6a1c75b6debd9ed6b18d751a3e04585a6337`, `vllm==0.35.0`, `torch==2.14.0+cu130` (CUDA `13.0`), `transformers==5.25.1`, `compressed-tensors==0.20.1`.
- **Hardware:** `1× NVIDIA B200` (`183,359 MiB` HBM, NVIDIA driver `620.70.06`, CUDA driver `13.5` / runtime `13.2`).
