---
title: "Qwen/Qwen3-8B — Ablations around quantized verifiers with DFlash (@why1te)"
tags:
  - DFlash
  - Qwen3
  - Quantization
  - FP8
  - NVFP4
---

<div class="entry-byline" markdown>
[![why1te](https://github.com/why1te.png?size=64){ .entry-avatar }](https://github.com/why1te)
**[@why1te](https://github.com/why1te)** posted on **2026-12-28**
</div>

# Qwen/Qwen3-8B — Ablations around quantized verifiers with DFlash (@why1te)

## At a glance

| Setting                 | Value                                                                                                                                                                                                                           |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Model**               | [RedHatAI/Qwen3-8B-speculator.dflash](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.dflash) [`e488639b`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.dflash/tree/e488639bef37448c6d644fe38b1358e5c5c6d9d3) (BF16) |
| **Verifier**            | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) [`b968826d`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) (BF16)                                                                   |
| **FP8 dynamic**         | [RedHatAI/Qwen3-8B-FP8-dynamic](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic) [`89080294`](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic/tree/890802947aff79ff55e36f966e60a332a61e52cb)                          |
| **NVFP4**               | [RedHatAI/Qwen3-8B-NVFP4](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4) [`312e3de7`](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4/tree/312e3de703471d60194c6a5cd513e06f4316ee28)                                            |
| **Evaluation settings** | LongBench GovReport, 200 documents before length filtering, greedy decoding (temperature 0), one RTX 5090                                                                                                                       |
| **Block size**          | Training block size 16 (15 draft tokens). We set `num_speculative_tokens` to 3, 7 and 15.                                                                                                                                       |

| Dataset (aggregate) | Verifier | Greedy AL, K=3 |   K=7 |  K=15 |
| ------------------- | -------- | -------------: | ----: | ----: |
| **GovReport**       | BF16     |          2.368 | 2.591 | 2.621 |
| **GovReport**       | FP8      |          2.363 | 2.584 | 2.609 |
| **GovReport**       | NVFP4    |          2.337 | 2.543 | 2.565 |

Acceptance length (AL) includes the verifier bonus token and equals 1 + accepted draft tokens / draft steps. Each cell averages the four workloads with results for all three verifiers, giving each workload equal weight.

## Summary

With the same BF16 drafter, the draft acceptance rate was 0.24–1.57 percentage points lower with NVFP4 than with BF16 across 12 matched settings, while FP8 differed by −0.81 to +0.78 points. Both quantized verifiers delivered more output tokens per second than BF16 in every matched setting.

## Results

We tested 1,024–16,384 input tokens and 1–32 concurrent requests at K=3, 7 and 15. The four workloads in the first row give 12 comparisons across all three verifiers. The second row compares FP8 and NVFP4.

| Input tokens × concurrency        | Verifiers compared | Settings |
| --------------------------------- | ------------------ | -------: |
| 1K × 16, 4K × 8, 6K × 1, 8K × 1   | BF16, FP8, NVFP4   |       12 |
| 1K × 32, 4K × 16, 8K × 8, 16K × 4 | FP8, NVFP4         |       12 |

<details markdown="1">
<summary>Compare ACC, AL and throughput by workload (K=3 → 7 → 15)</summary>

| Input × C | Verifier |                      ACC |                    AL |                       tok/s |
| --------- | -------- | -----------------------: | --------------------: | --------------------------: |
| 1K × 16   | BF16     | 52.49% → 28.15% → 13.63% | 2.575 → 2.970 → 3.045 | 1617.88 → 1632.33 → 1208.23 |
| 1K × 16   | FP8      | 52.51% → 28.01% → 13.53% | 2.575 → 2.961 → 3.029 | 2215.73 → 2300.85 → 1711.87 |
| 1K × 16   | NVFP4    | 52.18% → 27.91% → 13.37% | 2.565 → 2.954 → 3.005 | 2779.35 → 3039.48 → 2477.10 |
| 4K × 8    | BF16     | 43.72% → 20.97% → 10.00% | 2.312 → 2.468 → 2.500 |    523.65 → 537.52 → 506.05 |
| 4K × 8    | FP8      |  43.04% → 20.98% → 9.86% | 2.291 → 2.469 → 2.479 |    712.73 → 732.52 → 700.35 |
| 4K × 8    | NVFP4    |  42.48% → 20.68% → 9.75% | 2.274 → 2.447 → 2.463 |    906.60 → 942.55 → 913.83 |
| 6K × 1    | BF16     |  43.49% → 21.23% → 9.94% | 2.305 → 2.486 → 2.492 |    105.28 → 111.42 → 111.03 |
| 6K × 1    | FP8      | 44.27% → 21.51% → 10.13% | 2.328 → 2.506 → 2.520 |    138.80 → 147.98 → 148.48 |
| 6K × 1    | NVFP4    |  42.47% → 20.31% → 9.53% | 2.274 → 2.422 → 2.430 |    160.42 → 169.70 → 169.68 |
| 8K × 1    | BF16     |  42.72% → 20.57% → 9.66% | 2.282 → 2.440 → 2.449 |       91.52 → 97.33 → 97.28 |
| 8K × 1    | FP8      |  41.91% → 20.03% → 9.39% | 2.257 → 2.402 → 2.409 |    117.42 → 123.37 → 123.47 |
| 8K × 1    | NVFP4    |  41.15% → 19.28% → 9.09% | 2.235 → 2.350 → 2.363 |    135.23 → 141.47 → 141.85 |
| 1K × 32   | FP8      | 52.40% → 28.02% → 13.52% | 2.572 → 2.962 → 3.028 | 2875.68 → 2530.57 → 1827.20 |
| 1K × 32   | NVFP4    | 52.28% → 27.73% → 13.42% | 2.569 → 2.941 → 3.013 | 3798.45 → 3614.27 → 2709.47 |
| 4K × 16   | FP8      |  43.06% → 20.98% → 9.88% | 2.292 → 2.469 → 2.481 |    857.42 → 857.05 → 736.22 |
| 4K × 16   | NVFP4    |  42.46% → 20.68% → 9.73% | 2.274 → 2.448 → 2.459 | 1098.83 → 1131.08 → 1020.73 |
| 8K × 8    | FP8      |  42.12% → 20.17% → 9.46% | 2.264 → 2.412 → 2.419 |    415.20 → 419.05 → 411.40 |
| 8K × 8    | NVFP4    |  41.85% → 19.83% → 9.40% | 2.256 → 2.388 → 2.409 |    529.32 → 546.48 → 535.00 |
| 16K × 4   | FP8      |  41.37% → 19.90% → 9.34% | 2.241 → 2.393 → 2.401 |    188.75 → 192.97 → 189.95 |
| 16K × 4   | NVFP4    |  40.77% → 19.33% → 9.34% | 2.223 → 2.353 → 2.400 |    234.15 → 242.43 → 244.88 |

</details>

Each valid run used a 60-second window after warm-up. ACC is the fraction of proposed draft tokens accepted. Mean ITL divides the sum of intervals between consecutive nonempty outputs within each request by the total tokens in the later outputs. Speedup uses the same verifier and workload without DFlash (AR). ACC and AL do not apply to the AR baseline.

<details markdown="1">
<summary>Target only (AR) · throughput and mean ITL at 1.00×</summary>

| Input × C | BF16 tok/s | BF16 ITL (ms) | FP8 tok/s | FP8 ITL (ms) | NVFP4 tok/s | NVFP4 ITL (ms) |
| --------- | ---------: | ------------: | --------: | -----------: | ----------: | -------------: |
| 1K × 16   |    1055.25 |         14.97 |   1606.98 |         9.84 |     2083.90 |           7.59 |
| 1K × 32   |    1593.67 |         19.86 |   2391.42 |        13.24 |     3123.55 |          10.15 |
| 4K × 8    |     409.80 |         18.69 |    618.75 |        12.44 |      844.20 |           9.24 |
| 4K × 16   |     541.27 |         28.64 |    813.23 |        19.13 |     1095.20 |          14.33 |
| 6K × 1    |      84.48 |         10.81 |    126.17 |         7.21 |      175.78 |           5.36 |
| 8K × 1    |      80.05 |         10.99 |    119.23 |         7.39 |      165.17 |           5.57 |
| 8K × 8    |     271.22 |         27.74 |    395.00 |        19.08 |      529.35 |          14.48 |
| 16K × 4   |     128.88 |         27.22 |    176.75 |        19.87 |      232.87 |          15.46 |

</details>

### BF16 peak concurrency

These BF16 runs fell short of the requested concurrency (— in the results tables). † indicates preemption during warm-up.

| Input | Requested | K=3 | K=7 | K=15 |
| ----- | --------: | --: | --: | ---: |
| 1K    |        32 | 29† | 28† |  29† |
| 4K    |        16 |   9 |   9 |  10† |
| 8K    |         8 |   5 |   5 |    5 |
| 16K   |         4 |   3 |   3 |    3 |

### K=3

| Input × C | Verifier |   tok/s |    ACC |    AL | ITL (ms) | vs. AR |
| --------- | -------: | ------: | -----: | ----: | -------: | -----: |
| 1K × 16   |     BF16 | 1617.88 | 52.49% | 2.575 |     9.65 | 1.533× |
| 1K × 16   |      FP8 | 2215.73 | 52.51% | 2.575 |     7.06 | 1.379× |
| 1K × 16   |    NVFP4 | 2779.35 | 52.18% | 2.565 |     5.65 | 1.334× |
| 1K × 32   |     BF16 |       — |      — |     — |        — |      — |
| 1K × 32   |      FP8 | 2875.68 | 52.40% | 2.572 |    10.93 | 1.203× |
| 1K × 32   |    NVFP4 | 3798.45 | 52.28% | 2.569 |     8.31 | 1.216× |
| 4K × 8    |     BF16 |  523.65 | 43.72% | 2.312 |    14.45 | 1.278× |
| 4K × 8    |      FP8 |  712.73 | 43.04% | 2.291 |    10.69 | 1.152× |
| 4K × 8    |    NVFP4 |  906.60 | 42.48% | 2.274 |     8.52 | 1.074× |
| 4K × 16   |     BF16 |       — |      — |     — |        — |      — |
| 4K × 16   |      FP8 |  857.42 | 43.06% | 2.292 |    17.94 | 1.054× |
| 4K × 16   |    NVFP4 | 1098.83 | 42.46% | 2.274 |    14.17 | 1.003× |
| 6K × 1    |     BF16 |  105.28 | 43.49% | 2.305 |     8.36 | 1.246× |
| 6K × 1    |      FP8 |  138.80 | 44.27% | 2.328 |     6.49 | 1.100× |
| 6K × 1    |    NVFP4 |  160.42 | 42.47% | 2.274 |     5.86 | 0.913× |
| 8K × 1    |     BF16 |   91.52 | 42.72% | 2.282 |     9.35 | 1.143× |
| 8K × 1    |      FP8 |  117.42 | 41.91% | 2.257 |     7.59 | 0.985× |
| 8K × 1    |    NVFP4 |  135.23 | 41.15% | 2.235 |     6.89 | 0.819× |
| 8K × 8    |     BF16 |       — |      — |     — |        — |      — |
| 8K × 8    |      FP8 |  415.20 | 42.12% | 2.264 |    18.06 | 1.051× |
| 8K × 8    |    NVFP4 |  529.32 | 41.85% | 2.256 |    14.33 | 1.000× |
| 16K × 4   |     BF16 |       — |      — |     — |        — |      — |
| 16K × 4   |      FP8 |  188.75 | 41.37% | 2.241 |    18.18 | 1.068× |
| 16K × 4   |    NVFP4 |  234.15 | 40.77% | 2.223 |    15.14 | 1.006× |

### K=7

| Input × C | Verifier |   tok/s |    ACC |    AL | ITL (ms) | vs. AR |
| --------- | -------: | ------: | -----: | ----: | -------: | -----: |
| 1K × 16   |     BF16 | 1632.33 | 28.15% | 2.970 |     9.52 | 1.547× |
| 1K × 16   |      FP8 | 2300.85 | 28.01% | 2.961 |     6.79 | 1.432× |
| 1K × 16   |    NVFP4 | 3039.48 | 27.91% | 2.954 |     5.17 | 1.459× |
| 1K × 32   |     BF16 |       — |      — |     — |        — |      — |
| 1K × 32   |      FP8 | 2530.57 | 28.02% | 2.962 |    12.40 | 1.058× |
| 1K × 32   |    NVFP4 | 3614.27 | 27.73% | 2.941 |     8.72 | 1.157× |
| 4K × 8    |     BF16 |  537.52 | 20.97% | 2.468 |    13.97 | 1.312× |
| 4K × 8    |      FP8 |  732.52 | 20.98% | 2.469 |    10.35 | 1.184× |
| 4K × 8    |    NVFP4 |  942.55 | 20.68% | 2.447 |     8.19 | 1.117× |
| 4K × 16   |     BF16 |       — |      — |     — |        — |      — |
| 4K × 16   |      FP8 |  857.05 | 20.98% | 2.469 |    17.95 | 1.054× |
| 4K × 16   |    NVFP4 | 1131.08 | 20.68% | 2.448 |    13.73 | 1.033× |
| 6K × 1    |     BF16 |  111.42 | 21.23% | 2.486 |     7.80 | 1.319× |
| 6K × 1    |      FP8 |  147.98 | 21.51% | 2.506 |     6.05 | 1.173× |
| 6K × 1    |    NVFP4 |  169.70 | 20.31% | 2.422 |     5.52 | 0.965× |
| 8K × 1    |     BF16 |   97.33 | 20.57% | 2.440 |     8.77 | 1.216× |
| 8K × 1    |      FP8 |  123.37 | 20.03% | 2.402 |     7.17 | 1.035× |
| 8K × 1    |    NVFP4 |  141.47 | 19.28% | 2.350 |     6.57 | 0.857× |
| 8K × 8    |     BF16 |       — |      — |     — |        — |      — |
| 8K × 8    |      FP8 |  419.05 | 20.17% | 2.412 |    17.75 | 1.061× |
| 8K × 8    |    NVFP4 |  546.48 | 19.83% | 2.388 |    13.86 | 1.032× |
| 16K × 4   |     BF16 |       — |      — |     — |        — |      — |
| 16K × 4   |      FP8 |  192.97 | 19.90% | 2.393 |    17.89 | 1.092× |
| 16K × 4   |    NVFP4 |  242.43 | 19.33% | 2.353 |    14.60 | 1.041× |

### K=15

| Input × C | Verifier |   tok/s |    ACC |    AL | ITL (ms) | vs. AR |
| --------- | -------: | ------: | -----: | ----: | -------: | -----: |
| 1K × 16   |     BF16 | 1208.23 | 13.63% | 3.045 |    12.93 | 1.145× |
| 1K × 16   |      FP8 | 1711.87 | 13.53% | 3.029 |     9.15 | 1.065× |
| 1K × 16   |    NVFP4 | 2477.10 | 13.37% | 3.005 |     6.36 | 1.189× |
| 1K × 32   |     BF16 |       — |      — |     — |        — |      — |
| 1K × 32   |      FP8 | 1827.20 | 13.52% | 3.028 |    17.20 | 0.764× |
| 1K × 32   |    NVFP4 | 2709.47 | 13.42% | 3.013 |    11.65 | 0.867× |
| 4K × 8    |     BF16 |  506.05 | 10.00% | 2.500 |    14.90 | 1.235× |
| 4K × 8    |      FP8 |  700.35 |  9.86% | 2.479 |    10.87 | 1.132× |
| 4K × 8    |    NVFP4 |  913.83 |  9.75% | 2.463 |     8.44 | 1.082× |
| 4K × 16   |     BF16 |       — |      — |     — |        — |      — |
| 4K × 16   |      FP8 |  736.22 |  9.88% | 2.481 |    20.95 | 0.905× |
| 4K × 16   |    NVFP4 | 1020.73 |  9.73% | 2.459 |    15.26 | 0.932× |
| 6K × 1    |     BF16 |  111.03 |  9.94% | 2.492 |     7.82 | 1.314× |
| 6K × 1    |      FP8 |  148.48 | 10.13% | 2.520 |     6.03 | 1.177× |
| 6K × 1    |    NVFP4 |  169.68 |  9.53% | 2.430 |     5.52 | 0.965× |
| 8K × 1    |     BF16 |   97.28 |  9.66% | 2.449 |     8.79 | 1.215× |
| 8K × 1    |      FP8 |  123.47 |  9.39% | 2.409 |     7.16 | 1.036× |
| 8K × 1    |    NVFP4 |  141.85 |  9.09% | 2.363 |     6.55 | 0.859× |
| 8K × 8    |     BF16 |       — |      — |     — |        — |      — |
| 8K × 8    |      FP8 |  411.40 |  9.46% | 2.419 |    18.13 | 1.042× |
| 8K × 8    |    NVFP4 |  535.00 |  9.40% | 2.409 |    14.13 | 1.011× |
| 16K × 4   |     BF16 |       — |      — |     — |        — |      — |
| 16K × 4   |      FP8 |  189.95 |  9.34% | 2.401 |    18.17 | 1.075× |
| 16K × 4   |    NVFP4 |  244.88 |  9.34% | 2.400 |    14.35 | 1.052× |

NVFP4 accepted the first draft token less often than BF16 in all 12 matched settings. At K=15, mean acceptance for all three verifiers on the four shared workloads fell below 1% by position 9 and reached about 0.04% at position 15.

## Observations

**Small changes in acceptance can coincide with a loss of speedup.** For single requests with 6K or 8K inputs, DFlash improved BF16 throughput at every K. With NVFP4, it reduced throughput by 3.5%–18.1% and increased mean ITL by 2.9%–23.8% across all six settings, relative to NVFP4 alone.

**At 32 concurrent requests with 1K inputs, throughput peaked at K=3.** Both verifiers still outperformed their own AR baselines at K=7, but fell below them at K=15 despite further gains in AL.

| Throughput vs. AR |    K=3 |    K=7 |   K=15 |
| ----------------- | -----: | -----: | -----: |
| FP8               | +20.3% |  +5.8% | −23.6% |
| NVFP4             | +21.6% | +15.7% | −13.3% |

We measured greedy decoding only. Treat these acceptance rates as an upper bound for sampled decoding.

## Setup

| Setting   | Details                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hardware  | One RTX 5090 (32 GB), TP=1, PP=1                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Runtime   | vLLM 0.35.0 Python API, PyTorch 2.14.0, Transformers 5.25.1. CUDA build unrecorded.                                                                                                                                                                                                                                                                                                                                                                |
| Drafter   | Third-party BF16 DFlash [`e488639b`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.dflash/tree/e488639bef37448c6d644fe38b1358e5c5c6d9d3), five layers, trained depth 15, served at K=3, 7 and 15                                                                                                                                                                                                                                             |
| Verifiers | BF16 [`b968826d`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), FP8 dynamic [`89080294`](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic/tree/890802947aff79ff55e36f966e60a332a61e52cb), NVFP4 [`312e3de7`](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4/tree/312e3de703471d60194c6a5cd513e06f4316ee28). Quantization covers attention and MLP projections. Embeddings and output heads remain BF16. |
| Inputs    | LongBench GovReport, 200 documents before filtering, BF16 Qwen tokenizer, same prompt order at each length (seed 20261218), thinking disabled                                                                                                                                                                                                                                                                                                      |
| Decoding  | Greedy, EOS enabled, up to 512 output tokens per request                                                                                                                                                                                                                                                                                                                                                                                           |
| Serving   | Continuous batching, asynchronous scheduling and CUDA graphs enabled, prefix caching disabled                                                                                                                                                                                                                                                                                                                                                      |

## Reproduction

Warm-up ended at the first completion with the requested peak reached or after 45 seconds. We excluded runs with preemption or insufficient peak concurrency. We ran the AR baseline and K=7, 3 and 15 in separate engine processes for each verifier. The benchmark collected draft counts from the vLLM scheduler and timed incremental engine outputs. We used the vLLM Python API directly, so the Speculators evaluation and launcher artifacts are unavailable. The following command illustrates BF16 serving at K=7.

```bash
vllm serve Qwen/Qwen3-8B \
  --dtype bfloat16 \
  --max-model-len 33280 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --speculative-config '{"method":"dflash","model":"RedHatAI/Qwen3-8B-speculator.dflash","num_speculative_tokens":7}'
```

### Draft acceptance by position at each K

Group A covers 1K × 16, 4K × 8, 6K × 1 and 8K × 1. Group B covers 1K × 32, 4K × 16, 8K × 8 and 16K × 4. For each position, we divide accepted tokens by proposals at that position and average the four workload rates equally within each group.

#### K=3

| Position | A · BF16 | A · FP8 | A · NVFP4 | B · FP8 | B · NVFP4 |
| -------: | -------: | ------: | --------: | ------: | --------: |
|        1 |   71.33% |  71.02% |    70.06% |  70.08% |    70.09% |
|        2 |   42.04% |  41.97% |    41.10% |  41.15% |    40.67% |
|        3 |   23.44% |  23.31% |    22.55% |  22.98% |    22.26% |

#### K=7

| Position | A · BF16 | A · FP8 | A · NVFP4 | B · FP8 | B · NVFP4 |
| -------: | -------: | ------: | --------: | ------: | --------: |
|        1 |   70.30% |  69.96% |    69.11% |  69.10% |    68.80% |
|        2 |   40.86% |  40.47% |    39.77% |  39.95% |    39.11% |
|        3 |   22.20% |  21.97% |    21.01% |  21.69% |    21.01% |
|        4 |   11.96% |  12.22% |    11.53% |  11.90% |    11.43% |
|        5 |    7.04% |   7.12% |     6.65% |   6.82% |     6.61% |
|        6 |    4.22% |   4.15% |     3.88% |   4.00% |     3.89% |
|        7 |    2.52% |   2.53% |     2.36% |   2.42% |     2.40% |

#### K=15

| Position | A · BF16 | A · FP8 | A · NVFP4 | B · FP8 | B · NVFP4 |
| -------: | -------: | ------: | --------: | ------: | --------: |
|        1 |   70.28% |  69.88% |    68.97% |  69.01% |    68.78% |
|        2 |   40.81% |  40.28% |    39.43% |  39.76% |    39.40% |
|        3 |   22.09% |  21.70% |    20.93% |  21.35% |    21.15% |
|        4 |   11.69% |  11.99% |    11.34% |  11.61% |    11.39% |
|        5 |    6.81% |   6.90% |     6.41% |   6.60% |     6.49% |
|        6 |    4.09% |   3.98% |     3.73% |   3.83% |     3.85% |
|        7 |    2.43% |   2.40% |     2.27% |   2.30% |     2.33% |
|        8 |    1.54% |   1.55% |     1.38% |   1.44% |     1.42% |
|        9 |   0.928% |  0.907% |    0.819% |  0.863% |    0.862% |
|       10 |   0.580% |  0.560% |    0.493% |  0.575% |    0.552% |
|       11 |   0.375% |  0.329% |    0.317% |  0.355% |    0.345% |
|       12 |   0.224% |  0.205% |    0.202% |  0.233% |    0.221% |
|       13 |   0.144% |  0.135% |    0.119% |  0.155% |    0.139% |
|       14 |   0.080% |  0.074% |    0.074% |  0.098% |    0.085% |
|       15 |   0.041% |  0.043% |    0.040% |  0.051% |    0.048% |
