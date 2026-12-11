---
title: "Low-evidence term for adaptive verification (@shubhra)"
tags:
  - DFlash2
  - Adaptive verification
  - Qwen3
  - Qwen3.8
  - vLLM
---

<div class="entry-byline" markdown>
[![shubhra](https://github.com/shubhra.png?size=64){ .entry-avatar }](https://github.com/shubhra)
**[@shubhra](https://github.com/shubhra)** posted on **2026-11-13**
</div>

# Low-evidence term for adaptive verification (@shubhra)

## Summary

Speculative decoding drafts several tokens ahead. Adaptive verification then decides how many of those drafts to send to the target model. It does that from a predicted acceptance probability at each draft position: the point estimate. Positions that look likely to match are verified. Positions that do not are dropped, because verifying them costs a target forward.

This entry tests one change to that probability. A low-evidence term is added on the logit, before the sigmoid. It is large when that draft position has rarely been verified, and it falls toward zero as evidence on that position accumulates. The idea was that a position with little evidence should be given another chance. The drafted tokens do not change. Only the probability used to choose the width changes. `AV_BONUS_LAMBDA=0` is the point estimate. `AV_BONUS_LAMBDA=1` adds the term. Adaptive verification stays on in both arms.

On the measured runs the two arms stay close in closed-loop output throughput and acceptance length. One repeat, temperature 0, concurrency 1 through 128, on [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (HumanEval and math reasoning) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (HumanEval and a high-entropy set). The largest gap is about 3.4% output tokens/s, on 4B math reasoning at 8 requests, with acceptance length 4.60 on both arms. The section below describes how the budget is chosen, and why a small change in the acceptance probability does not select a new width inside a CUDA-graph step.

## Setup

- Target models: [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), revision not pinned. [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), cache snapshot `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
- Draft models: [RedHatAI/Qwen3-4B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen3-4B-speculator.dflash2), revision not pinned, 8 draft tokens. [RedHatAI/Qwen3.8-27B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2), cache snapshot `da81e5f1f548e50dccc889e9d24ef1d09d52d709`, 7 draft tokens.
- Algorithm: DFlash2, served as `method=dflash`, `enable_adaptive_verification=true`.
- The term: before the sigmoid, add `λ · σ / (σ + 1)` with `σ = 1 / sqrt(C_k + 0.001)`. `C_k` counts labels at draft position `k`: each accepted token at that position, and the first rejected token. Positions past the first reject are not labeled. `λ` is `AV_BONUS_LAMBDA`. The term does not change the drafted tokens. It changes the probability used to choose how many of them are verified. The `0.001` ridge keeps `σ` finite when `C_k` is zero.
- Evaluation: temperature 0, chat completions, `max_tokens=1024`, prefix caching off. HumanEval and math reasoning from `RedHatAI/speculator_benchmarks`. High entropy is the local SPEED-Bench throughput 1k high-entropy jsonl (512 prompts).
- Serving: vLLM `0.33.0rc1.dev756+gbeaa72618`, branch `av-acceptance-uncertainty`. The term that ran is the working-tree formula later committed as `fd3006c582` ([draft of the term](https://github.com/shubhra/vllm/pull/1), stacked on the [logging draft](https://github.com/vllm-project/vllm/pull/66831)). 4B is 1 GPU. 27B is tensor parallel 2. `--max-model-len 16384`, `--max-num-seqs 128`, `--max-num-batched-tokens 16384`, `--gpu-memory-utilization 0.9`, `--no-enable-prefix-caching`.
- Measurement: GuideLLM 0.8.1, closed loop, one repeat. Concurrency 1, 2, 4, 8, 16: 30 s warmup, 90 s window. Concurrency 32, 64, 128: 60 s warmup, 120 s window. Warmup is excluded. Output tokens/s is tokens completed inside the window divided by the window. Interactivity is `1000 / mean inter-token latency` of requests completed in the window. Acceptance length is `1 + accepted draft tokens / drafts`, from vLLM's spec-decode counters.
- Hardware: 1× H100 for the 4B server, 2× H100 for the 27B server. The serve log does not print the device name.
- Software versions other than vLLM and GuideLLM: N/A, not recorded in the run notes.

Both arms use the same server command. The point-estimate arm exports `AV_BONUS_LAMBDA=0`. The low-evidence arm exports `AV_BONUS_LAMBDA=1`. `AV_VERIFY_ALL` is unset.

## Reproduction

Point estimate and low-evidence use the same server command. Export `AV_BONUS_LAMBDA=0` or `AV_BONUS_LAMBDA=1` before launching. Leave `AV_VERIFY_ALL` unset. For the 27B server, add `--tensor-parallel-size 2` and set the speculator to `RedHatAI/Qwen3.8-27B-speculator.dflash2` with `num_speculative_tokens` 7.

```bash
AV_BONUS_LAMBDA=0 vllm serve Qwen/Qwen3-4B \
  --max-model-len 16384 --max-num-seqs 128 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 --no-enable-prefix-caching \
  --speculative-config '{"model":"RedHatAI/Qwen3-4B-speculator.dflash2","num_speculative_tokens":8,"method":"dflash","enable_adaptive_verification":true}'
```

The client is GuideLLM 0.8.1 through `scripts/evaluate/throughput_interactivity.py` at commit [`65c60eb`](https://github.com/vllm-project/speculators/blob/65c60eb/scripts/evaluate/throughput_interactivity.py). That file is not on current `main`. Closed loop, temperature 0, `max_tokens` 1024. Concurrency 1, 2, 4, 8, 16 uses a 30 s warmup and a 90 s window. Concurrency 32, 64, 128 uses a 60 s warmup and a 120 s window. HumanEval and math reasoning are subsets of `RedHatAI/speculator_benchmarks`. The high-entropy arm uses a local SPEED-Bench throughput 1k jsonl of 512 prompts, passed as `--dataset` with `--subset high_entropy`. A target-only launch was not run, and `scripts/launch_vllm.py` provenance was not collected.

## Results

Target-only throughput is N/A. Adaptive verification is on for every row. In the tables, Term is the low-evidence arm. Each pair is one repeat, so the gaps are descriptive.

### Qwen3-4B, HumanEval

![Qwen3-4B HumanEval. Point estimate and the low-evidence term overlap from 1 to 128 concurrent requests.](../assets/research/av-uncertainty-qwen3-4b-humaneval.png)

|   N | Point tok/s | Term tok/s | Point interactivity | Term interactivity | Point acc. | Term acc. |
| --: | ----------: | ---------: | ------------------: | -----------------: | ---------: | --------: |
|   1 |       661.2 |      661.7 |               672.1 |              673.3 |       4.37 |      4.36 |
|   2 |      1212.0 |     1232.4 |               616.7 |              627.5 |       4.15 |      4.16 |
|   4 |      2173.5 |     2180.8 |               552.6 |              554.8 |       3.82 |      3.83 |
|   8 |      3691.2 |     3680.9 |               468.2 |              466.9 |       3.51 |      3.50 |
|  16 |      6291.6 |     6281.4 |               398.6 |              398.4 |       3.29 |      3.29 |
|  32 |     13910.4 |    13917.5 |               443.0 |              443.4 |       4.80 |      4.81 |
|  64 |     14733.8 |    14678.5 |               233.9 |              232.9 |       4.82 |      4.82 |
| 128 |     18244.2 |    18187.9 |               144.7 |              144.3 |       4.80 |      4.80 |

### Qwen3-4B, math reasoning

![Qwen3-4B math reasoning. The curves stay close. The widest throughput gap in this sweep is at 8 requests.](../assets/research/av-uncertainty-qwen3-4b-math.png)

|   N | Point tok/s | Term tok/s | Point interactivity | Term interactivity | Point acc. | Term acc. |
| --: | ----------: | ---------: | ------------------: | -----------------: | ---------: | --------: |
|   1 |       822.8 |      820.0 |               840.9 |              839.4 |       5.48 |      5.46 |
|   2 |      1494.9 |     1542.1 |               766.8 |              791.8 |       5.28 |      5.29 |
|   4 |      2793.5 |     2857.0 |               714.9 |              730.3 |       5.04 |      5.02 |
|   8 |      4770.2 |     4933.3 |               609.8 |              631.4 |       4.60 |      4.60 |
|  16 |      7918.9 |     8150.2 |               505.4 |              520.7 |       4.18 |      4.18 |
|  32 |     17471.3 |    17680.0 |               561.1 |              568.1 |       6.01 |      6.01 |
|  64 |     18086.4 |    18269.8 |               289.0 |              292.0 |       5.99 |      5.99 |
| 128 |     22146.8 |    22550.7 |               177.0 |              180.1 |       6.04 |      6.04 |

At N=8 the low-evidence arm is 4933.3 against 4770.2 output tokens/s, about 3.4%, with acceptance length 4.60 on both arms. That is the largest gap in these four sweeps. One repeat, so it is not a measured effect of the term.

### Qwen3.8-27B, HumanEval

![Qwen3.8-27B HumanEval. Point estimate and the low-evidence term overlap. Past 32 requests the curves flatten because requests wait.](../assets/research/av-uncertainty-qwen38-27b-humaneval.png)

|   N | Point tok/s | Term tok/s | Point interactivity | Term interactivity | Point acc. | Term acc. |
| --: | ----------: | ---------: | ------------------: | -----------------: | ---------: | --------: |
|   1 |       266.8 |      266.3 |               275.3 |              274.9 |       4.38 |      4.38 |
|   2 |       512.5 |      507.9 |               271.1 |              267.7 |       4.40 |      4.34 |
|   4 |       951.6 |      948.2 |               250.9 |              251.1 |       4.33 |      4.29 |
|   8 |      1685.3 |     1679.0 |               221.2 |              221.1 |       4.21 |      4.19 |
|  16 |      2778.6 |     2759.2 |               182.8 |              182.0 |       3.83 |      3.80 |
|  32 |      4383.5 |     4379.5 |               143.6 |              143.0 |       4.52 |      4.51 |
|  64 |      5407.4 |     5437.7 |               102.3 |              102.8 |       4.41 |      4.44 |
| 128 |      5437.5 |     5440.9 |               102.9 |              102.8 |       4.44 |      4.44 |

### Qwen3.8-27B, high entropy

![Qwen3.8-27B high entropy. Acceptance length is lower than HumanEval, and the two arms still overlap.](../assets/research/av-uncertainty-qwen38-27b-high-entropy.png)

|   N | Point tok/s | Term tok/s | Point interactivity | Term interactivity | Point acc. | Term acc. |
| --: | ----------: | ---------: | ------------------: | -----------------: | ---------: | --------: |
|   1 |       200.7 |      200.3 |               202.7 |              202.4 |       3.25 |      3.26 |
|   2 |       379.5 |      384.3 |               193.0 |              196.4 |       3.20 |      3.23 |
|   4 |       697.2 |      704.9 |               177.2 |              179.2 |       3.09 |      3.13 |
|   8 |      1231.9 |     1231.2 |               156.1 |              155.8 |       3.01 |      3.01 |
|  16 |      2101.7 |     2120.2 |               132.8 |              133.5 |       2.94 |      2.96 |
|  32 |      2941.6 |     2940.9 |                93.0 |               93.1 |       3.27 |      3.29 |
|  64 |      3904.1 |     3908.7 |                77.0 |               77.3 |       3.22 |      3.24 |
| 128 |      3928.4 |     3923.6 |                77.4 |               77.4 |       3.25 |      3.23 |

On the 27B server, mean waiting requests at N=64 is 9.1 (HumanEval) and 12.9 (high entropy), with about 51–55 requests running. At N=128 about 73–77 requests are waiting and about 51–55 are running. Those two points mix queue time with decode. From N=1 through N=32, waiting is about 0 and the arms still match.

## How the budget is chosen

Each step, adaptive verification picks one number for the whole batch: how many draft tokens to verify. The score of a candidate count is the expected number of accepted tokens divided by the cost of the target forward at that size. The count with the best score is the budget. That budget is then given to the requests with the highest predicted acceptance, always as a prefix of each request's draft. A width of 5 means the first 5 drafted tokens are verified and the last ones are not.

The cost is not smooth. vLLM runs the target forward as a CUDA graph recorded for a fixed length, and it only records a sparse set of lengths (here 1, 2, 4, 8, 9, and so on). A forward whose length was not recorded is padded up to the next recorded length and pays that cost. Every real length inside one of those steps has the same cost. The score still counts the extra tokens in the numerator, so the longest budget inside a step wins. A shorter budget on the same graph cannot win.

With one request the batch budget and the request width are the same number, so the steps are visible directly. These two charts are the Qwen3-4B concurrency-1 HumanEval run, temperature 0, point estimate. Over 9,525 steps the width was 3 on 820 steps, 7 on 7,164, and 8 on 1,541. The forward length is one target token plus that width. Width 3 is a forward of 4, a captured graph. Widths 4, 5, and 6 are forwards of 5, 6, and 7, which pad up to the captured graph of 8. Width 7 is a forward of 8, that same graph, and it expects more accepted tokens, so 4, 5, and 6 lose. Width 8 is a forward of 9, the next captured graph. It wins only when that extra token pays for the jump. The captured length 4 in the list above is the forward for width 3, not a draft width of 4.

![Concurrency 1. Of 9,525 steps, 820 verified 3 tokens, 7,164 verified 7, and 1,541 verified 8.](../assets/research/av-c1-tokens-verified.png)

![Concurrency 1. Chosen widths sit on the right edge of a CUDA graph: 3, 7, and 8. The gray bars pad to the same graph as a longer chosen bar.](../assets/research/av-c1-budget-vs-graph.png)

The same cost steps decide the batch total when many requests are running. The total is then split across requests. The low-evidence term adds a small amount to the acceptance logit. That can change the budget only by pushing the score across one of those steps. It cannot select a length in the middle of a step, because that length costs the same as the long edge and loses.

## Observations

The term is large only while a draft position has few labels. It shrinks for positions that are accepted or that supply the first reject. A later position the budget does not admit gets no label and keeps the term. At concurrency 1 the chosen width is often 3 or 7 rather than 8, so the last draft position is not labeled on those steps. High entropy lowers acceptance length (about 3.2 against about 4.4 on 27B HumanEval at N=128) and the two arms still stay close. The count tracks how often a position is labeled, not how often the draft is wrong.

Not measured: adaptive verification off, a target-only server, temperature above 0, more than one repeat, and any model other than these two. The position-outcome bar charts from the one-pass runs are not included. Their right-hand column is the tail of a short run, after the batch has drained to one request, and it is not a second regime.

A follow-up asks how much is left if the budget could see which individual drafts the target will accept, and whether a per-request correction can recover any of it. That note is [speculators#1430](https://github.com/vllm-project/speculators/pull/1430). It replays traces from a verify-all run, which checks every drafted token instead of only the ones the budget kept, and reports the oracle gap as extra tokens per step rather than as a throughput bound.

The term is [shubhra/vllm#1](https://github.com/shubhra/vllm/pull/1), stacked on the logging draft [vllm#66831](https://github.com/vllm-project/vllm/pull/66831). Verify-all is not in that pull request.
