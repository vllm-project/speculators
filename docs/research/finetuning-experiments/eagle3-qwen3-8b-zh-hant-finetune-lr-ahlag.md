---
title: "lik93/Qwen3-8B-eagle3-multilingual-zh-hant on regenerated Aya Dolly zh-Hant — fine-tuning LR 1e-5 … 3e-4 (@ahlag)"
tags:
  - EAGLE-3
  - Qwen3
  - multilingual
  - zh-Hant
---

<div class="entry-byline" markdown>
[![ahlag](https://github.com/ahlag.png?size=64){ .entry-avatar }](https://github.com/ahlag)
**[@ahlag](https://github.com/ahlag)** posted on **2026-12-09**
</div>

# lik93/Qwen3-8B-eagle3-multilingual-zh-hant on regenerated Aya Dolly zh-Hant — fine-tuning LR 1e-5 … 3e-4 (@ahlag)

## At a glance

|                        |                                                                                                                                                                                                                                                                                                                         |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tuned model**        | [lik93/Qwen3-8B-eagle3-multilingual-zh-hant](https://huggingface.co/lik93/Qwen3-8B-eagle3-multilingual-zh-hant), starting from [samal92/Qwen3-8B-eagle3-multilingual-language-vocab](https://huggingface.co/samal92/Qwen3-8B-eagle3-multilingual-language-vocab) ("head B") with 1,000 draft tokens swapped for zh-Hant |
| **Verifier**           | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)                                                                                                                                                                                                                                                                   |
| **Training dataset**   | [CohereLabs/aya_collection](https://huggingface.co/datasets/CohereLabs/aya_collection) `translated_dolly` prompts, answers regenerated with Qwen3-8B (thinking off): 1,916 rows / 1.13M tokens (1,416 zh-Hant + 50 each for 10 languages head B already covers). Copy in `data/` of the tuned model repo                |
| **Evaluation dataset** | FLORES-200 devtest, first 100 sentences per language, "continue this text" prompt in that language, greedy, 128 tokens, 16 concurrent clients                                                                                                                                                                           |
| **What varied**        | fine-tuning learning rate, 1e-5 … 3e-4 (plus one control at 1e-4 without the token swap)                                                                                                                                                                                                                                |

| Evaluation dataset | Acceptance length before | After | Change |
| ------------------ | ------------------------ | ----- | ------ |
| FLORES-200 zh-Hant | 1.23                     | 1.49  | +21%   |
| FLORES-200 zh-Hans | 1.40                     | 1.41  | +1%    |
| FLORES-200 ja      | 1.85                     | 1.82  | −2%    |
| FLORES-200 ko      | 1.86                     | 1.87  | +1%    |
| FLORES-200 en      | 1.57                     | 1.57  | 0%     |

Acceptance length = `1 + accepted speculative tokens / draft iterations`, including the verifier bonus token. "Before" is head B as published; "After" is the token swap + 3 epochs at lr 1e-4, evaluated under the same settings.

## Reproduction

I put the entire pipeline into a resumable script, [`kaggle/zh_hant_run.py`](https://github.com/ahlag/spec-decode-cjk/blob/main/kaggle/zh_hant_run.py). Below are the commands it runs.

### 1. Environment

I ran everything on a single NVIDIA L4 (24 GB) on Colab using Speculators `6dca1b351bd08ee0aba220cc4d40eb477af4ff6d` (0.10.0a105), vLLM 0.34.0, torch 2.14.0+cu132, transformers 5.19.0 and Python 3.12.

I used `VLLM_USE_FLASHINFER_SAMPLER=0` throughout because the FlashInfer sampler JIT build failed on Colab with Speculators installed. Absolute throughput may differ slightly from runs with it enabled.

### 2. Data preparation

I used 1,500 zh-Hant (`zho`, `Hant`) prompts from `translated_dolly` at revision `09069079`, the same source and revision used for head B. To reduce forgetting, I added 50 replay prompts each for zh-Hans, ja, ko, hi, ta, th, ar, he, ru and en.

I regenerated the responses with Qwen3-8B (thinking disabled) and filtered out zh-Hant prompts where the model responded in Simplified Chinese. This left 1,916 rows: 1,416 zh-Hant and 500 replay samples. The commands below use `regen.jsonl` after filtering.

```bash
vllm serve Qwen/Qwen3-8B --port 8000 --dtype bfloat16 --max-model-len 4096 --generation-config vllm

speculators regenerate-responses --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --dataset prompts.jsonl --max-tokens 768 --concurrency 64 --seed 0 \
  --sampling-params '{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "chat_template_kwargs": {"enable_thinking": false}}' \
  --outfile regen.raw.jsonl

speculators prepare-data --model Qwen/Qwen3-8B --data regen.jsonl --output prep \
  --seq-length 4096 --no-skip-token-freq
```

For the vocabulary swap, I took the 1,000 most frequent zh-Hant tokens missing from head B's draft vocabulary and replaced the 1,000 tokens with the lowest pooled frequency across its existing languages. I kept special tokens and tokens also present in the RedHat Qwen3-8B EAGLE-3 vocabulary. The swap was done once, before training.

On held-out FLORES data, zh-Hant token coverage increased from 75.4% to 92.9%, with no other language losing more than 0.8 percentage points. The resulting `d2t.npy` and `t2d.npy` are in [zh-hant/](https://github.com/ahlag/spec-decode-cjk/tree/main/zh-hant).

### 3. Render server

I didn't use a render server during training. Since the verifier and trainer wouldn't fit on one L4 together, I generated the hidden states offline and stopped the server before training.

```bash
python scripts/launch_vllm.py Qwen/Qwen3-8B -- --port 8000 --dtype bfloat16 --max-model-len 4096
speculators generate-offline-data --preprocessed-data prep --endpoint http://localhost:8000/v1 \
  --output prep/hidden_states --concurrency 32 --validate-outputs
```

### 4. Fine-tune

One issue I ran into was that changing `d2t` and `t2d` alone wasn't enough. When loading the checkpoint with `--from-pretrained`, the existing `lm_head` rows are retained. Since the new mapping is sorted, 31,724 out of 32,000 rows ended up pointing to the wrong tokens.

I reported this in [#1502](https://github.com/vllm-project/speculators/issues/1502). For this experiment, I worked around it by reloading the `lm_head` weights from the verifier and saving the resulting checkpoint as `init/`.

```python
m = Eagle3DraftModel.from_pretrained(HEAD_B, config=cfg, t2d=t2d, d2t=d2t)
m._load_verifier_weights(overwrite_lm_head=True)
m.save_pretrained("init")
```

```bash
python -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --from-pretrained init \
  --data-path prep --hidden-states-path prep/hidden_states --on-missing raise \
  --save-path ckpt-<LR> --no-resume-from-checkpoint \
  --draft-vocab-size 32000 --d2t-path d2t.npy --t2d-path t2d.npy \
  --epochs 3 --lr <LR> --scheduler-type cosine --scheduler-warmup-ratio 0.04 \
  --total-seq-len 4096 --num-workers 4
```

Make sure to pass `--d2t-path` and `--t2d-path` explicitly. Otherwise, the trainer rebuilds the draft vocabulary using the token frequencies of the new training data.

### 5. Evaluation server

```bash
vllm serve Qwen/Qwen3-8B --port 8000 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.92 --served-model-name bench --max-num-seqs 16 \
  --no-enable-prefix-caching --generation-config vllm \
  --speculative-config '{"method": "eagle3", "model": "<checkpoint>", "num_speculative_tokens": 3}'
```

### 6. Evaluate

Since I was interested in acceptance by output language, I used my own [`accept.py`](https://github.com/ahlag/spec-decode-cjk/blob/main/accept.py) instead of `scripts/evaluate/evaluate.py`. It sends FLORES prompts one language at a time and measures the difference in vLLM's `spec_decode` counters before and after each run.

```bash
CONC=16 LANGS=zh-Hant,zh-Hans,ja,ko,en python accept.py warmup-<arm> 8
CONC=16 LANGS=zh-Hant,zh-Hans,ja,ko,en python accept.py zhhant-<arm>-c16 100
```

The raw results and training metrics are available here: [zh-hant/results-l4.json](https://github.com/ahlag/spec-decode-cjk/blob/main/zh-hant/results-l4.json) (1e-5, 1e-4, control), [zh-hant/results-l4-3e-4.txt](https://github.com/ahlag/spec-decode-cjk/blob/main/zh-hant/results-l4-3e-4.txt) (3e-4) and [zh-hant/results-a100-3e-4-replay200.txt](https://github.com/ahlag/spec-decode-cjk/blob/main/zh-hant/results-a100-3e-4-replay200.txt) (3e-4 with 200 replay prompts per language; checkpoint in `ft-lr3e-4-replay200/`). The training commands, validation metrics and logs are also in the tuned model repo (`train_command.txt`, `val_metrics.json`, `logs/`).

## Summary

With the token swap and three epochs of fine-tuning at 1e-4, zh-Hant acceptance length improved from 1.23 to 1.49 (+21%), while the other four evaluated languages stayed within 0.03 of their baselines. Increasing the LR to 3e-4 improved zh-Hant further (1.58) but hurt acceptance in ja, ko and en, and four times more replay data only partly recovered it, so 1e-4 seems to be a reasonable starting point for extending this multilingual head.

## Results

Each fine-tuning run used three epochs, with 273 steps per epoch (819 steps in total). The table below shows zh-Hant acceptance length and speed-up against target-only decoding.

The 3e-4 experiment ran on a second L4 runtime later the same day. I re-ran head B and the swap-only baseline, and their acceptance lengths matched the first runtime within 0.01. The speed-ups for 3e-4 are calculated against the target-only baseline on that runtime.

| Arm                          | Steps | Acceptance length | Change vs. before | Speed-up vs no spec |
| ---------------------------- | ----- | ----------------- | ----------------- | ------------------- |
| before (head B, un-tuned)    | —     | 1.23              | 1.00x             | 0.93x               |
| token swap only, no training | 0     | 1.23              | 1.00x             | 0.95x               |
| swap + lr 1e-5               | 819   | 1.23              | 1.00x             | 0.94x               |
| **swap + lr 1e-4**           | 819   | **1.49**          | **1.21x**         | **1.14x**           |
| swap + lr 3e-4               | 819   | 1.58              | 1.29x             | 1.21x               |
| control: no swap + lr 1e-4   | 819   | 1.41              | 1.15x             | 1.09x               |

Other languages, acceptance length (speed-up):

| Language | head B       | swap + lr 1e-4 | no swap + lr 1e-4 | swap + lr 3e-4 |
| -------- | ------------ | -------------- | ----------------- | -------------- |
| zh-Hans  | 1.40 (1.08x) | 1.41 (1.10x)   | 1.41 (1.10x)      | 1.41 (1.09x)   |
| ja       | 1.85 (1.34x) | 1.82 (1.33x)   | 1.83 (1.34x)      | 1.71 (1.24x)   |
| ko       | 1.86 (1.33x) | 1.87 (1.35x)   | 1.85 (1.33x)      | 1.70 (1.23x)   |
| en       | 1.57 (1.18x) | 1.57 (1.18x)   | 1.57 (1.18x)      | 1.49 (1.13x)   |

## Observations

I wanted to see if I could extend an existing multilingual EAGLE-3 head to support Traditional Chinese without training a new head from scratch or hurting acceptance in the languages it already supports. I tried three learning rates after swapping 1,000 draft vocabulary tokens, and ran a control at 1e-4 without changing the vocabulary.

- **A small learning rate wasn't enough in this case.** I initially expected a lower LR to be enough since I was fine-tuning an existing head. I started at 1e-5 based on @MeganEFlynn's [code fine-tuning entry](dspark-qwen3-4b-code-finetune-lr-ablation-meganeflynn.md), where the best results came at roughly 1/8 to 1/20 of the from-scratch LR. Over three epochs, validation loss went from 9.37 to 9.32, first-position validation accuracy stayed at 0.50, and the weights changed by only around 0.05%. One possible reason is the size of the distribution shift: her experiments involved adapting an already code-aware head to more code, or English to German, whereas here I was trying to extend the head to a different script. I haven't isolated this, though.
- **Most of the improvement came from fine-tuning rather than the token swap.** This was probably the most interesting result for me. Although the swap increased zh-Hant token coverage from 75.4% to 92.9%, acceptance length stayed at 1.23 without training. Fine-tuning with the original vocabulary already brought it to 1.41; with the swap, it reached 1.49. Improving vocabulary coverage alone wasn't enough in this experiment. The head still needed to learn to predict those tokens.
- **A higher learning rate improved zh-Hant but hurt some existing languages.** At 1e-4, 50 replay prompts per language kept acceptance in the other four evaluated languages within 0.03 of the baseline. At 3e-4, zh-Hant improved from 1.49 to 1.58, but ja dropped from 1.85 to 1.71, ko from 1.86 to 1.70, and en from 1.57 to 1.49. zh-Hans was largely unaffected. Increasing the replay data to 200 prompts per language at 3e-4 helped only a little: zh-Hant stayed at 1.58, ja and ko came back to 1.74 and en to 1.51, still 0.06–0.12 below head B. This run used an A100 because no L4 was available, so I only compare acceptance lengths; head B's matched the L4 runs within 0.01.
- **Validation loss didn't capture the regression in other languages.** The 3e-4 checkpoint actually had lower validation loss (5.16 vs 5.44 at 1e-4) and higher first-position validation accuracy (0.63 vs 0.61), even though serving acceptance dropped in three languages. This is because the validation split is a random 10% of the training data (about 190 rows): roughly three quarters zh-Hant and only about 5 rows each for ja, ko and en, too few to show their regression. Having a separate validation set for each language might make it easier to catch these regressions during training.
- **There is still a gap between validation accuracy and serving acceptance.** At 1e-4, first-position validation accuracy was 0.61, while first-position acceptance on zh-Hant FLORES during serving was only 0.34. I'm not sure yet how much of this comes from the domain difference between Dolly responses and FLORES text, or whether the two metrics are measuring slightly different things. I haven't investigated this further.
- **Not tested:** learning rates between 1e-4 and 3e-4, different vocabulary swap sizes, more or fewer epochs, sampled decoding, other languages supported by head B, or different seeds. Each arm was run once with 100 evaluation prompts per language and greedy decoding. I'd probably try learning rates between 1e-4 and 3e-4 next.

## Setup

- Starting checkpoint: head B (EAGLE-3, 1 layer, 32k draft vocabulary, verifier hidden-state layers 2/18/33/36), trained from scratch at lr 1e-4 for 3 epochs according to its model card.
- Optimizer: Speculators default, Muon on 2D weights with AdamW for the rest, `--muon-lr` unset so it equals `--lr`. Weight decay default (0.01).
- Schedule: cosine, 4% warmup, 3 epochs, 273 steps per epoch. Varied: `--lr` ∈ {1e-5, 1e-4, 3e-4}.
- Loss: default for EAGLE-3 (`kl_div`), sequence length 4,096, world size 1, default seed.
- Training corpus: `regen.jsonl`, 1,916 rows / 1,130,971 tokens (zh-Hant 1,416; zh-Hans, ja, ko, hi, ta, th, ar, he, ru, en 50 each).
- Speculators `6dca1b351bd08ee0aba220cc4d40eb477af4ff6d`, vLLM 0.34.0.
- I manually added `zh-Hant` to `speculators_config.languages` in the tuned checkpoint.
