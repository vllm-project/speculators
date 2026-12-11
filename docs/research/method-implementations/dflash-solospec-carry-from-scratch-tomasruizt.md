---
title: "SoloSpec-style top-k carry for DFlash: Speculators training and vLLM serving (@tomasruizt)"
tags:
  - DFlash
  - SoloSpec
  - Qwen3
  - Training
  - vLLM
---

<div class="entry-byline" markdown>
[![tomasruizt](https://github.com/tomasruizt.png?size=64){ .entry-avatar }](https://github.com/tomasruizt)
**[@tomasruizt](https://github.com/tomasruizt)** posted on **2026-12-11**
</div>

# SoloSpec-style top-k carry for DFlash: Speculators training and vLLM serving (@tomasruizt)

## At a glance

|                        |                                                                                                                                                                                                                                                                                                                                                                              |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Method**             | Top-k carry from SoloSpec ([vLLM PR #71887](https://github.com/vllm-project/vllm/pull/71887)): after a rejection, the next draft block starts each slot from the probability-weighted embedding of the verifier's top k tokens at that position, instead of the mask token.                                                                                                  |
| **Implemented in**     | Both. Training in Speculators ([tomasruizt/speculators `carry-dflash`](https://github.com/tomasruizt/speculators/tree/carry-dflash) at `8275d70a`, the reported runs used `1cfb8bc9`, before the duplicate-slot fix), serving in vLLM ([tomasruizt/vllm `carry-gate0`](https://github.com/tomasruizt/vllm/tree/carry-gate0) at `be5189c2bb`, on top of the SoloSpec branch). |
| **Landed as**          | Not submitted. Both are fork branches.                                                                                                                                                                                                                                                                                                                                       |
| **Scope**              | DFlash, Qwen3-4B target with the z-lab b16 drafter architecture, BF16, greedy decoding, TP1 serving, DDP training. Carry is trained on simulated speculative rounds (rejection memory).                                                                                                                                                                                      |
| **Not supported**      | Sampling with temperature > 0 was not tested. vLLM's torch.compile cache does not key on the carry setting, so a cached graph from a run with carry off silently drops the carry. Evals must set `VLLM_DISABLE_COMPILE_CACHE=1`.                                                                                                                                             |
| **Correctness check**  | Indirect. A drafter trained with carry loses 0.06 to 0.16 AL when served with carry off, so vLLM delivers a carry the model was trained to use. No direct train/serve parity check of the carry rows, and no fixed-stream replay of the AL gain.                                                                                                                             |
| **Status**             | Prototype. The AL gain is not yet confirmed by a fixed-stream replay.                                                                                                                                                                                                                                                                                                        |
| **Smoke-test numbers** | Carry on minus control: +0.015 to +0.057 AL (0.5 to 1.9%) across 2 seeds, 2 checkpoints each and thinking on/off, with CE loss. With CE plus TV loss: -0.021 to -0.011 AL. Absolute AL 2.4 to 3.4, untuned. Throughput not measured.                                                                                                                                         |

## Summary

We implemented top-k carry training for DFlash in Speculators and carry serving in vLLM, and trained two drafters from scratch for each of two seeds, one with carry and one without (control). Carry on beats the control in all 8 comparisons, by +0.015 to +0.057 AL (0.5 to 1.9%), and the paired 95% CI excludes 0 in 6 of them. With a CE plus TV loss, one more pair shows no gain (carry on 0.011 to 0.021 AL below the control). The gain is small, and it is measured on each arm's own greedy continuation, which differ between arms. A replay against one fixed target-only continuation has not been run, and neither has a throughput comparison. This report reaches "runs" and "correct" (indirectly), with a small, untuned acceptance gain.

## Results

### Does it run?

- Training: 4 DDP trainers plus 4 vLLM extraction engines (data parallel) on one 8×A100 node per arm, 262K tokens per step, at about 6.9 s per step. The extraction engines are the bottleneck.
- Serving: `vllm.LLM` with DFlash, K=15, greedy, max 32 sequences, torch.compile and CUDA graphs at their defaults, prefix caching off, one A100 per eval.

### Is it correct?

| Check                           | Reference                                                                                                                      | Result                                                                                                         |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| The served model uses the carry | Same checkpoint served with carry off                                                                                          | Carry off is 0.06 to 0.16 AL below carry on in every eval                                                      |
| Carry training path             | Overfit test on 16 samples with an oracle carry (the true token), against the same training without carry (`carry_overfit.py`) | Held-out accuracy on carried slots rises from 0.25 to 0.61 with the oracle carry, and stays at 0.34 without it |

### Smoke-test performance

AL over 100 GSM8K test and 100 HumanEval prompts, K=15, greedy, `max_tokens` 1024. AL is one plus accepted drafts divided by verification rounds. The CI is a paired bootstrap over the 200 prompts of carry on minus control. It covers eval noise only, not training noise. Untuned.

| Seed (schedule) | Checkpoint | Thinking | Control | Carry on | Carry off | Carry on minus control (95% CI) |
| --------------- | ---------- | -------- | ------- | -------- | --------- | ------------------------------- |
| 42 (2 epochs)   | epoch 1    | on       | 2.930   | 2.976    | 2.856     | +0.046 (+0.027 to +0.064)       |
| 42 (2 epochs)   | epoch 2    | on       | 3.323   | 3.380    | 3.231     | +0.057 (+0.035 to +0.081)       |
| 42 (2 epochs)   | epoch 1    | off      | 2.786   | 2.821    | 2.716     | +0.036 (+0.014 to +0.056)       |
| 42 (2 epochs)   | epoch 2    | off      | 3.204   | 3.249    | 3.087     | +0.045 (+0.016 to +0.073)       |
| 1 (1 epoch)     | half epoch | on       | 2.532   | 2.553    | 2.472     | +0.021 (+0.007 to +0.036)       |
| 1 (1 epoch)     | epoch 1    | on       | 2.927   | 2.943    | 2.854     | +0.015 (-0.004 to +0.035)       |
| 1 (1 epoch)     | half epoch | off      | 2.389   | 2.408    | 2.322     | +0.019 (-0.005 to +0.045)       |
| 1 (1 epoch)     | epoch 1    | off      | 2.762   | 2.814    | 2.688     | +0.052 (+0.027 to +0.077)       |

By dataset, at the end of training (100 prompts each, so the CIs are wider), the gain is clearest on HumanEval. On GSM8K with thinking on it is within noise for both seeds.

| Seed | Thinking | Dataset   | Control | Carry on | Carry on minus control (95% CI) |
| ---- | -------- | --------- | ------- | -------- | ------------------------------- |
| 42   | on       | GSM8K     | 3.965   | 3.980    | +0.015 (-0.026 to +0.050)       |
| 42   | on       | HumanEval | 2.860   | 2.937    | +0.077 (+0.050 to +0.104)       |
| 42   | off      | GSM8K     | 3.764   | 3.802    | +0.037 (-0.019 to +0.088)       |
| 42   | off      | HumanEval | 2.908   | 2.948    | +0.040 (+0.010 to +0.071)       |
| 1    | on       | GSM8K     | 3.443   | 3.434    | -0.009 (-0.040 to +0.024)       |
| 1    | on       | HumanEval | 2.547   | 2.577    | +0.031 (+0.004 to +0.054)       |
| 1    | off      | GSM8K     | 3.240   | 3.295    | +0.054 (+0.014 to +0.095)       |
| 1    | off      | HumanEval | 2.502   | 2.549    | +0.047 (+0.018 to +0.076)       |

With a CE plus TV loss instead of CE alone, the gain disappears. We trained one more pair (seed 42, 1 epoch) with `--loss-fn '{"ce": 0.3, "tv": 2.7}'` and `fixed-exp-decay` position weights, everything else unchanged. Carry on is now slightly below the control in all 4 comparisons. Carry off still costs 0.06 to 0.09 AL on the carry checkpoint, so the drafter does use the carry, it just does not beat a control trained the same way. The TV controls are also 0.04 to 0.09 AL below the CE controls of the 1-epoch seed-1 runs (different seed).

| Loss    | Checkpoint | Thinking | Control | Carry on | Carry off | Carry on minus control (95% CI) |
| ------- | ---------- | -------- | ------- | -------- | --------- | ------------------------------- |
| CE + TV | half epoch | on       | 2.484   | 2.470    | 2.406     | -0.015 (-0.030 to -0.001)       |
| CE + TV | epoch 1    | on       | 2.889   | 2.878    | 2.785     | -0.011 (-0.030 to +0.007)       |
| CE + TV | half epoch | off      | 2.303   | 2.282    | 2.222     | -0.021 (-0.039 to -0.004)       |
| CE + TV | epoch 1    | off      | 2.713   | 2.697    | 2.614     | -0.017 (-0.035 to +0.002)       |

Speculative decoding is lossless, but the greedy outputs of different arms still diverge: only 36 to 53 of the 200 thinking-on outputs are identical between the pairs of arms we compared, including pairs where neither arm uses carry. Different drafters change how many tokens each verify step checks, and BF16 numerics then flip near-ties in long traces. So each arm is scored on a slightly different continuation. Counting only the rounds before the first divergence between carry on and the control still gives a positive gain in every row (+0.03 to +0.07 AL). A replay against one fixed target-only continuation would remove this effect and has not been run.

Train and validation loss of the two arms overlap (seed 42 validation loss after 2 epochs: carry 0.615, control 0.616). Carry only changes the rounds right after a rejection, so a gain of a few percent in AL does not show in the averaged loss.

For reference, the published `z-lab/Qwen3-4B-DFlash-b16` reaches AL 6.34 with thinking off and 3.30 with thinking on in the same harness (the thinking-on run is an earlier one on H100). Our control after 2 epochs matches it with thinking on (3.32), and is far weaker with thinking off (3.20), because all our training responses were generated with thinking on.

## Observations

- Carry must come from simulated rounds. In DFlash training, the verifier's top k at a teacher-forced position are the loss targets, so a teacher-forced carry leaks the answer. We build the carry from the verifier's logits on the prefix plus the drafter's own rejected drafts, with branch requests to a vLLM extraction server.
- Fine-tuning the published z-lab drafter with carry did not help, with an earlier recipe (AdamW from the z-lab checkpoint, on less data). Without a gate, carry on fell from 3.82 (control) to 3.10 AL. With a zero-initialized per-dimension gate, carry on, carry off and the control all reached 3.60, and the learned gate stayed near 0. This null result applies to that recipe only.
- The runs differ from seed to seed: the gain at the end of training is +0.057 AL for seed 42 and +0.015 for seed 1 with thinking on. The two seeds also use different cosine schedules (2 epochs and 1 epoch). Two seeds are too few to estimate the training variance.
- Training and serving use the carry under different policies. The simulated training rounds draft without carry and decide acceptance against the sampled response tokens, while serving drafts with carry and accepts greedily. Two sampled rounds can also reach the same rejection anchor and write their carry into the same slots. CUDA `index_put_` does not define which of the duplicate writes wins, so the reported runs trained on an arbitrary one of the carries in those slots. A simulation with our response lengths puts this at 0.4 to 4% of carry rows, and each of the colliding carries is still a real carry (identical in slot 1, where both rounds share the verified prefix). Commit `8275d70a` keeps the first row per slot and logs the dropped share as `carry/dup_frac`. No run uses it yet.
- The carry adds a top-k over the vocabulary and a weighted embedding per draft step. With gains of this size, 0.5 to 1.8% more time per decode step would cancel the throughput gain. Throughput with carry on and off has not been measured.
- The training data are 64K records (about 149M tokens) of Qwen3-4B responses with thinking on. About a quarter were truncated at 3072 tokens. This limits absolute AL, especially with thinking off.
- The evals run with thinking on are cut at 1024 tokens, so they measure AL on the start of the reasoning trace.
- The trainer's mid-epoch checkpoints are overwritten by the end-of-epoch save. The branch adds `--keep-mid-epoch-checkpoints` to keep a copy of each.
- The 8 main comparisons use cross-entropy loss with `dpace` position weights. The gain depends on that loss: with CE plus TV and `fixed-exp-decay` weights, carry on falls 0.011 to 0.021 AL below the control. We did not separate the loss from the position weights, and this is one seed.

### Open work before building on the gain

1. Fixed-stream replay: force the verifier's accepted, correction and bonus tokens to a target-only greedy reference stream in vLLM's greedy rejection path, keep each arm's own proposals and carry, and check that every arm returns the full reference stream. This scores all arms on the same tokens.
2. Train/serve parity: compare the top-8 ids, weights and destination slots of one rejected block in training and in serving.
3. Throughput with carry on and off, with the carry log disabled.

## Setup

- Target: `Qwen/Qwen3-4B`, BF16
- Drafter: z-lab b16 DFlash architecture (`z-lab/Qwen3-4B-DFlash-b16` converted with Speculators), random init, aux layers 2, 10, 18, 26, 34
- Training: Muon (lr 6e-4, Muon lr 3e-3), cosine schedule with 5% warmup, 65,536 tokens per trainer per step (262K global), sampled anchors (40 per document, at most 1536 per batch), carry top 8, seed 42 for 2 epochs or seed 1 for 1 epoch
- Data: Qwen3-4B responses (thinking on, `--max-tokens 3072`) to MagPie (29,076 records), GSM8K train (7,473) and UltraChat (27,696 per-turn records), packed to 4096 tokens
- Evaluation: 100 GSM8K test and 100 HumanEval prompts, chat template with thinking on or off, K=15, temperature 0, `max_tokens` 1024, `VLLM_DFLASH_CARRY_TOP_K` 8 (carry on) or 0, `VLLM_DISABLE_COMPILE_CACHE=1`. AL comes from the per-step carry log, last execution only, engine warmup requests excluded.
- Software: vLLM `be5189c2bb` (main `a43016526d` from 2026-12-06 plus the SoloSpec and carry commits), Speculators `1cfb8bc9`, PyTorch 2.14.1, transformers 5.19.0, CUDA 13.0
- Hardware: 8× A100-SXM4-80GB per training arm, 1 A100 per eval

## Reproduction

Scripts, setup at the pinned commits and exact commands: [vllm-scripts `experiments/carry_gate0`](https://github.com/tomasruizt/vllm-scripts/tree/master/experiments/carry_gate0).

- Data: [tomasruiz/qwen3-4b-dflash-carry-data](https://huggingface.co/datasets/tomasruiz/qwen3-4b-dflash-carry-data)
- Checkpoints: [tomasruiz/qwen3-4b-dflash-b16-carry-scratch](https://huggingface.co/tomasruiz/qwen3-4b-dflash-b16-carry-scratch), as `<seed>/<arm>/<checkpoint>`, each with its `train_command.txt`

Training one arm (on its own node, from the experiment dir, after `setup.sh` and the data):

```bash
ARM=carry CARRY_TOP_K=8 bash scratch.sh     # control: ARM=control CARRY_TOP_K=0
```

The CE plus TV pair adds `EPOCHS=1 EXTRA_ARGS='--loss-fn {"ce":0.3,"tv":2.7} --per-position-loss-weight fixed-exp-decay'` (these checkpoints are not uploaded).

which runs the trainers on 4 GPUs

```bash
SPECULATORS_VLLM_DP=4 python -m torch.distributed.run --standalone --nproc-per-node 4 -m speculators.train \
    --speculator-type dflash --from-pretrained scratch-init \
    --verifier-name-or-path Qwen/Qwen3-4B --data-path data50k/prepared \
    --vllm-endpoint http://localhost:8200/v1 --on-missing generate \
    --simulated-memory --memory-lookahead --carry-top-k 8 \
    --block-size 16 --total-seq-len 65536 --epochs 2 \
    --lr 6e-4 --scheduler-type cosine --scheduler-warmup-ratio 0.05 --seed 42 \
    --optimizer muon --muon-lr 3e-3 --memory-anchors sampled --memory-branches 40 \
    --max-anchors 1536 --max-memory-rows 24576 --checkpoint-freq 0.5 \
    --keep-mid-epoch-checkpoints --train-data-ratio 0.98 --save-path runs/carry/checkpoints
```

against an extraction server on the other 4 GPUs:

```bash
HS_CONNECTORS_BRANCH_PREFILL=1 python scripts/launch_vllm.py Qwen/Qwen3-4B \
    --hidden-states-path /tmp/carry_hs --target-layer-ids 2 10 18 26 34 --include-last-layer \
    --provenance-dir runs/carry -- \
    --port 8200 --block-size 16 --max-model-len 4096 --data-parallel-size 4 \
    --max-num-batched-tokens 16384
```

Both processes have the Speculators branch's `src` and `hs_connectors/src` on `PYTHONPATH`. The reported runs did not yet pass `--provenance-dir` (the vLLM commit is pinned above). The seed-1 runs predate `--keep-mid-epoch-checkpoints`, so their half-epoch models were copied out by hand right after the save.

Evals, one GPU per case (`evals.sh`):

```bash
VLLM_DFLASH_CARRY_TOP_K=8 VLLM_DISABLE_COMPILE_CACHE=1 python carry_run.py \
    --drafter runs/carry/checkpoints/1 --out-dir results/s_carry_on_e1   # add --no-thinking for thinking off
```

`carry_run.py` builds `LLM(model="Qwen/Qwen3-4B", speculative_config={"method": "dflash", "model": <drafter>, "num_speculative_tokens": 15}, max_num_seqs=32, max_model_len=4096, enable_prefix_caching=False)` and logs every draft step to `carry_log.jsonl`. `al_compare.py` computes AL and the paired bootstrap CI from those logs.
