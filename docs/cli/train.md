# train

Trains speculator models using either online or offline hidden states. Supports single-GPU and multi-GPU distributed training.

## Basic Usage

**Single-GPU:**

```bash
speculators train \
  --verifier-name-or-path meta-llama/Llama-3.1-8B-Instruct \
  --data-path ./training_data \
  --save-path ./checkpoints \
  --draft-vocab-size 32000 \
  --epochs 10
```

**Multi-GPU (DDP):**

```bash
torchrun --standalone --nproc_per_node=4 -m speculators.train \
  --verifier-name-or-path meta-llama/Llama-3.1-8B-Instruct \
  --data-path ./training_data \
  --save-path ./checkpoints \
  --draft-vocab-size 32000 \
  --epochs 10
```

**Multi-GPU (FSDP sharded):**

```bash
torchrun --standalone --nproc_per_node=4 -m speculators.train \
  --verifier-name-or-path meta-llama/Llama-3.1-8B-Instruct \
  --data-path ./training_data \
  --save-path ./checkpoints \
  --draft-vocab-size 32000 \
  --epochs 10 \
  --fsdp-shard
```

## Arguments

### Model Arguments

- **`--verifier-name-or-path`** (str, required) HuggingFace model ID or local path for the verifier/target model.

- **`--trust-remote-code`** (flag) Allow executing code from HF Hub when loading the verifier's tokenizer.

- **`--speculator-type`** (str, default: `"eagle3"`) Type of speculator model to train. Options: `eagle3`, `dflash`, `dflash2`, `dspark`, `dspine`, `xpress`, `lilicorr`, `peagle`, `mtp`. `peagle` is deprecated and scheduled for removal in Speculators 0.11.

- **`--from-pretrained`** (str, default: `""`) Path or HF id of an existing draft checkpoint to load weights from and train — either a previously trained draft or the initialized-but-untrained checkpoint produced by `--dry-run`. May also point to a local directory containing only a `config.json`, in which case a fresh draft is initialized from that full speculator config. Takes precedence over all other model-definition options: it is mutually exclusive with `--draft-config` and the decoder-shaping flags (`--num-layers`, `--draft-arch`, `--draft-hidden-act`, `--sliding-window`, `--full-attention-indices`).

- **`--draft-config`** (str, default: `""`) HF id, directory, or JSON path of a decoder config (`LlamaConfig` for eagle3/peagle, `Qwen3Config` for DFlash-family models, `DeepseekV3Config` (`model_type=deepseek_v3`, dense layers only) for the GLM-5 MLA draft on dflash/dspark) used as the draft `transformer_layer_config`; the rest of the speculator is built from the other CLI args. The draft `hidden_size` must match the verifier (mismatch is not yet supported). If a full speculator config is passed, its nested `transformer_layer_config` is extracted. Mutually exclusive with `--from-pretrained` and with the decoder-shaping flags (`--num-layers`, `--draft-arch`, `--draft-hidden-act`, `--sliding-window`, `--full-attention-indices`).

- **`--dry-run`** (flag) Build the speculator, initialize weights, save a checkpoint to `--save-path`, then exit before training. Useful to validate the config/weights in vLLM before launching a full run; the saved checkpoint can be fed straight back via `--from-pretrained`.

- **`--num-layers`** (int, default: `5` for DFlash-family models, `1` otherwise) Number of transformer layers in the draft model.

- **`--draft-arch`** (str, default: `"llama"`) Architecture for the synthesized draft decoder layers. Options: `llama`, `qwen3`, `dense_mla`. Used by Eagle3 and P-EAGLE, which select the decoder layer class from this value; DFlash/DSpark select `qwen3` (GQA) or `dense_mla` (Dense MLA), while `dflash2` and other DFlash-family types always use a Qwen3-style decoder regardless. `dense_mla` is only supported with `--speculator-type dflash` or `dspark` and is meant for GLM-5-family verifiers: the draft shares the verifier's compressed KV page layout (`kv_lora_rank + qk_rope_head_dim`), which is what decode-context parallelism shards. `llama` and `qwen3` are supported in vLLM for inference, and the target and draft architectures do not have to match.

- **`--draft-hidden-act`** (str, default: `"silu"`) Activation function for draft decoder layers. Setting as `None` will inherit activation function from the verifier model.

- **`--q-lora-rank`** (int, optional) Rank of the Q-LoRA projection for the `dense_mla` draft attention. Only valid with `--draft-arch dense_mla` (or a dense `deepseek_v3` `--draft-config`); requires `--speculator-type dflash` or `dspark`. Defaults to the verifier's `q_lora_rank`. Set `0` to disable Q-LoRA and use a full `q_proj` instead of `q_a_proj`/`q_b_proj`.

- **`--kv-lora-rank`** (int, optional) Rank of the KV-LoRA latent for the `dense_mla` draft attention (must be `>= 1`). Only valid with `--draft-arch dense_mla` (or a dense `deepseek_v3` `--draft-config`); requires `--speculator-type dflash` or `dspark`. Defaults to the verifier's `kv_lora_rank`; together with `qk_rope_head_dim` it defines the compressed KV page size the draft shares with the verifier.

### Data Arguments

- **`--data-path`** (str, default: `"./data"`) Path to the processed training data directory.

- **`--on-missing`** (choice: `generate`|`skip`|`warn`|`raise`, default: `generate`) Behavior when cached hidden states are missing. Online training uses `generate`:

  - `generate`: Generate hidden states on-demand using vLLM endpoint
  - `skip`: Skip the sample silently, pads to fill batch.
  - `warn`: Skip the sample with a warning, pads to fill batch.
  - `raise`: Raise an error

- **`--on-generate`** (choice: `delete`, default: `"delete"`) Deprecated compatibility option with no effect. Generated hidden states are always discarded once loaded. Remove it from existing commands and configuration files.

- **`--hidden-states-path`** (str, default: `{data-path}/hidden_states`) Path where cached hidden states files are stored (or will be stored if generating).

- **`--vllm-endpoint`** (str, default: `"http://localhost:8000/v1"`) vLLM endpoint address for generating hidden states on-demand (online training). Ignored if `--on-missing` is not set to `generate`.

- **`--request-timeout`** (float, default: `180.0`) Timeout in seconds for each individual vLLM request.

- **`--max-retries`** (int, default: `3`) Maximum number of retry attempts per vLLM request on failure.

- **`--total-seq-len`** (int, default: `8192`) Maximum total sequence length for training batches. Note: samples will be packed into batches with total combined sequence length `{total-seq-len}`.

### Vocabulary Mapping Arguments

- **`--draft-vocab-size`** (int, default: `None`) Vocabulary size for the draft model. If not specified and no vocab mapping files are provided, uses full verifier vocabulary. If specified, the mapping is loaded from `{data-path}/d2t-{size}.npy`/`t2d-{size}.npy` or built from `--token-freq-path`; training stops with an error if neither exists, so run `prepare-data` with `--no-skip-token-freq`.

- **`--token-freq-path`** (str, default: `{data-path}/token_freq.pt`) Path to token frequency distribution file. This is used to determine which tokens to include in the reduced draft vocab.

- **`--d2t-path`** (str, default: `None`) Path to draft-to-target vocabulary mapping file (`.npy`). Must be provided with `--t2d-path`.

- **`--t2d-path`** (str, default: `None`) Path to target-to-draft vocabulary mapping file (`.npy`). Must be provided with `--d2t-path`.

- **`--mask-token-id`** (int, default: auto-detect) Token ID to use as mask token (for DFlash). Auto-detected if not provided.

- **`--target-layer-ids`** (int list, default: auto-select) Space-separated list of layer IDs for the auxiliary hidden states. Default: `[2, num_layers//2, num_layers-3]` **If custom layers were specified when launching vLLM, pass the same ids here.**

### Distributed Training Arguments

- **`--fsdp-shard`** (flag) Shard model parameters across GPUs with FSDP. By default, parameters are fully replicated (DDP-like). Enable this when the model does not fit in a single GPU's memory. With `--optimizer muon`, Muon's Newton-Schulz iterations then run on the parameter shards: they communicate at every iteration, and the update depends on the number of GPUs and can be less precise than on whole matrices; `--muon-fsdp-whole-matrix` avoids both.

- **`--gradient-checkpointing`** (flag) Enable gradient checkpointing on decoder layers to save activation memory at the cost of ~30-50% slower backward. Each decoder layer's forward is checkpointed: only the layer input is saved for backward; intermediate activations (MLP, attention) are recomputed. Saves ~10 GB for a 5-layer DSpark model with 32K sequence length. Recommended for 32K+ sequence lengths or large `--max-anchors`.

### Training Arguments

- **`--save-path`** (str, default: `"./checkpoints"`) Directory to save model checkpoints.

- **`--epochs`** (int, default: `20`) Number of training epochs.

- **`--lr`** (float, default: `1e-3`) Learning rate.

- **`--gradient-accumulation-steps`** (int, default: `1`) Accumulate gradients over N microbatches before updating the model, giving an effective batch size of `per-microbatch batch size × N` without extra activation memory per microbatch. Must be ≥ 1. One optimizer update and one LR scheduler advance occur after each complete group of N microbatches. `global_step`, `--log-freq`, and sub-epoch `--checkpoint-freq` count these optimizer updates, not individual microbatches. An explicit `--scheduler-total-steps` also means optimizer updates and is not divided by N; a warning calls this out. Trailing microbatches that do not complete a group are dropped each epoch, and N must not change when resuming. On multi-GPU DDP and FSDP2, gradient synchronization is skipped until the final microbatch in each group. With FSDP2 this can increase peak memory because unsharded gradients are retained until that boundary.

- **`--train-data-ratio`** (float, default: `0.9`) Ratio of data to use for training, the rest of the provided data will be used for validation.

- **`--no-resume-from-checkpoint`** (flag) Disable automatic checkpoint resumption. Without this flag, this script will automatically load the latest checkpoint in `{save-path}` if one exists.

- **`--logger`** (str, default: `""`) Metric logging backend(s). Options: `trackio`, `wandb`, `tensorboard`, `mlflow` Can specify multiple comma-separated: `--logger tensorboard,wandb`. **Warning:** backend must be pip installed before using.

- **`--log-dir`** (str, default: `"./logs"`) Directory to save training logs. Only applies to some logging backends (e.g. `tensorboard`)

- **`--run-name`** (str, default: `None`) Name for the training run (used by logging backends).

- **`--seed`** (int, default: `42`) Random seed for reproducibility.

- **`--hidden-states-dtype`** (str, default: `"bfloat16"`) Data type for dataloader hidden states and autocast compute. Model master weights are always kept in fp32. Options: `float32` (full precision, for debugging), `bfloat16` (recommended for mixed precision training). Note: `float16` is not supported as it requires gradient scaling to prevent underflow.

- **`--deterministic-cuda`** (flag) Enable deterministic CUDA operations. May impact performance.

- **`--loss-fn`** (str, default: `"ce"` for dflash, `"kl_div"` otherwise) Loss function specification. Pass a name for a single loss (`kl_div`, `rkl`, `jsd`, `ce`, `tv`, `nla`, `lk_hybrid`) or a JSON dict for a weighted combination, e.g. `'{"ce": 0.1, "tv": 0.9}'`. Required to be `ce` when `--per-position-loss-weight dpace` is used. DSpine uses its own CE/L1 and embedding-supervision objective instead.

- **`--loss-implementation`** (str, default: `"fused"`) Loss implementation: `fused` (Triton kernels), `eager` (for compatibility and numerical validation; may OOM with DFlash-family models), or `fused_linear` (DFlash only; computes the loss from hidden states without materializing the draft logits, see [Loss Functions](../user_guide/loss_functions.md#memory-efficient-dflash-loss)).

### Optimizer Arguments

- **`--optimizer`** (str, default: `"muon"`) Optimizer to use. Options: `adamw`, `muon`. The `muon` option applies the Muon optimizer to 2D weight matrices and AdamW to the remaining parameters (norms, biases, embeddings, lm_head).

- **`--optimizer-implementation`** (str, default: `"fused"`) AdamW implementation to use. Options: `fused`, `eager`. The `fused` option runs the update in a single kernel; `eager` falls back to PyTorch's default (foreach) path for accelerators or dtypes where the fused kernel is unsupported.

- **`--weight-decay`** (float, default: `0.01`) Weight decay for the AdamW optimizer (and the AdamW group in muon mode).

- **`--max-grad-norm`** (float, default: `1.0`) Clip the total gradient norm to this value before each optimizer step. Must be > 0; pass `inf` to disable clipping.

- **`--muon-lr`** (float, default: `lr`) Learning rate for the Muon (2D weights) group. Only used with `--optimizer muon`. Defaults to the `--lr` value.

- **`--muon-momentum`** (float, default: `0.95`) Momentum for the Muon optimizer. Only used with `--optimizer muon`.

- **`--muon-weight-decay`** (float, default: `0.1`) Weight decay for the Muon optimizer. Only used with `--optimizer muon`.

- **`--muon-ns-steps`** (int, default: `5`) Number of Newton-Schulz steps for Muon. Only used with `--optimizer muon`.

- **`--muon-adjust-lr-fn`** (str, default: `"match_rms_adamw"`) Muon LR adjustment strategy. Options: `original`, `match_rms_adamw`. Only used with `--optimizer muon`.

- **`--muon-fsdp-whole-matrix`** (flag) With `--fsdp-shard`, gather each Muon matrix on one GPU, run Newton-Schulz on it there and scatter the result back, instead of running Newton-Schulz on the shards: the update Muon computes on whole matrices, as with DDP, without communication at every iteration. Each GPU gathers at most one whole matrix at a time. Only used with `--optimizer muon`.

### Eagle3-Specific Arguments

- **`--norm-before-residual` / `--no-norm-before-residual`** (flag, default: `True`) Toggle normalization before residual connections.

- **`--embed-requires-grad` / `--no-embed-requires-grad`** (flag, default: `False`) Whether to train embedding layer weights.

- **`--norm-before-fc` / `--no-norm-before-fc`** (flag, default: `True` for eagle3, `False` otherwise) Apply a single RMSNorm to the concatenated auxiliary hidden states before the FC projection (gpt-oss style). See `--fc-norm` for the per-layer alternative from the Eagle 3.1 paper.

- **`--fc-norm`** (flag, default: `False`) Apply per-layer RMSNorm to each auxiliary hidden state before concatenation and FC projection (Eagle 3.1 paper approach).

- **`--norm-output` / `--no-norm-output`** (flag, default: `True` for eagle3, `False` otherwise) Feed post-norm hidden states back across TTT steps to stabilize magnitude drift across speculation depths.

- **`--ttt-steps`** (int, default: `3`) Number of test-time training steps

- **`--ttt-step-loss-decay`** (float, default: `1.0`) Loss decay factor for test-time training steps.

### P-EAGLE-Specific Arguments

- **`--num-depths`** (int, default: `8`) Number of parallel prediction depths.

- **`--down-sample-ratio`** (float, default: `0.7`) Geometric decay ratio for COD sampling.

- **`--down-sample-ratio-min`** (float, default: `0.2`) Minimum retention ratio for COD sampling.

### Attention Backend Arguments

- **`--draft-attn-impl`** (str, default: `"simple_flex_attention"`) Attention implementation for draft layers. Options: `simple_flex_attention`, `sdpa`, `eager`. Use `sdpa` or `eager` on hardware where flex attention is unavailable (e.g. Ascend NPU). Applies to Eagle3, P-EAGLE, and DFlash-family models. Not supported for MTP.

### DFlash-Specific Arguments

- **`--causal-attention` / `--no-causal-attention`** (bool, default: unset) Override causality for every draft layer when building a fresh DFlash-family model. The choice is saved as `transformer_layer_config.is_causal`, which vLLM reads before its legacy causality settings. Without an explicit setting in the decoder config or this flag, full-attention layers remain bidirectional and sliding-window layers follow `--sliding-window-non-causal`. Loading with `--from-pretrained` retains the checkpoint's attention configuration.

- **`--block-size`** (int, default: `8`) Block size for DFlash-family models.

- **`--sample-from-anchor`** / **`--no-sample-from-anchor`** (bool, default: algorithm-specific) Whether to sample from the anchor position. `True`: sample from anchor and all mask positions (default for dspark, produces block_size tokens). `False`: anchor is bonus token (default for dflash/dflash2/dspine, produces block_size-1 tokens).

- **`--max-anchors`** (int, default: `512`) Maximum anchor positions for DFlash-family and P-EAGLE training.

- **`--dflash-decay-gamma`** (float, default: `4.0`) Decay gamma for DFlash-family loss weighting.

- **`--per-position-loss-weight`** (str, default: `"dpace"` for dflash, `"fixed-exp-decay"` otherwise) Per-position loss weighting scheme. Options: `fixed-exp-decay`, `dpace`. Applies to DFlash-family models. `dpace` requires `--loss-fn ce`.

- **`--dpace-alpha`** (float, default: `0.5`) Confidence smoothing constant for the D-PACE loss. Only used with `--per-position-loss-weight dpace`.

### LiLiCorr-Specific Arguments

LiLiCorr uses DFlash's backbone settings with five draft layers, block size 8, CE loss, and the full verifier vocabulary by default. Anchor sampling (`--sample-from-anchor`), reduced draft vocabularies, and `--loss-implementation fused_linear` are unsupported.

- **`--lilicorr-w-ce`** (float, default: `0.25`) Weight of the teacher-forced lattice cross-entropy term.

- **`--lilicorr-w-pen`** (float, default: `0.25`) Weight of the distractor penalty.

### DFlash2-Specific Arguments

DFlash2 builds on DFlash, so all DFlash-specific arguments apply as well. It defaults to five draft layers, block size 8, and KL loss.

- **`--conv-kernel-size`** (int, default: `2`) Local convolution kernel size.

- **`--conv-group-size`** (int, default: `16`) Channel group size for local convolution.

- **`--selector-rank`** (int, default: `256`) Low-rank dimension of the candidate selector.

- **`--selector-top-k`** (int, default: `16`) Number of candidates retained per position.

- **`--selector-loss-alpha`** (float, default: `1.0`) Weight of the candidate-selector K-way cross-entropy term.

- **`--selector-miss-policy`** (str, default: `"strict"`) DFlash2 selector target-miss policy. `replace` inserts the gold token into the training candidates when it's missing from the unary top-K; `strict` leaves top-K unchanged and excludes that position from the selector cross-entropy. The unary loss remains active either way. Options: `replace`, `strict`.

### DSpark-Specific Arguments

DSpark builds on DFlash, so all DFlash-specific arguments apply as well.

- **`--markov-rank`** (int, default: `256`) Low-rank dim of the Markov logit-bias head. `0` disables it.

- **`--markov-head-type`** (str, default: `"vanilla"`) Sequential head variant. Options: `vanilla`, `gated`, `rnn`.

- **`--enable-confidence-head`** / **`--no-enable-confidence-head`** (flag, default: `True`) Attach the per-position acceptance confidence head.

- **`--confidence-head-with-markov`** / **`--no-confidence-head-with-markov`** (flag, default: `True`) Feed the Markov previous-token embedding into the confidence head alongside the backbone hidden state.

- **`--confidence-head-alpha`** (float, default: `1.0`) Weight of the confidence-head BCE term.

### DSpine-Specific Arguments

DSpine builds on DFlash and requires the full verifier vocabulary. It defaults to five draft layers, block size 8, position decay gamma 4.0, and causal block attention. For the paper recipe, explicitly set `--block-size 16 --dflash-decay-gamma 7.0`. Anchor sampling and D-PACE are unsupported.

- **`--transfer-dim`** (int, default: `1024`) PCA-whitened output-embedding transfer-space dimension.
- **`--message-dim`** (int, default: `512`) Gated adjacent-injection message dimension.
- **`--transition-top-k`** (int, default: `16`) Unary candidates retained per position for refinement and transition caching.
- **`--distribution-loss-alpha`** (float, default: `0.1`) Cross-entropy weight in the CE/L1 distribution objective.
- **`--embedding-loss-beta`** (float, default: `0.5`) Maximum layer-wise embedding-supervision multiplier.
- **`--embedding-loss-warmup-steps`** (int, default: `146`) Linear warmup steps for embedding supervision.
- **`--curriculum-probability`** (float, default: `0.5`) Initial probability of correct-predecessor substitution.
- **`--curriculum-hold-ratio`** (float, default: `1/6`) Training fraction holding the initial curriculum probability.
- **`--curriculum-end-ratio`** (float, default: `1/3`) Training fraction at which substitution reaches zero.
- **`--curriculum-layers`** (int, default: `3`) Number of shallow layers receiving curriculum substitution.
- **`--transition-min-target-mass`** (float, default: `1e-4`) Minimum verifier mass in top-K required for the refinement L1 term.
- **`--transfer-space-eps`** (float, default: `1e-6`) Numerical floor for PCA whitening and normalization.

### Sliding Window Attention Arguments

All speculator types (except `mtp`) use sliding window attention on all draft layers by default.

- **`--sliding-window`** (int, default: `2048`) Sliding window size for sliding window attention layers.

- **`--full-attention-indices`** (int list, default: none) Space-separated draft layer indices that should use full attention instead of sliding window. Example: `--full-attention-indices 0 2` makes layers 0 and 2 use full attention; the rest use sliding window.

- **`--sliding-window-non-causal`** (flag) Use non-causal (bidirectional) masking within draft blocks for sliding window attention layers. Without an explicit causality override, full-attention layers remain bidirectional and sliding-window layers follow this flag. DSpine requires causal attention.

### Dataloader Arguments

- **`--num-workers`** (int, default: `12`) Number of dataloader worker processes.

- **`--prefetch-factor`** (int, default: `4`) Number of batches to prefetch per worker.

### Checkpoint Arguments

- **`--checkpoint-freq`** (int, default: `1`) Save a checkpoint every N epochs. Must be ≥ 1.

- **`--save-best`** (flag) Save a symbolic link to the checkpoint with the lowest validation loss.

### Performance and Shutdown Environment Variables

These opt-in knobs are inert by default and leave upstream training behavior unchanged.

- **`TRAIN_UNCHECKPOINTED_LAYERS`** (str, default: empty) Comma-separated indices of gradient-checkpointed modules (in `named_modules()` order) to run *without* checkpointing, e.g. `TRAIN_UNCHECKPOINTED_LAYERS=1,2`. Trades resident activations for less recomputation. Only applies when `--gradient-checkpointing` is enabled.
- **`TRAIN_BF16_MASTERS`** (`0` | `1`, default: `0`) Cast DDP model parameters to bf16, matching FSDP's `param_dtype` and reducing fixed HBM for master weights, gradients, and optimizer states.
- **`DDP_BUCKET_CAP_MB`** (int, default: DDP's 25) DDP gradient bucket cap in MiB; increase on high-latency inter-node links to reduce all-reduce round trips (e.g. `200`).
- **`DDP_GRADIENT_AS_BUCKET_VIEW`** (`0` | `1`, default: `0`) Pass `gradient_as_bucket_view=True` to DDP to avoid one gradient copy.
- **`DDP_STATIC_GRAPH`** (`0` | `1`, default: `0`) Pass `static_graph=True` to DDP for constant-shape training graphs.
- **Graceful shutdown**: the coordinated checkpoint-save timeout is 600 seconds (previously 120 seconds, which could expire on large rank-0 saves). On interruption, `training_state.json` is now written into the `interrupted/` checkpoint directory alongside the model and optimizer, recording the last completed epoch, local step, global step, and gradient accumulation steps so it can be renamed (e.g. `mv interrupted 0`) and resumed mid-epoch.

### Learning Rate Scheduler Arguments

- **`--scheduler-type`** (str, default: `"linear"`) Type of learning rate scheduler. Options: `linear`, `cosine`, `none`

- **`--scheduler-warmup-steps`** (int, default: `None`) Number of warmup steps for the scheduler.

- **`--scheduler-warmup-ratio`** (float, default: `None`) Warmup as a fraction of total scheduler steps, in `[0, 1]`. Ignored (with a warning) when `--scheduler-warmup-steps` is also set.

- **`--scheduler-total-steps`** (int, default: `None`) Total number of optimizer updates over which the scheduler runs. With gradient accumulation, this value is not divided by `--gradient-accumulation-steps`.

- **`--scheduler-num-cosine-cycles`** (float, default: `0.5`) Number of cosine cycles for cosine scheduler.

## Examples

### Online Training

```bash
# First, start vLLM server
python scripts/launch_vllm.py \
  meta-llama/Llama-3.1-8B-Instruct \
  -- --port 8000

# Then train with on-demand hidden states generation
speculators train \
  --verifier-name-or-path meta-llama/Llama-3.1-8B-Instruct \
  --data-path ./training_data \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-missing generate \
  --save-path ./checkpoints \
  --draft-vocab-size 32000 \
  --epochs 10 \
  --lr 3e-5
```

### Offline Training

```bash
# Train using pre-generated hidden states
speculators train \
  --verifier-name-or-path meta-llama/Llama-3.1-8B-Instruct \
  --data-path ./training_data \
  --hidden-states-path ./hidden_states \
  --on-missing raise \
  --save-path ./checkpoints \
  --draft-vocab-size 32000 \
  --epochs 10 \
  --lr 3e-5
```

### Multi-GPU Training with WandB Logging

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --standalone \
  --nproc_per_node 4 \
  -m speculators.train \
  --verifier-name-or-path meta-llama/Llama-3.1-70B-Instruct \
  --data-path ./training_data \
  --hidden-states-path ./hidden_states \
  --save-path ./checkpoints \
  --draft-vocab-size 32000 \
  --epochs 20 \
  --lr 1e-4 \
  --logger wandb \
  --run-name eagle3-llama-70b \
  --scheduler-type cosine \
  --scheduler-warmup-steps 100 \
  --checkpoint-freq 2 \
  --save-best \
  --fsdp-shard
```

### Fine-tuning a Pretrained Model

```bash
speculators train \
  --verifier-name-or-path meta-llama/Llama-3.1-8B-Instruct \
  --from-pretrained ./pretrained_speculator \
  --data-path ./new_training_data \
  --hidden-states-path ./hidden_states \
  --save-path ./finetuned_checkpoints \
  --epochs 5 \
  --lr 5e-6
```

### Initializing From a Decoder Config (with Dry-Run Validation)

```bash
# Build the speculator from a plain decoder config, initialize weights, save a
# checkpoint, and exit before training so it can be validated in vLLM first.
speculators train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --speculator-type dflash \
  --draft-config ./qwen3_draft_decoder_config.json \
  --draft-vocab-size 32000 \
  --save-path ./draft_init \
  --dry-run

# After validating ./draft_init in vLLM, train starting from it:
speculators train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --speculator-type dflash \
  --from-pretrained ./draft_init \
  --data-path ./training_data \
  --epochs 5 \
  --lr 5e-6
```
