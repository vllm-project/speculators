# LongSpark

LongSpark trains a draft model for long contexts. In the Qwen3-8B recipe, each draft block attends to 16 memory slots summarizing the prefix, up to 256 recent verifier tokens, and the draft block itself.

## Train with Qwen3-8B

LongSpark uses the shared Trainer. Each worker captures hidden states and post-RoPE keys and values from a frozen Hugging Face verifier in the same process. Both models must fit on each device. This recipe does not support FSDP sharding.

Create `train.jsonl` in the repository root with one unpadded sequence per line. Each JSON object needs two integer arrays of equal length. Use `input_ids` for token IDs and `loss_mask` to mark prompt tokens with `0` and assistant tokens with `1`.

```json
{"input_ids": [11, 12, 13, 14, 15, 16, 17, 18, 19], "loss_mask": [0, 0, 1, 1, 1, 1, 1, 1, 1]}
```

The recipe keeps the first 4,096 tokens of each sequence. The trainer skips examples without a full block of seven consecutive supervised tokens starting at the third token or later.

From the repository root, run the recipe with at least one usable document per worker.

```bash
python -m speculators.train --config examples/train/longspark_qwen3_8b.yaml
```

To run the same recipe with two workers, launch it with `torchrun`.

```bash
torchrun --standalone --nproc-per-node=2 -m speculators.train --config examples/train/longspark_qwen3_8b.yaml
```

Add `--gradient-checkpointing` to reduce activation memory. If the five-layer draft still does not fit, `--target-layer-ids 0 18 35` selects a smaller three-layer draft.

The loader assigns usable documents from the same JSONL file round-robin, one per worker per microbatch. It drops the last incomplete group to keep workers in sync. There is no validation split, so `--save-best` is unavailable.

The recipe uses a constant learning rate. The Trainer saves numbered epoch checkpoints under `outputs/longspark-qwen3-8b` and exports the final draft to that directory. Increase `--epochs` to resume from the latest checkpoint or use a new output directory for a separate run.
