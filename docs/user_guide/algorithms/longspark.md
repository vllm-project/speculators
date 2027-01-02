# LongSpark

LongSpark trains a draft model for long contexts. In the Qwen3-8B recipe, each draft block attends to 16 memory slots summarizing the prefix, up to 256 recent verifier tokens, and the draft block itself.

## Train with Qwen3-8B

Run the verifier and draft model in one process on a single device. The trainer captures verifier features directly, so you do not need a separate inference server. Distributed training and FSDP sharding are unsupported.

Create `train.jsonl` in the repository root with one unpadded sequence per line. Each JSON object needs two integer arrays of equal length. Use `input_ids` for token IDs and `loss_mask` to mark prompt tokens with `0` and assistant tokens with `1`.

```json
{"input_ids": [11, 12, 13, 14, 15, 16, 17, 18, 19], "loss_mask": [0, 0, 1, 1, 1, 1, 1, 1, 1]}
```

The recipe keeps the first 4,096 tokens of each sequence. The trainer skips examples without a full block of seven consecutive supervised tokens starting at the third token or later.

From the repository root, run the example with `speculator_type` set to `longspark` in the supplied configuration.

```bash
python -m speculators.train --config examples/train/longspark_qwen3_8b.yaml
```

The trainer exports the final draft model to `outputs/longspark-qwen3-8b`.
