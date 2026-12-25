# Native GLM-5.3 Flash MTP training

The GLM entry point loads the native no-RoPE, single-layer MTP prediction head.
The same head recurs over the requested number of prediction steps. The GLM
path uses its native layer keys, packed-document boundaries and attention
implementation. The existing generic MTP entry point retains its own model
and attention behavior.

## Context parallelism

Run on an Ascend environment with the GLM vendor Transformers model
`transformers.models.glm5_next` and matching `torch_npu`/HCCL support.
For reproducible inputs, use a Hugging Face Dataset saved with
`save_to_disk` containing `seq_len`, `input_ids` and `loss_mask`.
Put each full document's frozen teacher features in
`document-<zero-based dataset row>.safetensors`, with `token_ids` shaped
`[tokens]` and `hidden_states` shaped `[tokens, 1, hidden_size]`.

```bash
torchrun --standalone --nproc-per-node=8 -m speculators.train.glm5_mtp \
  --model /path/to/native-glm --data /path/to/dataset \
  --feature-dir /path/to/features --output /path/to/output \
  --context-parallel-size 8 --cp-share-dir /dev/shm/glm5-mtp-cp \
  --preserve-documents --sequence-length 131072 --mtp-steps 5 \
  --attention-chunk-size 128 --attention-backward-head-chunk 16 \
  --attention-stats-steps 4 5 --max-steps 3 --save-at-stop --no-export
```

The CP group handles one pack and exchanges local positions for local heads
before attention. The inverse exchange returns outputs to local positions.
The per-document split can be uneven. Each rank must have at least one usable
position per document after the MTP offsets. The number of attention heads and
the training world must both be divisible by CP.

With `--cp-share-dir`, every group must fit within one host. Rank zero of each
group reads the full teacher payload and shares it locally. The group counts
the input once for throughput. Cross-entropy and accuracy are reduced by
valid-label count. Shared training parameters use FSDP2 over all training
ranks.

Use `--epochs` for a data-epoch plan with a persisted pack cursor and
`--resume PATH` to restore DCP model/AdamW state. With `--max-steps`, resume
with the same data topology and plan. Native inference export is separate
from a DCP restart checkpoint.

The CPU test compares uneven layout exchange and its gradient with a dense
reference. The Ascend command requires an independent run to verify the
vendor model, HCCL and native checkpoint path.
