# Eagle-4

Eagle-4 extends [Eagle-3](eagle3.md) with a low-rank candidate head (the "efficient LM head"), sliding-window attention on the draft layers, and a dynamic tree schedule that lives in the inference engine. This page documents Stage 1 of the training pipeline: the dense draft model.

> **Note: Stage 1 only**
>
> This implementation covers the dense draft model. The low-rank candidate head is trained in Stage 2, and the native `LlamaForCausalLMEagle4` export format is not implemented yet. Checkpoints produced here use the standard Speculators format and are not loadable by EAGLE-4 inference frameworks as-is.

## How It Works

### Architecture

Eagle-4 reuses the Eagle-3 draft backbone: the target model's hidden states from `num_aux_hidden_states` layers (three by default) are concatenated and projected through the FC layer, then concatenated with the token embedding before passing through a single Llama-style decoder layer and the LM head.

The Stage 1 training defaults are:

1. **Per-layer auxiliary normalization.** Each auxiliary hidden state is RMSNorm'd before concatenation and the FC projection (`fc_norm=True`). This is on by default and corresponds to the Eagle 3.1 per-layer norm carried into Eagle-4.
2. **Post-norm feedback.** The post-norm hidden state is fed back across the TTT steps that stabilize magnitude drift across speculation depths (`norm_output=True`).
3. **Residual normalization.** `norm_before_residual=False` by default, following the EAGLE-4 draft layer's residual path. EAGLE-3 defaults to `True`.
4. **Sliding-window attention.** Draft layers use `sliding_attention` with a window of 4096 tokens by default, so long sequences cost less than full attention. Pass `--full-attention-indices 0` to disable it for the single draft layer.

The draft vocabulary is always the full verifier vocabulary. Eagle-4 does not support pruned draft vocabularies; a checkpoint whose `draft_vocab_size` differs from `vocab_size` is rejected.

### Inference Process

1. Eagle-4 autoregressively drafts K tokens through the draft layers and the LM head
2. Target model verifies all K draft tokens in one forward pass
3. The longest correct prefix is accepted

Stage 1 drafts with the full LM head. The low-rank candidate head that makes drafting cheaper by scoring only K gathered rows of the LM head arrives in Stage 2.

## Training

Train with the standard Speculators training entry point, selecting `eagle4` as the speculator type:

```bash
speculators train \
  --speculator-type eagle4 \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./data \
  --save-path ./output/eagle4-qwen3-8b
```

The training CLI resolves the following defaults:

| Parameter                | Eagle-4 default     | Eagle-3 default                    | Note                                                                       |
| ------------------------ | ------------------: | ---------------------------------: | -------------------------------------------------------------------------- |
| `--fc-norm`              |              `True` |                            `False` | Per-layer auxiliary RMSNorm on by default                                  |
| `--norm-before-fc`       |             `False` |                             `True` | Mutually exclusive with `--fc-norm`                                        |
| `--norm-before-residual` |             `False` |                             `True` | Controls whether the first-layer residual uses the normalized hidden state |
| `--sliding-window`       |              `4096` |                             `2048` | Applies to every draft layer unless overridden                             |
| Draft vocabulary         | Full verifier vocab | Full by default (pruning optional) | EAGLE-4 rejects pruning (`draft_vocab_size != vocab_size`)                 |
| `--draft-arch`           |             `llama` |                            `llama` | Same                                                                       |
| `--norm-output`          |              `True` |                             `True` | Same                                                                       |
| `--num-layers`           |                 `1` |                                `1` | Same                                                                       |

Because the draft layers use sliding-window attention, `--draft-attn-impl simple_flex_attention` requires `--total-seq-len` to be a multiple of the flex-attention block size, exactly as for Eagle-3.

Eagle-4 automatically recomputes vocabulary-head chunks during backward to limit peak activation memory. Do not enable `--gradient-checkpointing` for the decoder: recomputing the decoder would mutate the KV cache shared by TTT steps.

For offline warm starts on Transformers versions that enable Hugging Face Hub kernels by default, set `USE_HUB_KERNELS=NO` if those kernels are not cached.

### Hidden states

Pass the same auxiliary layer IDs to capture and training. `scripts/launch_vllm.py` includes the verifier's final layer by default. Capture it only once even if it is also an auxiliary input. For Qwen3-8B, the default capture order is `[2, 18, 33, 36]`.

Eagle-4 training checks the payload shape and uses `layer_ids`, when present, to reorder the captured states for `--target-layer-ids` and locate the teacher. Without layer IDs, it assumes vLLM execution order (ascending layer ID). Regenerate untagged caches if you cannot verify their layer IDs and order.

## Export and Serving

There is no Eagle-4 export path in this stage. Checkpoints saved with `save_pretrained` use the Speculators internal key layout (the 15 trainable draft weights plus `embed_tokens.weight` and `lm_head.weight`; `verifier_lm_head.weight`, `verifier_norm.weight`, and `d2t`/`t2d` are omitted from the saved file, with verifier tensors reloaded from the verifier when resuming training). Mapping these weights plus the Stage 2 low-rank head matrices to the public `LlamaForCausalLMEagle4` layout is the job of a later export stage.

## Research and Implementation Reference

The architecture follows the EAGLE-4 paper from the EAGLE team. This implementation was written independently from scratch under Apache-2.0 using only the public paper and public checkpoint metadata; it contains no code or weights from `eagle-hq/EAGLE-4`, and this project is not affiliated with or endorsed by the EAGLE-4 authors.

- Paper: [EAGLE4_Paper.pdf](https://github.com/eagle-hq/EAGLE-4/blob/main/EAGLE4_Paper.pdf)
- Public checkpoint metadata: [EAGLE-Corp/Qwen3.8-27B-EAGLE4](https://huggingface.co/EAGLE-Corp/Qwen3.8-27B-EAGLE4)

Speculators' training and export code remains Apache-2.0, and neither `eagle-hq/EAGLE-4` nor `eagle-harness` is a dependency of this project. Note that serving exported checkpoints through `eagle-harness` is governed separately by the Eagle 4 Source-Available License.

## See Also

- [Eagle-3](eagle3.md) -- The draft backbone Eagle-4 reuses
- [Train a Speculator](../tutorials/train.md) -- End-to-end training workflow
