# Algorithm Decision Guide

The [algorithm overview](index.md) lists the supported speculative decoding algorithms. When paired with lossless verification, speculative decoding preserves the target model’s output distribution.

> ⚠️ **Warning: P-EAGLE is deprecated**
>
> P-EAGLE training is scheduled for removal in Speculators 0.11. Selecting it emits a `FutureWarning`.

## How They Differ

**Eagle-3** predicts draft tokens autoregressively, one at a time.

**Eagle-4** extends Eagle-3 with per-layer auxiliary normalization, post-norm feedback, and sliding-window draft attention. Only the dense Stage 1 drafter is implemented so far; the low-rank candidate head and native export are not.

**P-EAGLE** extends Eagle-3 with parallel multi-token prediction across multiple depths, using COD sampling for memory-efficient training.

**DFlash** predicts all draft tokens in a single forward pass using block-based prediction with anchor points.

**DFlash2** extends DFlash with local dynamic convolutions and a low-rank candidate selector. Its current training objective is experimental because the public inference implementation does not include training code.

**DSpark** extends DFlash with a Markov head, so positions inside a block depend on earlier ones, plus a confidence head that predicts per-position acceptance.

**LiLiCorr** extends DFlash with a candidate-lattice reranker that rescores the backbone's per-slot top-k candidates jointly, so serving commits a consistent path through the block instead of independent top-1 tokens.

**DSpine** extends DFlash with adjacent causal injection at every backbone layer, output-embedding supervision, and top-K transition-cached decoding. Training and checkpoint support are experimental; serving needs a DSpine-aware runtime.

**MTP** finetunes the model's native multi-token prediction head on domain-specific data. Unlike the other algorithms, MTP does not train from scratch -- it starts from pre-existing MTP layers and is only available for models with native MTP support.

Eagle-3, P-EAGLE, DFlash, and DSpark can be paired with any supported verifier model (including quantized variants) -- the draft architecture is independent of the verifier architecture. Eagle-4 requires the verifier’s full vocabulary. DFlash2 and DSpine currently require the verifier's full, unquantized language-model head because their conditional decoding operates in the complete verifier vocabulary. MTP requires a model with native MTP layers (e.g. Qwen3-Next, Qwen3.5).

## Current Support

|                     | Eagle-3       | Eagle-4              | P-EAGLE             | DFlash              | DFlash2              | DSpark              | DSpine               | MTP                         |
| ------------------- | ------------- | -------------------- | ------------------- | ------------------- | -------------------- | ------------------- | -------------------- | --------------------------- |
| **Draft layers**    | Llama-style   | Llama-style          | Llama-style         | Qwen3-style         | Qwen3-style          | Qwen3-style         | Qwen3-style          | Native MTP layers           |
| **Verifier models** | Any supported | Full vocabulary only | Any supported       | Any supported       | Full vocabulary only | Any supported       | Full vocabulary only | Models with native MTP only |
| **Training mode**   | From scratch  | From scratch         | From scratch        | From scratch        | Experimental         | From scratch        | Experimental         | Finetune existing MTP head  |
| **Speculators**     | Mature        | Stage 1 only         | Newer, growing fast | Newer, growing fast | Experimental         | Newer, growing fast | Experimental         | Newer, growing fast         |
| **vLLM**            | Mature        | Not yet              | Newer, growing fast | Newer, growing fast | Experimental         | Newer, growing fast | Not yet integrated   | Newer, growing fast         |

Eagle-3 has been available longer and has broader support in both Speculators and vLLM. Eagle-4 currently trains the dense Stage 1 drafter only; the low-rank candidate head that EAGLE-4 inference frameworks expect, and the native `LlamaForCausalLMEagle4` export format, are not implemented yet, so Stage 1 checkpoints cannot be served as Eagle-4. P-EAGLE, DFlash, DSpark, and MTP were added more recently and support is improving rapidly. DFlash2 and DSpine are experimental prototypes pending broader training and serving evaluation.

## Which Should I Use?

If you're unsure, start with Eagle-3 -- it has the most mature tooling and documentation. Eagle-4 is the newer Eagle-family variant but only its dense Stage 1 drafter is implemented. P-EAGLE offers parallel multi-token prediction with an Eagle-3-based architecture, but it is **DEPRECATED**; see its [guide](peagle.md) for the removal timeline. DFlash offers single-forward-pass block prediction. DFlash2 adds local convolution and candidate reranking, DSpark adds intra-block dependencies and confidence scheduling, and DSpine propagates adjacent conditioning through backbone depth. If your model already has native MTP layers (e.g. Qwen3-Next, Qwen3.5), MTP finetuning lets you improve the existing MTP head on domain-specific data without training a separate draft model.

For more details on each algorithm, see:

- [Eagle-3](eagle3.md)
- [Eagle-4](eagle4.md)
- [P-EAGLE](peagle.md)
- [DFlash](dflash.md)
- [DFlash2](dflash2.md)
- [DSpark](dspark.md)
- [LiLiCorr](lilicorr.md)
- [DSpine](dspine.md)
- [MTP](mtp.md)
