# Algorithms

Speculators supports ten speculative decoding algorithms. When paired with lossless verification, speculative decoding preserves the target model’s output distribution.

## [Eagle-3](eagle3.md)

Predicts draft tokens autoregressively using Llama-style draft layers. The more established algorithm with mature support in both Speculators and vLLM.

## [Eagle-4](eagle4.md)

Extends Eagle-3 with per-layer auxiliary normalization, post-norm feedback, and sliding-window draft attention. Currently Stage 1 only -- the dense draft model is trainable, the low-rank candidate head and the native export format are not implemented yet.

## [P-EAGLE](peagle.md)

Extends Eagle-3 with parallel multi-token prediction across multiple depths, using COD sampling for memory-efficient training.

## [DFlash](dflash.md)

Predicts all draft tokens in a single forward pass using block-based prediction with Qwen3-style draft layers. Newer, with support improving rapidly.

## [DFlash2](dflash2.md)

Adds local dynamic convolutions and a predecessor-conditioned candidate selector to DFlash while retaining one parallel draft-model forward pass. Experimental training support.

## [DSpark](dspark.md)

Extends DFlash with a Markov head for intra-block token dependencies and a confidence head predicting per-position acceptance. Newest, with support improving rapidly.

## [XPress](xpress.md)

Extends DFlash with a causal refiner resolved by Jacobi iteration, giving each draft position visibility of the ones before it at a constant number of refine passes. Experimental training support.

## [LiLiCorr](lilicorr.md)

Extends DFlash with a candidate-lattice reranker that rescores the backbone's per-slot top-k candidates jointly, so serving commits a consistent path through the block instead of independent top-1 tokens.

## [DSpine](dspine.md)

Adds gated adjacent causal injection at every DFlash backbone layer, a unified output-embedding transfer space, and transition-cached predecessor-conditioned decoding. Experimental training and checkpoint support.

## [MTP](mtp.md)

Finetunes the model's native multi-token prediction head on domain-specific data. Available for models with built-in MTP support (e.g. Qwen3-Next, Qwen3.5).

## Choosing an Algorithm

Most algorithms can be paired with any supported verifier model. Eagle-4 requires the verifier’s full vocabulary. DFlash2 and DSpine currently require the verifier's full vocabulary and an unquantized language-model head; MTP requires a model with native MTP layers. For help choosing between them, see the [Decision Guide](decision_guide.md).

## Adding New Algorithms

See the [Developer Guide](../../developer/add_algorithm.md) for instructions on adding custom algorithms to Speculators.
