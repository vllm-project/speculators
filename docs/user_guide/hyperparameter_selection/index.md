# Hyperparameter Selection

Guides for choosing training hyperparameters that materially affect drafter quality.

## [Hidden State Layer IDs](hidden_state_layer_id_selection.md)

Pick which verifier hidden-state layers the drafter consumes, using cheap small-data ablations.

## [Learning Rate and Batch Size](learning_rate_and_batch_size.md)

What to test for `--lr` / `--muon-lr` when gradient accumulation or the GPU count changes, what a larger batch cost at a fixed token budget, and how to select checkpoints.
