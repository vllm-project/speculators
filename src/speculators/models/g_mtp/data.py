"""Batch preprocessing for G-MTP training."""

from speculators.train.data import BatchType

__all__ = ["shift_batch_g_mtp"]


def shift_batch_g_mtp(batch: BatchType) -> BatchType:
    """Pass target context and final activations through to the G-MTP forward.

    The forward pass performs teacher-forced per-step slicing internally, so no
    token-level shift is applied here. ``hidden_states`` carries the captured
    target-layer context for cross-attention and ``verifier_last_hidden_states``
    carries the final target activation used for injection.
    """
    return {
        "input_ids": batch["input_ids"],
        "hidden_states": batch["hidden_states"],
        "verifier_last_hidden_states": batch["verifier_last_hidden_states"],
        "loss_mask": batch["loss_mask"],
        "lengths": batch["lengths"],
        "position_ids": batch["position_ids"],
    }
