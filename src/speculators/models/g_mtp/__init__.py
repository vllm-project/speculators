"""G-MTP (Gemma-style Multi-Token Prediction) speculator implementation."""

from speculators.models.g_mtp.clustered_vocab import ClusteredVocabProjection
from speculators.models.g_mtp.config import GMTPSpeculatorConfig
from speculators.models.g_mtp.core import GMTPDraftModel, compute_step_weights
from speculators.models.g_mtp.data import shift_batch_g_mtp

__all__ = [
    "ClusteredVocabProjection",
    "GMTPDraftModel",
    "GMTPSpeculatorConfig",
    "compute_step_weights",
    "shift_batch_g_mtp",
]
