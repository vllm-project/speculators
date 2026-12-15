"""HSM/HSGD: training-only improvements for autoregressive MTP drafters.

Hidden State Mixing (HSM) and Hidden State Gradient Detach (HSGD) change only the
training pass; inference stays identical to the parent MTP drafter.
"""

from speculators.models.hsm_hsgd.config import HSMHSGDSpeculatorConfig
from speculators.models.hsm_hsgd.core import (
    HSMHSGDAugmenter,
    HSMHSGDDraftModel,
    mix_aligned_hidden_states,
)

__all__ = [
    "HSMHSGDAugmenter",
    "HSMHSGDDraftModel",
    "HSMHSGDSpeculatorConfig",
    "mix_aligned_hidden_states",
]
