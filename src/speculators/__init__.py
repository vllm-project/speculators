"""
Speculators: A Unified Library for Speculative Decoding Algorithms for LLMs

Speculators provides a standardized framework for creating, representing, and
storing speculative decoding algorithms for large language model (LLM) inference.
It enables developers to implement and productize various speculative decoding
approaches with a consistent interface, making them ready for integration with
LLM inference servers like vLLM.

Speculative decoding is a technique that can significantly improve LLM inference
performance by predicting multiple tokens with a smaller, speculative model and
then verifying the predictions with the original, larger model.
This approach tradesoff extra computation for reduced latency, making it suitable
for real-time applications on deployments that are not compute-constrained.

The library offers a modular architecture with components for:
- Standardized interfaces for working with speculative decoding algorithms that
  build on top of Transformers pathways for simple integration.
- Centralized definition, configuration, and validation of speculative decoding
  algorithms.
"""

from .config import (
    SpeculatorModelConfig,
    SpeculatorsConfig,
    VerifierConfig,
    reload_schemas,
)
from .model import SpeculatorModel
from .models import (
    DFlash2DraftModel,
    DFlash2SpeculatorConfig,
    DFlashDraftModel,
    DFlashSpeculatorConfig,
    DSparkDraftModel,
    DSparkSpeculatorConfig,
    DSpineDraftModel,
    DSpineSpeculatorConfig,
    Eagle3DraftModel,
    Eagle3SpeculatorConfig,
    LiLiCorrDraftModel,
    LiLiCorrSpeculatorConfig,
    MambaAttnHybridDraftModel,
    MambaAttnHybridSpeculatorConfig,
    MTPDraftModel,
    MTPSpeculatorConfig,
    PEagleDraftModel,
    PEagleSpeculatorConfig,
    XPressDraftModel,
    XPressSpeculatorConfig,
)
from .proposals import TokenProposalConfig

__all__ = [
    "DFlash2DraftModel",
    "DFlash2SpeculatorConfig",
    "DFlashDraftModel",
    "DFlashSpeculatorConfig",
    "DSparkDraftModel",
    "DSparkSpeculatorConfig",
    "DSpineDraftModel",
    "DSpineSpeculatorConfig",
    "Eagle3DraftModel",
    "Eagle3SpeculatorConfig",
    "LiLiCorrDraftModel",
    "LiLiCorrSpeculatorConfig",
    "MTPDraftModel",
    "MTPSpeculatorConfig",
    "MambaAttnHybridDraftModel",
    "MambaAttnHybridSpeculatorConfig",
    "PEagleDraftModel",
    "PEagleSpeculatorConfig",
    "SpeculatorModel",
    "SpeculatorModelConfig",
    "SpeculatorsConfig",
    "TokenProposalConfig",
    "VerifierConfig",
    "XPressDraftModel",
    "XPressSpeculatorConfig",
    "reload_schemas",
]

# Imports have registered built-ins; rebuild the config schemas with those classes.
reload_schemas()
