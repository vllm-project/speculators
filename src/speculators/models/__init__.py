from speculators.models.attention import ALL_ATTENTION_FUNCTIONS  # noqa: F401

from .dflash import DFlashDraftModel, DFlashSpeculatorConfig
from .dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from .dspark import DSparkDraftModel, DSparkSpeculatorConfig
from .dspine import DSpineDraftModel, DSpineSpeculatorConfig
from .eagle3 import Eagle3DraftModel, Eagle3SpeculatorConfig
from .lilicorr import LiLiCorrDraftModel, LiLiCorrSpeculatorConfig
from .mtp import MTPDraftModel, MTPSpeculatorConfig
from .peagle import PEagleDraftModel, PEagleSpeculatorConfig
from .real_loss import RealLossDraftModel, RealLossSpeculatorConfig
from .xpress import XPressDraftModel, XPressSpeculatorConfig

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
    "PEagleDraftModel",
    "PEagleSpeculatorConfig",
    "RealLossDraftModel",
    "RealLossSpeculatorConfig",
    "XPressDraftModel",
    "XPressSpeculatorConfig",
]
