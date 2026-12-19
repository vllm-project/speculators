from typing import Literal

from pydantic import Field

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = [
    "RealLossSpeculatorConfig",
]


@SpeculatorModelConfig.register("real_loss")
class RealLossSpeculatorConfig(DFlashSpeculatorConfig):
    """DFlash architecture trained with the REAL expected-acceptance-length loss.

    REAL changes only the training objective, so every architectural field is
    inherited from DFlash. ``real_lambda`` mixes the path-weighted EAL term with
    an auxiliary cross-entropy term, following Eq. (19) of arXiv:2611.14399.
    """

    speculators_model_type: Literal["real_loss"] = "real_loss"  # type: ignore[assignment]
    architectures: list[str] = Field(
        default_factory=lambda: ["RealLossDraftModel"],
        description="Model architectures that can load these weights",
    )

    real_lambda: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description=(
            "Weight of the REAL EAL term; the auxiliary CE term uses 1 - real_lambda."
        ),
    )
    real_use_rao_blackwell: bool = Field(
        default=True,
        description=(
            "Use the branch estimator (Rao-Blackwellized last step) instead of the "
            "higher-variance sampled-path estimator."
        ),
    )
    real_ce_weight: float | None = Field(
        default=None,
        description=(
            "Override the auxiliary CE weight. When None, it is 1 - real_lambda."
        ),
    )
