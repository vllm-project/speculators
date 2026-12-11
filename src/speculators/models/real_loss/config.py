"""Configuration for the REAL expected-acceptance-length drafter."""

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

    REAL changes only the training objective: it replaces the windowed
    total-variation surrogate with an unbiased branch estimator of the expected
    acceptance length (EAL), using path weights and Rao-Blackwellization. The
    drafter architecture and inference procedure are inherited unchanged from
    DFlash, so all backbone fields keep their DFlash meaning.
    """

    speculators_model_type: Literal["real_loss"] = "real_loss"  # type: ignore[assignment]
    architectures: list[str] = Field(
        default_factory=lambda: ["RealLossSpeculator"],
        description="Model architectures that can load these weights",
    )

    real_loss_lambda: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Weight of the REAL EAL term; the auxiliary CE term receives "
        "the remaining weight unless real_ce_weight is set explicitly.",
    )
    real_ce_weight: float | None = Field(
        default=None,
        ge=0.0,
        description="Explicit weight of the auxiliary cross-entropy term. "
        "None derives it as 1 - real_loss_lambda.",
    )
    real_temperature: float = Field(
        default=1.0,
        gt=0.0,
        description="Sampling temperature used to scale draft and target "
        "probabilities in the REAL path weights and acceptance overlap.",
    )
    real_rao_blackwell: bool = Field(
        default=True,
        description="Marginalize the last factor of each prefix term (the REAL "
        "branch estimator). False keeps the sampled path estimator, REAL w/o RB.",
    )
