from typing import Literal

from pydantic import Field

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = [
    "PaPaSpecSpeculatorConfig",
]


@SpeculatorModelConfig.register("papaspec")
class PaPaSpecSpeculatorConfig(DFlashSpeculatorConfig):
    """DFlash with prefix/depth-causal conditioning and looped draft layers.

    PaPaSpec keeps DFlash's block-diffusion drafter and D-PACE objective but
    makes the target-latent conditioning layer-specific, so drafting can run
    concurrently with verification.  The middle drafter layers are also looped
    at inference time to trade spare compute for acceptance length.
    """

    speculators_model_type: Literal["papaspec"] = "papaspec"  # type: ignore[assignment]
    architectures: list[str] = Field(
        default_factory=lambda: ["PaPaSpecDraftModel"],
        description="Model architectures that can load these weights",
    )

    num_loops: int = Field(
        default=3,
        ge=1,
        description="Maximum number of times the middle drafter block is applied.",
    )
    loop_start_layer: int | None = Field(
        default=None,
        ge=0,
        description="First drafter layer of the looped block (default: middle).",
    )
    loop_end_layer: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Last drafter layer of the looped block, inclusive (default: middle)."
        ),
    )
    randomize_loops: bool = Field(
        default=True,
        description="Sample the loop count from {1, num_loops} during training.",
    )
    depth_causal_rho: float = Field(
        default=0.9,
        gt=0.0,
        lt=1.0,
        description="Success probability of the geometric acceptance-length prior.",
    )
