from typing import Any, Literal

from pydantic import Field

from speculators import SpeculatorModelConfig
from speculators.models.dflash2.config import DFlash2SpeculatorConfig
from speculators.models.dmtp.config import DMTPSpeculatorConfig

__all__ = [
    "DMTP2SpeculatorConfig",
]


@SpeculatorModelConfig.register("dmtp2")
class DMTP2SpeculatorConfig(DMTPSpeculatorConfig, DFlash2SpeculatorConfig):
    """DFlash2 configuration plus the frozen-MTP first-token path (D-MTP).

    Inherits the local-convolution and candidate-selector fields from
    :class:`DFlash2SpeculatorConfig` and ``mtp_transformer_config`` (with its
    serializers) from :class:`DMTPSpeculatorConfig`.
    """

    speculators_model_type: Literal["dmtp2"] = "dmtp2"  # type: ignore[assignment]
    mtp_prefix_rank: int | None = Field(
        default=None,
        ge=1,
        description="Use the hidden-only RMS/SiLU T1 residual of the dense 27B draft.",
    )
    draft_context_window: int | None = Field(
        default=None,
        ge=1,
        description="Uniform number of context tokens visible before each anchor.",
    )
    architectures: list[str] = Field(
        default_factory=lambda: ["DMTP2DraftModel"],
        description="Model architectures that can load these weights",
    )
    # Redeclared: the D-MTP parent precedes DFlash2 in the MRO, which would
    # otherwise reset this to DFlash's False default.
    sliding_window_non_causal: bool = Field(
        default=True,
        description="Use bidirectional masking inside sliding-window draft blocks.",
    )

    def dual_anchor_contract(self) -> dict[str, Any]:
        """D-MTP contract plus the DFlash2 selector the engine must sample from."""
        contract = super().dual_anchor_contract()
        if self.mtp_prefix_rank is not None:
            contract.update(
                mtp_prefix_injection="add_to_t1_input_embedding",
                mtp_t1_fusion=False,
                mtp_t1_residual=True,
                mtp_hidden_only=True,
                mtp_prefix_rank=self.mtp_prefix_rank,
                mtp_prefix_eps=self.transformer_layer_config.rms_norm_eps,
            )
        contract.update(
            {
                "selector": True,
                "selector_top_k": self.selector_top_k,
                "selector_rank": self.selector_rank,
                "conv_kernel_size": self.conv_kernel_size,
                "conv_group_size": self.conv_group_size,
            }
        )
        return contract
