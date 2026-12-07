"""Configuration for the G-MTP speculator model."""

from typing import Literal

import torch  # noqa: F401  (pydantic rebuild namespace)
from pydantic import Field, model_validator
from transformers import PretrainedConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = ["GMTPSpeculatorConfig"]


@SpeculatorModelConfig.register("g_mtp")
class GMTPSpeculatorConfig(DFlashSpeculatorConfig):
    """Configuration for G-MTP (Gemma-style Multi-Token Prediction) drafting.

    G-MTP extends a multi-token-prediction head with target-activation
    injection, recurrent draft-state propagation and optional clustered
    vocabulary projection.  The draft decoder shape is carried by
    ``transformer_layer_config`` (``num_hidden_layers`` is the number of
    shared draft layers), while ``aux_hidden_state_layer_ids`` selects the
    target layers whose activations are used as cross-attention context.
    """

    speculators_model_type: Literal["g_mtp"] = "g_mtp"
    architectures: list[str] = Field(
        default_factory=lambda: ["GMTPDraftModel"],
        description="Model architectures that can load these weights",
    )

    transformer_layer_config: PretrainedConfig = Field(
        default_factory=Qwen3Config,
        description="Configuration for the shared draft transformer layers",
    )

    aux_hidden_state_layer_ids: list[int] | None = Field(
        default=None,
        description=(
            "Target layer indices whose hidden states are injected as the "
            "drafter's cross-attention K/V context. The final target hidden "
            "state is separately used for target-activation injection."
        ),
    )

    distill_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Weight w_distill of the total-variation distillation term. The "
            "per-step head loss is (1 - w) * NTP_CE + w * TVD; the paper uses 1.0."
        ),
    )

    step_weight_beta: float = Field(
        default=0.6,
        description="Exponential decay factor for per-draft-step loss weights.",
    )

    use_clustered_vocab: bool = Field(
        default=False,
        description=(
            "Use the two-stage clustered vocabulary projection (top-k clusters "
            "of the frozen LM head) instead of full-vocabulary logits."
        ),
    )

    num_clusters: int | None = Field(
        default=None,
        description=(
            "Number of vocabulary clusters. None derives it from the vocabulary "
            "size and cluster_token_size."
        ),
    )

    cluster_token_size: int = Field(
        default=128,
        gt=0,
        description="Number of vocabulary tokens per cluster.",
    )

    top_k_clusters: int = Field(
        default=32,
        gt=0,
        description="Number of most probable clusters scored per draft token.",
    )

    @property
    def hidden_size(self) -> int:
        return self.transformer_layer_config.hidden_size  # type: ignore[return-value]

    @property
    def vocab_size(self) -> int:
        return self.transformer_layer_config.vocab_size  # type: ignore[return-value]

    @property
    def num_draft_layers(self) -> int:
        return (  # type: ignore[return-value]
            self.transformer_layer_config.num_hidden_layers
        )

    @property
    def resolved_num_clusters(self) -> int:
        if self.num_clusters is not None:
            return self.num_clusters
        return self.vocab_size // self.cluster_token_size

    @property
    def num_speculative_steps(self) -> int:
        if (
            self.speculators_config is None
            or not self.speculators_config.proposal_methods
        ):
            raise ValueError(
                "Cannot determine num_speculative_steps: speculators_config is "
                "missing or has no proposal_methods."
            )
        return (  # type: ignore[union-attr,attr-defined]
            self.speculators_config.proposal_methods[0].speculative_tokens
        )

    @model_validator(mode="after")
    def _validate_clusters(self) -> "GMTPSpeculatorConfig":
        if not self.use_clustered_vocab:
            return self
        vocab_size = self.vocab_size
        num_clusters = self.resolved_num_clusters
        if num_clusters <= 0 or vocab_size % num_clusters != 0:
            raise ValueError(
                "Clustered vocabulary projection requires the vocabulary size "
                f"({vocab_size}) to be divisible by num_clusters ({num_clusters})."
            )
        if vocab_size // num_clusters != self.cluster_token_size:
            raise ValueError(
                "num_clusters and cluster_token_size are inconsistent for "
                f"vocab_size={vocab_size}: expected cluster size "
                f"{vocab_size // num_clusters}, got {self.cluster_token_size}."
            )
        if not 0 < self.top_k_clusters <= num_clusters:
            raise ValueError(
                f"top_k_clusters must be in (0, {num_clusters}], "
                f"got {self.top_k_clusters}."
            )
        return self

GMTPSpeculatorConfig.model_rebuild()
