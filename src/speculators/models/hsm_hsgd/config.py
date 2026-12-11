"""Configuration for the HSM/HSGD MTP speculator variant."""

from typing import Literal

from pydantic import Field, field_validator

from speculators import SpeculatorModelConfig
from speculators.models.mtp.config import MTPSpeculatorConfig

__all__ = ["HSMHSGDSpeculatorConfig"]


@SpeculatorModelConfig.register("hsm_hsgd")
class HSMHSGDSpeculatorConfig(MTPSpeculatorConfig):
    """MTP configuration with Hidden State Mixing (HSM) and Gradient Detach (HSGD).

    The architecture and inference path are identical to ``mtp``. HSM and HSGD are
    training-only: HSM samples depth-aligned hidden states (backbone and earlier MTP
    steps) as the input to each MTP step; HSGD stochastically cuts gradients through
    the hidden-state recurrence and the token-embedding input while leaving the
    forward pass unchanged. Neither adds inference cost.

    :param hsm_strategy: ``"uniform"`` (default) samples one aligned source per token
        position per step; ``"off"`` disables mixing.
    :param hsgd_hidden_detach_prob: Per-step Bernoulli probability of detaching the
        hidden-state input. Paper default ``p_h = 0.3``. The first step never detaches.
    :param hsgd_embed_detach_prob: Per-step Bernoulli probability of detaching the
        token-embedding input. Paper default ``p_e = 0.3``. Inert when the shared
        embedding table is frozen (as in MTP finetuning).
    """

    speculators_model_type: Literal["hsm_hsgd"] = "hsm_hsgd"
    architectures: list[str] = Field(
        default_factory=lambda: ["HSMHSGDDraftModel"],
        description="Model architectures that can load these weights",
    )

    hsm_strategy: Literal["uniform", "off"] = Field(
        default="uniform",
        description="Hidden state mixing strategy: 'uniform' or 'off'.",
    )
    hsgd_hidden_detach_prob: float = Field(
        default=0.3,
        description="Bernoulli probability of detaching the hidden-state input.",
    )
    hsgd_embed_detach_prob: float = Field(
        default=0.3,
        description="Bernoulli probability of detaching the token-embedding input.",
    )

    @field_validator("hsgd_hidden_detach_prob", "hsgd_embed_detach_prob")
    @classmethod
    def validate_probability(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"detach probability must be in [0, 1], got {value}.")
        return value
