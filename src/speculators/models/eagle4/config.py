import copy
from typing import Any, Literal

from pydantic import Field, model_validator
from transformers import LlamaConfig, PretrainedConfig

from speculators import SpeculatorModelConfig
from speculators.models.eagle3.config import Eagle3SpeculatorConfig

__all__ = [
    "DEFAULT_EAGLE4_SLIDING_WINDOW",
    "Eagle4SpeculatorConfig",
]

# EAGLE-4 Section 3.1: single-layer sliding-window drafter with window 4096.
DEFAULT_EAGLE4_SLIDING_WINDOW = 4096


def _default_eagle4_transformer_layer_config() -> LlamaConfig:
    return LlamaConfig(num_hidden_layers=1)


@SpeculatorModelConfig.register("eagle4")
class Eagle4SpeculatorConfig(Eagle3SpeculatorConfig):
    """Configuration for EAGLE-4 dense draft model (Stage 1, Section 3.1).

    Uses full verifier vocabulary (no draft-vocabulary pruning), per-layer
    auxiliary hidden-state normalization (``fc_norm=True``), post-norm feedback
    (``norm_output=True``), and sliding-window attention (default window 4096).
    """

    speculators_model_type: Literal["eagle4"] = "eagle4"  # type: ignore[assignment]
    architectures: list[str] = Field(
        default_factory=lambda: ["Eagle4Speculator"],
        description="Model architectures that can load these weights",
    )

    transformer_layer_config: PretrainedConfig = Field(
        default_factory=_default_eagle4_transformer_layer_config,
        description="Configuration for the EAGLE-4 transformer decoder layer",
    )

    fc_norm: bool = Field(
        default=True,
        description=(
            "Apply per-layer RMSNorm to each auxiliary hidden state before "
            "concatenation and FC projection (EAGLE-4 Section 3.1)."
        ),
    )

    norm_output: bool = Field(
        default=True,
        description=(
            "Feed post-norm hidden states back across TTT steps to stabilize "
            "magnitude drift across speculation depths (EAGLE-4 Section 3.1)."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _default_full_vocab_size(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("draft_vocab_size") is not None:
            return data

        tl_config = data.get("transformer_layer_config")
        if tl_config is None:
            vocab_size = _default_eagle4_transformer_layer_config().vocab_size
            return {**data, "draft_vocab_size": vocab_size}
        tl_config = cls.validate_transformer_config(tl_config)
        if not isinstance(tl_config, PretrainedConfig):
            return data
        return {
            **data,
            "transformer_layer_config": tl_config,
            "draft_vocab_size": tl_config.vocab_size,
        }

    @model_validator(mode="after")
    def _validate_eagle4_config(self) -> "Eagle4SpeculatorConfig":
        if self.draft_vocab_size != self.target_vocab_size:
            raise ValueError(
                "EAGLE-4 requires full vocabulary without draft vocab pruning "
                f"(draft_vocab_size == vocab_size), got "
                f"draft_vocab_size={self.draft_vocab_size} and "
                f"vocab_size={self.target_vocab_size}."
            )

        tl_config = copy.copy(self.transformer_layer_config)
        layer_types = getattr(tl_config, "layer_types", None)
        if layer_types is None:
            # Transformers >= 5.0 requires explicit layer_types for sliding-window
            # layers; omitting it causes Eagle3DraftModel to fall back to full attn.
            tl_config.layer_types = ["sliding_attention"] * tl_config.num_hidden_layers
            layer_types = tl_config.layer_types
        has_sliding = "sliding_attention" in layer_types
        if has_sliding and getattr(tl_config, "sliding_window", None) is None:
            tl_config.sliding_window = DEFAULT_EAGLE4_SLIDING_WINDOW
        tl_config.use_sliding_window = has_sliding

        self.transformer_layer_config = tl_config
        return self
