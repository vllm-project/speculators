"""LongSpark draft dimensions and verifier feature selection."""

from typing import Literal

from pydantic import Field, PositiveInt, model_validator

from speculators.config import SpeculatorModelConfig


@SpeculatorModelConfig.register("longspark")
class LongSparkConfig(SpeculatorModelConfig):
    """Full-vocabulary parallel drafter with one layer per selected target layer."""

    speculators_model_type: Literal["longspark"] = "longspark"
    architectures: list[str] = Field(default_factory=lambda: ["LongSparkDraftModel"])
    hidden_size: PositiveInt = 4096
    intermediate_size: PositiveInt = 12288
    num_hidden_layers: PositiveInt = 5
    num_attention_heads: PositiveInt = 32
    num_key_value_heads: PositiveInt = 8
    head_dim: PositiveInt = 128
    vocab_size: PositiveInt = 151936
    target_layer_ids: list[int] = Field(default_factory=lambda: [0, 9, 18, 26, 35])
    block_size: PositiveInt = 7
    mask_token_id: int = 151669
    global_memory_slots: PositiveInt = 16
    recent_kv_window: PositiveInt = 256
    markov_rank: PositiveInt = 256
    rope_theta: float = Field(default=1_000_000.0, gt=0)
    rms_norm_eps: float = Field(default=1e-6, gt=0)
    gradient_checkpointing: bool = False
    initializer_range: float = Field(default=0.02, gt=0)

    @model_validator(mode="after")
    def validate_layout(self):
        if len(self.target_layer_ids) != self.num_hidden_layers:
            raise ValueError("one draft layer is required per selected target layer")
        if (
            len(set(self.target_layer_ids)) != self.num_hidden_layers
            or min(self.target_layer_ids) < 0
        ):
            raise ValueError("target layer ids must be unique and nonnegative")
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("mask token must be in the target vocabulary")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("invalid GQA head ratio or odd rotary head dimension")
        return self
