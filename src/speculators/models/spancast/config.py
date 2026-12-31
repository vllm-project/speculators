"""Configuration for the Spancast native draft architecture."""

from typing import Literal

from pydantic import Field
from transformers import PretrainedConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators import SpeculatorModelConfig

__all__ = ["SpancastSpeculatorConfig"]


@SpeculatorModelConfig.register("spancast")
class SpancastSpeculatorConfig(SpeculatorModelConfig):
    """Configuration for Spancast (arXiv:2612.05048).

    Spancast is a target-agnostic, non-Transformer drafter. It reuses the
    verifier vocabulary and tokenizer but never consumes verifier hidden
    states, so a single drafter can be paired zero-shot with any target model.
    """

    speculators_model_type: Literal["spancast"] = "spancast"
    architectures: list[str] = Field(
        default_factory=lambda: ["SpancastDraftModel"],
        description="Model architectures that can load these weights",
    )

    transformer_layer_config: PretrainedConfig = Field(
        default_factory=Qwen3Config,
        description=(
            "Config supplying hidden_size, vocab_size, num_attention_heads and "
            "rms_norm_eps for the drafter (taken from the verifier)."
        ),
    )

    draft_vocab_size: int = Field(
        default=32000,
        description="Draft vocabulary size; defaults to the verifier vocabulary.",
    )

    span_horizon: int = Field(
        default=8,
        description="Number of future tokens drafted per span (K_train).",
    )
    prefix_layers: int = Field(
        default=6,
        description="Number of Grouped State Channel prefix encoder layers.",
    )
    num_decoder_cells: int = Field(
        default=2,
        description="Parameter-shared parallel draft decoder cells (N_cells).",
    )
    depth_stage0: int = Field(default=4, description="Stage-0 depth R_0.")
    depth_path: int = Field(default=2, description="Path-scoring depth R_path.")
    depth_branch: int = Field(default=2, description="Branch-completion depth R_1.")
    branch_width: int = Field(default=16, description="Branch expansion width B.")
    num_prefix_positions: int = Field(
        default=16,
        description="Prefix positions (anchors) supervised per training sequence.",
    )

    gsc_groups: int = Field(default=8, description="GSC channel groups G.")
    gsc_group_width: int = Field(default=32, description="GSC width per group d_g.")
    gsc_kappa_state: float = Field(
        default=1.0, description="Nonlinear state increment scale."
    )
    gsc_chunk_size: int = Field(
        default=64, description="Prefix chunk length used by the recurrence."
    )
    gsc_chunk_overlap: int = Field(
        default=16, description="Overlap between prefix recurrence chunks."
    )

    num_attention_heads: int = Field(
        default=16, description="Prefix encoder attention heads."
    )
    num_decoder_heads: int = Field(
        default=16, description="Parallel draft decoder attention heads."
    )
    phase_scale: float = Field(
        default=0.5, description="Continuous-phase RoPE scale kappa_phi."
    )
    rope_base: float = Field(default=65536.0, description="RoPE base frequency.")
    null_bias_init: float = Field(
        default=-4.0, description="Initial per-head null-key bias."
    )
    gamma_init: float = Field(default=1.0, description="Initial inverse temperature.")

    loss_pref_weight: float = Field(default=1.0, description="lambda_pref")
    loss_blk_weight: float = Field(default=1.0, description="lambda_blk")
    loss_path_weight: float = Field(default=1.0, description="lambda_path")
    loss_branch_weight: float = Field(default=1.0, description="lambda_branch")
    horizon_decay: float = Field(
        default=4.0, description="Exponential decay gamma for per-span-position loss."
    )

    @property
    def hidden_size(self) -> int:
        return self.transformer_layer_config.hidden_size  # type: ignore[return-value]

    @property
    def vocab_size(self) -> int:
        return self.transformer_layer_config.vocab_size  # type: ignore[return-value]
