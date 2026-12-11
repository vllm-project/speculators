from typing import Any, Literal

from pydantic import Field, field_serializer, field_validator
from transformers import AutoConfig, PretrainedConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = [
    "DMTPSpeculatorConfig",
]


@SpeculatorModelConfig.register("dmtp")
class DMTPSpeculatorConfig(DFlashSpeculatorConfig):
    """DFlash configuration plus the frozen-MTP first-token path (D-MTP).

    ``transformer_layer_config`` describes the DFlash draft decoder as usual.
    ``mtp_transformer_config`` describes the *verifier's* decoder architecture,
    which the frozen MTP block is built from -- the two may differ (e.g. a
    qwen3 draft on a qwen3_5 verifier); they only share hidden size and vocab.
    """

    speculators_model_type: Literal["dmtp"] = "dmtp"  # type: ignore[assignment]
    architectures: list[str] = Field(
        default_factory=lambda: ["DMTPDraftModel"],
        description="Model architectures that can load these weights",
    )
    mtp_transformer_config: PretrainedConfig = Field(
        default_factory=Qwen3Config,
        description="Verifier decoder architecture config used to build the "
        "frozen MTP block (its weights are extracted from the verifier's "
        "native mtp.* keys).",
    )
    train_mtp: bool = Field(
        default=False,
        description="D-MTP v1.5 joint training: unfreeze the MTP block and "
        "add a T1 LogTV term against the frozen verifier distribution. The "
        "MTP hidden fed to the fusion module stays detached, so only the T1 "
        "term updates the MTP; tail objectives keep training the draft, "
        "selector, and fusion. False keeps the v1 frozen-MTP behavior.",
    )

    @field_serializer("mtp_transformer_config", check_fields=False)
    def serialize_mtp_transformer_config(
        self, value: PretrainedConfig
    ) -> dict[str, Any]:
        """Serialize the MTP decoder config using the Transformers diff format."""
        return value.to_diff_dict()

    @field_validator("mtp_transformer_config", mode="before", check_fields=False)
    @classmethod
    def validate_mtp_transformer_config(cls, value: Any) -> PretrainedConfig:
        """Resolve a serialized MTP decoder config dict back to its class."""
        if not isinstance(value, dict):
            return value
        if "model_type" in value:
            config_class = AutoConfig.for_model(value["model_type"]).__class__
        else:
            config_class = Qwen3Config
        return config_class(**value)

    def dual_anchor_contract(self) -> dict[str, Any]:
        """The dual-anchor block contract in the official sglang vocabulary.

        Field names follow sglang PR #50270's ``mtp_prefix_contract`` export
        schema so downstream engines can validate the checkpoint layout
        against what they implement. The layout fields ([A, T1, MASK x (B-2)],
        two known prefix tokens, the T1-predicting MTP hidden at absolute
        index T1-2, context strictly before the anchor, bidirectional block
        attention) match the official dual-anchor contract exactly. The
        injection fields are honest about the speculators variant: the T1
        slot carries ``e(T1) + MTPTokenFusion(e(T1), h_MTP)`` -- a full-rank
        zero-initialized fusion residual consuming both inputs -- not the
        official hidden-only low-rank ``t1_residual`` conditioner, so the
        official ``add_to_t1_input_embedding`` loader must not claim it.
        """
        block_size = self.block_size
        return {
            "mtp_prefix": True,
            "known_prefix_tokens": 2,
            "block_size": block_size,
            "mtp_t1_input_slot": 1,
            "input_layout": ["A", "T1"] + ["MASK"] * (block_size - 2),
            "mtp_hidden_index_relative_to_T1": -2,
            "context_kv_boundary": "strictly_before_anchor",
            "block_attention": "bidirectional",
            "draft_prediction_offsets": list(range(2, block_size)),
            "mtp_prefix_injection": "fuse_t1_input_embedding",
            "mtp_t1_fusion": True,
            "mtp_t1_residual": False,
            "mtp_hidden_only": False,
            "mtp_drop_anchor": False,
            "mask_token_id": self.mask_token_id,
            # Speculators indexing (verifier hidden-state layer ids as used by
            # aux_hidden_state_layer_ids). vLLM's self-built dflash_config
            # applies a -1 shift to its own ids (vllm#40727); consumers of
            # this contract must not re-shift.
            "target_layer_ids": self.aux_hidden_state_layer_ids,
            "target_layer_ids_indexing": "speculators_aux_hidden_state_layer_ids",
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize, embedding the dual-anchor contract as ``dflash_config``.

        Recomputed on every call so a loaded-then-resaved config never carries
        a stale contract block.
        """
        config_dict = super().to_dict()
        config_dict["dflash_config"] = self.dual_anchor_contract()
        return config_dict
