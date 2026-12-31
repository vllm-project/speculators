"""Thin GLM-MoE-DSA adaptation for the MTP draft layer.

The MTP head reuses the upstream ``GlmMoeDsaDecoderLayer`` instead of
re-implementing a GLM decoder.  This module only contains the deltas that
cannot be expressed through ``ModelComponents``:

* force a single sparse MoE layer with a full DSA indexer;
* force the eager expert loop (the grouped/GEMM kernels are not required and
  are not exercised by the MTP training path);
* align the MLA ``q_a`` / ``kv_a`` LayerNorm eps with the checkpoint
  ``rms_norm_eps`` (upstream defaults to 1e-6);
* zero the token embedding at position 0 without touching the vocabulary row;
* use the MTP prefix cache with a non-shared-indexer forward.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import transformers
from packaging import version
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
    GlmMoeDsaConfig,
)
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaRMSNorm,
)

from speculators.models.mtp.model_definitions import MTPLayerMixin

__all__ = ["GlmMTPLayer"]

_MIN_TRANSFORMERS_VERSION = version.parse("5.17.0")
_MAX_TRANSFORMERS_VERSION = version.parse("5.26.0")


class GlmMTPLayer(MTPLayerMixin, GlmMoeDsaDecoderLayer):
    """Upstream GLM decoder layer plus the MTP input/final projections."""

    def __init__(self, config: GlmMoeDsaConfig, layer_idx: int = 0) -> None:
        current_version = version.parse(transformers.__version__)
        if current_version < _MIN_TRANSFORMERS_VERSION:
            raise ValueError(
                "GLM-MoE-DSA MTP currently requires transformers>=5.17.0,<5.26.0; "
                "transformers <5.17.0 lacks bool-mask support in the DSA indexer, "
                "which silently breaks causality with sdpa."
            )
        if current_version >= _MAX_TRANSFORMERS_VERSION:
            raise ValueError(
                "GLM-MoE-DSA MTP currently requires transformers>=5.17.0,<5.26.0; "
                "transformers >=5.26 changed the DSA indexer cache/mask contract."
            )
        attn_impl = getattr(config, "_attn_implementation", None)
        if attn_impl in (None, "simple_flex_attention"):
            raise ValueError(
                "GLM-MoE-DSA MTP requires --draft-attn-impl sdpa or eager; "
                "simple_flex_attention is not supported by the DSA indexer."
            )
        if config.head_dim != config.qk_rope_head_dim:
            raise ValueError(
                "GLM MTP expects head_dim == qk_rope_head_dim, got "
                f"{config.head_dim} != {config.qk_rope_head_dim}."
            )
        if layer_idx != 0:
            # The single-element indexer_types below are indexed by layer_idx
            # upstream; the MTP head is always layer 0.
            raise ValueError(
                f"GlmMTPLayer expects layer_idx=0 (single MTP head), got {layer_idx}."
            )

        modified = copy.copy(config)
        # The MTP head is a single sparse MoE block that must compute its own
        # DSA top-k mask (never reuse a previous layer's indices).
        modified.indexer_types = ["full"]
        modified.mlp_layer_types = ["sparse"]
        modified._experts_implementation = "eager"  # noqa: SLF001

        super().__init__(modified, layer_idx)
        self._setup_mtp_modules(modified, GlmMoeDsaRMSNorm)

        # Upstream builds these two norms without an eps argument (1e-6), while
        # the checkpoint and the rest of the decoder use ``rms_norm_eps``.
        for norm_name in ("q_a_layernorm", "kv_a_layernorm"):
            norm = getattr(self.self_attn, norm_name, None)
            if norm is not None:
                norm.variance_epsilon = modified.rms_norm_eps

        indexer = getattr(self.self_attn, "indexer", None)
        if indexer is not None:
            for parameter in indexer.parameters():
                parameter.requires_grad = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if attention_mask is None:
            # transformers 5.17-5.25 index ``attention_mask[:, 0, :, :]`` as a
            # dense 4D additive causal mask.
            seq_len = hidden_states.shape[1]
            additive = torch.full(
                (seq_len, seq_len),
                torch.finfo(hidden_states.dtype).min,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            additive = torch.triu(additive, diagonal=1)
            attention_mask = (
                additive.unsqueeze(0)
                .unsqueeze(0)
                .expand(hidden_states.shape[0], 1, -1, -1)
            )

        if (
            position_ids is not None
            and token_embeddings.shape[:-1] == position_ids.shape
        ):
            token_embeddings = token_embeddings.masked_fill(
                (position_ids == 0).unsqueeze(-1), 0
            )

        kwargs["use_cache"] = False
        kwargs["prev_topk_indices"] = None

        return super().forward(
            hidden_states=hidden_states,
            token_embeddings=token_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **kwargs,
        )
