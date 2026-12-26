"""DFlash transformer body, independent of vocabulary and training objectives."""

from typing import ClassVar

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from transformers import PretrainedConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

from speculators.models.components import BackboneOutput
from speculators.models.dflash.mla import DFlashMLADecoderLayer
from speculators.models.dflash.model_definitions import (
    DFlashDecoderLayer,
    Qwen3DFlashDecoderLayer,
)
from speculators.models.utils import flatten_rope_parameters


class DFlashBackbone(nn.Module):
    decoder_layer_class: ClassVar[type[DFlashDecoderLayer] | None] = None

    def __init__(
        self,
        tl_config: PretrainedConfig,
        num_target_layers: int,
        **decoder_layer_kwargs: int,
    ) -> None:
        super().__init__()
        decoder_layer_class = self.decoder_layer_class or (
            DFlashMLADecoderLayer
            if tl_config.model_type == "deepseek_v3"
            else Qwen3DFlashDecoderLayer
        )
        self.layers = nn.ModuleList(
            [
                decoder_layer_class(
                    tl_config,  # type: ignore[arg-type]
                    layer_idx,
                    **decoder_layer_kwargs,
                )
                for layer_idx in range(tl_config.num_hidden_layers)
            ]
        )
        self.sliding_window_indices = [
            i
            for i, layer_type in enumerate(
                getattr(tl_config, "layer_types", None) or []
            )
            if layer_type == "sliding_attention"
        ]

        self.norm = Qwen3RMSNorm(
            tl_config.hidden_size,
            eps=tl_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        rotary_config = flatten_rope_parameters(tl_config)
        self.rotary_emb = Qwen3RotaryEmbedding(rotary_config)  # type: ignore[arg-type]

        self.fc = nn.Linear(
            num_target_layers * tl_config.hidden_size,
            tl_config.hidden_size,
            bias=False,
        )
        self.hidden_norm = Qwen3RMSNorm(
            tl_config.hidden_size,
            eps=tl_config.rms_norm_eps,  # type: ignore[arg-type]
        )

    def post_init(self) -> None:
        """Run variant initialization after the enclosing model initializes weights."""

    def project_context(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Project target hidden states to the backbone context width."""
        return self.hidden_norm(self.fc(target_hidden))

    def compute_position_embeddings(
        self, reference: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute RoPE embeddings with the dtype and device of ``reference``."""
        return self.rotary_emb(reference, position_ids)

    def forward(
        self,
        token_embeddings: torch.Tensor,  # [1, num_blocks * block_size, hidden_size]
        # [1, total_seq_len, num_target_layers * hidden_size]
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,  # [1, total_seq_len + num_blocks * block_size]
        # Dense masks: [1, 1, num_blocks * block_size,
        #               total_seq_len + num_blocks * block_size].
        # BlockMask has the same logical query/key lengths.
        sliding_window_attn_mask: torch.Tensor | BlockMask | None = None,
        full_attn_mask: torch.Tensor | BlockMask | None = None,
        *,
        aux_outputs: tuple[str, ...] = (),
        projected_context: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> BackboneOutput:
        """Run the draft blocks.

        ``projected_context`` and ``position_embeddings`` may be supplied by a
        caller that reuses the sequence-wide context across several forwards.
        """
        if projected_context is None:
            projected_context = self.project_context(target_hidden)
        # shape: [1, total_seq_len, hidden_size]
        available = {"projected_context": projected_context}
        aux = {name: available[name] for name in aux_outputs}

        if position_embeddings is None:
            position_embeddings = self.compute_position_embeddings(
                target_hidden, position_ids
            )

        hidden = token_embeddings
        for layer_idx, layer in enumerate(self.layers):
            hidden = layer(
                hidden_states=hidden,
                target_hidden=projected_context,
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        return BackboneOutput(self.norm(hidden), aux)
