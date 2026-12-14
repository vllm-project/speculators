"""PaPaSpec transformer body with depth-causal conditioning and layer looping."""

from typing import ClassVar

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from speculators.models.dflash.backbone import DFlashBackbone
from speculators.models.dflash.model_definitions import Qwen3DFlashDecoderLayer


class PaPaSpecBackbone(DFlashBackbone):
    """DFlash backbone whose conditioning depends on the drafter layer depth.

    For prefix positions every layer reads the full mix of projected target
    latents.  For positions currently under verification, layer ``l`` may only
    read the first ``l + 1`` selected latents, which is what makes macro-parallel
    drafting possible.
    """

    decoder_layer_class: ClassVar[type[Qwen3DFlashDecoderLayer]] = (
        Qwen3DFlashDecoderLayer
    )

    def __init__(
        self,
        tl_config,
        num_target_layers: int,
        num_loops: int = 3,
        loop_start_layer: int | None = None,
        loop_end_layer: int | None = None,
        **decoder_layer_kwargs: int,
    ) -> None:
        super().__init__(tl_config, num_target_layers, **decoder_layer_kwargs)
        self.num_target_layers = num_target_layers
        self.hidden_size = tl_config.hidden_size
        self.num_loops = num_loops
        num_layers = len(self.layers)
        if loop_start_layer is None or loop_end_layer is None:
            if num_layers <= 2:  # noqa: PLR2004
                loop_start_layer = 0
                loop_end_layer = max(num_layers - 1, 0)
            else:
                loop_start_layer = 1
                loop_end_layer = num_layers - 2
        self.loop_start_layer = min(max(loop_start_layer, 0), max(num_layers - 1, 0))
        self.loop_end_layer = min(
            max(loop_end_layer, self.loop_start_layer), max(num_layers - 1, 0)
        )

        # Layer-tied mixing logits; zero-initialised so alpha starts uniform,
        # i.e. the same conditioning DFlash uses.
        self.alpha_logits = nn.Parameter(torch.zeros(num_target_layers))
        self.beta_logits = nn.Parameter(torch.zeros(num_target_layers))

    def loop_indices(self, num_loops: int | None = None) -> list[int]:
        """Build the layer execution schedule, repeating the middle block."""
        indices = list(range(len(self.layers)))
        loops = max(1, int(self.num_loops if num_loops is None else num_loops))
        if loops == 1 or not indices:
            return indices
        block = indices[self.loop_start_layer : self.loop_end_layer + 1]
        return (
            indices[: self.loop_start_layer]
            + block * loops
            + indices[self.loop_end_layer + 1 :]
        )

    def mix_conditioning(
        self,
        target_hidden: torch.Tensor,
        verification_mask: torch.Tensor | None,
        layer_idx: int,
    ) -> torch.Tensor:
        """Mix projected latents according to prefix/depth-causal conditioning."""
        hidden_size = self.hidden_size
        latents = target_hidden.reshape(
            *target_hidden.shape[:-1], self.num_target_layers, hidden_size
        )
        # shape: [..., num_target_layers, hidden_size]

        alpha = torch.softmax(self.alpha_logits, dim=0)
        prefix = (latents * alpha.view(1, 1, -1, 1)).sum(dim=-2)

        available = min(layer_idx + 1, self.num_target_layers)
        beta = torch.softmax(self.beta_logits[:available], dim=0)
        verified = (
            latents[..., :available, :] * beta.view(1, 1, -1, 1)
        ).sum(dim=-2)

        if verification_mask is None:
            mixed = prefix
        else:
            mask = verification_mask.to(prefix.dtype).view(1, -1, 1)
            mixed = verified * mask + prefix * (1.0 - mask)
        return self.hidden_norm(mixed)

    def forward(
        self,
        token_embeddings: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        sliding_window_attn_mask: torch.Tensor | BlockMask | None = None,
        full_attn_mask: torch.Tensor | BlockMask | None = None,
        verification_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        position_embeddings = self.rotary_emb(target_hidden, position_ids)
        hidden = token_embeddings
        for layer_idx in self.loop_indices(num_loops):
            layer = self.layers[layer_idx]
            conditioning = self.mix_conditioning(
                target_hidden, verification_mask, layer_idx
            )
            hidden = layer(
                hidden_states=hidden,
                target_hidden=conditioning,
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden)
