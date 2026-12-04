"""DFlash transformer body built from adjacent-injection decoder layers."""

from typing import Literal, NamedTuple, overload

import torch
from torch.nn.attention.flex_attention import BlockMask
from transformers import PretrainedConfig

from speculators.models.dflash.backbone import DFlashBackbone
from speculators.models.dspine.model_definitions import (
    AdjacentCausalInjection,
    Qwen3DSpineDecoderLayer,
)


class DSpineBackboneOutput(NamedTuple):
    hidden_states: torch.Tensor
    final_pre_injection: torch.Tensor
    layer_features: tuple[torch.Tensor, ...]
    block_tokens: torch.Tensor


class DSpineBackbone(DFlashBackbone):
    decoder_layer_class = Qwen3DSpineDecoderLayer

    def __init__(
        self,
        tl_config: PretrainedConfig,
        num_target_layers: int,
        *,
        curriculum_layers: int,
    ) -> None:
        super().__init__(tl_config, num_target_layers)
        self.curriculum_layers = curriculum_layers

    @overload
    def forward(
        self, *, return_injection_state: Literal[True], **kwargs
    ) -> DSpineBackboneOutput: ...

    @overload
    def forward(
        self, *args, return_injection_state: Literal[False] = False, **kwargs
    ) -> torch.Tensor: ...

    def forward(self, *args, return_injection_state=False, **kwargs):
        output = self._forward_with_injection(*args, **kwargs)
        return output if return_injection_state else output.hidden_states

    def _forward_with_injection(
        self,
        token_embeddings: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        sliding_window_attn_mask: torch.Tensor | BlockMask | None = None,
        full_attn_mask: torch.Tensor | BlockMask | None = None,
        *,
        block_tokens: torch.Tensor,
        injection: AdjacentCausalInjection,
        transfer_embeddings: torch.Tensor,
        curriculum_probability: float = 0.0,
        **kwargs,
    ) -> DSpineBackboneOutput:
        target_hidden_projected = self.hidden_norm(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(target_hidden, position_ids)
        curriculum_blocks = (
            torch.rand(block_tokens.shape[0], device=token_embeddings.device)
            < curriculum_probability
            if curriculum_probability > 0
            else None
        )
        hidden = token_embeddings
        layer_features = []
        for layer_idx, layer in enumerate(self.layers):
            output = layer(
                hidden_states=hidden,
                target_hidden=target_hidden_projected,
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                injection=injection,
                transfer_embeddings=transfer_embeddings,
                block_tokens=block_tokens,
                curriculum_blocks=curriculum_blocks
                if layer_idx < self.curriculum_layers
                else None,
                return_injection_state=True,
                **kwargs,
            )
            hidden = output.hidden_states
            layer_features.append(output.features)
        return DSpineBackboneOutput(
            self.norm(hidden), output.pre_injection, tuple(layer_features), block_tokens
        )
