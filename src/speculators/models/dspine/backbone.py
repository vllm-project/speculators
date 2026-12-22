"""DFlash decoder layers with adjacent causal injection after each layer."""

import torch
from torch.nn.attention.flex_attention import BlockMask
from transformers import PretrainedConfig

from speculators.models.components import BackboneOutput
from speculators.models.dflash.backbone import DFlashBackbone
from speculators.models.dflash.model_definitions import Qwen3DFlashDecoderLayer
from speculators.models.dspine.model_definitions import AdjacentCausalInjection


class DSpineBackbone(DFlashBackbone):
    decoder_layer_class = Qwen3DFlashDecoderLayer

    def __init__(
        self,
        tl_config: PretrainedConfig,
        num_target_layers: int,
        *,
        curriculum_layers: int,
    ) -> None:
        super().__init__(tl_config, num_target_layers)
        self.curriculum_layers = curriculum_layers

    def forward(
        self,
        token_embeddings: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        sliding_window_attn_mask: torch.Tensor | BlockMask | None = None,
        full_attn_mask: torch.Tensor | BlockMask | None = None,
        *,
        curriculum_probability: float = 0.0,
        aux_outputs: tuple[str, ...] = (),
        **kwargs,
    ) -> BackboneOutput:
        injection: AdjacentCausalInjection = kwargs.pop("injection")
        transfer_embeddings = kwargs.pop("transfer_embeddings")
        block_tokens = kwargs.pop("block_tokens")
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
            pre_injection = layer(
                hidden_states=hidden,
                target_hidden=target_hidden_projected,
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden, features = injection(
                layer_idx,
                pre_injection,
                codebook=transfer_embeddings,
                block_tokens=block_tokens,
                curriculum_blocks=curriculum_blocks
                if layer_idx < self.curriculum_layers
                else None,
            )
            if "layer_features" in aux_outputs:
                layer_features.append(features)

        available = {
            "projected_context": target_hidden_projected,
            "final_pre_injection": pre_injection,
            "block_tokens": block_tokens,
        }
        if layer_features:
            available["layer_features"] = torch.stack(layer_features)
        aux = {name: available[name] for name in aux_outputs}
        return BackboneOutput(self.norm(hidden), aux)
