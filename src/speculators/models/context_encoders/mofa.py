"""Mixture-of-Features Attention (MoFA) context encoder (DNeo, arXiv:2611.21925)."""

from collections.abc import Sequence

import torch
from torch import nn
from transformers import PretrainedConfig

from speculators.models.context_encoders.base import ContextEncoder


@ContextEncoder.register("mofa")
class MoFAContextEncoder(ContextEncoder):
    """A softmax-weighted sum of the target layers' normalized hidden states, with
    one learned weight per layer (``layer_logits``) and no mixing across hidden
    coordinates.

    Each layer is normalized with the frozen RMSNorm gain the verifier applies to
    it (``input_norm_weight``, stored as the effective gain, so ``1 + w`` for
    Gemma-style norms), so the encoder fuses what the target's attention layers
    consume and needs no norm after it. Requires the target's hidden size to equal
    the draft's.
    """

    reads_verifier_weights = True
    input_norm_weight: torch.Tensor

    def __init__(self, config: PretrainedConfig, num_target_layers: int) -> None:
        super().__init__()
        self.num_layers = num_target_layers
        self.hidden_size: int = config.hidden_size
        self.eps: float = config.rms_norm_eps  # type: ignore[assignment]
        self.layer_logits = nn.Parameter(torch.zeros(num_target_layers))
        self.register_buffer(
            "input_norm_weight", torch.ones(num_target_layers, self.hidden_size)
        )

    def forward(self, target_hidden: torch.Tensor) -> torch.Tensor:
        x = target_hidden.view(
            *target_hidden.shape[:-1], self.num_layers, self.hidden_size
        )
        xf = x.float()
        # each layer's RMSNorm, rounded to the input dtype as the target does
        normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.input_norm_weight.to(x.dtype)
        weights = self.layer_logits.float().softmax(-1).to(x.dtype)
        return (normed * weights[:, None]).sum(-2)

    def verifier_weight_names(
        self, target_layer_ids: Sequence[int], num_verifier_layers: int
    ) -> list[str]:
        """The norm that reads each target layer's hidden state: layer ``i``'s
        ``input_layernorm``, or the final norm for ``i == num_verifier_layers``
        (the final hidden state).

        Keys are qualified with ``model.`` so suffix resolution cannot pick an MTP
        module (``mtp.layers.*``, or ``model.layers.{num_verifier_layers}``); it
        still matches nested language models (``model.language_model.*``).
        """
        return [
            "model.norm.weight"
            if i == num_verifier_layers
            else f"model.layers.{i}.input_layernorm.weight"
            for i in target_layer_ids
        ]

    def load_verifier_weights(
        self, weights: Sequence[torch.Tensor], *, norm_gain_offset: float
    ) -> None:
        if len(weights) != self.num_layers:
            raise ValueError(
                f"expected {self.num_layers} verifier norm weights, got {len(weights)}"
            )
        gains = torch.stack([weight.float() for weight in weights])
        with torch.no_grad():
            self.input_norm_weight.copy_(gains + norm_gain_offset)
