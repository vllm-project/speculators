"""DFlash's context encoder: a linear projection of the concatenated layers."""

import torch
from torch import nn
from transformers import PretrainedConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from speculators.models.context_encoders.base import ContextEncoder


@ContextEncoder.register("dense")
class DenseContextEncoder(nn.Linear, ContextEncoder):
    """``RMSNorm(W @ concat(layers))``.

    Subclasses ``Linear`` so the weight initializes, and is inspected
    (``in_features``), exactly as DFlash's former ``fc`` projection.
    """

    def __init__(self, config: PretrainedConfig, num_target_layers: int) -> None:
        super().__init__(
            num_target_layers * config.hidden_size, config.hidden_size, bias=False
        )
        self.hidden_norm = Qwen3RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,  # type: ignore[arg-type]
        )

    def forward(self, target_hidden: torch.Tensor) -> torch.Tensor:
        return self.hidden_norm(super().forward(target_hidden))
