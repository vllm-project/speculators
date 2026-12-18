"""DNeo transformer body: DFlash2's convolutional layers, optionally with
prefix-only attention, reading context through a MoFA feature encoder."""

from torch import nn
from transformers import PretrainedConfig

from speculators.models.dflash2.backbone import DFlash2Backbone
from speculators.models.dneo.model_definitions import (
    FeatureEncoder,
    Qwen3DNeoDecoderLayer,
)


class DNeoBackbone(DFlash2Backbone):
    decoder_layer_class = Qwen3DNeoDecoderLayer  # type: ignore[assignment]

    def __init__(
        self,
        tl_config: PretrainedConfig,
        num_target_layers: int,
        **decoder_layer_kwargs: int,
    ) -> None:
        super().__init__(tl_config, num_target_layers, **decoder_layer_kwargs)
        # Replace DFlash's dense encoder; its inputs are already normalized.
        self.fc = FeatureEncoder(  # type: ignore[assignment]
            num_target_layers,
            tl_config.hidden_size,
            eps=tl_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        self.hidden_norm = nn.Identity()  # type: ignore[assignment]
