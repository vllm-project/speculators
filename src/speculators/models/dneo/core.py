import logging
from typing import ClassVar, cast

import torch
from transformers import PretrainedConfig

from speculators.model import SpeculatorModel
from speculators.models.components import BackboneOutput
from speculators.models.dflash.config import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dneo.backbone import DNeoBackbone
from speculators.models.dneo.config import DNeoSpeculatorConfig
from speculators.models.dneo.model_definitions import (
    DNeoCausalHead,
    FeatureEncoder,
    create_prefix_only_mask_mod,
    dneo_target_layer_ids,
)
from speculators.models.utils import (
    get_verifier_config,
    uses_gemma_style_final_norm,
)
from speculators.utils.loading import load_model_layers

logger = logging.getLogger(__name__)

__all__ = [
    "DNeoDraftModel",
]


@SpeculatorModel.register("dneo")
class DNeoDraftModel(DFlashDraftModel):
    """DNeo parallel drafter (arXiv:2611.21925) on the DFlash backbone.

    Differences from DFlash:

    - ``fc`` is a MoFA :class:`FeatureEncoder` that fuses the target layers'
      normalized attention inputs coordinate-wise instead of projecting their
      concatenation, with no norm after it;
    - prefix-only attention (switchable): draft positions attend to the context
      features and their block's anchor slot only;
    - DFlash-2's 2-tap dynamic convolutions around attention and MLP;
    - the folded DNeo causal head (``causal_head_rank`` > 0) corrects each draft
      position's logits given the previous token, teacher-forced on the block's
      ground-truth tokens during training.

    Checkpoints load in vLLM's ``dneo`` speculative method unchanged.

    Rejection memory (cross-attention to the verifier's features at the previous
    round's rejected positions) is not implemented: it needs on-policy rollouts
    with those features, which the offline data pipeline does not produce.
    """

    config_class: ClassVar[type[DNeoSpeculatorConfig]] = DNeoSpeculatorConfig  # type: ignore[misc,assignment]
    _no_split_modules = ["Qwen3DNeoDecoderLayer"]

    def _make_backbone(self, config: DFlashSpeculatorConfig) -> DNeoBackbone:
        assert isinstance(config, DNeoSpeculatorConfig)  # noqa: S101
        return DNeoBackbone(
            config.transformer_layer_config,
            len(self.target_layer_ids),
            block_size=config.block_size,
            conv_kernel_size=config.conv_kernel_size,
            conv_group_size=config.conv_group_size,
            prefix_only_attention=config.prefix_only_attention,
        )

    def __init__(self, config: DNeoSpeculatorConfig) -> None:
        hidden_size = config.transformer_layer_config.hidden_size
        if config.target_hidden_size not in (None, hidden_size):
            raise ValueError(
                "DNeo's feature encoder needs the drafter's hidden size to equal the "
                f"target's ({config.target_hidden_size}), got {hidden_size}"
            )
        super().__init__(config=config)
        self.causal_head: DNeoCausalHead | None = None
        if config.causal_head_rank > 0:
            self.causal_head = DNeoCausalHead(
                verifier_vocab_size=self.verifier_vocab_size,
                draft_vocab_size=self.draft_vocab_size,
                hidden_size=hidden_size,
                rank=config.causal_head_rank,
                block_size=config.block_size,
            )

    def load_verifier_weights(self):
        """DFlash's verifier weights, plus the attention-input norm gains of the
        target layers the encoder reads: id ``i`` is layer ``i``'s input, so its
        ``input_layernorm``; the last id may be the final hidden state (one past
        the target's last layer), read through the final norm."""
        super().load_verifier_weights()
        verifier = self.config.speculators_config
        if verifier is None or verifier.verifier.name_or_path is None:
            return
        final_norm = "model.norm.weight"
        # any language-model prefix
        names = [f"layers.{i}.input_layernorm.weight" for i in self.target_layer_ids]
        weights = load_model_layers(
            [*names, final_norm], verifier.verifier.name_or_path
        )
        if names[-1] not in weights and final_norm in weights:
            names[-1] = final_norm  # no such layer: the final hidden state
        missing = [n for n in names if n not in weights]
        if missing:
            raise ValueError(f"verifier has no norm weights {missing}")
        gains = torch.stack([weights[n].float() for n in names])
        if uses_gemma_style_final_norm(self.config):
            gains = 1.0 + gains
        with torch.no_grad():
            cast("FeatureEncoder", self.backbone.fc).input_norm_weight.copy_(gains)

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "DNeoDraftModel":
        """Create a DNeo model from training arguments.

        Without ``target_layer_ids`` the DNeo protocol picks them: the first
        target layer's input plus ``num_target_layers - 1`` from its second half.
        """
        if kwargs.get("target_layer_ids") is None:
            num_layers = get_verifier_config(
                kwargs["verifier_name_or_path"],
                trust_remote_code=kwargs.get("trust_remote_code", False),
            ).num_hidden_layers
            kwargs["target_layer_ids"] = dneo_target_layer_ids(
                num_layers, kwargs.get("num_target_layers") or 7
            )
            logger.warning(
                "DNeo protocol target layers %s: capture the training data with "
                "--target-layer-ids %s",
                kwargs["target_layer_ids"],
                " ".join(map(str, kwargs["target_layer_ids"])),
            )
        config = DNeoSpeculatorConfig(
            **cls._build_base_config_kwargs("dneo", verifier_config, **kwargs),
            prefix_only_attention=kwargs.get("prefix_only_attention", True),
            conv_kernel_size=kwargs.get("dneo_conv_kernel_size", 2),
            conv_group_size=kwargs.get("dneo_conv_group_size", 16),
            causal_head_rank=kwargs.get("causal_head_rank", 256),
        )
        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @torch.compiler.disable
    def _build_attention_mask(self, loss_mask, max_anchors, document_ids, device):
        """Anchor only where the drafter has context: with prefix-only attention a
        document's first token has no earlier position to attend to."""
        if self.config.prefix_only_attention:
            docs = document_ids.to(loss_mask.device)
            has_context = torch.zeros_like(loss_mask, dtype=torch.bool)
            has_context[:, 1:] = (docs[:, 1:] == docs[:, :-1]) & (docs[:, 1:] != -1)
            loss_mask = loss_mask * has_context.to(loss_mask.dtype)
        return super()._build_attention_mask(
            loss_mask, max_anchors, document_ids, device
        )

    @torch.compiler.disable
    def _create_attention_mask(
        self,
        document_ids: torch.Tensor,
        total_seq_len: int,
        anchor_positions: torch.Tensor,
        device: torch.device,
        sliding_window: int | None = None,
    ):
        if not self.config.prefix_only_attention:
            return super()._create_attention_mask(
                document_ids, total_seq_len, anchor_positions, device, sliding_window
            )
        mask_mod, q_len, kv_len = create_prefix_only_mask_mod(
            document_ids=document_ids.squeeze(0).to(device),
            total_seq_len=total_seq_len,
            anchor_positions=anchor_positions,
            block_size=self.block_size,
            sliding_window=sliding_window,
        )
        return self._create_mask_fn(
            mask_mod, B=None, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device
        )

    def apply_training_correction(
        self,
        output: BackboneOutput,
        logits,
        _targets,
        layout,
        input_ids,
        _document_ids,
        **_kwargs,
    ):
        """The causal head's corrected logits, teacher-forced on the block's
        ground-truth previous tokens."""
        if self.causal_head is None:
            return logits
        num_blocks = layout.anchor_positions.numel()
        return self.causal_head(
            layout.predecessor_ids(input_ids),
            output.hidden.view(num_blocks, self.block_size, -1),
            logits.view(num_blocks, self.block_size, -1),
        ).view_as(logits)

    def compute_loss_and_metrics(  # type: ignore[override]
        self, _logits, targets, layout, correction, **kwargs
    ):
        if kwargs.get("fused_linear"):
            raise ValueError("DNeo needs materialized logits (no fused_linear)")
        return super().compute_loss_and_metrics(
            correction, targets, layout, None, **kwargs
        )
