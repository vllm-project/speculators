import logging
from typing import ClassVar

import torch
from transformers import PretrainedConfig
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3RotaryEmbedding

from speculators.losses import resolve_loss_config
from speculators.model import SpeculatorModel
from speculators.models.dflash2.core import DFlash2DraftModel
from speculators.models.dflash2.metrics import selector_training_candidates
from speculators.models.dmtp.core import MTPFirstTokenMixin
from speculators.models.dmtp.model_definitions import MTPHiddenResidual
from speculators.models.dmtp2.config import DMTP2SpeculatorConfig
from speculators.models.dmtp2.metrics import compute_metrics
from speculators.models.utils import conditional_torch_compile

logger = logging.getLogger(__name__)

__all__ = [
    "DMTP2DraftModel",
]


@SpeculatorModel.register("dmtp2")
class DMTP2DraftModel(MTPFirstTokenMixin, DFlash2DraftModel):
    """DFlash2 backbone whose block starts from a frozen-MTP-proposed token.

    Combines D-MTP's first-token path (frozen MTP proposes T1, fused into
    block slot 1) with DFlash2's local dynamic convolutions and
    predecessor-conditioned candidate selector for the continuation slots.
    The two mechanisms are complementary: D-MTP fixes the first token while
    DFlash2 improves within-block decay. Slots 0 (anchor) and 1 (T1) receive
    no draft loss; the unary and selector objectives cover slots 2..B-1.
    """

    config_class: ClassVar[type[DMTP2SpeculatorConfig]] = DMTP2SpeculatorConfig  # type: ignore[misc,assignment]
    _no_split_modules = ["Qwen3DFlash2DecoderLayer"]

    def __init__(self, config: DMTP2SpeculatorConfig) -> None:
        self._validate_dmtp_config(config)
        super().__init__(config=config)
        if config.draft_context_window is not None:
            # The context window ends at the anchor for every slot. The block
            # itself remains bidirectional, including its earliest query.
            self.sliding_window = config.draft_context_window
            self.backbone.sliding_window_indices = list(range(len(self.layers)))
            self.uses_sliding_window_attn = True
            self.uses_full_attn = False
            self.config.sliding_window_non_causal = True
        if config.mtp_prefix_rank is not None:
            decoder = config.transformer_layer_config
            # Only the context projection uses zero-centered gamma in this export.
            if getattr(decoder, "hidden_norm_zero_centered_gamma", False):
                self.backbone.hidden_norm = GemmaRMSNorm(
                    decoder.hidden_size, eps=decoder.rms_norm_eps
                )
            # Qwen3's default rotary embedding in some Transformers versions ignores
            # partial_rotary_factor. Build frequencies at the actual rotated width.
            factor = getattr(decoder, "partial_rotary_factor", None)
            rope = getattr(decoder, "rope_parameters", None) or {}
            width = int(
                decoder.head_dim * (factor or rope.get("partial_rotary_factor", 1.0))
            )
            if not 0 < width <= decoder.head_dim or width % 2:
                raise ValueError(
                    f"Invalid rotary width {width} for head_dim {decoder.head_dim}"
                )
            self.backbone.rotary_emb = Qwen3RotaryEmbedding(
                Qwen3Config(
                    head_dim=width,
                    max_position_embeddings=decoder.max_position_embeddings,
                    rope_theta=rope.get(
                        "rope_theta", getattr(decoder, "rope_theta", 10000.0)
                    ),
                )
            )
        self._init_mtp_first_token(config)

    def _make_t1_fusion(self, config):
        if config.mtp_prefix_rank is None:
            return super()._make_t1_fusion(config)
        decoder = config.transformer_layer_config
        return MTPHiddenResidual(
            decoder.hidden_size, config.mtp_prefix_rank, decoder.rms_norm_eps
        )

    @classmethod
    def from_training_args(
        cls,
        verifier_config: PretrainedConfig,
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "DMTP2DraftModel":
        """Create a D-MTP2 model; the verifier must carry native mtp.* weights."""
        config = DMTP2SpeculatorConfig(
            **cls._build_base_config_kwargs("dmtp2", verifier_config, **kwargs),
            conv_kernel_size=kwargs.get("conv_kernel_size", 2),
            conv_group_size=kwargs.get("conv_group_size", 16),
            selector_rank=kwargs.get("selector_rank", 256),
            selector_top_k=kwargs.get("selector_top_k", 16),
            mtp_transformer_config=cls._resolve_mtp_transformer_config(kwargs),
            train_mtp=bool(kwargs.get("dmtp_train_mtp")),
        )
        model = cls(config=config)
        cls._load_frozen_mtp_weights(model, kwargs["verifier_name_or_path"])
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Resolve the unary and selector objectives used during training."""
        loss_config = resolve_loss_config(
            kwargs["loss_fn"], kwargs.get("loss_implementation", "fused")
        )
        shared = {
            "loss_config": loss_config,
            "gamma": kwargs.get("dflash_decay_gamma", 4.0),
            "max_anchors": kwargs.get("max_anchors", 512),
            "per_position_loss_weight": kwargs.get(
                "per_position_loss_weight", "fixed-exp-decay"
            ),
            "dpace_alpha": kwargs.get("dpace_alpha", 0.5),
            "selector_loss_alpha": kwargs.get("selector_loss_alpha", 1.0),
            # Official SpecForge behavior: a top-K miss carries no selector CE
            # ("strict"); DFlash2's standalone default ("replace") injects the
            # gold token, which trains the selector on candidates that never
            # appear at inference.
            "selector_miss_policy": kwargs.get("selector_miss_policy") or "strict",
            "t1_loss_alpha": kwargs.get("t1_loss_alpha", 1.0),
        }
        return dict(shared), dict(shared)

    @conditional_torch_compile
    def forward(
        self,
        hidden_states: torch.Tensor,  # shape: [1, total_seq_len,num_hidden*hidden_size]
        input_ids: torch.Tensor,  # shape: [1, total_seq_len]
        loss_mask: torch.Tensor,  # shape: [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # shape: [1, total_seq_len, hidden_size] # noqa: E501
        document_ids: torch.Tensor,  # shape: [1, total_seq_len]
        position_ids: torch.Tensor | None = None,  # shape: [1, total_seq_len]
        loss_config=None,
        gamma: float = 4.0,
        max_anchors: int = 512,
        selector_loss_alpha: float = 1.0,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        selector_miss_policy: str = "strict",
        t1_loss_alpha: float = 1.0,
        **kwargs,
    ):
        use_token_labels = (
            self.config.mtp_prefix_rank is not None
            and not self.config.train_mtp
            and loss_config is not None
            and set(loss_config) == {"ce"}
        )
        hidden, unary_logits, targets, aligned_loss_mask, layout = (
            self._backbone_forward(
                hidden_states,
                input_ids,
                loss_mask,
                verifier_last_hidden_states,
                document_ids,
                position_ids,
                max_anchors=max_anchors,
                use_token_labels=use_token_labels,
                **kwargs,
            )
        )
        # v1.5 joint training: the T1 slot trains the MTP block via LogTV.
        # Read the slot-1 pieces before the mask below zeroes them.
        t1_logits = t1_targets = t1_mask = None
        if self.config.train_mtp:
            t1_logits, t1_targets, t1_mask = self._t1_outputs(
                targets, aligned_loss_mask
            )
        # Slot 1 holds T1, a known input: no draft loss (slot 0, the anchor,
        # is already zeroed by the base sample_from_anchor=False path).
        aligned_loss_mask = aligned_loss_mask.clone()
        aligned_loss_mask[:, 1 :: self.block_size] = 0

        predecessor_ids = layout.predecessor_ids(input_ids)

        target_ids = targets if use_token_labels else targets.argmax(dim=-1)
        candidate_ids = unary_logits.topk(self.candidate_selector.top_k, dim=-1).indices
        training_candidate_ids, target_positions, contains_target = (
            selector_training_candidates(
                candidate_ids, target_ids, miss_policy=selector_miss_policy
            )
        )
        candidate_logits = self.candidate_selector.score_candidates(
            unary_logits,
            hidden,
            predecessor_ids.reshape(1, -1),
            training_candidate_ids,
        )

        loss, metrics = compute_metrics(
            unary_logits=unary_logits,
            targets=targets,
            training_candidate_ids=training_candidate_ids,
            candidate_logits=candidate_logits,
            target_positions=target_positions,
            contains_target=contains_target,
            loss_mask=aligned_loss_mask,
            block_size=self.block_size,
            top_k=self.candidate_selector.top_k,
            loss_config=loss_config,
            gamma=gamma,
            selector_loss_alpha=selector_loss_alpha,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            selector_miss_policy=selector_miss_policy,
            t1_logits=t1_logits,
            t1_targets=t1_targets,
            t1_mask=t1_mask,
            t1_loss_alpha=t1_loss_alpha,
        )
        return None, loss, metrics
