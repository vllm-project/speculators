from typing import ClassVar

import torch
from transformers import PretrainedConfig

from speculators.losses import LossConfig
from speculators.model import SpeculatorModel
from speculators.models.components import BlockLayout
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.lilicorr.config import LiLiCorrSpeculatorConfig
from speculators.models.lilicorr.metrics import (
    compute_metrics,
    compute_selector_objective,
)
from speculators.models.lilicorr.model_definitions import LiLiCorrHead

__all__ = [
    "LiLiCorrDraftModel",
]


@SpeculatorModel.register("lilicorr")
class LiLiCorrDraftModel(DFlashDraftModel):
    """DFlash backbone plus the LiLiCorr candidate-lattice head.

    The head scores the backbone's per-slot top-k candidates and serving commits
    a path with a greedy left-to-right walk. Training adds the paper's ``base``
    objective to the DFlash loss::

        loss = dflash_loss + w_ce * CE + w_pen * penalty

    Both lattice terms are teacher-forced on the ground-truth predecessor and
    only cover the prefix of slots whose ground truth is in the top-k at that
    slot and every earlier one. They reach the backbone through the candidates'
    log-probs, the draft hidden states and the anchor row's ``fc``/``hidden_norm``.
    """

    config_class: ClassVar[type[LiLiCorrSpeculatorConfig]] = LiLiCorrSpeculatorConfig  # type: ignore[misc]

    def __init__(self, config: LiLiCorrSpeculatorConfig) -> None:
        super().__init__(config=config)
        if self.use_draft_vocab:
            raise ValueError(
                "LiLiCorr requires the full verifier vocabulary (vLLM cannot serve "
                "a reduced draft vocab); omit --draft-vocab-size."
            )
        if config.sample_from_anchor:
            raise ValueError("LiLiCorr requires sample_from_anchor=False.")
        topk = config.lilicorr_candidate_topk
        if topk < 1 or topk > 16 or topk & (topk - 1):  # noqa: PLR2004
            raise ValueError("lilicorr_candidate_topk must be a power of two <= 16.")
        tl_config = config.transformer_layer_config
        self.lilicorr = LiLiCorrHead(
            model_hidden_size=tl_config.hidden_size,
            block_size=self.block_size,
            candidate_topk=topk,
            hidden_size=config.lilicorr_hidden_size,
            factor_dim=config.lilicorr_factor_dim,
            num_layers=config.lilicorr_num_layers,
            num_heads=config.lilicorr_num_heads,
            mlp_ratio=config.lilicorr_mlp_ratio,
            logit_scale=config.lilicorr_logit_scale,
            vector_eps=config.lilicorr_vector_eps,
            rms_norm_eps=tl_config.rms_norm_eps,  # type: ignore[arg-type]
        )

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "LiLiCorrDraftModel":
        config = LiLiCorrSpeculatorConfig(
            **cls._build_base_config_kwargs("lilicorr", verifier_config, **kwargs)
        )
        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        train_kwargs, val_kwargs = DFlashDraftModel.get_trainer_kwargs(**kwargs)
        if train_kwargs["fused_linear"]:
            raise ValueError(
                "LiLiCorr requires candidate logits; use fused or eager losses."
            )
        target_source = kwargs.get("lilicorr_target_source", "input_ids")
        if target_source not in ("argmax", "input_ids"):
            raise ValueError("lilicorr_target_source must be 'argmax' or 'input_ids'.")
        for call_kwargs in (train_kwargs, val_kwargs):
            call_kwargs.update(
                lilicorr_w_ce=kwargs.get("lilicorr_w_ce", 0.25),
                lilicorr_w_pen=kwargs.get("lilicorr_w_pen", 0.25),
                lilicorr_target_source=target_source,
            )
        return train_kwargs, val_kwargs

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        verifier_last_hidden_states: torch.Tensor,
        document_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        loss_config: LossConfig | None = None,
        gamma: float = 4.0,
        max_anchors: int = 512,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        lilicorr_w_ce: float = 0.25,
        lilicorr_w_pen: float = 0.25,
        lilicorr_target_source: str = "argmax",
        fused_linear: bool = False,
        **kwargs,
    ):
        if fused_linear:
            raise ValueError(
                "LiLiCorr requires candidate logits; use fused or eager losses."
            )
        return super().forward(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            max_anchors=max_anchors,
            loss_config=loss_config,
            gamma=gamma,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            correction_kwargs={
                "target_hidden": hidden_states,
                "target_source": lilicorr_target_source,
            },
            loss_kwargs={
                "lilicorr_w_ce": lilicorr_w_ce,
                "lilicorr_w_pen": lilicorr_w_pen,
            },
            **kwargs,
        )

    def apply_training_correction(
        self,
        hidden,
        logits,
        targets,
        layout,
        input_ids,
        document_ids,
        *,
        target_hidden,
        target_source,
    ):
        anchor_pos = layout.anchor_positions
        prev_pos = (anchor_pos - 1).clamp(min=0)
        anchor_valid = (anchor_pos > 0) & (
            document_ids[0, prev_pos] == document_ids[0, anchor_pos]
        )
        anchor_hidden = self.backbone.hidden_norm(
            self.backbone.fc(target_hidden[0, prev_pos])
        )
        selector_output = compute_selector_objective(
            self.lilicorr,
            self.embed_tokens,
            anchor_hidden,
            anchor_valid,
            logits,
            targets,
            hidden,
            layout,
            document_ids,
            input_ids,
            target_source,
        )
        ce_target_ids = (
            input_ids[:, layout.block_positions]
            if target_source == "input_ids"
            else None
        )
        return selector_output, ce_target_ids

    def compute_loss_and_metrics(
        self,
        logits,
        targets,
        layout: BlockLayout,
        correction,
        *,
        lilicorr_w_ce=0.25,
        lilicorr_w_pen=0.25,
        fused_linear=False,  # noqa: ARG002 - consumed by the DFlash forward contract
        **metric_kwargs,
    ):
        return compute_metrics(
            logits,
            targets,
            layout,
            correction,
            lilicorr_w_ce=lilicorr_w_ce,
            lilicorr_w_pen=lilicorr_w_pen,
            **metric_kwargs,
        )
