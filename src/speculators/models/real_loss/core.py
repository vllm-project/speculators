from typing import ClassVar

import torch
from transformers import PretrainedConfig

from speculators.model import SpeculatorModel
from speculators.models.components import BlockLayout
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.real_loss.config import RealLossSpeculatorConfig
from speculators.models.real_loss.metrics import compute_real_metrics
from speculators.models.utils import conditional_torch_compile

__all__ = [
    "RealLossDraftModel",
]


@SpeculatorModel.register("real_loss")
class RealLossDraftModel(DFlashDraftModel):
    """DFlash drafter trained with the REAL expected-acceptance-length loss.

    The architecture, verifier-weight loading, and inference layout are identical
    to DFlash. Only the training objective changes: a target-sampled,
    path-weighted branch estimator of EAL (with Rao-Blackwellization) is mixed
    with an auxiliary cross-entropy term.
    """

    config_class: ClassVar[type[RealLossSpeculatorConfig]] = RealLossSpeculatorConfig  # type: ignore[misc]

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "RealLossDraftModel":
        """Create a REAL drafter from the same arguments as DFlash."""
        config = RealLossSpeculatorConfig(
            **cls._build_base_config_kwargs("real_loss", verifier_config, **kwargs),
            real_lambda=kwargs.get("real_lambda", 0.9),
            real_use_rao_blackwell=kwargs.get("real_use_rao_blackwell", True),
            real_ce_weight=kwargs.get("real_ce_weight"),
        )
        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Forward REAL hyperparameters into ``forward`` (no standard loss needed)."""
        shared = {
            "loss_config": None,
            "gamma": kwargs.get("dflash_decay_gamma", 4.0),
            "max_anchors": kwargs.get("max_anchors", 512),
            "per_position_loss_weight": kwargs.get(
                "per_position_loss_weight", "fixed-exp-decay"
            ),
            "dpace_alpha": kwargs.get("dpace_alpha", 0.5),
            "real_lambda": kwargs.get("real_lambda", 0.9),
            "real_use_rao_blackwell": kwargs.get("real_use_rao_blackwell", True),
            "real_ce_weight": kwargs.get("real_ce_weight"),
        }
        return dict(shared), dict(shared)

    def _block_token_ids(
        self, input_ids: torch.Tensor, layout: BlockLayout
    ) -> torch.Tensor:
        """Data token id at each draft slot (target-sampled trajectory)."""
        if self.config.sample_from_anchor:
            return input_ids[:, layout.block_positions + 1]
        return input_ids[:, layout.block_positions]

    @conditional_torch_compile
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        verifier_last_hidden_states: torch.Tensor,
        document_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        loss_config=None,
        gamma: float = 4.0,
        max_anchors: int = 512,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        materialize_logits: bool = True,
        real_lambda: float | None = None,
        real_use_rao_blackwell: bool | None = None,
        real_ce_weight: float | None = None,
        *,
        fused_linear: bool = False,
        correction_kwargs=None,
        loss_kwargs=None,
        **backbone_kwargs,
    ):
        if fused_linear:
            raise ValueError("REAL requires materialized logits; fused_linear is unsupported")
        inputs, layout = self.prepare_backbone_inputs(
            hidden_states, input_ids, loss_mask, document_ids, position_ids, max_anchors
        )
        hidden = self.backbone(*inputs, **backbone_kwargs)
        logits = self.lm_head(hidden) if materialize_logits else hidden
        targets = self._build_targets(
            verifier_last_hidden_states, layout.block_positions
        )
        token_ids = self._block_token_ids(input_ids, layout)
        correction = self.apply_training_correction(
            hidden,
            logits,
            targets,
            layout,
            input_ids,
            document_ids,
            **(correction_kwargs or {}),
        )
        loss, metrics = self.compute_loss_and_metrics(
            logits,
            targets,
            layout,
            correction,
            token_ids=token_ids,
            loss_config=loss_config,
            gamma=gamma,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            real_lambda=real_lambda,
            real_use_rao_blackwell=real_use_rao_blackwell,
            real_ce_weight=real_ce_weight,
            **(loss_kwargs or {}),
        )
        return None, loss, metrics

    def compute_loss_and_metrics(
        self,
        logits,
        targets,
        layout: BlockLayout,
        correction,  # noqa: ARG002 - REAL has no correction output
        *,
        token_ids: torch.Tensor,
        loss_config=None,  # noqa: ARG002 - REAL replaces the standard objective
        gamma: float = 4.0,  # noqa: ARG002
        per_position_loss_weight: str = "fixed-exp-decay",  # noqa: ARG002
        dpace_alpha: float = 0.5,  # noqa: ARG002
        real_lambda: float | None = None,
        real_use_rao_blackwell: bool | None = None,
        real_ce_weight: float | None = None,
        **_kwargs,
    ):
        if self.use_draft_vocab:
            raise ValueError(
                "REAL trajectory losses require equal target and draft vocabularies"
            )
        lam = self.config.real_lambda if real_lambda is None else real_lambda
        use_rb = (
            self.config.real_use_rao_blackwell
            if real_use_rao_blackwell is None
            else real_use_rao_blackwell
        )
        ce_weight = self.config.real_ce_weight if real_ce_weight is None else real_ce_weight
        return compute_real_metrics(
            logits,
            targets,
            token_ids,
            layout.loss_mask,
            self.block_size,
            sample_from_anchor=self.config.sample_from_anchor,
            real_lambda=lam,
            use_rao_blackwell=use_rb,
            ce_weight=ce_weight,
        )
