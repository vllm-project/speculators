"""REAL drafter: the DFlash architecture trained with the REAL EAL loss."""

from typing import ClassVar

import torch
from transformers import PretrainedConfig

from speculators.model import SpeculatorModel
from speculators.models.components import BlockLayout
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.real_loss.config import RealLossSpeculatorConfig
from speculators.models.real_loss.metrics import compute_real_loss_metrics

__all__ = [
    "RealLossDraftModel",
]


@SpeculatorModel.register("real_loss")
class RealLossDraftModel(DFlashDraftModel):
    """DFlash backbone trained with the REAL expected-acceptance-length loss.

    Only the training objective differs from DFlash. ``forward`` still exposes
    the standard ``(output, loss, metrics)`` contract, and the saved checkpoint
    is a plain DFlash draft, so inference uses the existing DFlash proposer.
    """

    config_class: ClassVar[type[RealLossSpeculatorConfig]] = RealLossSpeculatorConfig  # type: ignore[misc,assignment]

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "RealLossDraftModel":
        """Create a REAL model from training arguments (DFlash plus loss knobs)."""
        config = RealLossSpeculatorConfig(
            **cls._build_base_config_kwargs("real_loss", verifier_config, **kwargs),
            real_loss_lambda=kwargs.get("real_loss_lambda", 0.9),
            real_ce_weight=kwargs.get("real_ce_weight"),
            real_temperature=kwargs.get("real_temperature", 1.0),
            real_rao_blackwell=kwargs.get("real_rao_blackwell", True),
        )
        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Resolve REAL's lambda, auxiliary CE, and path-estimator options."""
        real_loss_lambda = kwargs.get("real_loss_lambda", 0.9)
        shared = {
            "max_anchors": kwargs.get("max_anchors", 512),
            "loss_kwargs": {
                "real_loss_lambda": real_loss_lambda,
                "real_ce_weight": kwargs.get("real_ce_weight"),
                "real_temperature": kwargs.get("real_temperature", 1.0),
                "real_rao_blackwell": kwargs.get("real_rao_blackwell", True),
            },
        }
        return dict(shared), dict(shared)

    def apply_training_correction(
        self,
        _hidden,
        _logits,
        _targets,
        layout: BlockLayout,
        input_ids: torch.Tensor,
        _document_ids,
        **_kwargs,
    ) -> torch.Tensor:
        """Return the target-sampled token id at every proposal slot."""
        offset = int(self.config.sample_from_anchor)
        return input_ids[:, layout.block_positions + offset]

    def compute_loss_and_metrics(
        self,
        logits,
        targets,
        layout: BlockLayout,
        correction: torch.Tensor,
        *,
        loss_config=None,  # noqa: ARG002 - REAL owns its objective
        gamma: float = 4.0,  # noqa: ARG002 - REAL normalizes by the fixed window
        per_position_loss_weight: str = "fixed-exp-decay",  # noqa: ARG002
        dpace_alpha: float = 0.5,  # noqa: ARG002
        real_loss_lambda: float | None = None,
        real_ce_weight: float | None = None,
        real_temperature: float | None = None,
        real_rao_blackwell: bool | None = None,
        **_kwargs,
    ):
        if correction is None:
            raise ValueError(
                "REAL requires target-sampled token ids; forward did not provide "
                "a correction tensor"
            )
        if real_loss_lambda is None:
            real_loss_lambda = self.config.real_loss_lambda
        if real_ce_weight is None:
            real_ce_weight = self.config.real_ce_weight
        if real_temperature is None:
            real_temperature = self.config.real_temperature
        if real_rao_blackwell is None:
            real_rao_blackwell = self.config.real_rao_blackwell
        return compute_real_loss_metrics(
            logits,
            targets,
            correction,
            layout.loss_mask,
            self.block_size,
            sample_from_anchor=self.config.sample_from_anchor,
            temperature=real_temperature,
            real_loss_lambda=real_loss_lambda,
            real_ce_weight=real_ce_weight,
            real_rao_blackwell=real_rao_blackwell,
        )
