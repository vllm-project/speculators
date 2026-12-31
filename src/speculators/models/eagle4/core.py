from functools import partial
from typing import ClassVar

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig

from speculators.losses import compound_loss, exp_loss_decay, kl_div_loss
from speculators.model import SpeculatorModel
from speculators.models.eagle3.core import Eagle3DraftModel
from speculators.models.eagle3.metrics import step_metrics
from speculators.models.eagle4.config import Eagle4SpeculatorConfig

__all__ = [
    "Eagle4DraftModel",
]

_HEAD_CHUNK_ROWS = 256


@SpeculatorModel.register("eagle4")
class Eagle4DraftModel(Eagle3DraftModel):
    """EAGLE-4 dense draft model (Stage 1, EAGLE-4 Section 3.1).

    Reuses the ``Eagle3DraftModel`` packed-sequence TTT backbone with full
    vocabulary (no ``d2t``/``t2d`` pruning), per-layer auxiliary RMSNorm
    (``fc_norm=True``), post-norm feedback (``norm_output=True``), frozen
    ``lm_head``/``embed_tokens``, and sliding-window attention.
    """

    config_class: ClassVar[type[Eagle4SpeculatorConfig]] = Eagle4SpeculatorConfig  # type: ignore[misc]

    def _prepare_teacher(self, hidden):
        # Cache H-wide states across TTT steps. Project only the current token chunk.
        return self.verifier_norm(hidden)

    def _head_chunk(self, hidden, teacher, mask, step, decay, loss_config):
        logits = self.lm_head(hidden)
        with torch.no_grad():
            targets = self.verifier_lm_head(teacher)
        return compound_loss(
            logits,
            targets,
            mask,
            torch.full_like(mask, step, dtype=torch.long),
            loss_config,
            decay_fn=partial(exp_loss_decay, gamma=decay),
            with_ids=True,
        )

    @torch.compiler.disable
    def _score_step(
        self,
        hidden,
        teacher,
        loss_mask,
        prev_correct,
        step,
        decay,
        loss_config,
    ):
        if teacher is None:
            preds = [
                self.lm_head(chunk).argmax(dim=-1)
                for chunk in hidden.split(_HEAD_CHUNK_ROWS, dim=1)
            ]
            return torch.cat(preds, dim=1), None, {}

        # Shift before splitting so the last row of a chunk can use a teacher
        # target from the next chunk. Pad the tail to keep one prediction per
        # input position and exclude those padded targets from the loss.
        length = hidden.size(1)
        shift = min(step, length)
        mask = torch.nn.functional.pad(loss_mask[:, shift:], (0, shift))
        teacher = torch.nn.functional.pad(teacher[:, shift:], (0, 0, 0, shift))
        if loss_config is None:
            loss_config = {"kl_div": (kl_div_loss, 1.0)}
        loss = hidden.new_zeros((), dtype=torch.float32)
        metrics: dict[str, torch.Tensor] = {}
        predictions = []
        for start in range(0, length, _HEAD_CHUNK_ROWS):
            rows = slice(start, start + _HEAD_CHUNK_ROWS)
            args = (
                hidden[:, rows],
                teacher[:, rows],
                mask[:, rows],
                step,
                decay,
                loss_config,
            )
            if torch.is_grad_enabled() and length > _HEAD_CHUNK_ROWS:
                # Recompute only the heads and loss. Replaying the decoder would
                # append the same keys and values to the shared TTT cache twice.
                out = checkpoint(self._head_chunk, *args, use_reentrant=False)
            else:
                out = self._head_chunk(*args)
            loss = loss + out.loss
            predictions.append(out.pred_ids)
            counts = step_metrics(
                out,
                out.pred_ids,
                out.target_ids,
                mask[:, rows],
                prev_correct[:, rows],
                step,
            )
            for key, value in counts.items():
                metrics[key] = metrics[key] + value if key in metrics else value
        return torch.cat(predictions, dim=1), loss, metrics

    @classmethod
    def from_training_args(
        cls,
        verifier_config: PretrainedConfig,
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "Eagle4DraftModel":
        kwargs.setdefault("norm_before_residual", False)
        kwargs.setdefault("fc_norm", True)
        kwargs.setdefault("norm_output", True)
        kwargs.setdefault("ttt_steps", 3)
        if kwargs.get("draft_vocab_size") is None:
            kwargs["draft_vocab_size"] = verifier_config.vocab_size
        return super().from_training_args(  # type: ignore[return-value]
            verifier_config=verifier_config,
            t2d=t2d,
            d2t=d2t,
            **kwargs,
        )
