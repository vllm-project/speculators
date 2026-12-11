"""G-MTP speculator model implementation."""

import logging
from typing import Any, ClassVar

import torch
from torch import nn

from speculators import SpeculatorModel
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.g_mtp.clustered_vocab import ClusteredVocabProjection
from speculators.models.g_mtp.config import GMTPSpeculatorConfig
from speculators.models.mtp.core import compute_step_weights
from speculators.models.utils import resolve_target_layer_ids
from speculators.proposals.greedy import GreedyTokenProposalConfig

logger = logging.getLogger(__name__)

__all__ = ["GMTPDraftModel", "compute_step_weights"]

# Bound the fp32 logits buffer per CE + TVD chunk (a full-vocab TVD term is
# roughly twice the CE buffer, hence the smaller chunk than MTP's 2048).
_LOSS_CHUNK = 512


def _shift_left(x: torch.Tensor, k: int, fill: int | bool) -> torch.Tensor:
    """Return ``x[..., t + k]`` at position ``t``, filling past the end."""
    return torch.cat([x[..., k:], x.new_full((*x.shape[:-1], k), fill)], dim=-1)


@SpeculatorModel.register("g_mtp")
class GMTPDraftModel(DFlashDraftModel):
    """G-MTP drafter with target-activation injection and recurrent drafting.

    The shared draft stack runs once per draft step.  Step 0 projects the target
    final activation together with the next token embedding; later steps feed
    back the previous draft hidden state through a post-projection, matching the
    G-MTP recurrence.  Every layer cross-attends to target activations captured
    from ``aux_hidden_state_layer_ids`` (the training analogue of the target's
    shared KV cache) and to its own current draft state.
    """

    config_class: ClassVar[type[GMTPSpeculatorConfig]] = (  # type: ignore[misc]
        GMTPSpeculatorConfig
    )

    def __init__(self, config: GMTPSpeculatorConfig) -> None:
        # The forward builds a dense additive context/draft mask, which the
        # DFlash attention can apply with eager or SDPA. Flex attention expects
        # a BlockMask, so fall back to eager when the shared default (flex) is
        # selected. ``_attn_implementation`` is not serialized.
        if config.transformer_layer_config._attn_implementation in (  # noqa: SLF001
            None,
            "simple_flex_attention",
        ):
            config.transformer_layer_config._attn_implementation = (  # noqa: SLF001
                "eager"
            )
        super().__init__(config)
        hidden_size = config.transformer_layer_config.hidden_size
        init_std = getattr(config.transformer_layer_config, "initializer_range", 0.02)
        # W_down: [e(x) || target activation] -> draft hidden.
        self.pre_projection = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        # W_up: previous draft hidden -> backbone-width state for the next step.
        self.post_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.normal_(self.pre_projection.weight, std=init_std)
        nn.init.normal_(self.post_projection.weight, std=init_std)

        self.masked_embedding: ClusteredVocabProjection | None = None
        if config.use_clustered_vocab:
            self.masked_embedding = ClusteredVocabProjection(
                hidden_size=hidden_size,
                vocab_size=config.vocab_size,
                num_clusters=config.resolved_num_clusters,
                cluster_token_size=config.cluster_token_size,
                top_k_clusters=config.top_k_clusters,
            )
            self.refresh_clusters()

    def refresh_clusters(self) -> None:
        """Rebuild clustered-vocabulary centroids from the current LM head."""
        if self.masked_embedding is not None:
            self.masked_embedding.refresh_from_lm_head(self.lm_head.weight)

    def load_verifier_weights(self) -> None:
        """Load verifier-owned weights, then rebuild any derived clusters."""
        super().load_verifier_weights()
        self.refresh_clusters()

    def _draft_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.masked_embedding is not None:
            return self.masked_embedding(hidden, self.lm_head.weight)
        return self.lm_head(hidden)

    def _draft_context_mask(
        self,
        document_ids: torch.Tensor,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Causal target-context mask plus a diagonal draft-state mask.

        Query anchor ``t`` may read target context positions ``<= t`` in the same
        document and only its own current draft key.  Padded queries keep their
        diagonal entry so softmax never sees an all-masked row.
        """
        doc = document_ids.reshape(-1)[:seq_len].to(device=device, dtype=torch.long)
        positions = torch.arange(seq_len, device=device)
        same_doc = (doc[:, None] == doc[None, :]) & (doc[:, None] != -1)
        causal = positions[None, :] <= positions[:, None]
        context = same_doc & causal
        diagonal = torch.eye(seq_len, dtype=torch.bool, device=device)
        allow = torch.cat([context, diagonal], dim=-1)
        mask = torch.zeros_like(allow, dtype=torch.float32)
        mask.masked_fill_(~allow, float("-inf"))
        return mask.unsqueeze(0).unsqueeze(0)

    @torch.compiler.disable
    def _head_loss_chunked(
        self,
        hidden: torch.Tensor,
        target_hidden: torch.Tensor,
        targets: torch.Tensor,
        distill_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chunked CE + TVD head loss and greedy predictions."""
        ce_losses: list[torch.Tensor] = []
        tvd_losses: list[torch.Tensor] = []
        preds: list[torch.Tensor] = []
        for start in range(0, hidden.shape[0], _LOSS_CHUNK):
            h = hidden[start : start + _LOSS_CHUNK]
            th = target_hidden[start : start + _LOSS_CHUNK]
            t = targets[start : start + _LOSS_CHUNK]
            logits = self._draft_logits(h)
            ce = nn.functional.cross_entropy(
                logits.float(), t, reduction="none"
            )
            ce_losses.append(ce)
            preds.append(logits.argmax(dim=-1))
            if distill_weight > 0.0:
                with torch.no_grad():
                    target_logits = self.verifier_lm_head(self.verifier_norm(th))
                    target_probs = torch.softmax(target_logits.float(), dim=-1)
                draft_probs = torch.softmax(logits.float(), dim=-1)
                tvd = 0.5 * (draft_probs - target_probs).abs().sum(dim=-1)
                tvd_losses.append(tvd)
        if not ce_losses:
            zero = hidden.float().sum(dim=-1)
            return zero, zero, targets.new_zeros(0)
        ce_all = torch.cat(ce_losses)
        pred_all = torch.cat(preds)
        if not tvd_losses:
            return ce_all, torch.zeros_like(ce_all), pred_all
        return ce_all, torch.cat(tvd_losses), pred_all

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        verifier_last_hidden_states: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        step_weights: list[float] | None = None,
        distill_weight: float | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> tuple:
        """Teacher-forced multi-step G-MTP training forward.

        :param input_ids: Packed token IDs ``[1, seq_len]``.
        :param hidden_states: Target layer activations used as cross-attention
            context ``[1, seq_len, num_target_layers * hidden_size]``.
        :param verifier_last_hidden_states: Pre-final-norm target last-layer
            activations ``[1, seq_len, hidden_size]`` for activation injection.
        :param document_ids: Document index per position, ``-1`` for padding.
        :param loss_mask: Optional supervision mask ``[1, seq_len]``.
        :param position_ids: Optional positions ``[1, seq_len]``.
        :param step_weights: Optional per-step loss weights.
        :param distill_weight: Optional override of the config's TVD weight.
        :return: ``(draft_tokens, loss, metrics)``.
        """
        input_ids = input_ids.long()
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        if batch_size != 1:
            raise ValueError("G-MTP forward expects packed batches of size 1")
        num_steps = self.config.num_speculative_steps
        if step_weights is not None and len(step_weights) != num_steps:
            raise ValueError(
                f"step_weights has {len(step_weights)} entries but "
                f"num_speculative_steps={num_steps}"
            )
        if distill_weight is None:
            distill_weight = self.config.distill_weight
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        if document_ids is None:
            document_ids = torch.zeros_like(input_ids)
        if verifier_last_hidden_states is None:
            hidden_size = self.config.hidden_size
            verifier_last_hidden_states = hidden_states[..., -hidden_size:]

        draft_tokens: list[torch.Tensor] = []
        total_loss = torch.tensor(0.0, device=device)
        metrics: dict[str, float | torch.Tensor] = {}
        effective_steps = min(num_steps, max(0, seq_len - 2))
        if effective_steps == 0:
            metrics["loss_sum"] = total_loss.detach().clone()
            metrics["loss_total"] = torch.tensor(1.0, device=device)
            return (draft_tokens, total_loss, metrics)

        doc = document_ids.reshape(-1).to(device=device, dtype=torch.long)
        supervised = (
            torch.ones(seq_len, dtype=torch.bool, device=device)
            if loss_mask is None
            else loss_mask.reshape(-1).bool()
        )
        text_pos = position_ids[:, :seq_len]
        # The DFlash attention concatenates context and current draft keys, so
        # rotary positions cover both halves; draft queries reuse anchor
        # positions (constant positional encoding across draft steps).
        backbone_positions = torch.cat([text_pos, text_pos], dim=-1)
        attn_mask = self._draft_context_mask(document_ids, seq_len, device)

        # The final target activation is normalized exactly as the target's
        # LM head expects it; the paper injects the post-final-norm activation.
        target_activation = self.verifier_norm(verifier_last_hidden_states)
        prev_draft_hidden: torch.Tensor | None = None
        anchors: torch.Tensor | None = None
        run_correct: torch.Tensor | None = None

        for step in range(effective_steps):
            token_embeddings = self.embed_tokens(
                _shift_left(input_ids, step + 1, 0)
            )
            if prev_draft_hidden is None:
                recurrent_state = target_activation
            else:
                recurrent_state = self.post_projection(prev_draft_hidden)
            draft_input = self.pre_projection(
                torch.cat([token_embeddings, recurrent_state], dim=-1)
            )
            draft_hidden = self.backbone(
                token_embeddings=draft_input,
                target_hidden=hidden_states,
                position_ids=backbone_positions,
                sliding_window_attn_mask=attn_mask,
                full_attn_mask=attn_mask,
            )
            prev_draft_hidden = draft_hidden

            step_targets = _shift_left(input_ids, step + 2, 0)[0]
            step_mask = (
                _shift_left(supervised, step + 2, False)
                & (_shift_left(doc, step + 2, -1) == doc)
                & (doc != -1)
            )
            step_target_hidden = _shift_left(
                verifier_last_hidden_states, step + 2, 0
            )[0]
            selected_hidden = draft_hidden[0][step_mask]
            selected_target_hidden = step_target_hidden[step_mask]
            selected_targets = step_targets[step_mask]

            ce, tvd, pred = self._head_loss_chunked(
                selected_hidden,
                selected_target_hidden,
                selected_targets,
                distill_weight,
            )
            draft_tokens.append(pred)

            weight = step_weights[step] if step_weights is not None else 1.0
            step_loss = weight * (
                (1.0 - distill_weight) * ce.sum() + distill_weight * tvd.sum()
            ) / step_mask.sum().clamp(min=1)
            total_loss = total_loss + step_loss
            metrics[f"loss_step_{step}"] = step_loss.detach().clone()
            metrics[f"ce_step_{step}"] = ce.mean().detach().clone()
            metrics[f"tvd_step_{step}"] = (
                tvd.mean().detach().clone() if tvd.numel() else tvd.detach().clone()
            )

            with torch.no_grad():
                correct = torch.zeros_like(step_mask)
                correct[step_mask] = pred == selected_targets
                if anchors is None:
                    anchors = step_mask
                run_correct = correct if run_correct is None else run_correct & correct
                metrics[f"accept_pos_{step + 1}_sum"] = (
                    (run_correct & anchors).sum().float()
                )
                metrics[f"accept_pos_{step + 1}_total"] = anchors.sum().float()
                metrics[f"step_{step + 1}_acc_sum"] = correct.sum().float()
                metrics[f"step_{step + 1}_acc_total"] = step_mask.sum().float()

        metrics["loss_sum"] = total_loss.detach().clone()
        metrics["loss_total"] = torch.tensor(1.0, device=device)
        return (draft_tokens, total_loss, metrics)

    @classmethod
    def from_training_args(  # type: ignore[override]
        cls,
        verifier_config: Any,
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> "GMTPDraftModel":
        verifier_name_or_path = kwargs.get("verifier_name_or_path")
        if verifier_name_or_path is None:
            raise ValueError(
                "verifier_name_or_path is required for G-MTP training."
            )
        target_layer_ids = resolve_target_layer_ids(
            kwargs.get("target_layer_ids"),
            verifier_name_or_path,
            trust_remote_code=kwargs.get("trust_remote_code", False),
        )
        verifier_config._attn_implementation = kwargs.get(  # noqa: SLF001
            "draft_attn_impl", "simple_flex_attention"
        )
        num_steps = int(kwargs.get("num_speculative_steps") or 3)
        draft_vocab_size = kwargs.get("draft_vocab_size") or verifier_config.vocab_size
        config = GMTPSpeculatorConfig(
            transformer_layer_config=verifier_config,
            draft_vocab_size=draft_vocab_size,
            aux_hidden_state_layer_ids=target_layer_ids,
            block_size=kwargs.get("block_size") or num_steps + 1,
            mask_token_id=kwargs.get("mask_token_id"),
            distill_weight=float(kwargs.get("distill_weight", 1.0)),
            step_weight_beta=float(kwargs.get("step_weight_beta", 0.6)),
            use_clustered_vocab=bool(kwargs.get("use_clustered_vocab", False)),
            num_clusters=kwargs.get("num_clusters"),
            cluster_token_size=int(kwargs.get("cluster_token_size", 128)),
            top_k_clusters=int(kwargs.get("top_k_clusters", 32)),
            speculators_config=SpeculatorsConfig(
                algorithm="g_mtp",
                proposal_methods=[
                    GreedyTokenProposalConfig(speculative_tokens=num_steps)
                ],
                default_proposal_method="greedy",
                verifier=VerifierConfig.from_pretrained(verifier_name_or_path),
            ),
        )
        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs: Any) -> tuple[dict, dict]:
        """Return per-step loss weights and the configured distillation weight."""
        step_weights = kwargs.get("step_weights")
        if step_weights is None:
            if "num_speculative_steps" not in kwargs:
                raise ValueError(
                    "num_speculative_steps must be set from the model config "
                    "before calling get_trainer_kwargs"
                )
            step_weights = compute_step_weights(
                beta=kwargs.get("step_weight_beta", 0.6),
                num_steps=kwargs["num_speculative_steps"],
            )
        shared = {
            "step_weights": step_weights,
            "distill_weight": float(kwargs.get("distill_weight", 1.0)),
        }
        return dict(shared), dict(shared)
