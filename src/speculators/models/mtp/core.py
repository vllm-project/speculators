"""MTP speculator model implementation."""

import logging
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, create_mask
from transformers import PretrainedConfig

from speculators import SpeculatorModel
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.model import DraftVocabMixin
from speculators.models.attention import create_float_mask
from speculators.models.eagle3.attention import (
    create_combined_mask_mod,
    extend_dense_mask_for_draft_tokens,
    extend_mask_for_draft_tokens,
)
from speculators.models.mtp.config import MTPSpeculatorConfig
from speculators.models.mtp.model_definitions import (
    mtp_model_classes,
    resolve_model_type,
)
from speculators.models.utils import (
    flatten_rope_parameters,
    resolve_verifier_norm_class,
)
from speculators.proposals.greedy import GreedyTokenProposalConfig

logger = logging.getLogger(__name__)

__all__ = ["MTPDraftModel", "compute_step_weights"]

_QWEN3_5_MODEL_TYPES = {"qwen3_5_text", "qwen3_5_moe_text"}
_QWEN4_MODEL_TYPES = {"qwen4_moe_text"}
_MROPE_MODEL_TYPES = _QWEN3_5_MODEL_TYPES | _QWEN4_MODEL_TYPES
_MROPE_POSITION_ID_RANK = 3
_MROPE_SECTIONS = 3
_DEFAULT_QSA_INDEXER_LOSS_COEF = 1.0


# Supervised positions per LM-head + CE chunk (bounds the fp32 logits buffer to
# ~2 GB at a 248k vocabulary).
_HEAD_CE_CHUNK = 2048


class _TTTCache:
    """Minimal cache for the HF attention's `past_key_values.update` call.

    Returns the frozen prefix (step-0 "context" KV plus earlier draft steps' KV)
    concatenated with this step's KV, and keeps this step's KV so the caller can
    append it for later steps. Stateless across calls, so a gradient-checkpoint
    recompute of the same step returns identical tensors.
    """

    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor]) -> None:
        self.prefix_k, self.prefix_v = keys, values
        # set by update(), which the attention layer calls once per forward
        self.new_k: torch.Tensor
        self.new_v: torch.Tensor

    def update(
        self,
        key_states,
        value_states,
        layer_idx,  # noqa: ARG002
        cache_kwargs=None,  # noqa: ARG002
        **kwargs,  # noqa: ARG002
    ):
        self.new_k, self.new_v = key_states, value_states
        if not self.prefix_k:
            return key_states, value_states
        return (
            torch.cat([*self.prefix_k, key_states], dim=-2),
            torch.cat([*self.prefix_v, value_states], dim=-2),
        )


# Flex block masks are extended by whole blocks per draft step
# (`extend_mask_for_draft_tokens`), so the flex path pads rows to a multiple of it.
_FLEX_BLOCK_SIZE = 128


def _shift_left(x: torch.Tensor, k: int, fill: int | bool) -> torch.Tensor:
    """``x[..., t + k]`` at position t, ``fill`` past the end."""
    return torch.cat([x[..., k:], x.new_full((*x.shape[:-1], k), fill)], dim=-1)


def _prepare_mtp_position_ids(
    position_ids: torch.Tensor,
    valid_len: int,
    model_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare mask/layer and rotary position IDs for an MTP step.

    Released transformers versions expand Qwen3.5's 2-D position IDs inside
    the rotary embedding. Newer versions (and Qwen4) expect the caller to
    provide the three MRoPE sections explicitly. Keep the 2-D text positions
    for mask construction and the decoder layer, while providing the 3-D form
    to the rotary embedding when needed.

    Returns:
        A pair of ``(text_position_ids, rotary_position_ids)``.
    """
    if position_ids.ndim == _MROPE_POSITION_ID_RANK:
        if model_type not in _MROPE_MODEL_TYPES:
            raise ValueError(
                "3-D position_ids are only supported for Qwen3.5/Qwen4 MTP models; "
                f"got model type {model_type!r}."
            )
        if position_ids.shape[0] != _MROPE_SECTIONS:
            raise ValueError(
                "Qwen3.5/Qwen4 MTP position_ids must have shape "
                f"[3, batch, seq_len]; got {tuple(position_ids.shape)}."
            )
        rotary_position_ids = position_ids[:, :, :valid_len]
        return rotary_position_ids[0], rotary_position_ids

    step_position_ids = position_ids[:, :valid_len]
    if model_type in _MROPE_MODEL_TYPES:
        rotary_position_ids = step_position_ids.unsqueeze(0).expand(
            _MROPE_SECTIONS, -1, -1
        )
    else:
        rotary_position_ids = step_position_ids
    return step_position_ids, rotary_position_ids


def compute_step_weights(beta: float = 0.6, num_steps: int = 3) -> list[float]:
    """Compute normalized exponential-decay step weights.

    alpha_k = beta^(k-1) / sum(beta^(j-1) for j=1..K)

    See FastMTP (arXiv:2509.18362), Equation 2.
    """
    raw = [beta**k for k in range(num_steps)]
    total = sum(raw)
    return [w / total for w in raw]


@SpeculatorModel.register("mtp")
class MTPDraftModel(DraftVocabMixin, SpeculatorModel):
    """MTP speculator model for multi-token prediction.

    Predicts multiple future tokens (default: 3) per forward pass using
    a single layer with weighted multi-step loss for training.

    embed_tokens and lm_head are managed by DraftVocabMixin — initialized
    to NaN, populated via load_verifier_weights() (called automatically by
    from_pretrained), and excluded from saved checkpoints.
    verifier_lm_head is created by DraftVocabMixin but not used in
    the MTP forward pass.
    """

    config_class: ClassVar[type[MTPSpeculatorConfig]] = MTPSpeculatorConfig  # type: ignore[misc]
    # The MTP layer mixes into the HF decoder layer, which is a
    # GradientCheckpointingLayer; HF defaults to use_reentrant=False, so the
    # keyword-only call in forward() still propagates gradients. Needed for
    # many speculative steps x long sequences, where each step's activations
    # are otherwise all kept for backward.
    supports_gradient_checkpointing = True
    _keys_to_ignore_on_save: ClassVar[list[str]] = [  # type: ignore[misc,assignment]
        "embed_tokens.weight",
        "lm_head.weight",
        "verifier_norm.weight",
    ]
    _keys_to_ignore_on_load_missing: ClassVar[list[str]] = [  # type: ignore[misc]
        "embed_tokens.weight",
        "lm_head.weight",
        "verifier_lm_head.weight",
        "verifier_norm.weight",
        "t2d",
        "d2t",
    ]

    t2d: torch.Tensor | None
    d2t: torch.Tensor | None

    def __init__(self, config: MTPSpeculatorConfig) -> None:
        tc = config.transformer_layer_config
        self._multi_stream = tc.model_type in _QWEN4_MODEL_TYPES
        # Same attention backends as Eagle3: flex by default, sdpa / eager (dense
        # masks) for hardware without flex attention. Qwen4 QSA uses sparse masks
        # built from top-k selections, which require sdpa or eager.
        if self._multi_stream:
            if tc._attn_implementation in (None, "simple_flex_attention"):  # noqa: SLF001
                if tc._attn_implementation == "simple_flex_attention":  # noqa: SLF001
                    logger.info(
                        "Qwen4 MTP QSA does not support simple_flex_attention; "
                        "using 'sdpa' instead."
                    )
                tc._attn_implementation = "sdpa"  # noqa: SLF001
        elif tc._attn_implementation is None:  # noqa: SLF001
            tc._attn_implementation = "simple_flex_attention"  # noqa: SLF001
        self._attn_impl = tc._attn_implementation  # noqa: SLF001
        self._create_mask_fn = (
            create_block_mask
            if self._attn_impl == "simple_flex_attention"
            else create_float_mask
            if self._attn_impl == "eager"
            else create_mask
        )
        super().__init__(config=config)
        self._init_vocab(config)
        if self.use_draft_vocab:
            raise NotImplementedError(
                "Vocab reduction is not supported for MTP speculators"
            )

        self._model_definitions = mtp_model_classes[resolve_model_type(tc.model_type)]
        self.mtp_layers = nn.ModuleList(
            [self._model_definitions.first_layer_class(tc, layer_idx=0)]
        )
        self.rotary_emb = self._model_definitions.rotary_emb_class(
            flatten_rope_parameters(tc)
        )
        # vLLM feeds the MTP head the verifier's output hidden states (after its
        # final norm); training data holds the pre-norm last-layer hidden states.
        # Qwen4 consumes pre-mixer multi-stream states directly without a final norm.
        self.verifier_norm = (
            nn.Identity()
            if self._multi_stream
            else resolve_verifier_norm_class(config)(
                tc.hidden_size,
                eps=tc.rms_norm_eps,  # type: ignore[arg-type]
            )
        )
        self.verifier_norm.requires_grad_(False)
        # The layer only reads the prefix KV (see _TTTCache), so it may keep the
        # cache under gradient checkpointing.
        self.mtp_layers[0]._can_checkpoint_with_cache = True  # type: ignore[assignment]  # noqa: SLF001

        self.post_init()

    @property
    def layers(self) -> nn.ModuleList:
        """Expose mtp_layers for FSDP wrapping compatibility."""
        return self.mtp_layers

    @property
    def target_layer_ids(self) -> list[int]:
        """MTP only uses the last hidden layer (verifier_last_hidden_states)."""
        return [self.config.transformer_layer_config.num_hidden_layers]

    def load_verifier_weights(self) -> None:
        """Re-set NaN sentinel before loading — meta-device init may clear
        it. Deletes verifier_lm_head after loading since MTP does not use it.
        """
        with torch.no_grad():
            self.embed_tokens.weight.fill_(torch.nan)
            self.lm_head.weight.fill_(torch.nan)
        super().load_verifier_weights()
        del self.verifier_lm_head

    def _head_ce(
        self, hidden: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """LM head + unreduced cross entropy; also returns the greedy prediction.

        Not compiled: the number of supervised positions changes every batch,
        and a `dynamic=False` compile would recompile on each new size.
        """
        logits = self.lm_head(hidden)
        loss = nn.functional.cross_entropy(logits.float(), targets, reduction="none")
        return loss, logits.argmax(dim=-1)

    @torch.compiler.disable
    def _head_ce_chunked(
        self, hidden: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`_head_ce` over chunks of supervised positions, each checkpointed.

        A single checkpoint over all positions still materializes the full fp32
        logits in forward and again in backward (~10 GB at 10k positions x 248k
        vocab), which happens when almost every token is supervised (e.g.
        self-distilled chat data). Per-chunk checkpoints keep one chunk alive.
        """
        losses, preds = [], []
        for start in range(0, hidden.shape[0], _HEAD_CE_CHUNK):
            h = hidden[start : start + _HEAD_CE_CHUNK]
            t = targets[start : start + _HEAD_CE_CHUNK]
            if torch.is_grad_enabled():
                loss, pred = torch.utils.checkpoint.checkpoint(
                    self._head_ce, h, t, use_reentrant=False
                )
            else:
                loss, pred = self._head_ce(h, t)
            losses.append(loss)
            preds.append(pred)
        if not losses:
            # nothing supervised: an empty loss that is still part of the graph, so
            # backward() works (and DDP sees every parameter) on such batches
            return hidden.float().sum(dim=-1), targets.new_zeros(0)
        return torch.cat(losses), torch.cat(preds)

    @torch.compiler.disable
    def _extend_attn_mask(self, mask, seq_len: int):
        """Append a diagonal KV block (each anchor's own draft-step KV)."""
        if self._attn_impl == "simple_flex_attention":
            return extend_mask_for_draft_tokens(mask)
        return extend_dense_mask_for_draft_tokens(mask, seq_len)

    def _pad_for_flex(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        doc: torch.Tensor,
        supervised: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        """Pad to whole flex blocks; padded rows are document -1 (masked)."""
        seq_len = input_ids.shape[1]
        pad = (
            -seq_len % _FLEX_BLOCK_SIZE
            if self._attn_impl == "simple_flex_attention"
            else 0
        )
        total_len = seq_len + pad
        if pad:
            input_ids = nn.functional.pad(input_ids, (0, pad))
            hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad))
            position_ids = nn.functional.pad(position_ids, (0, pad))
            doc = nn.functional.pad(doc, (0, pad), value=-1)
            supervised = nn.functional.pad(supervised, (0, pad), value=False)
        return input_ids, hidden_states, position_ids, doc, supervised, total_len

    def _build_step_attention(
        self,
        doc: torch.Tensor,
        total_len: int,
        indexer_loss_coef: float | None,
    ) -> tuple[float, torch.Tensor | None, Any]:
        """Build per-forward attention state for QSA or dense/flex MTP."""
        if self._multi_stream:
            from speculators.models.mtp.qwen4 import (  # noqa: PLC0415
                build_qsa_compression_mask,
            )

            eff_indexer_coef = (
                _DEFAULT_QSA_INDEXER_LOSS_COEF
                if indexer_loss_coef is None
                else indexer_loss_coef
            )
            comp_mask = build_qsa_compression_mask(
                doc, self.config.transformer_layer_config.indexer_compress_ratio
            )
            return eff_indexer_coef, comp_mask, None

        attn_mask = self._create_mask_fn(
            create_combined_mask_mod(doc, total_len),
            B=None,
            H=None,
            Q_LEN=total_len,
            KV_LEN=total_len,
            device=doc.device,
        )
        return 0.0, None, attn_mask

    def _run_step_layer(
        self,
        current_hidden: torch.Tensor,
        token_embeds: torch.Tensor,
        pos_embeds: Any,
        text_pos: torch.Tensor,
        step: int,
        total_len: int,
        doc: torch.Tensor,
        comp_mask: torch.Tensor | None,
        kv_k: list[torch.Tensor],
        kv_v: list[torch.Tensor],
        topk_indices: torch.Tensor | None,
        attn_mask: Any,
        eff_indexer_coef: float,
        step_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        torch.Tensor | None,
        torch.Tensor | None,
        Any,
    ]:
        """Run one MTP step and return updated hidden, KV, mask, and indexer loss."""
        layer = self.mtp_layers[0]
        if self._multi_stream:
            is_first_step = topk_indices is None
            (
                mtp_output,
                next_hidden,
                new_k,
                new_v,
                new_topk_indices,
                step_indexer_loss,
            ) = layer(
                current_hidden,
                token_embeds,
                pos_embeds,
                doc=doc,
                comp_mask=comp_mask,
                prefix_k=tuple(kv_k),
                prefix_v=tuple(kv_v),
                prefix_topk_indices=topk_indices,
                compute_indexer_loss=is_first_step and eff_indexer_coef > 0.0,
                indexer_query_mask=step_mask,
            )
            next_topk = new_topk_indices if is_first_step else topk_indices
            return (
                mtp_output,
                next_hidden,
                [*kv_k, new_k],
                [*kv_v, new_v],
                next_topk,
                step_indexer_loss if is_first_step else None,
                attn_mask,
            )

        cache = _TTTCache(kv_k, kv_v)
        mtp_output = layer(
            hidden_states=current_hidden,
            token_embeddings=token_embeds,
            attention_mask=attn_mask,
            position_ids=text_pos + step,
            position_embeddings=pos_embeds,
            past_key_values=cache,
        )
        return (
            mtp_output,
            mtp_output,
            [*kv_k, cache.new_k],
            [*kv_v, cache.new_v],
            topk_indices,
            None,
            self._extend_attn_mask(attn_mask, total_len),
        )

    @staticmethod
    def _fill_skipped_step_metrics(
        metrics: dict[str, float | torch.Tensor],
        effective_steps: int,
        num_steps: int,
        zero_loss: torch.Tensor,
        device: torch.device,
    ) -> None:
        if effective_steps >= num_steps:
            return
        zero_count = torch.zeros((), device=device, dtype=torch.int64)
        for step in range(effective_steps, num_steps):
            metrics[f"loss_step_{step}"] = zero_loss
            metrics[f"accept_pos_{step + 1}_sum"] = zero_count
            metrics[f"accept_pos_{step + 1}_total"] = zero_count
            metrics[f"step_{step + 1}_acc_sum"] = zero_count
            metrics[f"step_{step + 1}_acc_total"] = zero_count

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        document_ids: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        step_weights: list[float] | None = None,
        indexer_loss_coef: float | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> tuple:
        """Multi-step MTP training forward, matching vLLM's MTP proposer.

        - The head sees the verifier's output hidden states, i.e. after its final
          norm, except Qwen4, which consumes flattened pre-mixer streams directly
          with native QSA sparse attention.
        - Draft step k at anchor t runs at position t + k and attends to the step-0
          KV (computed from verifier hidden states) at positions <= t in the same
          document, plus only anchor t's own KV from earlier draft steps -- the
          Eagle3 TTT mask (``create_combined_mask_mod``), extended by one diagonal
          block per step.

        Step k is teacher-forced: its token input at anchor t is ``input_ids[t+k+1]``
        and its target ``input_ids[t+k+2]``, supervised where ``loss_mask`` is set
        and the target is in the anchor's document.

        :param input_ids: Token IDs [1, seq_len], packed documents.
        :param hidden_states: Verifier last-layer hidden states [1, seq_len, hidden]
            (or [1, seq_len, hc_count * hidden] for Qwen4 multi-stream).
        :param document_ids: Document index per position [1, seq_len], -1 for
            padding (as the training collate produces).
        :param loss_mask: Optional [1, seq_len]; 1 = supervise this target token.
        :param position_ids: Optional [1, seq_len]; Qwen3.5/Qwen4 also accept the
            MRoPE layout [3, 1, seq_len].
        :param step_weights: Per-step loss weights (None = uniform).
        :param indexer_loss_coef: Optional KL distillation weight for Qwen4 QSA
            indexer training (defaults to 1.0 for Qwen4, 0.0 otherwise).
        :return: ``(draft_tokens, loss, metrics)``. ``draft_tokens[k]`` holds the
            step-k greedy predictions at the supervised positions only.
        """
        input_ids = input_ids.long()
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        if batch_size != 1:
            raise ValueError("MTP forward expects packed batches of size 1")
        num_steps = self.config.num_speculative_steps
        if step_weights is not None and len(step_weights) != num_steps:
            raise ValueError(
                f"step_weights has {len(step_weights)} entries but "
                f"num_speculative_steps={num_steps}"
            )
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

        draft_tokens: list[torch.Tensor] = []
        total_loss = torch.tensor(0.0, device=device)
        loss_total = torch.zeros((), device=device, dtype=torch.int64)
        metrics: dict[str, float | torch.Tensor] = {}
        effective_steps = min(num_steps, max(0, seq_len - 2))
        self._fill_skipped_step_metrics(
            metrics, effective_steps, num_steps, total_loss.detach(), device
        )
        if effective_steps == 0:
            metrics["loss_sum"] = total_loss.detach()
            metrics["loss_total"] = loss_total
            return (draft_tokens, total_loss, metrics)

        doc = document_ids.reshape(-1).to(device=device, dtype=torch.long)
        supervised = (
            torch.ones(seq_len, dtype=torch.bool, device=device)
            if loss_mask is None
            else loss_mask.reshape(-1).bool()
        )
        input_ids, hidden_states, position_ids, doc, supervised, total_len = (
            self._pad_for_flex(input_ids, hidden_states, position_ids, doc, supervised)
        )
        text_pos, rotary_pos = _prepare_mtp_position_ids(
            position_ids, total_len, self.config.transformer_layer_config.model_type
        )

        kv_k: list[torch.Tensor] = []
        kv_v: list[torch.Tensor] = []
        topk_indices: torch.Tensor | None = None
        anchors: torch.Tensor | None = None
        run_correct: torch.Tensor | None = None
        current_hidden = self.verifier_norm(hidden_states)
        eff_indexer_coef, comp_mask, attn_mask = self._build_step_attention(
            doc, total_len, indexer_loss_coef
        )

        for step in range(effective_steps):
            step_targets = _shift_left(input_ids, step + 2, 0)[0]
            step_mask = (
                _shift_left(supervised, step + 2, False)
                & (_shift_left(doc, step + 2, -1) == doc)
                & (doc != -1)
            )
            token_embeds = self.embed_tokens(_shift_left(input_ids, step + 1, 0))
            pos_embeds = self.rotary_emb(current_hidden, rotary_pos + step)
            (
                mtp_output,
                current_hidden,
                kv_k,
                kv_v,
                topk_indices,
                step_indexer_loss,
                attn_mask,
            ) = self._run_step_layer(
                current_hidden,
                token_embeds,
                pos_embeds,
                text_pos,
                step,
                total_len,
                doc,
                comp_mask,
                kv_k,
                kv_v,
                topk_indices,
                attn_mask,
                eff_indexer_coef,
                step_mask,
            )

            sel_targets = step_targets[step_mask]
            unreduced, sel_pred = self._head_ce_chunked(
                mtp_output[0][step_mask], sel_targets
            )
            draft_tokens.append(sel_pred)

            weight = step_weights[step] if step_weights is not None else 1.0
            step_sum = weight * unreduced.sum()
            step_count = step_mask.sum()
            total_loss = total_loss + step_sum
            loss_total += step_count
            metrics[f"loss_step_{step}"] = step_sum.detach() / step_count.clamp(min=1)
            if step_indexer_loss is not None and eff_indexer_coef > 0.0:
                total_loss = total_loss + eff_indexer_coef * step_indexer_loss
                metrics[f"indexer_loss_step_{step}"] = (
                    step_indexer_loss.detach() / step_count.clamp(min=1)
                )

            with torch.no_grad():
                correct = torch.zeros_like(step_mask)
                correct[step_mask] = sel_pred == sel_targets
                if anchors is None:
                    anchors = step_mask
                run_correct = correct if run_correct is None else run_correct & correct
                # Teacher-forced step inputs equal the drafted tokens whenever all
                # earlier steps are correct, so this cumulative rate matches vLLM's
                # spec_decode_num_accepted_tokens_per_pos / num_drafts.
                metrics[f"accept_pos_{step + 1}_sum"] = (run_correct & anchors).sum()
                metrics[f"accept_pos_{step + 1}_total"] = anchors.sum()
                metrics[f"step_{step + 1}_acc_sum"] = correct.sum()
                metrics[f"step_{step + 1}_acc_total"] = step_count

        metrics["loss_sum"] = total_loss.detach()
        metrics["loss_total"] = loss_total
        return (draft_tokens, total_loss, metrics)

    @classmethod
    def from_training_args(  # type: ignore[override]
        cls,
        verifier_config: PretrainedConfig,
        *,
        num_speculative_steps: int = 3,
        verifier_name_or_path: str | None = None,
        **kwargs: Any,
    ) -> "MTPDraftModel":
        if verifier_name_or_path is None:
            raise ValueError(
                "verifier_name_or_path is required for MTP training. "
                "The verifier model must contain native MTP weights "
                "(mtp.* keys) to extract."
            )

        verifier_config._attn_implementation = kwargs.get(  # noqa: SLF001
            "draft_attn_impl", "simple_flex_attention"
        )
        verifier_cfg = VerifierConfig.from_pretrained(verifier_name_or_path)
        if verifier_config.model_type in _QWEN4_MODEL_TYPES:
            # Qwen4 MTP consumes pre-mixer multi-stream states, not hc_mix.
            verifier_cfg.aux_hidden_state = None
        config = MTPSpeculatorConfig(
            transformer_layer_config=verifier_config,
            speculators_config=SpeculatorsConfig(
                algorithm="mtp",
                proposal_methods=[
                    GreedyTokenProposalConfig(
                        speculative_tokens=num_speculative_steps,
                    )
                ],
                default_proposal_method="greedy",
                # Read architectures from the verifier's published config.json (like
                # eagle3/dflash/peagle and the MTP converter). from_config would read
                # them off verifier_config, but that is the unwrapped text_config for
                # composite verifiers (e.g. Qwen3.5-MoE), which carries no
                # architectures -- leaving verifier.architectures empty.
                verifier=verifier_cfg,
            ),
        )

        model = cls(config=config)

        from speculators.convert.mtp.converter import MTPConverter  # noqa: PLC0415

        state_dict = MTPConverter().convert_to_state_dict(
            verifier_name_or_path  # type: ignore[arg-type]
        )
        model.load_state_dict(state_dict, strict=False)

        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Get training and validation kwargs for MTP.

        Step weights are computed from ``step_weight_beta`` and
        ``num_speculative_steps`` using the normalized exponential-decay
        formula from FastMTP (arXiv:2509.18362), Equation 2.

        Pass ``step_weights`` to override the computed weights.
        """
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
        train_kwargs: dict[str, Any] = {"step_weights": step_weights}
        val_kwargs = train_kwargs.copy()

        return train_kwargs, val_kwargs
