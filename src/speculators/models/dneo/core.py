import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from transformers import PretrainedConfig

from speculators.losses import LossConfig
from speculators.model import SpeculatorModel
from speculators.models.components import BackboneInputs, BlockLayout
from speculators.models.dflash.config import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.utils import select_anchors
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


@dataclass
class _RejectionMemory:
    """One forward's rejection memory (see ``DNeoDraftModel.forward``)."""

    hidden_states: torch.Tensor  # [1, M, num_layers * hidden]
    positions: torch.Tensor  # [1, M] RoPE positions
    anchors: torch.Tensor  # [M] packed index of the anchor whose block reads it
    blocks: torch.Tensor | None = None  # [M] that block's index, -1: not drafted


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

    Rejection memory: given the verifier's features at the previous round's
    rejected positions (``memory_*`` inputs), the blocks anchored where those
    rounds left off also attend to them, K/V only (``rejection_memory``).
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
        self._memory: _RejectionMemory | None = None
        # anchors drafted first (simulated speculative rounds), and how many of
        # the memory's and these anchors the last mask kept (its first blocks)
        self._forced_anchors: torch.Tensor | None = None
        self._kept_anchors = 0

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
        ids = kwargs.get("target_layer_ids")
        if ids is not None and list(ids) != sorted(ids):
            # the server returns features in layer order; the encoder's frozen
            # norm gains follow these ids
            raise ValueError(f"DNeo needs sorted target layer ids, got {list(ids)}")
        if ids is None:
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

    def prepare_backbone_inputs(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        document_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        max_anchors: int = 512,
    ) -> tuple[BackboneInputs, BlockLayout]:
        """DFlash's inputs, with the rejection memory's rows after the context's:
        ``[context | memory | anchor slots]``, encoded like the context."""
        inputs, layout = super().prepare_backbone_inputs(
            hidden_states, input_ids, loss_mask, document_ids, position_ids, max_anchors
        )
        memory = self._memory_hidden_states()
        if memory is None:
            return inputs, layout
        total_seq_len = hidden_states.shape[1]
        positions = inputs.position_ids
        memory_positions = self._memory_positions().to(positions)  # type: ignore[union-attr]
        return inputs._replace(
            target_hidden=torch.cat([hidden_states, memory.to(hidden_states)], 1),
            position_ids=torch.cat(
                [
                    positions[:, :total_seq_len],
                    memory_positions,
                    positions[:, total_seq_len:],
                ],
                dim=1,
            ),
        ), layout

    @torch.compiler.disable
    def _memory_hidden_states(self) -> torch.Tensor | None:
        return None if self._memory is None else self._memory.hidden_states

    @torch.compiler.disable
    def _memory_positions(self) -> torch.Tensor | None:
        return None if self._memory is None else self._memory.positions

    @torch.compiler.disable
    def _build_attention_mask(self, loss_mask, max_anchors, document_ids, device):
        """Anchor only where the drafter has context: with prefix-only attention a
        document's first token has no earlier position to attend to. The memory's
        anchors come first, then any forced anchors (``_forced_anchors``)."""
        if self.config.prefix_only_attention:
            docs = document_ids.to(loss_mask.device)
            has_context = torch.zeros_like(loss_mask, dtype=torch.bool)
            has_context[:, 1:] = (docs[:, 1:] == docs[:, :-1]) & (docs[:, 1:] != -1)
            loss_mask = loss_mask * has_context.to(loss_mask.dtype)
        memory, forced = self._memory, self._forced_anchors
        if memory is None and forced is None:
            return super()._build_attention_mask(
                loss_mask, max_anchors, document_ids, device
            )
        total_seq_len = loss_mask.shape[1]
        first = [] if memory is None else [memory.anchors.to(loss_mask.device)]
        if forced is not None:
            first.append(forced.to(loss_mask.device))
        anchors = torch.unique(torch.cat(first))
        trainable = loss_mask[0].bool().clone()
        trainable[-self.block_size :] = False  # as select_anchors
        anchors = anchors[(anchors >= 0) & (anchors < total_seq_len)]
        anchors = anchors[trainable[anchors]][:max_anchors]
        self._kept_anchors = anchors.numel()
        rest_mask = loss_mask.clone()
        rest_mask[0, anchors] = 0
        rest, rest_valid = select_anchors(
            rest_mask, max_anchors - anchors.numel(), self.block_size
        )
        anchor_positions = torch.cat([anchors, rest])
        anchor_valid = torch.cat(
            [torch.ones_like(anchors, dtype=torch.bool), rest_valid]
        )
        if memory is not None:
            block_of = torch.full(
                (total_seq_len,), -1, dtype=torch.long, device=loss_mask.device
            )
            block_of[anchors] = torch.arange(anchors.numel(), device=loss_mask.device)
            mem_anchors = memory.anchors.to(loss_mask.device)
            memory.blocks = block_of[mem_anchors.clamp(0, total_seq_len - 1)]
            memory.blocks[(mem_anchors < 0) | (mem_anchors >= total_seq_len)] = -1
        masks = []
        for use, window in (
            (self.uses_full_attn, None),
            (self.uses_sliding_window_attn, self.sliding_window),
        ):
            masks.append(
                self._create_attention_mask(
                    document_ids=document_ids,
                    total_seq_len=total_seq_len,
                    anchor_positions=anchor_positions,
                    device=device,
                    sliding_window=window,
                )
                if use
                else None
            )
        return masks[0], masks[1], anchor_positions, anchor_valid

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
            memory_blocks=None if self._memory is None else self._memory.blocks,
        )
        return self._create_mask_fn(
            mask_mod, B=None, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # [1, total_seq_len, num_hidden*hidden_size]
        input_ids: torch.Tensor,  # [1, total_seq_len]
        loss_mask: torch.Tensor,  # [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # [1, total_seq_len, hidden_size]
        document_ids: torch.Tensor,  # [1, total_seq_len]
        position_ids: torch.Tensor | None = None,  # [1, total_seq_len]
        loss_config: LossConfig | None = None,
        gamma: float = 4.0,
        max_anchors: int = 512,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        memory_hidden_states: torch.Tensor | None = None,  # [1, M, num_hidden*H]
        memory_positions: torch.Tensor | None = None,  # [1, M]
        memory_anchors: torch.Tensor | None = None,  # [M] or [1, M]
        **kwargs,
    ):
        """``memory_*`` (optional): rejection memory rows. Row ``m`` holds the
        verifier's features at a rejected position (RoPE position
        ``memory_positions[m]``) for the block anchored at packed index
        ``memory_anchors[m]`` (-1: padding, read by no block): those anchors are
        drafted first, and their blocks attend to their rows."""
        self._memory = None
        if memory_hidden_states is not None and memory_hidden_states.shape[1]:
            if not self.config.prefix_only_attention:
                raise ValueError("DNeo's rejection memory needs prefix-only attention")
            if memory_positions is None or memory_anchors is None:
                raise ValueError(
                    "memory_hidden_states needs memory_positions and memory_anchors"
                )
            self._memory = _RejectionMemory(
                memory_hidden_states,
                memory_positions.view(1, -1),
                memory_anchors.view(-1),
            )
        try:
            return super().forward(
                hidden_states,
                input_ids,
                loss_mask,
                verifier_last_hidden_states,
                document_ids,
                position_ids,
                loss_config=loss_config,
                gamma=gamma,
                max_anchors=max_anchors,
                per_position_loss_weight=per_position_loss_weight,
                dpace_alpha=dpace_alpha,
                **kwargs,
            )
        finally:
            self._memory = None

    def apply_training_correction(
        self, hidden, logits, _targets, layout, input_ids, _document_ids, **_kwargs
    ):
        """The causal head's corrected logits, teacher-forced on the block's
        ground-truth previous tokens."""
        if self.causal_head is None:
            return logits
        num_blocks = layout.anchor_positions.numel()
        return self.causal_head(
            layout.predecessor_ids(input_ids),
            hidden.view(num_blocks, self.block_size, -1),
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

    @torch.no_grad()
    def greedy_drafts(
        self,
        hidden_states: torch.Tensor,  # [1, total_seq_len, num_hidden*hidden_size]
        input_ids: torch.Tensor,  # [1, total_seq_len]
        loss_mask: torch.Tensor,  # [1, total_seq_len]
        document_ids: torch.Tensor,  # [1, total_seq_len]
        anchors: torch.Tensor,  # [A] positions (sorted, unique)
        position_ids: torch.Tensor | None = None,
        chunk: int = 2048,
        select: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """What serving drafts at each anchor: the block's greedy draft tokens
        ``[A, block_size - 1]`` (target vocabulary) for positions ``anchor + 1 ..``,
        the causal head applied left to right on its own drafts, as vLLM's
        sequential sampling does. Returns ``(anchors drafted, drafts)``: anchors
        without a full block of context are left out.

        While the drafts equal the sequence's next tokens, the head's previous
        token is the sequence's own, so each anchor's drafts are first computed
        only up to the first that differs (``accepted`` = the count before it).
        ``select(anchors, accepted)`` then names the anchors whose drafts are
        completed (default: all); the others hold -1 past that first draft."""
        if self.config.sample_from_anchor:
            raise NotImplementedError("greedy drafts assume slot 0 is the anchor")
        b = self.block_size
        drafted, hiddens, tokens = [], [], []
        device = input_ids.device.type
        # under the trainer's autocast: keep this no-grad pass's weight casts out
        # of the autocast cache, which the training forward would reuse
        with torch.autocast(
            device,
            dtype=torch.get_autocast_dtype(device),
            enabled=torch.is_autocast_enabled(device),
            cache_enabled=False,
        ):
            try:
                for start in range(0, anchors.numel(), chunk):
                    part = anchors[start : start + chunk]
                    self._forced_anchors = part
                    inputs, layout = self.prepare_backbone_inputs(
                        hidden_states,
                        input_ids,
                        loss_mask,
                        document_ids,
                        position_ids,
                        # a fixed size, filled with filler anchors (dropped below):
                        # static shapes, and never FlexAttention's decode path,
                        # whose tiles do not fit a short query
                        max_anchors=chunk,
                    )
                    hidden = self.backbone(*inputs)
                    block_indices = layout.block_positions
                    at = block_indices.view(-1, b)[:, 0]
                    # the requested anchors the mask kept come first; the rest are
                    # filler or padding blocks (padding repeats anchor 0)
                    valid = (
                        torch.arange(at.numel(), device=at.device) < self._kept_anchors
                    )
                    drafted.append(at[valid])
                    hiddens.append(hidden.view(-1, b, hidden.shape[-1])[valid])
                    tokens.append(input_ids[0, block_indices].view(-1, b)[valid])
            finally:
                self._forced_anchors = None
            if not drafted:
                return anchors.new_empty(0), anchors.new_empty(0, b - 1)
            at, hidden, seq = torch.cat(drafted), torch.cat(hiddens), torch.cat(tokens)
            drafts = torch.full(
                (at.numel(), b - 1), -1, dtype=torch.long, device=at.device
            )
            # up to the first draft that differs from the sequence: previous tokens are
            # the sequence's (slot 0 is the anchor), only rows still matching
            rows = torch.arange(at.numel(), device=at.device)
            accepted = torch.zeros_like(rows)
            for k in range(1, b):
                token = self._draft_step(hidden[rows, k], seq[rows, k - 1], k)
                drafts[rows, k - 1] = token
                match = token == seq[rows, k]
                accepted[rows[match]] += 1
                rows = rows[match]
                if not rows.numel():
                    break
            # the selected rows' remaining drafts, after their own (rejected) drafts
            keep = (
                torch.ones_like(at, dtype=torch.bool)
                if select is None
                else select(at, accepted)
            )
            rows = torch.nonzero(keep & (accepted < b - 1)).flatten()
            first = accepted[rows] + 1  # slot of each row's first rejected draft
            for k in range(2, b):
                live = rows[first < k]
                if live.numel():
                    drafts[live, k - 1] = self._draft_step(
                        hidden[live, k], drafts[live, k - 2], k
                    )
            return at, drafts

    def _draft_step(
        self, hidden: torch.Tensor, prev: torch.Tensor, slot: int
    ) -> torch.Tensor:
        """Greedy draft tokens (target vocabulary) at one block slot, the causal
        head applied in the order vLLM's ``dneo`` serves it: the base logits,
        scaled by ``a + b``, plus the ``W2`` correction."""
        weight = self.lm_head.weight
        logits = hidden.to(weight.dtype) @ weight.T
        head = self.causal_head
        if head is not None:
            latent = head.step_latent(prev, hidden, slot)
            w2 = head.markov_w2.weight
            correction = (latent.to(w2.dtype) @ w2.T).to(logits.dtype)
            a = head.markov_scale[slot].to(logits.dtype)
            b = head.context_scale[slot].to(logits.dtype)
            logits = (a + b) * logits + correction
        token = logits.argmax(-1)
        d2t = getattr(self, "d2t", None)
        if d2t is not None:  # draft vocabulary -> target ids
            token = token + d2t[token]
        return token
