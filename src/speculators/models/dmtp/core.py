import logging
from typing import ClassVar

import torch
from torch import nn
from transformers import PretrainedConfig
from transformers.masking_utils import create_causal_mask

from speculators.losses import LossConfig
from speculators.model import SpeculatorModel
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dmtp.config import DMTPSpeculatorConfig
from speculators.models.dmtp.metrics import compute_metrics
from speculators.models.dmtp.model_definitions import MTPTokenFusion
from speculators.models.mtp.core import _prepare_mtp_position_ids
from speculators.models.mtp.model_definitions import (
    mtp_model_classes,
    resolve_model_type,
)
from speculators.models.utils import (
    conditional_torch_compile,
    flatten_rope_parameters,
    get_verifier_config,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DMTPDraftModel",
    "MTPFirstTokenMixin",
]

_MIN_BLOCK_SIZE = 2  # anchor slot + T1 slot


class MTPFirstTokenMixin:
    """D-MTP's frozen-MTP first-token path, reusable over any DFlash backbone.

    Adds a frozen MTP block (built from the verifier's architecture, weights
    extracted from its native ``mtp.*`` keys) plus the token/hidden fusion
    module, and overrides ``_build_noise_embedding`` so block slot 1 carries
    ``fusion(e_T1, h_MTP)`` in the two-anchor layout ``[A, T1, MASK x (B-2)]``.
    Concrete classes call :meth:`_validate_dmtp_config` before ``__init__``
    and :meth:`_init_mtp_first_token` after the backbone is built. DMTP pairs
    it with the plain DFlash backbone; DMTP2 with the DFlash2 backbone.
    """

    # Provided by the DFlash backbone
    config: DMTPSpeculatorConfig
    block_size: int
    embed_tokens: nn.Module

    # Official SpecForge anchor validity: the anchor's T1 and T2 must both be
    # supervised so every sampled block has a real fused T1 and at least one
    # trained slot, and the anchor must sit at index >= 1 so the T1-predicting
    # MTP hidden at ``anchor - 1`` never clamps to a misaligned row 0.
    _anchor_min_followups_supervised = 2
    _anchor_min_position = 1

    @staticmethod
    def _validate_dmtp_config(config: DMTPSpeculatorConfig) -> None:
        if config.block_size < _MIN_BLOCK_SIZE:
            raise ValueError(
                f"D-MTP requires block_size >= {_MIN_BLOCK_SIZE} (anchor + T1), "
                f"got {config.block_size}."
            )
        if config.sample_from_anchor:
            raise ValueError(
                "D-MTP uses the [anchor, T1, masks] block layout and does not "
                "support sample_from_anchor=True."
            )
        mtp_tc = config.mtp_transformer_config
        draft_hidden = config.transformer_layer_config.hidden_size
        if mtp_tc.hidden_size != draft_hidden:
            raise ValueError(
                "mtp_transformer_config.hidden_size "
                f"({mtp_tc.hidden_size}) must match the draft hidden size "
                f"({draft_hidden})."
            )

    def _init_mtp_first_token(self, config: DMTPSpeculatorConfig) -> None:
        mtp_tc = config.mtp_transformer_config
        # eager OOMs on long sequences for the full-attention MTP block (#886).
        if mtp_tc._attn_implementation is None:  # noqa: SLF001
            mtp_tc._attn_implementation = "sdpa"  # noqa: SLF001
        model_definitions = mtp_model_classes[resolve_model_type(mtp_tc.model_type)]
        # Named mtp_layers so MTPConverter's remapped keys (mtp_layers.0.*)
        # load directly. Unlike DFlash's verifier-owned weights these are
        # saved with the checkpoint, mirroring MTPDraftModel.
        self.mtp_layers = nn.ModuleList(
            [model_definitions.first_layer_class(mtp_tc, layer_idx=0)]
        )
        self.mtp_rotary_emb = model_definitions.rotary_emb_class(
            flatten_rope_parameters(mtp_tc)
        )
        self._apply_mtp_grad_policy()
        # Anchor-aligned MTP hidden cached by _build_noise_embedding for the
        # T1 head during joint training (v1.5); consumed once per forward.
        self._mtp_anchor_hidden: torch.Tensor | None = None
        self.fusion = self._make_t1_fusion(config)

    def _make_t1_fusion(self, config: DMTPSpeculatorConfig) -> nn.Module:
        return MTPTokenFusion(
            hidden_size=config.transformer_layer_config.hidden_size,
            rms_norm_eps=config.transformer_layer_config.rms_norm_eps,
        )

    def _apply_mtp_grad_policy(self) -> None:
        """Freeze the MTP block unless v1.5 joint training is enabled."""
        self.mtp_layers.requires_grad_(bool(self.config.train_mtp))

    def load_verifier_weights(self):
        """Reload verifier-owned weights, then re-apply the MTP grad policy.

        ``from_pretrained`` resets ``requires_grad`` on all parameters; the
        base DFlash hook re-freezes the verifier-owned heads and this override
        restores the frozen-vs-joint MTP state afterwards.
        """
        super().load_verifier_weights()
        self._apply_mtp_grad_policy()

    @classmethod
    def _resolve_mtp_transformer_config(cls, kwargs: dict) -> PretrainedConfig:
        """The verifier's decoder config, which the frozen MTP block is built from."""
        return get_verifier_config(
            kwargs["verifier_name_or_path"],
            trust_remote_code=kwargs.get("trust_remote_code", False),
        )

    @staticmethod
    def _load_frozen_mtp_weights(model, verifier_name_or_path: str) -> None:
        """Extract the verifier's native mtp.* weights into the MTP block."""
        from speculators.convert.mtp.converter import MTPConverter  # noqa: PLC0415

        mtp_state_dict = MTPConverter().convert_to_state_dict(verifier_name_or_path)
        _, unexpected = model.load_state_dict(mtp_state_dict, strict=False)
        if unexpected:
            raise ValueError(
                f"Verifier MTP weights contain unexpected keys: {unexpected}"
            )
        loaded = set(mtp_state_dict)
        not_loaded = [
            name
            for name, _ in model.mtp_layers.named_parameters(prefix="mtp_layers")
            if name not in loaded
        ]
        if not_loaded:
            raise ValueError(f"Verifier MTP weights are missing keys for: {not_loaded}")
        model._apply_mtp_grad_policy()  # noqa: SLF001

    def _compute_mtp_hidden(
        self,
        input_ids: torch.Tensor,  # [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # [1, total_seq_len, hidden]
        position_ids: torch.Tensor,  # [1, total_seq_len]
        anchor_positions: torch.Tensor,  # [num_anchors]
    ) -> torch.Tensor:
        """The MTP hidden that predicted each anchor's T1.

        One causal MTP pass over the packed sequence: output index ``t``
        (from verifier hidden ``h_t`` and the embedding of ``x_{t+1}``)
        predicts ``x_{t+2}``. T1 of anchor ``p`` is ``x_{p+1}``, so its
        predicting hidden sits at index ``p - 1``. Runs without grad in the
        frozen-MTP mode; with ``train_mtp`` the pass is differentiable so the
        T1 LogTV term can update the MTP block (v1.5 joint training).
        """
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and bool(self.config.train_mtp)
        ):
            total_seq_len = input_ids.shape[1]
            valid_len = total_seq_len - 1
            mtp_config = self.config.mtp_transformer_config
            hidden = verifier_last_hidden_states[:, :valid_len]
            embeds = self.embed_tokens(input_ids[:, 1 : 1 + valid_len])
            step_pos_ids, rotary_pos_ids = _prepare_mtp_position_ids(
                position_ids, valid_len, mtp_config.model_type
            )
            causal_mask = create_causal_mask(
                config=mtp_config,
                inputs_embeds=hidden,
                attention_mask=None,
                past_key_values=None,
                position_ids=step_pos_ids,
            )
            position_embeddings = self.mtp_rotary_emb(hidden, rotary_pos_ids)
            mtp_output = self.mtp_layers[0](
                hidden_states=hidden,
                token_embeddings=embeds,
                attention_mask=causal_mask,
                position_ids=step_pos_ids,
                position_embeddings=position_embeddings,
            )  # shape: [1, valid_len, hidden]
            predictor_indices = (anchor_positions - 1).clamp(min=0, max=valid_len - 1)
            return mtp_output[:, predictor_indices]  # shape: [1, num_anchors, hidden]

    def _build_noise_embedding(
        self,
        mask_token_ids: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        verifier_last_hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Place T1 in slot 1 of each block and fuse it with its MTP hidden."""
        total_seq_len = input_ids.shape[1]
        # Ground-truth T1 (teacher forcing), the token right after the anchor.
        t1_positions = (anchor_positions + 1).clamp(max=total_seq_len - 1)
        mask_token_ids = mask_token_ids.clone()
        mask_token_ids[:, 1 :: self.block_size] = input_ids[:, t1_positions]
        noise_embedding = self.embed_tokens(mask_token_ids)
        mtp_hidden = self._compute_mtp_hidden(
            input_ids, verifier_last_hidden_states, position_ids, anchor_positions
        )
        # Keep the differentiable anchor hidden around for the T1 head during
        # joint training; the fusion branch below detaches its own copy.
        self._mtp_anchor_hidden = mtp_hidden if self.config.train_mtp else None
        t1_embeddings = noise_embedding[:, 1 :: self.block_size]
        fused = self.fusion(t1_embeddings, mtp_hidden.to(t1_embeddings.dtype))
        # Out-of-place write: an in-place slice assignment would fail when the
        # frozen embedding output is a leaf that HF's input-require-grads hook
        # (installed by gradient_checkpointing_enable) flips to requires_grad.
        slot_indices = torch.arange(
            1,
            noise_embedding.shape[1],
            self.block_size,
            device=noise_embedding.device,
        )
        return noise_embedding.index_copy(
            1, slot_indices, fused.to(noise_embedding.dtype)
        )

    def _backbone_forward(
        self,
        hidden_states,
        input_ids,
        loss_mask,
        verifier_last_hidden_states,
        document_ids,
        position_ids,
        max_anchors,
        use_token_labels=False,
        **kwargs,
    ):
        inputs, layout = self.prepare_backbone_inputs(
            hidden_states,
            input_ids,
            loss_mask,
            document_ids,
            position_ids,
            max_anchors,
            verifier_last_hidden_states=verifier_last_hidden_states,
        )
        hidden = self.backbone(*inputs, **kwargs)
        targets = (
            input_ids[:, layout.block_positions]
            if use_token_labels
            else self._build_targets(
                verifier_last_hidden_states, layout.block_positions
            )
        )
        return hidden, self.lm_head(hidden), targets, layout.loss_mask, layout

    def _t1_outputs(
        self,
        targets: torch.Tensor,  # [1, num_anchors*block_size, draft_vocab_size]
        aligned_loss_mask: torch.Tensor,  # [1, num_anchors*block_size]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """T1 logits/targets/mask for the v1.5 joint objective.

        The MTP block's post-norm hidden that predicted T1 goes through the
        frozen verifier LM head -- the same projection that produced the
        verifier ``targets`` -- so both distributions live in the draft vocab
        space. ``aligned_loss_mask`` must still carry the original slot-1
        values (call this before zeroing the T1 slot for the tail loss).
        """
        mtp_hidden = self._mtp_anchor_hidden
        self._mtp_anchor_hidden = None
        if mtp_hidden is None:
            raise RuntimeError(
                "No cached MTP anchor hidden; _t1_outputs requires a prior "
                "_build_noise_embedding call with config.train_mtp=True."
            )
        t1_logits = self.verifier_lm_head(
            mtp_hidden.to(self.verifier_lm_head.weight.dtype)
        )  # shape: [1, num_anchors, draft_vocab_size]
        t1_targets = targets[:, 1 :: self.block_size]
        t1_mask = aligned_loss_mask[:, 1 :: self.block_size]
        return t1_logits, t1_targets, t1_mask


@SpeculatorModel.register("dmtp")
class DMTPDraftModel(MTPFirstTokenMixin, DFlashDraftModel):
    """DFlash backbone whose block starts from a frozen-MTP-proposed token.

    Implements D-MTP (https://sylvan820.github.io/D-MTP/) with the two-anchor
    block layout ``[A, T1, MASK x (B-2)]``: slot 0 is the committed anchor
    (standard DFlash), slot 1 holds the ground-truth T1 token whose embedding
    is replaced by ``fusion(e_T1, h_MTP)`` -- h_MTP being the frozen MTP
    block's hidden state that *predicted* T1 -- and slots 2..B-1 are mask
    placeholders trained with the usual position-decayed objective. Slots 0
    and 1 receive no draft loss. The verifier, its MTP block, and the LM head
    stay frozen; only the DFlash layers and the fusion module train.
    """

    config_class: ClassVar[type[DMTPSpeculatorConfig]] = DMTPSpeculatorConfig  # type: ignore[misc,assignment]

    def __init__(self, config: DMTPSpeculatorConfig) -> None:
        self._validate_dmtp_config(config)
        super().__init__(config=config)
        self._init_mtp_first_token(config)

    @classmethod
    def from_training_args(
        cls,
        verifier_config: PretrainedConfig,
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "DMTPDraftModel":
        """Create a D-MTP model; the verifier must carry native mtp.* weights."""
        config = DMTPSpeculatorConfig(
            **cls._build_base_config_kwargs("dmtp", verifier_config, **kwargs),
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
        """DFlash runtime knobs plus the v1.5 T1-term weight."""
        train_kwargs, val_kwargs = DFlashDraftModel.get_trainer_kwargs(**kwargs)
        if train_kwargs.pop("fused_linear", False):
            raise ValueError("DMTP requires logits and does not support fused_linear")
        val_kwargs.pop("fused_linear", None)
        t1_loss_alpha = kwargs.get("t1_loss_alpha", 1.0)
        train_kwargs["t1_loss_alpha"] = t1_loss_alpha
        val_kwargs["t1_loss_alpha"] = t1_loss_alpha
        return train_kwargs, val_kwargs

    @conditional_torch_compile
    def forward(
        self,
        hidden_states: torch.Tensor,  # shape: [1,total_seq_len,num_hidden*hidden_size]
        input_ids: torch.Tensor,  # shape: [1, total_seq_len]
        loss_mask: torch.Tensor,  # shape: [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # shape: [1, total_seq_len, hidden_size] # noqa: E501
        document_ids: torch.Tensor,  # shape: [1, total_seq_len]
        position_ids: torch.Tensor | None = None,  # shape: [1, total_seq_len]
        loss_config: LossConfig | None = None,
        gamma: float = 4.0,
        max_anchors: int = 512,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        t1_loss_alpha: float = 1.0,
        **kwargs,
    ):
        _, logits, targets, aligned_loss_mask, _ = self._backbone_forward(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            max_anchors=max_anchors,
            **kwargs,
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
        loss, metrics = compute_metrics(
            logits,
            targets,
            aligned_loss_mask,
            self.block_size,
            gamma=gamma,
            loss_config=loss_config,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            t1_logits=t1_logits,
            t1_targets=t1_targets,
            t1_mask=t1_mask,
            t1_loss_alpha=t1_loss_alpha,
        )
        return None, loss, metrics
