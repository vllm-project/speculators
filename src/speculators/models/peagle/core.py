"""P-EAGLE draft model implementation with parallel multi-token prediction."""

from typing import ClassVar

import torch
from torch.nn.attention.flex_attention import create_block_mask, create_mask
from transformers import PretrainedConfig

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import LossConfig, resolve_loss_config
from speculators.model import SpeculatorModel
from speculators.models.attention import create_float_mask
from speculators.models.eagle3.core import Eagle3DraftModel
from speculators.models.peagle.attention import (
    create_peagle_block_mask,
    create_peagle_float_mask,
    create_peagle_mask,
    create_peagle_mask_mod,
)
from speculators.models.peagle.config import PEagleSpeculatorConfig
from speculators.models.peagle.data import generate_cod_sample_indices
from speculators.models.peagle.metrics import compute_metrics
from speculators.models.utils import conditional_torch_compile, resolve_target_layer_ids
from speculators.proposals.greedy import GreedyTokenProposalConfig


def _build_peagle_attn_mask(
    create_mask_fn,
    anchor_pos: torch.Tensor,
    depth: torch.Tensor,
    document_ids: torch.Tensor,
    device: torch.device,
    sliding_window: int | None = None,
):
    if not torch.compiler.is_compiling():
        if create_mask_fn is create_block_mask:
            return create_peagle_block_mask(
                anchor_pos=anchor_pos,
                depth=depth,
                document_ids=document_ids,
                sliding_window=sliding_window,
            )
        if create_mask_fn is create_mask:
            return create_peagle_mask(
                anchor_pos=anchor_pos,
                depth=depth,
                document_ids=document_ids,
                sliding_window=sliding_window,
            )
        if create_mask_fn is create_float_mask:
            return create_peagle_float_mask(
                anchor_pos=anchor_pos,
                depth=depth,
                document_ids=document_ids,
                sliding_window=sliding_window,
            )
    mask_mod = create_peagle_mask_mod(
        anchor_pos=anchor_pos,
        depth=depth,
        document_ids=document_ids,
        sliding_window=sliding_window,
    )
    total_sampled = anchor_pos.shape[0]
    return create_mask_fn(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=total_sampled,
        KV_LEN=total_sampled,
        device=device,
    )


@SpeculatorModel.register("peagle")
class PEagleDraftModel(Eagle3DraftModel):
    """
    P-EAGLE (Parallel EAGLE) draft model for speculative decoding.

    P-EAGLE extends EAGLE-3 with parallel multi-token prediction using
    Conditional-On-Distribution (COD) sampling for memory-efficient training.
    """

    config_class: ClassVar[type[PEagleSpeculatorConfig]] = PEagleSpeculatorConfig  # type: ignore[misc]
    supports_gradient_checkpointing = True  # noqa: D003  # Llama/Qwen3 DecoderLayer inherits GradientCheckpointingLayer
    _keys_to_ignore_on_load_missing: ClassVar[list[str]] = [  # type: ignore[misc]
        *Eagle3DraftModel._keys_to_ignore_on_load_missing,  # noqa: SLF001
        "mask_hidden",
    ]

    def __init__(
        self,
        config: PEagleSpeculatorConfig,
    ):
        super().__init__(config=config)

        self.mask_token_id = config.mask_token_id

        # Learnable mask_hidden parameter for padding unsampled positions
        num_aux = (
            len(self.config.eagle_aux_hidden_state_layer_ids)
            if self.config.eagle_aux_hidden_state_layer_ids
            else 3
        )
        self.mask_hidden = torch.nn.Parameter(
            torch.randn(1, 1, num_aux * self.hidden_size)
        )

    @conditional_torch_compile
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        document_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        verifier_last_hidden_states: torch.Tensor | None = None,
        loss_config: LossConfig | None = None,
        max_anchors: int | None = None,
        num_depths: int = 8,
        down_sample_ratio: float = 0.7,
        down_sample_ratio_min: float = 0.2,
        **kwargs,
    ):
        """
        Forward pass for P-EAGLE model training with parallel group prediction.

        Args:
            hidden_states: Verifier hidden states [1, seq_len, 3*hidden_size]
            input_ids: Input token IDs [1, seq_len]
            document_ids: Document IDs [1, seq_len], maps positions to doc index, pad -1
            position_ids: Position IDs [1, seq_len] (optional)
            loss_mask: Loss mask for which tokens to compute loss on
                [1, seq_len]
            verifier_last_hidden_states: Verifier final hidden states for
                targets [1, seq_len, hidden_size]

        Returns:
            Tuple of (draft_tokens, loss, metrics)
        """
        if verifier_last_hidden_states is None:
            raise ValueError("verifier_last_hidden_states required for training")

        device = hidden_states.device
        seq_length = input_ids.shape[1]

        if loss_mask is None:
            loss_mask = torch.ones_like(input_ids, dtype=torch.float32)

        # Generate COD sampling indices
        anchor_pos, depth = generate_cod_sample_indices(
            seq_length=seq_length,
            loss_mask=loss_mask,
            num_depths=num_depths,
            down_sample_ratio=down_sample_ratio,
            down_sample_ratio_min=down_sample_ratio_min,
            max_anchors=max_anchors,
        )

        orig_positions = anchor_pos + depth
        is_depth_0 = depth == 0  # [total_sampled]

        if self.mask_token_id is None:
            raise ValueError("mask_token_id required for P-EAGLE training")

        # Build sampled input_ids: real tokens for depth 0, mask for others
        sampled_ids = torch.where(
            is_depth_0,
            input_ids[0, orig_positions],
            self.mask_token_id,
        ).unsqueeze(0)  # [1, total_sampled]
        inputs_embeds = self.embed_tokens(sampled_ids).to(
            hidden_states.dtype
        )  # [1, total_sampled, hidden_size]

        # Build sampled hidden states: real for depth 0, mask_hidden for others
        mask_hidden = self.mask_hidden.to(device=device, dtype=hidden_states.dtype)
        sampled_hidden = torch.where(
            is_depth_0.unsqueeze(-1),
            hidden_states[0, orig_positions],
            mask_hidden.squeeze(0).expand(orig_positions.shape[0], -1),
        ).unsqueeze(0)  # [1, total_sampled, 3*hidden_size]

        # Project concatenated hidden states (3*hidden_size) -> hidden_size
        if self.input_norm is not None:
            sampled_hidden = self.input_norm(sampled_hidden)
        if self.fc_norm is not None:
            chunks = sampled_hidden.chunk(len(self.fc_norm), dim=-1)
            sampled_hidden = torch.cat(
                [norm(chunk) for norm, chunk in zip(self.fc_norm, chunks, strict=True)],
                dim=-1,
            )
        sampled_hidden = self.fc(sampled_hidden)  # [1, total_sampled, hidden_size]

        layer_input = torch.cat(
            [inputs_embeds, sampled_hidden], dim=-1
        )  # [1, total_sampled, 2*hidden_size]

        position_ids = orig_positions.unsqueeze(0)  # [1, total_sampled]

        position_embeddings = self.rotary_emb(layer_input, position_ids)

        doc_ids_1d = document_ids.squeeze(0).to(device)

        full_attn_mask = (
            _build_peagle_attn_mask(
                self._create_mask_fn,
                anchor_pos,
                depth,
                doc_ids_1d,
                device,
            )
            if self.uses_full_attn
            else None
        )
        sliding_window_attn_mask = (
            _build_peagle_attn_mask(
                self._create_mask_fn,
                anchor_pos,
                depth,
                doc_ids_1d,
                device,
                self.sliding_window,
            )
            if self.uses_sliding_window_attn
            else None
        )

        hidden_states = layer_input
        for layer_idx, layer in enumerate(self.layers):
            layer_mask = (
                sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask
            )
            hidden_states = layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        logits = self.lm_head(
            self.norm(hidden_states)
        )  # [1, total_sampled, vocab_size]

        with torch.no_grad():
            targets = self.verifier_lm_head(
                self.verifier_norm(verifier_last_hidden_states)
            )

        targets = targets[:, orig_positions, :]  # [1, total_sampled, vocab_size]

        loss, metrics = compute_metrics(
            logits=logits,
            targets=targets,
            loss_mask=loss_mask,
            anchor_pos=anchor_pos,
            depth=depth,
            num_depths=num_depths,
            loss_config=loss_config,
        )

        return None, loss, metrics

    @classmethod
    def from_training_args(
        cls,
        verifier_config: PretrainedConfig,
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "PEagleDraftModel":
        """
        Create P-EAGLE model from training arguments.

        Args:
            verifier_config: Verifier model configuration
            **kwargs: Training arguments with P-EAGLE-specific params
                - draft_vocab_size: Size of draft vocabulary
                - norm_before_residual: Whether to normalize before residual
                - mask_token_id: Mask token ID
                - t2d: Target-to-draft vocabulary mapping
                - d2t: Draft-to-target vocabulary mapping
                - verifier_name_or_path: Path to verifier model

        Returns:
            Initialized PEagleDraftModel
        """
        # Resolve target layer IDs if not provided
        target_layer_ids = resolve_target_layer_ids(
            kwargs.get("target_layer_ids"),
            kwargs["verifier_name_or_path"],
            trust_remote_code=kwargs.get("trust_remote_code", False),
        )

        verifier_config._attn_implementation = kwargs.get(  # noqa: SLF001
            "draft_attn_impl", "simple_flex_attention"
        )

        config = PEagleSpeculatorConfig(
            transformer_layer_config=verifier_config,
            draft_vocab_size=kwargs["draft_vocab_size"],
            norm_before_residual=kwargs.get("norm_before_residual", False),
            norm_before_fc=kwargs.get("norm_before_fc", False),
            fc_norm=kwargs.get("fc_norm", False),
            norm_output=kwargs.get("norm_output", False),
            eagle_aux_hidden_state_layer_ids=target_layer_ids,
            mask_token_id=kwargs.get("mask_token_id"),
            speculators_config=SpeculatorsConfig(
                algorithm="peagle",
                proposal_methods=[
                    GreedyTokenProposalConfig(
                        speculative_tokens=kwargs.get("num_depths", 8),
                    )
                ],
                default_proposal_method="greedy",
                verifier=VerifierConfig.from_pretrained(
                    kwargs["verifier_name_or_path"]
                ),
            ),
        )

        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """
        Get training and validation kwargs for P-EAGLE.

        Args:
            **kwargs: Training arguments

        Returns:
            Tuple of (train_call_kwargs, val_call_kwargs)
        """
        loss_config = resolve_loss_config(
            kwargs["loss_fn"], kwargs.get("loss_implementation", "fused")
        )
        max_anchors = kwargs.get("max_anchors")
        num_depths = kwargs.get("num_depths", 8)
        down_sample_ratio = kwargs.get("down_sample_ratio", 0.7)
        down_sample_ratio_min = kwargs.get("down_sample_ratio_min", 0.2)
        shared = {
            "loss_config": loss_config,
            "max_anchors": max_anchors,
            "num_depths": num_depths,
            "down_sample_ratio": down_sample_ratio,
            "down_sample_ratio_min": down_sample_ratio_min,
        }
        return dict(shared), dict(shared)
