from typing import Any, ClassVar

import torch
from transformers import PretrainedConfig

from speculators.model import SpeculatorModel
from speculators.models.components import BackboneOutput, BlockLayout
from speculators.models.dflash.config import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dspine.backbone import DSpineBackbone
from speculators.models.dspine.config import DSpineSettings, DSpineSpeculatorConfig
from speculators.models.dspine.metrics import (
    DSpineTrainingOutput,
    compute_dspine_loss,
)
from speculators.models.dspine.model_definitions import (
    AdjacentCausalInjection,
    build_transfer_codebook,
)

__all__ = [
    "DSpineDraftModel",
]


@SpeculatorModel.register("dspine")
class DSpineDraftModel(DFlashDraftModel):
    """DFlash backbone with causal conditioning propagated through depth."""

    config_class: ClassVar[type[DSpineSpeculatorConfig]] = DSpineSpeculatorConfig  # type: ignore[misc,assignment]
    injection: AdjacentCausalInjection
    transfer_embeddings: torch.Tensor
    aux_outputs: ClassVar[tuple[str, ...]] = (
        "final_pre_injection",
        "layer_features",
        "block_tokens",
    )
    disable_ddp_buffer_broadcast: ClassVar[bool] = True

    def _make_backbone(self, config: DFlashSpeculatorConfig) -> DSpineBackbone:
        assert isinstance(config, DSpineSpeculatorConfig)  # noqa: S101
        return DSpineBackbone(
            config.transformer_layer_config,
            len(self.target_layer_ids),
            curriculum_layers=config.curriculum_layers,
        )

    def __init__(self, config: DSpineSpeculatorConfig) -> None:
        target_vocab_size = config.transformer_layer_config.vocab_size
        hidden_size = config.transformer_layer_config.hidden_size
        assert config.draft_vocab_size == target_vocab_size, (  # noqa: S101
            "DSpine requires the full verifier vocabulary."
        )
        assert config.curriculum_end_ratio >= config.curriculum_hold_ratio, (  # noqa: S101
            "curriculum_end_ratio must be >= curriculum_hold_ratio."
        )
        assert not config.sample_from_anchor, (  # noqa: S101
            "DSpine requires sample_from_anchor=False."
        )
        super().__init__(config=config)

        self.injection = AdjacentCausalInjection(
            hidden_size=hidden_size,
            transfer_dim=config.transfer_dim,
            message_dim=config.message_dim,
            num_layers=config.transformer_layer_config.num_hidden_layers,
            block_size=config.block_size,
            eps=config.transfer_space_eps,
        )
        # Register C(V * r)
        self.register_buffer(
            "transfer_embeddings",
            torch.full(
                (target_vocab_size, config.transfer_dim),
                torch.nan,
                dtype=self.lm_head.weight.dtype,
            ),
        )

    def load_verifier_weights(self) -> None:
        """Load verifier weights and derive the unified transfer space C."""
        super().load_verifier_weights()
        if self.transfer_embeddings.isnan().any():
            # Initialize the codebook and per-layer readouts.
            codebook, readout = build_transfer_codebook(
                self.lm_head.weight,
                self.config.transfer_dim,
                eps=self.config.transfer_space_eps,
            )
            self.transfer_embeddings.copy_(codebook)
            self.injection.initialize_readouts(readout)

    @classmethod
    def from_training_args(
        cls,
        verifier_config: PretrainedConfig,
        t2d: torch.Tensor | None = None,  # noqa: ARG003
        d2t: torch.Tensor | None = None,  # noqa: ARG003
        **kwargs,
    ) -> "DSpineDraftModel":
        """Create DSpine from the shared DFlash-family training arguments."""
        config = DSpineSpeculatorConfig(
            **cls._build_base_config_kwargs("dspine", verifier_config, **kwargs),
            **{
                name: kwargs[name]
                for name in DSpineSettings.model_fields
                if name in kwargs
            },
        )
        model = cls(config=config)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Return paper-specific loss and curriculum settings."""
        if kwargs.get("loss_implementation", "fused") == "fused_linear":
            raise ValueError(
                "loss_implementation='fused_linear' is only supported by DFlash; "
                "use 'fused' or 'eager' for this model"
            )
        shared = {
            "gamma": kwargs.get("dflash_decay_gamma", 4.0),
            "max_anchors": kwargs.get("max_anchors", 512),
        }
        return dict(shared), dict(shared)

    def _curriculum_probability(
        self, global_step: int, total_training_steps: int
    ) -> float:
        """Compute the curriculum probability from training progress."""
        if not self.training or total_training_steps <= 0:
            return 0.0

        config = self.config
        progress = global_step / total_training_steps
        span = config.curriculum_end_ratio - config.curriculum_hold_ratio
        if span == 0:
            return config.curriculum_probability * (
                progress <= config.curriculum_hold_ratio
            )

        remaining = (config.curriculum_end_ratio - progress) / span
        return config.curriculum_probability * min(1.0, max(0.0, remaining))

    def _backbone_kwargs(self, layout: BlockLayout, input_ids: torch.Tensor, /) -> dict:
        return {
            "block_tokens": input_ids[0, layout.block_positions].view(
                -1, self.block_size
            ),
            "injection": self.injection,
            "transfer_embeddings": self.transfer_embeddings,
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        verifier_last_hidden_states: torch.Tensor,
        document_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        gamma: float = 4.0,
        max_anchors: int = 512,
        global_step: int = 0,
        total_training_steps: int = 1,
        fused_linear: bool = False,
        **kwargs,
    ) -> tuple[None, torch.Tensor, dict[str, Any]]:
        if fused_linear:
            raise ValueError(
                "loss_implementation='fused_linear' is only supported by DFlash; "
                "use 'fused' or 'eager' for this model"
            )
        return super().forward(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            gamma=gamma,
            max_anchors=max_anchors,
            curriculum_probability=self._curriculum_probability(
                global_step, total_training_steps
            ),
            loss_kwargs={"global_step": global_step},
            **kwargs,
        )

    def apply_training_correction(
        self,
        output: BackboneOutput,
        unary_logits,
        _targets,
        _layout,
        _input_ids,
        _document_ids,
        **_kwargs,
    ) -> DSpineTrainingOutput:
        block_tokens = output.aux["block_tokens"]

        candidate_ids = unary_logits.topk(self.config.transition_top_k, dim=-1).indices

        refined_candidate_logits = self.injection.refine_candidates(
            unary_logits,
            candidate_ids,
            output.aux["final_pre_injection"],
            block_tokens,
            transfer_embeddings=self.transfer_embeddings,
            norm=self.backbone.norm,
            lm_head=self.lm_head,
        )

        target_ids = block_tokens.reshape(1, -1)
        target_features = self.injection.token_features(
            self.transfer_embeddings, target_ids
        )
        return DSpineTrainingOutput(
            refined_candidate_logits,
            candidate_ids,
            target_ids,
            output.aux["layer_features"],
            target_features,
        )

    def compute_loss_and_metrics(
        self,
        logits,
        targets,
        layout: BlockLayout,
        correction: DSpineTrainingOutput,
        *,
        gamma: float,
        global_step: int = 0,
        **_kwargs,
    ):
        return compute_dspine_loss(
            unary_logits=logits,
            refined_candidate_logits=correction.refined_candidate_logits,
            candidate_ids=correction.candidate_ids,
            targets=targets,
            target_ids=correction.target_ids,
            layer_features=correction.layer_features,
            target_features=correction.target_features,
            loss_mask=layout.loss_mask,
            block_size=self.block_size,
            gamma=gamma,
            alpha=self.config.distribution_loss_alpha,
            embedding_beta=self.config.embedding_loss_beta,
            embedding_warmup_steps=self.config.embedding_loss_warmup_steps,
            global_step=global_step,
            transition_min_target_mass=self.config.transition_min_target_mass,
        )
