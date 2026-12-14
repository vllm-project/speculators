import torch
from transformers import PretrainedConfig

from speculators.losses import LossConfig, resolve_loss_config
from speculators.model import SpeculatorModel
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.papaspec.backbone import PaPaSpecBackbone
from speculators.models.papaspec.config import PaPaSpecSpeculatorConfig

_LOOP_MAX_PROB = 0.5


@SpeculatorModel.register("papaspec")
class PaPaSpecDraftModel(DFlashDraftModel):
    """DFlash drafter with prefix/depth-causal conditioning and layer looping.

    The model is trained exactly like DFlash (D-PACE / block-diffusion targets)
    but conditions each layer on only the target latents that would already be
    available when drafting concurrently with verification.  At inference the
    middle layers can be applied several times to spend the hidden draft latency
    on a longer accepted prefix without adding parameters.
    """

    config_class = PaPaSpecSpeculatorConfig

    def _make_backbone(self, config: PaPaSpecSpeculatorConfig) -> PaPaSpecBackbone:
        return PaPaSpecBackbone(
            config.transformer_layer_config,
            len(self.target_layer_ids),
            num_loops=config.num_loops,
            loop_start_layer=config.loop_start_layer,
            loop_end_layer=config.loop_end_layer,
        )

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "PaPaSpecDraftModel":
        config = PaPaSpecSpeculatorConfig(
            **cls._build_base_config_kwargs("papaspec", verifier_config, **kwargs),
            num_loops=kwargs.get("num_loops", 3),
            loop_start_layer=kwargs.get("loop_start_layer"),
            loop_end_layer=kwargs.get("loop_end_layer"),
            randomize_loops=kwargs.get("randomize_loops", True),
            depth_causal_rho=kwargs.get("depth_causal_rho", 0.9),
        )
        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        train_kwargs, val_kwargs = DFlashDraftModel.get_trainer_kwargs(**kwargs)
        for call_kwargs in (train_kwargs, val_kwargs):
            call_kwargs["depth_causal_rho"] = kwargs.get("depth_causal_rho", 0.9)
            call_kwargs["num_loops"] = kwargs.get("num_loops")
        return train_kwargs, val_kwargs

    @torch.compiler.disable
    def _build_verification_mask(
        self,
        anchor_positions: torch.Tensor,
        loss_mask: torch.Tensor,
        document_ids: torch.Tensor,
        total_seq_len: int,
        rho: float,
    ) -> torch.Tensor:
        """Mark the last ``tau - 1`` tokens before each anchor as under verification.

        ``tau`` is sampled from the geometric acceptance-length prior used by
        the paper.  Tokens in this window are the ones the target is verifying
        while the drafter runs, so they receive depth-causal conditioning.
        """
        device = anchor_positions.device
        anchors = anchor_positions.to(dtype=torch.long).view(-1)
        valid = loss_mask[0, anchors] > 0
        steps = torch.arange(1, self.block_size + 1, device=device, dtype=torch.float)
        probs = (1.0 - rho) * rho ** (steps - 1)
        probs = probs / probs.sum()
        tau = torch.multinomial(probs, anchors.numel(), replacement=True) + 1

        positions = torch.arange(total_seq_len, device=device)
        lower = (anchors - tau + 1).clamp(min=0)
        upper = anchors - 1
        window = (positions.unsqueeze(0) >= lower.unsqueeze(1)) & (
            positions.unsqueeze(0) <= upper.unsqueeze(1)
        )
        same_doc = document_ids[0].unsqueeze(0) == document_ids[0, anchors].unsqueeze(1)
        window = window & same_doc & valid.unsqueeze(1)
        return window.any(dim=0)

    def _resolve_num_loops(self, num_loops: int | None) -> int:
        max_loops = max(1, self.config.num_loops)
        if num_loops is not None:
            return max(1, min(int(num_loops), max_loops))
        if self.training and self.config.randomize_loops and max_loops > 1:
            use_max = bool(torch.rand(1, device=self.device) < _LOOP_MAX_PROB)
            return max_loops if use_max else 1
        return max_loops

    def forward(
        self,
        # [1, total_seq_len, num_target_layers * hidden_size]
        hidden_states: torch.Tensor,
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
        depth_causal_rho: float = 0.9,
        num_loops: int | None = None,
        materialize_logits: bool = True,
        *,
        fused_linear: bool = False,
        correction_kwargs=None,
        loss_kwargs=None,
        **backbone_kwargs,
    ):
        inputs, layout = self.prepare_backbone_inputs(
            hidden_states, input_ids, loss_mask, document_ids, position_ids, max_anchors
        )
        verification_mask = self._build_verification_mask(
            layout.anchor_positions,
            loss_mask,
            document_ids,
            loss_mask.shape[1],
            depth_causal_rho,
        )
        hidden = self.backbone(
            *inputs,
            verification_mask=verification_mask,
            num_loops=self._resolve_num_loops(num_loops),
            **backbone_kwargs,
        )
        logits = (
            self.lm_head(hidden) if materialize_logits and not fused_linear else hidden
        )
        targets = self._build_targets(
            verifier_last_hidden_states, layout.block_positions
        )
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
            fused_linear=fused_linear,
            loss_config=loss_config,
            gamma=gamma,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            **(loss_kwargs or {}),
        )
        return None, loss, metrics
