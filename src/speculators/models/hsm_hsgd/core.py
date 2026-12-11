"""HSM/HSGD draft model: a training-only variant of the MTP speculator.

Implements Hidden State Mixing (HSM) and Hidden State Gradient Detach (HSGD) from
arXiv:2611.34092. Both change only the training pass; the saved architecture and
inference path are the parent MTP drafter's.
"""

import logging
from typing import Any, ClassVar

import torch

from speculators import SpeculatorModel
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.utils import ensure_checkpoint_is_local
from speculators.models.hsm_hsgd.config import HSMHSGDSpeculatorConfig
from speculators.models.mtp.core import MTPDraftModel
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.utils.loading import list_checkpoint_keys

logger = logging.getLogger(__name__)

__all__ = [
    "HSMHSGDAugmenter",
    "HSMHSGDDraftModel",
    "mix_aligned_hidden_states",
]

_NATIVE_MTP_PREFIX = "mtp."


def _shift_sequence(hidden: torch.Tensor, offset: int) -> torch.Tensor:
    """Return ``hidden[t + offset]`` at position ``t`` (zeros past the end).

    Operates on the sequence axis (``-2``) of a ``[..., L, H]`` tensor, unlike
    ``mtp.core._shift_left`` which shifts the last axis of token-id tensors.
    """
    if offset == 0:
        return hidden
    pad = hidden.new_zeros((*hidden.shape[:-2], offset, hidden.shape[-1]))
    return torch.cat([hidden[..., offset:, :], pad], dim=-2)


def mix_aligned_hidden_states(
    hidden_bank: list[torch.Tensor],
    step: int,
    doc: torch.Tensor,
    rand,
) -> torch.Tensor:
    """Sample depth-aligned hidden states for MTP step ``step`` (zero-indexed).

    ``hidden_bank[r]`` holds the sequence produced at depth ``r`` as ``[1, L, H]``.
    The input at position ``t`` for step ``step`` is drawn from
    ``{hidden_bank[r][t + step - r] : r in 0..step}``. Every entry in that set is
    trained to predict the same target token, so choosing among them only varies the
    accumulated approximation noise (uniform layer sampling, paper Section 4.4).

    :param hidden_bank: Depth-ordered hidden states, length ``step + 1``.
    :param step: Zero-indexed MTP step.
    :param doc: Flat document ids ``[L]``; ``-1`` marks padding.
    :param rand: Callable ``(shape, device) -> Tensor`` of uniform [0, 1) noise.
    :return: Mixed hidden states ``[1, L, H]``.
    """
    total_len = doc.shape[0]
    depth = step + 1
    hidden = hidden_bank[0].shape[-1]
    sources = torch.stack(
        [_shift_sequence(hidden_bank[r][0], step - r) for r in range(depth)], dim=0
    )
    positions = torch.arange(total_len, device=doc.device)
    valid = torch.zeros((depth, total_len), dtype=torch.bool, device=doc.device)
    for r in range(depth):
        index = positions + (step - r)
        in_range = index < total_len
        safe_index = index.clamp(max=total_len - 1)
        valid[r] = in_range & (doc[safe_index] == doc)
    scores = rand((depth, total_len), doc.device).masked_fill(~valid, -1.0)
    choice = scores.argmax(dim=0)
    gather_index = choice.view(1, total_len, 1).expand(1, total_len, hidden)
    return torch.gather(sources, 0, gather_index).squeeze(0).unsqueeze(0)


class HSMHSGDAugmenter:
    """Training-only hook consumed by :meth:`MTPDraftModel.forward`.

    HSM (``hidden_input``) mixes depth-aligned states before each step. HSGD
    (``hidden_input`` / ``token_embeddings``) applies a per-step, per-microbatch
    Bernoulli stop-gradient to the hidden-state recurrence and the embedding input.
    The forward values are unchanged; only the backward paths are truncated.
    """

    def __init__(self, config: HSMHSGDSpeculatorConfig, generator=None) -> None:
        self.strategy = config.hsm_strategy
        self.p_hidden = float(config.hsgd_hidden_detach_prob)
        self.p_embed = float(config.hsgd_embed_detach_prob)
        self.generator = generator

    def _rand(self, shape: tuple, device: torch.device) -> torch.Tensor:
        return torch.rand(shape, device=device, generator=self.generator)

    def _draw(self, probability: float, device: torch.device) -> bool:
        if probability <= 0.0:
            return False
        if probability >= 1.0:
            return True
        return bool((self._rand((), device) < probability).item())

    def hidden_input(
        self,
        step: int,
        hidden_bank: list[torch.Tensor],
        doc: torch.Tensor,
    ) -> torch.Tensor:
        if step == 0 or self.strategy == "off":
            mixed = hidden_bank[-1]
        else:
            mixed = mix_aligned_hidden_states(hidden_bank, step, doc, self._rand)
        # The first MTP step consumes backbone states in training and inference, so
        # it is never detached (paper Section 5.3).
        if step >= 1 and self._draw(self.p_hidden, mixed.device):
            mixed = mixed.detach()
        return mixed

    def token_embeddings(self, _step: int, embeddings: torch.Tensor) -> torch.Tensor:
        if self._draw(self.p_embed, embeddings.device):
            return embeddings.detach()
        return embeddings


def _checkpoint_has_native_mtp(path: str) -> bool:
    local_path = ensure_checkpoint_is_local(path)
    keys = list_checkpoint_keys(local_path)
    return any(key.startswith(_NATIVE_MTP_PREFIX) for key in keys)


@SpeculatorModel.register("hsm_hsgd")
class HSMHSGDDraftModel(MTPDraftModel):
    """MTP drafter trained with HSM and/or HSGD.

    Shares the MTP architecture, weight loading, and inference path. Only the
    training forward pass differs, via :class:`HSMHSGDAugmenter`. The augmenter is
    active only in training mode so validation metrics stay deterministic.
    """

    config_class: ClassVar[type[HSMHSGDSpeculatorConfig]] = HSMHSGDSpeculatorConfig  # type: ignore[misc]

    def forward(self, *args: Any, **kwargs: Any) -> tuple:
        generator = kwargs.pop("generator", None)
        if not self.training:
            return super().forward(*args, **kwargs)
        speculator_config: Any = self.config
        augmenter = HSMHSGDAugmenter(speculator_config, generator=generator)
        return super().forward(*args, augmenter=augmenter, **kwargs)

    @classmethod
    def from_training_args(  # type: ignore[override]
        cls,
        verifier_config,
        *,
        num_speculative_steps: int = 3,
        verifier_name_or_path: str | None = None,
        hsm_strategy: str = "uniform",
        hsgd_hidden_detach_prob: float = 0.3,
        hsgd_embed_detach_prob: float = 0.3,
        **kwargs: Any,
    ) -> "HSMHSGDDraftModel":
        if verifier_name_or_path is None:
            raise ValueError(
                "verifier_name_or_path is required for hsm_hsgd training. "
                "The verifier supplies hidden states and shared embeddings."
            )

        verifier_config._attn_implementation = kwargs.get(  # noqa: SLF001
            "draft_attn_impl", "simple_flex_attention"
        )
        config = HSMHSGDSpeculatorConfig(
            transformer_layer_config=verifier_config,
            hsm_strategy=hsm_strategy,  # type: ignore[arg-type]
            hsgd_hidden_detach_prob=hsgd_hidden_detach_prob,
            hsgd_embed_detach_prob=hsgd_embed_detach_prob,
            speculators_config=SpeculatorsConfig(
                algorithm="hsm_hsgd",
                proposal_methods=[
                    GreedyTokenProposalConfig(speculative_tokens=num_speculative_steps)
                ],
                default_proposal_method="greedy",
                verifier=VerifierConfig.from_pretrained(verifier_name_or_path),
            ),
        )

        model = cls(config=config)
        if _checkpoint_has_native_mtp(verifier_name_or_path):
            from speculators.convert.mtp.converter import MTPConverter  # noqa: PLC0415

            state_dict = MTPConverter().convert_to_state_dict(verifier_name_or_path)
            model.load_state_dict(state_dict, strict=False)
        else:
            logger.warning(
                "No native 'mtp.*' weights found in %s; initializing the MTP layer "
                "from scratch. HSM/HSGD are training-only and still apply.",
                verifier_name_or_path,
            )
        model.load_verifier_weights()
        return model
