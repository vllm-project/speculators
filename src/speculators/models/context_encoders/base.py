"""Interface and registry for context encoders."""

from collections.abc import Sequence
from typing import ClassVar

import torch
from torch import nn

from speculators.utils.registry import ClassRegistryMixin


class ContextEncoder(ClassRegistryMixin, nn.Module):
    """Fuses the target's auxiliary hidden states into the draft's context features.

    ``forward`` maps ``[..., num_target_layers * hidden_size]`` (the selected target
    layers' hidden states, concatenated in ``target_layer_ids`` order) to
    ``[..., hidden_size]``. Encoders are built as ``cls(config, num_target_layers)``,
    where ``config`` is the draft's transformer layer config, and are registered by
    name with ``@ContextEncoder.register(name)``.

    An encoder that derives weights from the verifier sets
    ``reads_verifier_weights`` and names them in ``verifier_weight_names``; the
    model wrapper loads them and hands them, in that order, to
    ``load_verifier_weights``.
    """

    registry: ClassVar[dict[str, type["ContextEncoder"]] | None] = None  # type: ignore[assignment]
    reads_verifier_weights: ClassVar[bool] = False

    def forward(self, target_hidden: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def verifier_weight_names(
        self,
        target_layer_ids: Sequence[int],  # noqa: ARG002
        num_verifier_layers: int,  # noqa: ARG002
    ) -> list[str]:
        """Verifier checkpoint keys this encoder needs. Default: none."""
        return []

    def load_verifier_weights(
        self,
        weights: Sequence[torch.Tensor],
        *,
        norm_gain_offset: float,
    ) -> None:
        """Copy the tensors named by ``verifier_weight_names``, in that order.

        ``norm_gain_offset`` is the verifier's RMSNorm convention: the effective
        gain is ``offset + w`` (1 for Gemma-style norms, otherwise 0).
        """


def context_encoder_class(name: str) -> type[ContextEncoder]:
    registry = ContextEncoder.registry or {}
    if name not in registry:
        raise ValueError(
            f"unknown context encoder {name!r}; available: {sorted(registry)}"
        )
    return registry[name]
