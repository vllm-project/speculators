"""Core modules for DSpine adjacent causal injection."""

import math
from typing import Literal, NamedTuple, cast, overload

import torch
from torch import nn
from torch.nn import functional
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from speculators.models.dflash.model_definitions import Qwen3DFlashDecoderLayer

__all__ = [
    "AdjacentCausalInjection",
    "DSpineLayerOutput",
    "Qwen3DSpineDecoderLayer",
    "build_transfer_codebook",
]


@torch.no_grad()
def build_transfer_codebook(
    output_embeddings: torch.Tensor,
    transfer_dim: int,
    *,
    eps: float = 1e-6,
    covariance_chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the fixed whitened codebook and PCA readout initialization.

    The implementation follows Appendix A of the DSpine paper while accumulating
    the hidden-size covariance in chunks, avoiding a full float32 copy of a large
    vocabulary embedding table.
    """
    vocab_size, hidden_size = output_embeddings.shape
    assert transfer_dim <= hidden_size, (  # noqa: S101
        f"transfer_dim ({transfer_dim}) cannot exceed hidden_size ({hidden_size})."
    )

    output_device = output_embeddings.device
    compute_device = output_device
    if output_device.type == "cpu" and torch.cuda.is_available():
        # Draft construction happens on CPU before Trainer.setup_model(). Move
        # only the chunked PCA work to the assigned accelerator so a 4096x4096
        # eigendecomposition does not dominate startup time.
        compute_device = torch.device("cuda", torch.cuda.current_device())

    # Prepare the unified transfer space C
    mean = torch.zeros(hidden_size, dtype=torch.float32, device=compute_device)
    gram = torch.zeros(
        hidden_size, hidden_size, dtype=torch.float32, device=compute_device
    )
    for start in range(0, vocab_size, covariance_chunk_size):
        rows = functional.normalize(
            output_embeddings[start : start + covariance_chunk_size]
            .to(compute_device)
            .float(),
            dim=-1,
            eps=eps,
        )
        mean.add_(rows.sum(dim=0))
        gram.addmm_(rows.transpose(0, 1), rows)
    mean.div_(vocab_size)
    covariance = gram - vocab_size * torch.outer(mean, mean)

    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    top_values = eigenvalues[-transfer_dim:].clamp_min(eps)
    basis = eigenvectors[:, -transfer_dim:]

    codebook = torch.empty(
        (vocab_size, transfer_dim),
        dtype=output_embeddings.dtype,
        device=output_device,
    )
    inv_scale = top_values.rsqrt()
    for start in range(0, vocab_size, covariance_chunk_size):
        rows = functional.normalize(
            output_embeddings[start : start + covariance_chunk_size]
            .to(compute_device)
            .float(),
            dim=-1,
            eps=eps,
        )
        whitened = ((rows - mean) @ basis) * inv_scale
        codebook[start : start + covariance_chunk_size].copy_(
            functional.normalize(whitened, dim=-1, eps=eps).to(output_device)
        )

    readout = (
        basis.transpose(0, 1)
        .contiguous()
        .to(device=output_device, dtype=output_embeddings.dtype)
    )
    return codebook, readout


class AdjacentCausalInjection(nn.Module):
    """Layer-shared gated messages with layer-specific read and write maps."""

    def __init__(
        self,
        *,
        hidden_size: int,
        transfer_dim: int,
        message_dim: int,
        num_layers: int,
        block_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.transfer_dim = transfer_dim
        self.num_layers = num_layers
        self.block_size = block_size
        self.eps = eps

        self.readouts = nn.ModuleList(
            nn.Linear(hidden_size, transfer_dim, bias=False) for _ in range(num_layers)
        )
        self.writes = nn.ModuleList(
            nn.Linear(message_dim, hidden_size, bias=False) for _ in range(num_layers)
        )
        self.message = nn.Linear(transfer_dim, message_dim, bias=False)
        self.receiver_gate = nn.Linear(transfer_dim, message_dim, bias=False)
        self.predecessor_gate = nn.Linear(transfer_dim, message_dim, bias=False)
        self.gate_bias = nn.Parameter(torch.zeros(message_dim))
        self.reset_identity_parameters()

    def reset_identity_parameters(self) -> None:
        """Make every injection an identity map at initialization."""
        for write in self.writes:
            nn.init.zeros_(cast("nn.Linear", write).weight)
        nn.init.zeros_(self.predecessor_gate.weight)
        nn.init.zeros_(self.gate_bias)

    @torch.no_grad()
    def initialize_readouts(self, readout: torch.Tensor) -> None:
        expected = (self.transfer_dim, self.hidden_size)
        if tuple(readout.shape) != expected:
            raise ValueError(
                f"readout must have shape {expected}, got {tuple(readout.shape)}."
            )
        for layer_readout in self.readouts:
            weight = cast("nn.Linear", layer_readout).weight
            weight.copy_(readout.to(weight))

    @staticmethod
    def rms(states: torch.Tensor) -> torch.Tensor:
        return (
            states.float()
            .square()
            .mean(-1, keepdim=True)
            .clamp_min(torch.finfo(torch.float32).tiny)
            .sqrt()
        )

    def project(self, layer_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = hidden_states.float() / (self.rms(hidden_states) + self.eps)
        projected = self.readouts[layer_idx](normalized.to(hidden_states.dtype)).float()
        features = (
            math.sqrt(self.transfer_dim)
            * projected
            / (projected.norm(dim=-1, keepdim=True) + self.eps)
        )
        return features.to(hidden_states.dtype)

    def token_features(
        self, codebook: torch.Tensor, token_ids: torch.Tensor
    ) -> torch.Tensor:
        return (codebook[token_ids.long()].float() * math.sqrt(self.transfer_dim)).to(
            codebook.dtype
        )

    def write(
        self,
        layer_idx: int,
        receiver_states: torch.Tensor,
        receiver_features: torch.Tensor,
        predecessor_features: torch.Tensor,
        *,
        refine: bool = False,
    ) -> torch.Tensor:
        def linear(layer: nn.Module, features: torch.Tensor) -> torch.Tensor:
            if refine:
                with torch.autocast(device_type=features.device.type, enabled=False):
                    weight = cast("nn.Linear", layer).weight
                    return functional.linear(features, weight.float())
            return layer(features).float()

        gate = torch.sigmoid(
            self.receiver_gate(receiver_features).float()
            + linear(self.predecessor_gate, predecessor_features)
            + self.gate_bias.float()
        )
        gated_message = gate * linear(self.message, predecessor_features)
        if not refine:
            gated_message = gated_message.to(receiver_states.dtype)
        update = linear(self.writes[layer_idx], gated_message)
        result = receiver_states.float() + self.rms(receiver_states) * update
        return result if refine else result.to(receiver_states.dtype)

    def forward(
        self,
        layer_idx: int,
        pre_injection_states: torch.Tensor,
        *,
        codebook: torch.Tensor,
        block_tokens: torch.Tensor,
        curriculum_blocks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inject every predecessor into its successor without crossing blocks."""
        original_shape = pre_injection_states.shape
        blocks = pre_injection_states.reshape(-1, self.block_size, self.hidden_size)
        features = self.project(layer_idx, blocks)
        predecessor = features[:, :-1]

        if curriculum_blocks is not None:
            correct = self.token_features(codebook, block_tokens[:, :-1])
            predecessor = torch.where(
                curriculum_blocks.reshape(-1, 1, 1),
                correct.to(predecessor.dtype),
                predecessor,
            )

        anchor_features = self.token_features(codebook, block_tokens[:, 0])
        predecessor = torch.cat(
            (anchor_features.reshape(-1, 1, self.transfer_dim), predecessor[:, 1:]),
            dim=1,
        )

        successors = self.write(
            layer_idx,
            blocks[:, 1:],
            features[:, 1:],
            predecessor,
        )
        output = torch.cat([blocks[:, :1], successors], dim=1).reshape(original_shape)
        return output, self.project(layer_idx, output)

    def last_write(
        self,
        pre_injection_states: torch.Tensor,
        predecessor_features: torch.Tensor,
    ) -> torch.Tensor:
        """Redo only the final-layer write using decided predecessor features."""
        layer_idx = self.num_layers - 1
        blocks = pre_injection_states.reshape(-1, self.block_size, self.hidden_size)
        receiver_features = self.project(layer_idx, blocks[:, 1:])
        return self.write(
            layer_idx,
            blocks[:, 1:],
            receiver_features,
            predecessor_features.float(),
            refine=True,
        )

    def refine_candidates(
        self,
        unary_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        pre_injection_states: torch.Tensor,
        block_tokens: torch.Tensor,
        *,
        transfer_embeddings: torch.Tensor,
        norm: Qwen3RMSNorm,
        lm_head: nn.Linear,
    ) -> torch.Tensor:
        """Refine successor candidates using ground-truth training predecessors."""
        predecessor_features = transfer_embeddings[block_tokens[:, :-1]].float()
        predecessor_features = predecessor_features * math.sqrt(self.transfer_dim)
        successors = self.last_write(pre_injection_states, predecessor_features)
        candidate_blocks = candidate_ids.view(
            block_tokens.shape[0], self.block_size, candidate_ids.shape[-1]
        )
        # Preserve FP32 last-write normalization and selected-row scoring.
        with torch.autocast(device_type=successors.device.type, enabled=False):
            hidden = (
                successors
                / (
                    successors.square().mean(-1, keepdim=True) + norm.variance_epsilon
                ).sqrt()
                * norm.weight.float()
            )
            candidate_weights = lm_head.weight[candidate_blocks[:, 1:]].float()
            successor_logits = torch.einsum(
                "...h,...kh->...k", hidden.float(), candidate_weights
            )

        refined_logits = unary_logits.new_zeros(
            candidate_ids.shape, dtype=torch.float32
        )
        refined_logits[:, :: self.block_size] = unary_logits[
            :, :: self.block_size
        ].gather(-1, candidate_ids[:, :: self.block_size])
        refined_logits.view_as(candidate_blocks)[:, 1:] = successor_logits
        return refined_logits


class DSpineLayerOutput(NamedTuple):
    hidden_states: torch.Tensor
    pre_injection: torch.Tensor
    features: torch.Tensor


class Qwen3DSpineDecoderLayer(Qwen3DFlashDecoderLayer):
    """DFlash decoder computation followed by adjacent causal injection.

    The injector is registered once on the draft model. Each layer receives it
    as an input so the message/gate weights stay shared and checkpoint names
    remain unchanged. Returned states have no mutable per-forward cache.
    """

    @overload
    def forward(
        self, *, return_injection_state: Literal[True], **kwargs
    ) -> DSpineLayerOutput: ...

    @overload
    def forward(
        self, *args, return_injection_state: Literal[False] = False, **kwargs
    ) -> torch.Tensor: ...

    def forward(self, *args, return_injection_state=False, **kwargs):
        injection: AdjacentCausalInjection = kwargs.pop("injection")
        transfer_embeddings = kwargs.pop("transfer_embeddings")
        block_tokens = kwargs.pop("block_tokens")
        curriculum_blocks = kwargs.pop("curriculum_blocks", None)
        pre_injection = super().forward(*args, **kwargs)
        hidden_states, features = injection(
            self.self_attn.layer_idx,
            pre_injection,
            codebook=transfer_embeddings,
            block_tokens=block_tokens,
            curriculum_blocks=curriculum_blocks,
        )
        if return_injection_state:
            return DSpineLayerOutput(hidden_states, pre_injection, features)
        return hidden_states
