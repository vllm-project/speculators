"""Clustered vocabulary projection for G-MTP drafting."""

import torch
from torch import nn

__all__ = ["ClusteredVocabProjection"]

_MIN_LOGIT = -1.0e4


class ClusteredVocabProjection(nn.Module):
    """Two-stage top-k cluster projection of a frozen LM head.

    The vocabulary is partitioned into contiguous, equally sized clusters.
    Cluster centroids are the mean of the corresponding LM-head rows, and a
    draft hidden state is first scored against the centroids. Only the tokens
    belonging to the ``top_k_clusters`` highest-scoring clusters receive exact
    logits; all other vocabulary entries are filled with a constant minimum.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        num_clusters: int,
        cluster_token_size: int,
        top_k_clusters: int,
    ) -> None:
        super().__init__()
        if vocab_size != num_clusters * cluster_token_size:
            raise ValueError(
                "vocab_size must equal num_clusters * cluster_token_size, got "
                f"{vocab_size} != {num_clusters} * {cluster_token_size}."
            )
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_clusters = num_clusters
        self.cluster_token_size = cluster_token_size
        self.top_k_clusters = min(top_k_clusters, num_clusters)
        self.centroids = nn.Linear(hidden_size, num_clusters, bias=False)
        self.register_buffer(
            "token_ordering", torch.arange(vocab_size, dtype=torch.long)
        )

    @torch.no_grad()
    def refresh_from_lm_head(self, lm_head_weight: torch.Tensor) -> None:
        """Rebuild contiguous balanced clusters from the frozen LM-head rows."""
        rows = lm_head_weight.detach().view(
            self.num_clusters, self.cluster_token_size, self.hidden_size
        )
        self.centroids.weight.copy_(rows.mean(dim=1))
        self.token_ordering.copy_(
            torch.arange(self.vocab_size, device=lm_head_weight.device)
        )

    def forward(
        self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        cluster_scores = self.centroids(hidden_states)
        top_k = min(self.top_k_clusters, self.num_clusters)
        top_indices = torch.topk(cluster_scores, k=top_k, dim=-1).indices
        clusters = self.token_ordering.view(
            self.num_clusters, self.cluster_token_size
        )
        selected = clusters[top_indices].reshape(
            num_tokens, top_k * self.cluster_token_size
        )
        embeddings = lm_head_weight[selected.reshape(-1)].view(
            num_tokens, top_k * self.cluster_token_size, self.hidden_size
        )
        logits = torch.einsum("nd,nsd->ns", hidden_states, embeddings)
        output = torch.full(
            (num_tokens, self.vocab_size),
            fill_value=_MIN_LOGIT,
            dtype=logits.dtype,
            device=logits.device,
        )
        return output.scatter_(-1, selected, logits)
