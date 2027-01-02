"""LongSpark draft model.

The drafter reads captured target K/V and hidden states and predicts a block of
tokens in parallel, without keeping a draft KV cache. The target embedding,
final norm and LM head are owned by the training wrapper and are not part of
this model's state dict.
"""

from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint
from transformers import initialization as init

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.model import SpeculatorModel
from speculators.models.dspark.model_definitions import MarkovHead
from speculators.proposals.greedy import GreedyTokenProposalConfig

from .config import LongSparkConfig
from .context import GlobalMemory, TargetContext
from .layers import (
    DraftBlockInput,
    DraftStateEncoder,
    LongSparkDecoderLayer,
    RMSNorm,
    shared_rope,
)

# Parameter-name prefixes used by checkpoints of the reference implementation.
_LEGACY_KEY_PREFIXES = (
    (
        "global16_raw256_reference.global_query_generator.learned_query",
        "global_memory.queries",
    ),
    ("decoder.", ""),
    ("draft_state_encoder.", "state_encoder."),
    ("parallel_shifted_input.", "block_input."),
    ("parallel_qwen_layers.", "layers."),
    ("parallel_markov_head.", "markov_head."),
)


def _rename_legacy_keys(
    module,
    state_dict,
    prefix,
    local_metadata,
    strict,
    missing_keys,
    unexpected_keys,
    error_msgs,
):
    """Load checkpoints saved with the reference implementation's names."""
    del module, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    for key in list(state_dict):
        if not key.startswith(prefix):
            continue
        local_key = key[len(prefix) :]
        for legacy, current in _LEGACY_KEY_PREFIXES:
            if local_key.startswith(legacy):
                new_key = prefix + current + local_key[len(legacy) :]
                state_dict.setdefault(new_key, state_dict.pop(key))
                break


@SpeculatorModel.register("longspark")
class LongSparkDraftModel(SpeculatorModel):
    config_class: ClassVar[type[LongSparkConfig]] = LongSparkConfig  # type: ignore[misc,assignment]

    @classmethod
    def from_training_args(cls, verifier_config, t2d=None, d2t=None, **kwargs):
        """Build from a full Qwen3 verifier config without loading a second target."""
        if (
            t2d is not None
            or d2t is not None
            or kwargs.get("draft_vocab_size") not in (None, verifier_config.vocab_size)
        ):
            raise ValueError("LongSpark requires the full verifier vocabulary")
        if verifier_config.model_type != "qwen3":
            raise ValueError("LongSpark in-process training requires a Qwen3 verifier")
        ids = kwargs.get("target_layer_ids")
        if ids is None:
            ids = LongSparkConfig().target_layer_ids
        if not ids:
            raise ValueError("target_layer_ids cannot be empty")
        if max(ids) >= verifier_config.num_hidden_layers:
            raise ValueError("selected layer outside verifier")
        rope = verifier_config.rope_parameters
        if rope["rope_type"] != "default":
            raise ValueError("LongSpark requires default rotary embeddings")
        block = kwargs.get("block_size", 7)
        return cls(
            LongSparkConfig(
                speculators_config=SpeculatorsConfig(
                    algorithm="longspark",
                    proposal_methods=[
                        GreedyTokenProposalConfig(speculative_tokens=block)
                    ],
                    default_proposal_method="greedy",
                    verifier=VerifierConfig(
                        name_or_path=kwargs.get(
                            "verifier_name_or_path", verifier_config.name_or_path
                        ),
                        architectures=verifier_config.architectures
                        or ["Qwen3ForCausalLM"],
                    ),
                ),
                target_layer_ids=ids,
                num_hidden_layers=len(ids),
                block_size=block,
                rope_theta=rope["rope_theta"],
                **{
                    k: getattr(verifier_config, k)
                    for k in (
                        "hidden_size",
                        "num_attention_heads",
                        "num_key_value_heads",
                        "head_dim",
                        "vocab_size",
                        "rms_norm_eps",
                        "initializer_range",
                    )
                },
                intermediate_size=kwargs.get(
                    "intermediate_size", verifier_config.intermediate_size
                ),
                **{
                    k: kwargs[k]
                    for k in (
                        "mask_token_id",
                        "global_memory_slots",
                        "recent_kv_window",
                        "markov_rank",
                        "gradient_checkpointing",
                    )
                    if kwargs.get(k) is not None
                },
            )
        )

    @staticmethod
    def get_trainer_kwargs(**kwargs):
        implementation = kwargs.get("loss_implementation", "fused")
        loss = resolve_loss_config(
            kwargs.get("loss_fn") or '{"ce":0.1,"tv":1.8}', implementation
        )
        if loss.keys() - {"tv", "ce"}:
            raise ValueError("LongSpark supports only CE and probability L1 (2 * TV)")
        options = {
            "fused": implementation == "fused",
            "num_anchors": kwargs.get("max_anchors", 512),
            "gamma": kwargs.get("dflash_decay_gamma", 4.0),
            "ce_weight": loss["ce"][1] if "ce" in loss else 0.0,
            "l1_weight": loss["tv"][1] / 2 if "tv" in loss else 0.0,
        }
        return options, options.copy()

    _no_split_modules = ["LongSparkDecoderLayer"]
    _supports_sdpa = True
    supports_gradient_checkpointing = True

    def __init__(self, config: LongSparkConfig):
        super().__init__(config)
        self.target_layer_ids = list(config.target_layer_ids)
        self.gradient_checkpointing = config.gradient_checkpointing
        self.block_size = config.block_size
        self.mask_token_id = config.mask_token_id
        self.state_encoder = DraftStateEncoder(
            config.num_hidden_layers, config.hidden_size
        )
        self.block_input = DraftBlockInput(
            config.hidden_size, config.block_size, config.mask_token_id
        )
        self.layers = nn.ModuleList(
            LongSparkDecoderLayer(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                rms_norm_eps=config.rms_norm_eps,
            )
            for _ in self.target_layer_ids
        )
        self.global_memory = GlobalMemory(
            num_layers=len(self.target_layer_ids),
            num_heads=config.num_attention_heads,
            num_slots=config.global_memory_slots,
            head_dim=config.head_dim,
        )
        self.markov_head = MarkovHead(
            verifier_vocab_size=config.vocab_size,
            draft_vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            markov_rank=config.markov_rank,
        )
        self.register_load_state_dict_pre_hook(_rename_legacy_keys)
        self.post_init()

    def _init_weights(self, module):
        # The ``init`` helpers skip tensors already loaded by from_pretrained.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            init.ones_(module.weight)

    def forward(self, *, objective=None, total_seq_len=None, **batch):
        """Keep direct draft calls independent of the frozen training objective."""
        if objective is None:
            return self.draft(**batch)
        numerator, denominator, ratios = objective(
            batch["input_ids"],
            batch["loss_mask"],
            batch["hidden_states"],
            batch["target_last_hidden_states"],
            batch["target_keys"],
            batch["target_values"],
        )
        # Trainer divides by total_seq_len and the accumulation count.
        # LongSpark weights each document by its own supervised anchor mass.
        loss = numerator / denominator
        metrics = {"loss": loss.detach()}
        for name, (value, count) in ratios.items():
            metrics[f"{name}_sum"] = value
            metrics[f"{name}_total"] = count
        return None, loss * total_seq_len, metrics

    def draft(
        self,
        *,
        keys: torch.Tensor,
        values: torch.Tensor,
        source_indices: torch.Tensor,
        anchor_positions: torch.Tensor,
        current_hidden_states: torch.Tensor,
        current_token_ids: torch.Tensor,
        target_embed_tokens: nn.Module,
    ) -> torch.Tensor:
        """Return draft hidden states ``[anchors, block_size, hidden]``.

        Anchor ``a`` sees target tokens ``[0, a)``, the selected target hidden
        states at ``a - 1`` and the token ``x[a]``; its labels are
        ``x[a + 1 : a + 1 + block_size]``.
        """
        anchors = source_indices.numel()
        expected_hidden = (anchors, len(self.target_layer_ids), self.config.hidden_size)
        if current_hidden_states.shape != expected_hidden:
            raise ValueError(f"current hidden states must have shape {expected_hidden}")
        if current_token_ids.shape != (anchors,) or anchor_positions.shape != (
            anchors,
        ):
            raise ValueError("current tokens and positions must match anchor count")
        compute_dtype = (
            torch.get_autocast_dtype(keys.device.type)
            if torch.is_autocast_enabled(keys.device.type)
            else next(self.parameters()).dtype
        )
        if keys.dtype != compute_dtype or values.dtype != keys.dtype:
            raise ValueError("target K/V must already match the drafter dtype")
        if (
            keys.requires_grad
            or values.requires_grad
            or current_hidden_states.requires_grad
        ):
            raise ValueError("target features must be frozen")
        if torch.any(anchor_positions <= 0) or torch.any(
            anchor_positions >= keys.shape[-2]
        ):
            raise ValueError("anchors must be strictly inside their target sequence")
        prefix_mask = (
            torch.arange(keys.shape[-2], device=keys.device)[None, :]
            < anchor_positions[:, None]
        )
        context = TargetContext(
            global_memory=self.global_memory,
            keys=keys,
            values=values,
            prefix_mask=prefix_mask,
            source_indices=source_indices,
            window=self.config.recent_kv_window,
        )
        latest = self.state_encoder(current_hidden_states)
        states = self.block_input(
            current_token_ids=current_token_ids,
            latest_target_state=latest,
            target_embed_tokens=target_embed_tokens,
            model_dtype=keys.dtype,
        )
        positions = (
            anchor_positions[:, None]
            + torch.arange(self.block_size, device=keys.device)[None, :]
        )
        # All draft layers use the same positions, head dimension and RoPE base.
        rotary_embeddings = shared_rope(
            positions, self.config.head_dim, self.config.rope_theta, keys.dtype
        )
        for index, layer in enumerate(self.layers):

            def apply_layer(hidden, decoder=layer, layer_index=index):
                return decoder(
                    hidden,
                    rotary_embeddings=rotary_embeddings,
                    context=context,
                    layer_index=layer_index,
                )

            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                states = checkpoint(apply_layer, states, use_reentrant=False)
            else:
                states = apply_layer(states)
        return states

    def project_logits(
        self,
        states: torch.Tensor,
        *,
        target_final_norm: nn.Module,
        target_lm_head: nn.Linear,
        previous_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the frozen target norm and LM head, plus the Markov bias."""
        normalized = target_final_norm(states)
        logits = functional.linear(
            normalized.to(target_lm_head.weight.dtype),
            target_lm_head.weight.detach(),
        ).float()
        return (
            logits
            + self.markov_head.block_bias(
                prev_token_ids=previous_token_ids, hidden_states=states
            ).float()
        )
