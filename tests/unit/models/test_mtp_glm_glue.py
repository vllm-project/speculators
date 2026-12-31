"""Unit tests for the thin GLM-MoE-DSA MTP layer."""

import pytest
import torch

pytest.importorskip("transformers.models.glm_moe_dsa")

from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
    GlmMoeDsaConfig,
)
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaRotaryEmbedding,
)

from speculators import SpeculatorsConfig, VerifierConfig
from speculators.convert.mtp.converter import MTPConverter
from speculators.models.eagle3.attention import extend_dense_mask_for_draft_tokens
from speculators.models.mtp import MTPDraftModel, MTPSpeculatorConfig
from speculators.models.mtp.core import _TTTCache
from speculators.models.mtp.glm_glue import GlmMTPLayer
from speculators.proposals import GreedyTokenProposalConfig

BATCH = 1
SEQ_LEN = 128
HIDDEN = 64


def make_tiny_config() -> GlmMoeDsaConfig:
    config = GlmMoeDsaConfig(
        vocab_size=128,
        hidden_size=HIDDEN,
        intermediate_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        routed_scaling_factor=2.5,
        kv_lora_rank=32,
        q_lora_rank=64,
        qk_rope_head_dim=16,
        qk_nope_head_dim=16,
        v_head_dim=16,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        rms_norm_eps=1e-5,
        first_k_dense_replace=1,
        index_topk=32,
        index_head_dim=16,
        index_n_heads=4,
        max_position_embeddings=2048,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    config._attn_implementation = "sdpa"
    return config


@pytest.fixture
def config() -> GlmMoeDsaConfig:
    return make_tiny_config()


@pytest.fixture
def layer(config) -> GlmMTPLayer:
    torch.manual_seed(0)
    module = GlmMTPLayer(config, layer_idx=0)
    # The upstream experts store uninitialized ``torch.empty`` weights.
    module.mlp.experts.gate_up_proj.data.normal_(std=0.02)
    module.mlp.experts.down_proj.data.normal_(std=0.02)
    module.eval()
    return module


def make_inputs(config, layer):
    torch.manual_seed(1)
    hidden_states = torch.randn(BATCH, SEQ_LEN, HIDDEN)
    token_embeddings = torch.randn(BATCH, SEQ_LEN, HIDDEN)
    position_ids = torch.arange(SEQ_LEN).unsqueeze(0)
    rotary = GlmMoeDsaRotaryEmbedding(config)
    position_embeddings = rotary(hidden_states, position_ids)
    return hidden_states, token_embeddings, position_ids, position_embeddings


def test_forward_shape_and_backward(layer, config):
    hidden_states, token_embeddings, position_ids, position_embeddings = make_inputs(
        config, layer
    )
    hidden_states.requires_grad_(True)
    token_embeddings.requires_grad_(True)

    output = layer(
        hidden_states=hidden_states,
        token_embeddings=token_embeddings,
        position_ids=position_ids,
        position_embeddings=position_embeddings,
    )

    assert output.shape == (BATCH, SEQ_LEN, HIDDEN)
    assert torch.isfinite(output).all()

    output.sum().backward()
    assert hidden_states.grad is not None
    assert token_embeddings.grad is not None
    assert torch.isfinite(hidden_states.grad).all()


def test_mla_norm_eps_matches_config(layer, config):
    assert layer.self_attn.q_a_layernorm.variance_epsilon == config.rms_norm_eps
    assert layer.self_attn.kv_a_layernorm.variance_epsilon == config.rms_norm_eps
    assert config.rms_norm_eps != 1e-6


def test_indexer_is_frozen(layer):
    indexer = layer.self_attn.indexer
    assert indexer is not None
    assert all(not parameter.requires_grad for parameter in indexer.parameters())


def test_position_zero_embedding_is_ignored(layer, config):
    hidden_states, token_embeddings, position_ids, position_embeddings = make_inputs(
        config, layer
    )
    perturbed = token_embeddings.clone()
    perturbed[:, 0] += 5.0

    with torch.no_grad():
        base = layer(
            hidden_states=hidden_states,
            token_embeddings=token_embeddings,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
        changed = layer(
            hidden_states=hidden_states,
            token_embeddings=perturbed,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )

    torch.testing.assert_close(base, changed)


def test_cache_is_updated_and_indexer_keys_accumulate(layer, config):
    hidden_states, token_embeddings, position_ids, position_embeddings = make_inputs(
        config, layer
    )
    cache = _TTTCache([], [])
    with torch.no_grad():
        output = layer(
            hidden_states=hidden_states,
            token_embeddings=token_embeddings,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=cache,
            use_cache=True,
            prev_topk_indices=torch.zeros(BATCH, 1, dtype=torch.long),
        )
    assert output.shape == (BATCH, SEQ_LEN, HIDDEN)
    assert torch.isfinite(output).all()
    assert cache.new_k.shape[-2] == SEQ_LEN
    assert cache.new_v.shape[-2] == SEQ_LEN
    assert cache.new_indexer_k is not None
    assert cache.new_indexer_k.shape[0] == BATCH
    assert cache.new_indexer_k.shape[1] == SEQ_LEN

    next_cache = _TTTCache([cache.new_k], [cache.new_v], [cache.new_indexer_k])
    base_mask = torch.zeros(BATCH, 1, SEQ_LEN, SEQ_LEN)
    next_mask = extend_dense_mask_for_draft_tokens(base_mask, SEQ_LEN)
    with torch.no_grad():
        next_output = layer(
            hidden_states=hidden_states,
            token_embeddings=token_embeddings,
            attention_mask=next_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=next_cache,
        )
    assert next_output.shape == (BATCH, SEQ_LEN, HIDDEN)
    assert torch.isfinite(next_output).all()
    assert next_cache.new_indexer_k is not None
    assert next_cache.new_indexer_k.shape[1] == SEQ_LEN


def test_transformers_before_5_17_is_rejected(config, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers, "__version__", "5.16.0")
    with pytest.raises(ValueError, match=">=5.17.0"):
        GlmMTPLayer(config, layer_idx=0)


def test_transformers_5_26_is_rejected(config, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers, "__version__", "5.26.0")
    with pytest.raises(ValueError, match="<5.26.0"):
        GlmMTPLayer(config, layer_idx=0)


def test_source_config_is_not_mutated(config):
    original_mlp = list(config.mlp_layer_types)
    GlmMTPLayer(config, layer_idx=0)
    assert config.mlp_layer_types == original_mlp


def test_flex_attention_is_rejected(config):
    config._attn_implementation = "simple_flex_attention"
    with pytest.raises(ValueError, match="sdpa or eager"):
        GlmMTPLayer(config, layer_idx=0)


def test_mtp_draft_model_glm_forward_and_backward():
    """End-to-end GLM-MoE-DSA MTP forward/backward through MTPDraftModel."""
    spec_config = MTPSpeculatorConfig(
        transformer_layer_config=make_tiny_config(),
        speculators_config=SpeculatorsConfig(
            algorithm="mtp",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=None,
                architectures=["GlmMoeDsaForCausalLM"],
            ),
        ),
    )
    torch.manual_seed(0)
    model = MTPDraftModel(spec_config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point():
                parameter.normal_(std=0.02)
    model.train()
    seq_len = 32
    input_ids = torch.randint(0, spec_config.vocab_size, (BATCH, seq_len))
    hidden_states = torch.randn(BATCH, seq_len, HIDDEN)
    document_ids = torch.zeros(BATCH, seq_len, dtype=torch.long)

    draft_tokens, loss, _ = model(
        input_ids=input_ids,
        hidden_states=hidden_states,
        document_ids=document_ids,
    )

    assert [tuple(tokens.shape) for tokens in draft_tokens] == [
        (seq_len - step - 2,) for step in range(spec_config.num_speculative_steps)
    ]
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name


def test_mtp_converter_defaults_glm_attn_impl_to_sdpa(monkeypatch):
    """Converting a GLM config without _attn_implementation selects sdpa."""
    source_config = make_tiny_config().to_dict()
    source_config.pop("_attn_implementation", None)
    verifier_config = {
        "hidden_size": HIDDEN,
        "architectures": ["GlmMoeDsaForCausalLM"],
    }
    monkeypatch.setattr(
        "speculators.convert.mtp.converter.PretrainedConfig.get_config_dict",
        staticmethod(lambda *args, **kwargs: (verifier_config, None)),
    )

    config = MTPConverter()._build_config(
        source_config, "dummy-glm-verifier", num_speculative_steps=1
    )

    assert config.transformer_layer_config._attn_implementation == "sdpa"
