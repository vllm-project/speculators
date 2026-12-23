"""Unit tests for GLM-5 Dense MLA DFlash / DSpark draft layers."""

import json
import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    apply_rotary_pos_emb_interleave,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from speculators import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.components import BackboneOutput
from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.mla import (
    DFlashMLAAttention,
    DFlashMLADecoderLayer,
    _apply_mla_rope,
)
from speculators.models.dflash.model_definitions import (
    Qwen3DFlashAttention,
    Qwen3DFlashDecoderLayer,
    apply_rotary_pos_emb,
)
from speculators.models.dspark import DSparkSpeculatorConfig
from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.mla import (
    mla_kwargs_from_verifier,
)
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.cli import (
    apply_lora_rank_overrides,
    create_transformer_layer_config,
)

TINY_DENSE_MLA_KWARGS: dict[str, Any] = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "q_lora_rank": 16,
    "kv_lora_rank": 8,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 4,
    "v_head_dim": 8,
    "rope_interleave": True,
    "layer_types": ["full_attention", "full_attention"],
    "_attn_implementation": "eager",
}


def _tiny_dense_mla_config(**overrides) -> DeepseekV3Config:
    kwargs = dict(TINY_DENSE_MLA_KWARGS)
    kwargs.update(overrides)
    return DeepseekV3Config(
        n_routed_experts=0, first_k_dense_replace=kwargs["num_hidden_layers"], **kwargs
    )


def _speculators_config(verifier: str = "some-verifier") -> SpeculatorsConfig:
    """Minimal speculators_config for save/load tests.

    Production configs always carry one (``from_training_args`` builds it),
    and ``model_dump``/``save_pretrained`` round-trips emit the field, so
    configs constructed without it fail validation on reload (the field
    defaults to an unvalidated ``None``).
    """
    return SpeculatorsConfig(
        algorithm="dspark",
        proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=1)],
        default_proposal_method="greedy",
        verifier=VerifierConfig(
            name_or_path=verifier,
            architectures=["GlmMoeDsaForCausalLM"],
        ),
    )


def test_qwen3_dflash_keeps_fc_and_hidden_norm():
    tl_config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    model = DFlashDraftModel(
        DFlashSpeculatorConfig(
            transformer_layer_config=tl_config,
            draft_vocab_size=64,
            block_size=4,
            aux_hidden_state_layer_ids=[0, 1],
            mask_token_id=0,
        )
    )
    assert isinstance(model.layers[0], Qwen3DFlashDecoderLayer)
    assert isinstance(model.layers[0].self_attn, Qwen3DFlashAttention)
    assert hasattr(model.backbone, "fc")
    assert hasattr(model.backbone, "hidden_norm")
    assert isinstance(model.backbone.rotary_emb, Qwen3RotaryEmbedding)
    assert model.backbone.rotary_emb.config.head_dim == 16
    keys = model.state_dict()
    assert "backbone.fc.weight" in keys
    assert "backbone.hidden_norm.weight" in keys


def test_mla_kwargs_from_verifier_copies_ranks():
    verifier = SimpleNamespace(
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=192,
        qk_head_dim=256,
    )
    kwargs = mla_kwargs_from_verifier(verifier, num_layers=2)
    assert kwargs["q_lora_rank"] == 2048
    assert kwargs["kv_lora_rank"] == 512
    assert kwargs["qk_nope_head_dim"] == 192
    assert kwargs["qk_rope_head_dim"] == 64
    assert kwargs["v_head_dim"] == 192
    assert "qk_head_dim" not in kwargs  # derived by DeepseekV3Config
    assert kwargs["rope_interleave"] is True


def test_mla_kwargs_defaults_v_head_to_qk_head_dim():
    # GLM-5.2: v_head_dim == qk_head_dim (256), not qk_nope (192).
    verifier = SimpleNamespace(
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        qk_head_dim=256,
    )
    kwargs = mla_kwargs_from_verifier(verifier, num_layers=2)
    assert kwargs["v_head_dim"] == 256


def test_mla_kwargs_recovers_qk_rope_when_autoconfig_clobbers_it():
    # transformers 5.5.x GlmMoe sets qk_rope_head_dim = head_dim = qk_nope.
    verifier = SimpleNamespace(
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=192,
        qk_head_dim=256,
        v_head_dim=256,
    )
    kwargs = mla_kwargs_from_verifier(verifier, num_layers=2)
    assert kwargs["qk_nope_head_dim"] == 192
    assert kwargs["qk_rope_head_dim"] == 64


def test_mla_kwargs_defaults_v_head_from_nope_plus_rope():
    verifier = SimpleNamespace(
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
    )
    kwargs = mla_kwargs_from_verifier(verifier, num_layers=2)
    assert kwargs["v_head_dim"] == 12


def test_dense_mla_config_derives_qk_head_dim():
    cfg = _tiny_dense_mla_config()
    assert cfg.qk_head_dim == 12  # 8 + 4


def test_mla_kwargs_rejects_non_mla_verifier():
    with pytest.raises(ValueError, match="requires verifier MLA fields"):
        mla_kwargs_from_verifier(SimpleNamespace(hidden_size=32), num_layers=2)


def test_create_transformer_layer_config_copies_dense_mla_fields():
    verifier = SimpleNamespace(
        vocab_size=128,
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_act="silu",
        max_position_embeddings=64,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        head_dim=8,
        intermediate_size=64,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        qk_head_dim=12,
    )
    with patch(
        "speculators.train.cli.AutoConfig.from_pretrained",
        return_value=verifier,
    ):
        config = create_transformer_layer_config(
            "dummy",
            num_layers=2,
            draft_arch="dense_mla",
            hidden_act=None,
            sliding_window=2048,
            full_attention_indices=[0, 1],
        )
    assert isinstance(config, DeepseekV3Config)
    assert config.model_type == "deepseek_v3"
    assert config.n_routed_experts == config.n_shared_experts == 0
    assert config.first_k_dense_replace == config.num_hidden_layers == 2
    assert config.head_dim == config.qk_rope_head_dim
    assert config.q_lora_rank == 16
    assert config.kv_lora_rank == 8
    assert config.qk_nope_head_dim == 8
    assert config.qk_rope_head_dim == 4
    assert config.qk_head_dim == 12
    assert config.num_attention_heads == 2
    assert config.num_key_value_heads == 2
    assert config.layer_types == ["full_attention", "full_attention"]
    assert config.rope_interleave is True


def test_apply_lora_rank_overrides():
    config = _tiny_dense_mla_config()
    apply_lora_rank_overrides(config, q_lora_rank=4096, kv_lora_rank=2048)
    assert config.q_lora_rank == 4096
    assert config.kv_lora_rank == 2048

    config = _tiny_dense_mla_config()
    apply_lora_rank_overrides(config, q_lora_rank=0, kv_lora_rank=None)
    assert config.q_lora_rank is None
    assert config.kv_lora_rank == 8

    # Rank bounds (q_lora_rank >= 0, kv_lora_rank >= 1) are enforced by the
    # DraftArgs schema (see test_schema.py), not here.
    with pytest.raises(ValueError, match="require --draft-arch dense_mla"):
        apply_lora_rank_overrides(
            Qwen3Config(),
            q_lora_rank=4096,
            kv_lora_rank=2048,
        )


def _rope_cache(kv_len: int, rope_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    # HF rotary layout: cat(freqs, freqs) along the last dim.
    angles = torch.randn(1, kv_len, rope_dim // 2)
    return (
        torch.cat([angles.cos(), angles.cos()], dim=-1),
        torch.cat([angles.sin(), angles.sin()], dim=-1),
    )


def test_apply_mla_rope_rotates_q_at_trailing_positions():
    torch.manual_seed(0)
    kv_len, q_len, rope_dim = 5, 3, 4
    k = torch.randn(1, 1, kv_len, rope_dim)
    q = k[..., -q_len:, :].clone()  # same vectors as the last q_len K positions
    cos, sin = _rope_cache(kv_len, rope_dim)
    for interleave in (True, False):
        q_out, k_out = _apply_mla_rope(interleave, q, k, cos, sin)
        assert q_out.shape == q.shape
        assert k_out.shape == k.shape
        # Q must be rotated with the trailing positions of the KV-length cache.
        assert torch.allclose(q_out, k_out[..., -q_len:, :], atol=1e-6)
    # Interleaved (pairwise) and NeoX (split-half) rotation genuinely differ,
    # and the interleaved path is the upstream DeepSeek helper.
    inter_q, _ = _apply_mla_rope(True, q, k, cos, sin)
    neox_q, _ = _apply_mla_rope(False, q, k, cos, sin)
    assert not torch.allclose(inter_q, neox_q)
    ref_q, _ = apply_rotary_pos_emb_interleave(
        q, q, cos[..., -q_len:, :], sin[..., -q_len:, :]
    )
    assert torch.allclose(inter_q, ref_q)


def _run_tiny_mla_attention(cfg: DeepseekV3Config) -> torch.Tensor:
    attn = DFlashMLAAttention(cfg, layer_idx=0)
    bsz, q_len, ctx_len = 1, 2, 4
    hidden = torch.randn(bsz, q_len, cfg.hidden_size)
    target = torch.randn(bsz, ctx_len, cfg.hidden_size)
    cos, sin = _rope_cache(ctx_len + q_len, cfg.qk_rope_head_dim)
    out, _ = attn(hidden, target, (cos, sin), attention_mask=None)
    assert out.shape == (bsz, q_len, cfg.hidden_size)
    assert torch.isfinite(out).all()
    return out


def test_mla_attention_reuses_upstream_and_calls_interleaved_rope():
    cfg = _tiny_dense_mla_config()
    attn = DFlashMLAAttention(cfg, layer_idx=0)
    assert isinstance(attn, DeepseekV3Attention)
    assert attn.is_causal is False
    assert attn.num_key_value_groups == 1
    assert attn.scaling == pytest.approx(cfg.qk_head_dim**-0.5)
    with patch(
        "speculators.models.dflash.mla.apply_rotary_pos_emb_interleave",
        wraps=apply_rotary_pos_emb_interleave,
    ) as mocked:
        _run_tiny_mla_attention(cfg)
    assert mocked.call_count == 2  # once for Q, once for K


def test_mla_attention_honors_rope_interleave_false():
    cfg = _tiny_dense_mla_config(rope_interleave=False)
    with (
        patch(
            "speculators.models.dflash.mla.apply_rotary_pos_emb_interleave",
            wraps=apply_rotary_pos_emb_interleave,
        ) as interleaved,
        patch(
            "speculators.models.dflash.mla.apply_rotary_pos_emb",
            wraps=apply_rotary_pos_emb,
        ) as neox,
    ):
        _run_tiny_mla_attention(cfg)
    interleaved.assert_not_called()
    neox.assert_called_once()


def test_mla_attention_applies_yarn_mscale_from_upstream():
    cfg = _tiny_dense_mla_config(
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 32.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 64,
        }
    )
    attn = DFlashMLAAttention(cfg, layer_idx=0)
    mscale = 0.1 * 1.0 * math.log(32.0) + 1.0
    assert attn.scaling == pytest.approx(cfg.qk_head_dim**-0.5 * mscale * mscale)


def _make_dflash_dense_mla(attn_impl: str = "eager") -> DFlashDraftModel:
    config = DFlashSpeculatorConfig(
        transformer_layer_config=_tiny_dense_mla_config(),
        draft_vocab_size=64,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=False,
    )
    # Transformers can drop the backend passed to the config constructor.
    config.transformer_layer_config._attn_implementation = attn_impl
    model = DFlashDraftModel(config)
    torch.nn.init.normal_(model.verifier_lm_head.weight)
    torch.nn.init.ones_(model.verifier_norm.weight)
    # embed_tokens and lm_head are verifier-owned and stay NaN until
    # load_verifier_weights; re-init them so the forward test runs without a
    # verifier checkpoint.
    torch.nn.init.normal_(model.embed_tokens.weight)
    torch.nn.init.normal_(model.lm_head.weight)
    return model.eval()


def test_dense_mla_dflash_uses_mla_projections():
    model = _make_dflash_dense_mla()
    assert isinstance(model.layers[0], DFlashMLADecoderLayer)
    attn = model.layers[0].self_attn
    assert isinstance(attn, DFlashMLAAttention)
    assert attn.q_a_proj is not None
    assert attn.kv_a_proj_with_mqa is not None
    assert attn.kv_b_proj is not None
    # Upstream keeps a ``q_proj = None`` placeholder when Q LoRA is enabled.
    assert getattr(attn, "q_proj", None) is None
    assert not hasattr(attn, "k_proj")
    assert hasattr(model.backbone, "fc")
    assert hasattr(model.backbone, "hidden_norm")
    keys = model.state_dict()
    assert "backbone.fc.weight" in keys
    assert "backbone.hidden_norm.weight" in keys
    assert "context_proj.weight" not in keys
    assert "backbone.layers.0.self_attn.q_a_proj.weight" in keys
    assert "backbone.layers.0.self_attn.kv_a_proj_with_mqa.weight" in keys
    assert "backbone.layers.0.self_attn.fused_qkv_a_proj.weight" not in keys
    # Rotary cache is built at qk_rope_head_dim, not the MLA v/nope dim;
    # the config points head_dim at the rope slice (upstream convention).
    assert isinstance(model.backbone.rotary_emb, Qwen3RotaryEmbedding)
    assert model.backbone.rotary_emb.config.head_dim == 4
    tl_config = model.config.transformer_layer_config
    assert tl_config.head_dim == tl_config.qk_rope_head_dim


def _forward_tiny_dense_mla(model):
    seq_len = 16
    hidden_size = 32
    hidden_states = torch.randn(1, seq_len, 2 * hidden_size)
    verifier_last = torch.randn(1, seq_len, hidden_size)
    input_ids = torch.randint(0, 64, (1, seq_len))
    loss_mask = torch.ones(1, seq_len)
    document_ids = torch.zeros(1, seq_len, dtype=torch.long)
    return model(
        hidden_states=hidden_states,
        input_ids=input_ids,
        loss_mask=loss_mask,
        verifier_last_hidden_states=verifier_last,
        document_ids=document_ids,
        max_anchors=2,
        # eager losses keep the test Triton-free (fused kernels need it).
        loss_config=resolve_loss_config("kl_div", "eager"),
    )


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_dense_mla_dflash_forward_finite_loss(attn_impl):
    torch.manual_seed(0)
    model = _make_dflash_dense_mla(attn_impl)
    with torch.no_grad():
        _, loss, metrics = _forward_tiny_dense_mla(model)
    assert torch.isfinite(loss)
    assert metrics is not None


def test_dense_mla_dflash_backward():
    """Training path: backward reaches trainable draft weights only."""
    torch.manual_seed(0)
    model = _make_dflash_dense_mla("sdpa")
    _, loss, _ = _forward_tiny_dense_mla(model)
    loss.backward()
    # Trainable draft-side weights get finite grads...
    assert model.backbone.fc.weight.grad is not None
    assert torch.isfinite(model.backbone.fc.weight.grad).all()
    # ... while verifier-owned weights stay frozen.
    assert model.verifier_norm.weight.grad is None
    assert model.verifier_lm_head.weight.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention needs CUDA")
def test_dense_mla_dflash_flex_attention_forward_finite_loss():
    # simple_flex_attention is the model default (core.py falls back to it
    # when _attn_implementation is None); exercise its mask path on CUDA.
    torch.manual_seed(0)
    model = _make_dflash_dense_mla("simple_flex_attention")
    with torch.no_grad():
        _, loss, metrics = _forward_tiny_dense_mla(model)
    assert torch.isfinite(loss)
    assert metrics is not None


def test_dense_mla_config_roundtrip():
    tl_config = _tiny_dense_mla_config()
    config = DSparkSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        markov_rank=8,
        speculators_config=_speculators_config(),
    )
    dumped = config.model_dump()
    reloaded = DSparkSpeculatorConfig(**dumped)
    assert isinstance(reloaded.transformer_layer_config, DeepseekV3Config)
    assert reloaded.transformer_layer_config.model_type == "deepseek_v3"
    assert reloaded.transformer_layer_config.q_lora_rank == 16
    assert reloaded.transformer_layer_config.kv_lora_rank == 8
    assert reloaded.speculators_config.verifier.name_or_path == "some-verifier"


def test_dense_mla_builds_mla_layers():
    tl_config = _tiny_dense_mla_config()
    config = DSparkSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        markov_rank=8,
    )
    model = DSparkDraftModel(config)
    assert isinstance(model.layers[0].self_attn, DFlashMLAAttention)
    assert model.markov_head is not None
    assert hasattr(model.backbone, "fc")


def test_dense_mla_save_pretrained_export_contract(tmp_path):
    tl_config = _tiny_dense_mla_config()
    config = DSparkSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        markov_rank=8,
        enable_confidence_head=False,
        speculators_config=_speculators_config(),
    )
    model = DSparkDraftModel(config)
    out = tmp_path / "dense_mla"
    model.save_pretrained(out)
    saved = json.loads((out / "config.json").read_text())
    assert saved["architectures"] == ["DSparkDraftModel"]
    assert saved["transformer_layer_config"]["model_type"] == "deepseek_v3"
    assert saved["transformer_layer_config"]["kv_lora_rank"] == 8
    assert saved["transformer_layer_config"]["q_lora_rank"] == 16
    weights = out / "model.safetensors"
    assert weights.exists()
    from safetensors import safe_open  # noqa: PLC0415

    with safe_open(str(weights), framework="pt") as f:
        keys = set(f.keys())
    assert "fc.weight" in keys
    assert "hidden_norm.weight" in keys
    assert "context_proj.weight" not in keys
    reloaded = DSparkSpeculatorConfig.from_pretrained(out)
    assert isinstance(reloaded.transformer_layer_config, DeepseekV3Config)
    assert reloaded.to_dict()["architectures"] == ["DSparkDraftModel"]


def test_qwen3_dspark_keeps_python_architecture_name(tmp_path):
    tl_config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    config = DSparkSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        markov_rank=8,
        enable_confidence_head=False,
    )
    out = tmp_path / "qwen3_dspark"
    DSparkDraftModel(config).save_pretrained(out)
    saved = json.loads((out / "config.json").read_text())
    assert saved["architectures"] == ["DSparkDraftModel"]


def test_dense_mla_backbone_returns_requested_aux_outputs():
    model = _make_dflash_dense_mla("eager")
    inputs = {
        "token_embeddings": torch.randn(1, 2, 32),
        "target_hidden": torch.randn(1, 4, 64),
        "position_ids": torch.arange(6).unsqueeze(0),
        "full_attn_mask": torch.zeros(1, 1, 2, 6),
    }
    plain = model.backbone(**inputs)
    with_context = model.backbone(**inputs, aux_outputs=("projected_context",))

    assert isinstance(plain, BackboneOutput)
    assert plain.hidden.shape == inputs["token_embeddings"].shape
    assert plain.aux == {}
    torch.testing.assert_close(with_context.hidden, plain.hidden)
    assert with_context.aux.keys() == {"projected_context"}
    torch.testing.assert_close(
        with_context.aux["projected_context"],
        model.backbone.hidden_norm(model.backbone.fc(inputs["target_hidden"])),
    )
