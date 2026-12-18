"""Unit tests for DNeoConverter on a tiny release-format checkpoint."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from speculators.convert import convert_model
from speculators.models.dneo import DNeoDraftModel

_HIDDEN, _HEADS, _KV_HEADS, _HEAD_DIM, _FFN = 32, 2, 1, 16, 64
_VOCAB, _RANK, _BLOCK, _TAPS, _GROUP = 64, 8, 4, 2, 16
_TARGET_LAYERS, _LAYER_IDS = 4, [0, 2, 3]


def _release_config(**overrides) -> dict:
    config = {
        "architectures": ["DNeoDraftModel"],
        "model_type": "dneo",
        "block_size": _BLOCK,
        "conv_group_size": _GROUP,
        "folded_rank": _RANK,
        "head_rank": _RANK,
        "head_dim": _HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": _HIDDEN,
        "intermediate_size": _FFN,
        "mask_token_id": _VOCAB - 1,
        "max_position_embeddings": 128,
        "num_attention_heads": _HEADS,
        "num_hidden_layers": 1,
        "num_key_value_heads": _KV_HEADS,
        "num_target_layers": _TARGET_LAYERS,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "shared_layer_mofa": True,
        "target_layer_ids": _LAYER_IDS,
        "vocab_size": _VOCAB,
    }
    config.update(overrides)
    return config


def _release_weights() -> dict[str, torch.Tensor]:
    groups = _HIDDEN // _GROUP
    shapes = {
        "draft.norm.weight": (_HIDDEN,),
        "draft.rejection_source_embeddings": (5, _HIDDEN),
        "draft.layers.0.input_layernorm.weight": (_HIDDEN,),
        "draft.layers.0.post_attention_layernorm.weight": (_HIDDEN,),
        "draft.layers.0.q_proj.weight": (_HEADS * _HEAD_DIM, _HIDDEN),
        "draft.layers.0.k_proj.weight": (_KV_HEADS * _HEAD_DIM, _HIDDEN),
        "draft.layers.0.v_proj.weight": (_KV_HEADS * _HEAD_DIM, _HIDDEN),
        "draft.layers.0.o_proj.weight": (_HIDDEN, _HEADS * _HEAD_DIM),
        "draft.layers.0.q_norm.weight": (_HEAD_DIM,),
        "draft.layers.0.k_norm.weight": (_HEAD_DIM,),
        "draft.layers.0.mlp.gate_proj.weight": (_FFN, _HIDDEN),
        "draft.layers.0.mlp.up_proj.weight": (_FFN, _HIDDEN),
        "draft.layers.0.mlp.down_proj.weight": (_HIDDEN, _FFN),
        "ar_head.folded_token_embed.weight": (_VOCAB, _RANK),
        "ar_head.predecessor_codebook.weight": (_VOCAB, _RANK),
        "ar_head.hidden_projection.weight": (_RANK, _HIDDEN),
        "ar_head.df2_latent_projection.weight": (_RANK, _RANK),
        "ar_head.folded_out_proj.weight": (_VOCAB, _RANK),
        "ar_head.dspark_logit_scale": (_BLOCK - 1,),
        "ar_head.df2_logit_scale": (_BLOCK - 1,),
        "conditioner.router_logits": (1, 1, _TARGET_LAYERS),
        "conditioner.shared_mofa_router_dual": (1,),
    }
    for conv in ("attention_conv", "mlp_conv"):
        shapes[f"draft.layers.0.{conv}.base_kernel"] = (2, _TAPS, _HIDDEN)
        shapes[f"draft.layers.0.{conv}.kernel_projection.weight"] = (
            2 * _TAPS * groups,
            _HIDDEN,
        )
    torch.manual_seed(0)
    weights = {name: torch.randn(shape) for name, shape in shapes.items()}
    weights["conditioner.fixed_layer_indices"] = torch.zeros(0, dtype=torch.long)
    weights["conditioner.shared_mofa_candidate_mask"] = torch.ones(
        _TARGET_LAYERS, dtype=torch.bool
    )
    weights["conditioner.shared_mofa_router_dual_fixed"] = torch.zeros(1).long()
    return weights


@pytest.fixture
def verifier(tmp_path):
    torch.manual_seed(1)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=_VOCAB,
            hidden_size=_HIDDEN,
            intermediate_size=_FFN,
            num_hidden_layers=_TARGET_LAYERS,
            num_attention_heads=_HEADS,
            num_key_value_heads=_KV_HEADS,
            head_dim=_HEAD_DIM,
        )
    )
    for layer in model.model.layers:
        torch.nn.init.normal_(layer.input_layernorm.weight)
    path = tmp_path / "verifier"
    model.save_pretrained(path)
    return path, model


def _write_release(path, config, weights):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    save_file(weights, path / "model.safetensors")


def test_converts_release(tmp_path, verifier):
    verifier_path, verifier_model = verifier
    release = _release_weights()
    _write_release(tmp_path / "release", _release_config(), release)

    convert_model(
        str(tmp_path / "release"),
        str(verifier_path),
        "dneo",
        output_path=str(tmp_path / "out"),
        validate_device="cpu",
    )
    model = DNeoDraftModel.from_pretrained(str(tmp_path / "out"))
    # the checkpoint's flat names, as vLLM loads them
    state = load_file(tmp_path / "out" / "model.safetensors")

    config = model.config
    assert config.aux_hidden_state_layer_ids == _LAYER_IDS
    assert config.block_size == _BLOCK
    assert config.causal_head_rank == _RANK
    assert config.rejection_memory
    renamed = {
        "norm.weight": "draft.norm.weight",
        "layers.0.self_attn.q_proj.weight": "draft.layers.0.q_proj.weight",
        "layers.0.mlp_conv.base_kernel": "draft.layers.0.mlp_conv.base_kernel",
        "causal_head.markov_w1.weight": "ar_head.folded_token_embed.weight",
        "causal_head.markov_w2.weight": "ar_head.folded_out_proj.weight",
        "causal_head.latent_projection.weight": "ar_head.df2_latent_projection.weight",
    }
    for ours, theirs in renamed.items():
        torch.testing.assert_close(state[ours], release[theirs])
    # scales of draft positions 1..B-1 fill block slots 1..B-1
    torch.testing.assert_close(
        state["causal_head.markov_scale"][1:], release["ar_head.dspark_logit_scale"]
    )
    torch.testing.assert_close(
        state["fc.layer_logits"], release["conditioner.router_logits"][0, 0, _LAYER_IDS]
    )
    gains = torch.stack(
        [verifier_model.model.layers[i].input_layernorm.weight for i in _LAYER_IDS]
    )
    torch.testing.assert_close(state["fc.input_norm_weight"], gains)


@pytest.mark.parametrize(
    ("overrides", "extra_tensor", "match"),
    [
        ({"shared_layer_mofa": False}, None, "shared MoFA router"),
        ({"folded_rank": _RANK // 2}, None, "folded_rank"),
        ({}, "ar_head.unknown_scale", "Unmapped tensors"),
    ],
)
def test_rejects_unsupported_releases(
    tmp_path, verifier, overrides, extra_tensor, match
):
    weights = _release_weights()
    if extra_tensor is not None:
        weights[extra_tensor] = torch.zeros(1)
    _write_release(tmp_path / "release", _release_config(**overrides), weights)
    with pytest.raises(ValueError, match=match):
        convert_model(
            str(tmp_path / "release"),
            str(verifier[0]),
            "dneo",
            output_path=str(tmp_path / "out"),
        )
