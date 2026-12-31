import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.eagle3.rotary_partial import partial_neox_apply_rotary_pos_emb
from speculators.models.mamba_attn_hybrid import (
    MambaAttnHybridDraftModel,
    MambaAttnHybridSpeculatorConfig,
)
from speculators.models.mamba_attn_hybrid.rotary import (
    attention_rope,
    build_rotary_embedding,
    build_rotary_tables,
)
from speculators.proposals.greedy import GreedyTokenProposalConfig


@pytest.mark.parametrize(
    ("head_dim", "width", "theta"), [(128, 128, 1e6), (256, 64, 1e7), (128, 64, 1e4)]
)
def test_draft_rotary(head_dim, width, theta):
    params = {"rope_type": "default", "rope_theta": theta}
    if width != head_dim:
        params["partial_rotary_factor"] = width / head_dim
    config = Qwen3Config(head_dim=head_dim, rope_parameters=params)
    rotary = build_rotary_embedding(config, params)
    positions = torch.tensor([[0, 3, 255]])
    q = torch.randn(1, 4, 3, head_dim)
    k = torch.randn(1, 2, 3, head_dim)
    cos, sin = rotary(q, positions)
    assert config.head_dim == head_dim
    assert cos.shape[-1] == width

    freq = 1 / (theta ** (torch.arange(0, width, 2).float() / width))
    angles = positions[:, None, :, None] * freq
    for x, rotated in zip(
        (q, k), partial_neox_apply_rotary_pos_emb(q, k, cos, sin), strict=True
    ):
        a, b = x[..., :width].chunk(2, dim=-1)
        expected = torch.cat(
            (a * angles.cos() - b * angles.sin(), b * angles.cos() + a * angles.sin()),
            dim=-1,
        )
        torch.testing.assert_close(rotated[..., :width], expected)
        assert torch.equal(rotated[..., width:], x[..., width:])


def test_rope_follows_kv_layer_order():
    config = Qwen3Config()
    config.layer_types = ["full_attention", "sliding_attention"]
    config.rope_parameters = {
        "full_attention": {
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        "sliding_attention": {"rope_theta": 1e4},
    }
    entries = attention_rope(config, [1, 0, 1])
    tables, indices = build_rotary_tables(Qwen3Config(head_dim=256), entries)
    assert indices == [0, 1, 0]
    assert [table.get_buffer("inv_freq").numel() for table in tables] == [128, 32]
    assert entries[0] == entries[2]
    assert entries[0]["rope_parameters"]["rope_theta"] == 1e4
    assert entries[1]["rope_parameters"] == {
        "rope_type": "default",
        "rope_theta": 1e7,
        "partial_rotary_factor": 0.25,
    }
    assert "mrope_section" in config.to_dict()["rope_parameters"]["full_attention"]


@pytest.mark.parametrize("width", [0, 63, 258])
def test_invalid_rotary_width(width):
    with pytest.raises(ValueError, match="Invalid rotary dimension"):
        build_rotary_embedding(Qwen3Config(head_dim=256), {"rope_dim": width})


def test_gated_query_weights(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen3_5_text"}')
    config = MambaAttnHybridSpeculatorConfig(
        transformer_layer_config=Qwen3Config(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 1e7,
                "partial_rotary_factor": 0.25,
            },
        ),
        block_pattern=["attention"],
        attn_kv_layer_ids=[3],
        latent_fusion_layer_ids=[3],
        mask_token_id=31,
        draft_vocab_size=32,
        speculators_config=SpeculatorsConfig(
            algorithm="mamba_attn_hybrid",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=7)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=str(tmp_path), architectures=[]),
        ),
    )
    model = MambaAttnHybridDraftModel(config)
    attn = model.attention_layers()[0].self_attn
    query = torch.randn(2, 8, 16)
    gated = torch.stack((query, torch.randn_like(query)), dim=1).reshape(32, 16)
    prefix = "model.language_model.layers.3.self_attn."
    save_file(
        {
            prefix + "q_proj.weight": gated,
            prefix + "k_proj.weight": torch.randn(8, 16),
            prefix + "v_proj.weight": torch.randn(8, 16),
            prefix + "q_norm.weight": torch.zeros(8),
            prefix + "k_norm.weight": torch.ones(8),
        },
        tmp_path / "model.safetensors",
    )
    model.init_from_verifier(str(tmp_path))
    torch.testing.assert_close(attn.q_proj.weight, query.flatten(0, 1))
    torch.testing.assert_close(attn.q_norm.weight, torch.ones(8))
    torch.testing.assert_close(attn.k_norm.weight, torch.full((8,), 2.0))
    assert (
        config.to_dict()["attn_rope"][0]["rope_parameters"]["partial_rotary_factor"]
        == 0.25
    )
