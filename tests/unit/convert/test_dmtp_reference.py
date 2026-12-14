import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from speculators.convert.dmtp.reference import (
    adapt_reference,
    export,
    initialize,
    transfer_source,
)
from speculators.losses.eager import ce_loss
from speculators.models.dflash.model_definitions import apply_rotary_pos_emb
from speculators.models.dflash.utils import select_anchors
from speculators.models.dmtp2 import DMTP2DraftModel, DMTP2SpeculatorConfig
from speculators.models.mtp.model_definitions import mtp_model_classes
from tests.unit.convert.test_dmtp_warmstart import _make_dflash, _make_dflash2


@pytest.fixture
def reference_and_verifier(tmp_path):
    source = _make_dflash2()
    decoder = source.config.transformer_layer_config.to_dict()
    ref = tmp_path / "reference"
    verifier = tmp_path / "verifier"
    ref.mkdir()
    verifier.mkdir()
    block = source.block_size
    ref_config = {
        **decoder,
        "architectures": ["DFlash2T1ResidualDraftModel"],
        "num_target_layers": 3,
        "block_size": block,
        "hidden_norm_zero_centered_gamma": True,
        "partial_rotary_factor": 0.5,
        "dflash_config": {
            "target_layer_ids": [0, 1],
            "mask_token_id": 0,
            "block_size": block,
            "input_layout": ["A", "T1"] + ["MASK"] * (block - 2),
            "mtp_hidden_only": True,
            "mtp_t1_residual": True,
            "mtp_prefix_eps": decoder["rms_norm_eps"],
            "mtp_prefix_rank": 4,
            "conv_base_kernel_identity_folded": True,
            "swa_window_size": 16,
            "draft_layer_context_windows": [16, 16],
            **{
                key: getattr(source.config, key)
                for key in (
                    "conv_kernel_size",
                    "conv_group_size",
                    "selector_rank",
                    "selector_top_k",
                )
            },
        },
    }
    (ref / "config.json").write_text(json.dumps(ref_config))
    expected = {
        key.removeprefix("backbone."): value
        for key, value in source.state_dict().items()
        if key.removeprefix("backbone.").startswith(
            ("layers.", "fc.", "norm.", "hidden_norm.", "candidate_selector.")
        )
    }
    expected["mtp_prefix_conditioner.down.weight"] = torch.randn(4, 16)
    expected["mtp_prefix_conditioner.up.weight"] = torch.randn(16, 4)
    save_file(
        {key: value.bfloat16() for key, value in expected.items()},
        ref / "model.safetensors",
    )

    qwen35 = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    tc = qwen35.Qwen3_5TextConfig(
        hidden_size=16,
        num_hidden_layers=3,
        intermediate_size=32,
        head_dim=8,
        layer_types=["full_attention"] * 3,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
        },
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
    )
    tc.save_pretrained(verifier)
    mtp = mtp_model_classes[tc.model_type].first_layer_class(tc, layer_idx=0)
    names = {
        "input_proj": "fc",
        "final_layernorm": "norm",
        "token_layernorm": "pre_fc_norm_embedding",
        "hidden_layernorm": "pre_fc_norm_hidden",
    }
    weights = {}
    for key, value in mtp.state_dict().items():
        module, rest = key.split(".", 1)
        name = (
            f"mtp.{names[module]}.{rest}" if module in names else f"mtp.layers.0.{key}"
        )
        weights[name] = value
    weights.update(
        {
            "model.embed_tokens.weight": torch.randn(64, 16),
            "lm_head.weight": torch.randn(64, 16),
            "model.norm.weight": torch.ones(16),
        }
    )
    save_file(weights, verifier / "model.safetensors")
    return ref, verifier


@pytest.mark.parametrize("kind", ["scratch", "dflash", "dflash2", "external_dflash2"])
def test_initialize_train_and_export(tmp_path, reference_and_verifier, kind):
    ref, verifier = reference_and_verifier
    checkpoint = tmp_path / "init"
    source_dir = None
    if kind != "scratch":
        source = _make_dflash() if kind == "dflash" else _make_dflash2()
        source.config.aux_hidden_state_layer_ids = [1, 2]
        source_dir = str(tmp_path / "source")
        source.save_pretrained(source_dir)
        if kind == "external_dflash2":
            external = source.config.transformer_layer_config.to_dict()
            external.update(
                architectures=["DFlash2DraftModel"],
                dflash_config={
                    "target_layer_ids": [0, 1],
                    "selector_rank": 8,
                    "conv_kernel_size": 2,
                    "conv_group_size": 16,
                },
            )
            (tmp_path / "source" / "config.json").write_text(json.dumps(external))
    initialize(ref, str(verifier), checkpoint, source_dir, allow_partial=False, seed=7)
    cfg = DMTP2SpeculatorConfig.from_pretrained(checkpoint)
    cfg.transformer_layer_config._attn_implementation = "eager"
    model = DMTP2DraftModel.from_pretrained(checkpoint, config=cfg).float().train()
    assert model.backbone.rotary_emb.inv_freq.numel() == 2
    assert model.fusion.up.weight.count_nonzero() == 0
    if kind != "scratch":
        torch.testing.assert_close(
            model.backbone.fc.weight, source.backbone.fc.weight.bfloat16().float()
        )
        torch.testing.assert_close(
            model.backbone.hidden_norm.weight,
            (source.backbone.hidden_norm.weight - 1).bfloat16().float(),
        )
        if kind in {"dflash2", "external_dflash2"}:
            torch.testing.assert_close(
                model.layers[0].attention_conv.base_kernel,
                source.layers[0].attention_conv.base_kernel.bfloat16().float(),
            )
            torch.testing.assert_close(
                model.candidate_selector.successor_codebook,
                source.candidate_selector.successor_codebook.bfloat16().float(),
            )
    _, loss, _ = model(
        torch.randn(1, 32, 32),
        torch.randint(0, 64, (1, 32)),
        torch.ones(1, 32),
        torch.randn(1, 32, 16),
        torch.zeros(1, 32, dtype=torch.long),
        max_anchors=3,
        loss_config={"ce": (ce_loss, 1.0)},
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.mtp_layers.parameters())
    assert model.fusion.up.weight.grad.abs().sum() > 0
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()
    trained = tmp_path / "trained"
    model.save_pretrained(trained)
    output = tmp_path / "draft"
    output.mkdir()
    export(ref, trained, output)
    saved = load_file(output / "model.safetensors")
    assert saved.keys() == load_file(ref / "model.safetensors").keys()
    params = {
        name.removeprefix("backbone."): param
        for name, param in model.named_parameters()
    }
    for key, value in saved.items():
        param = params[key.replace("mtp_prefix_conditioner.", "fusion.")]
        torch.testing.assert_close(value, param.bfloat16())
    assert (output / "config.json").read_bytes() == (ref / "config.json").read_bytes()


@pytest.mark.parametrize("kind", ["scratch", "dflash", "dflash2"])
def test_adapt_to_different_verifier(tmp_path, reference_and_verifier, kind):
    ref, verifier = reference_and_verifier
    template = tmp_path / "template"
    template.mkdir()
    original = json.loads((ref / "config.json").read_text())
    original.update(
        hidden_size=32,
        vocab_size=128,
        num_target_layers=9,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    original["dflash_config"].update(
        target_layer_ids=[0, 5], mask_token_id=100, context_fc_input_size=64
    )
    (template / "config.json").write_text(json.dumps(original))
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    mask = 3
    if kind == "scratch":
        tokenizer = Tokenizer(
            WordLevel({"<unk>": 0, "a": 1, "b": 2, "<mask>": 3}, unk_token="<unk>")
        )
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, mask_token="<mask>"
        ).save_pretrained(verifier)
        mask = None
    adapt_reference(
        template, str(verifier), recipe, mask_token_id=mask, target_layer_ids=None
    )
    config = json.loads((recipe / "config.json").read_text())
    assert config["architectures"] == original["architectures"]
    assert (
        config["hidden_size"],
        config["vocab_size"],
        config["num_target_layers"],
    ) == (16, 64, 3)
    assert (config["num_attention_heads"], config["num_key_value_heads"]) == (2, 1)
    dc = config["dflash_config"]
    assert (dc["target_layer_ids"], dc["native_hidden_layer"], dc["mask_token_id"]) == (
        [0, 1],
        2,
        3,
    )
    assert dc["context_fc_input_size"] == 32
    source_dir = None
    if kind != "scratch":
        source = _make_dflash() if kind == "dflash" else _make_dflash2()
        source.config.aux_hidden_state_layer_ids = [1, 2]
        source_dir = str(tmp_path / "source")
        source.save_pretrained(source_dir)
    init = tmp_path / "init"
    initialize(recipe, str(verifier), init, source_dir, False, 7)
    out = tmp_path / "draft"
    out.mkdir()
    export(recipe, init, out)
    assert (out / "config.json").read_bytes() == (recipe / "config.json").read_bytes()
    expected = load_file(ref / "model.safetensors")
    saved = load_file(out / "model.safetensors")
    assert {k: v.shape for k, v in saved.items()} == {
        k: v.shape for k, v in expected.items()
    }
    if kind == "scratch":
        weights = load_file(init / "model.safetensors")
        del weights["fusion.down.weight"]
        save_file(weights, init / "model.safetensors")
        with pytest.raises(ValueError, match="Draft tensor key mismatch"):
            export(recipe, init, out)


def test_sharded_reference_schema(tmp_path, reference_and_verifier):
    ref, verifier = reference_and_verifier
    init = tmp_path / "init"
    initialize(ref, str(verifier), init, None, False, 7)
    weights = load_file(ref / "model.safetensors")
    (ref / "model.safetensors").unlink()
    keys = sorted(weights)
    index = {}
    for i in range(2):
        shard = f"model-{i}.safetensors"
        save_file({key: weights[key] for key in keys[i::2]}, ref / shard)
        index.update(dict.fromkeys(keys[i::2], shard))
    (ref / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    out = tmp_path / "draft"
    out.mkdir()
    export(ref, init, out)
    assert load_file(out / "model.safetensors").keys() == weights.keys()


def test_partial_warmstart_checks_layer_identity(reference_and_verifier, tmp_path):
    ref, verifier = reference_and_verifier
    initialize(ref, str(verifier), tmp_path / "init", None, False, 7)
    target = DMTP2DraftModel(DMTP2SpeculatorConfig.from_pretrained(tmp_path / "init"))
    source = _make_dflash()
    # External DFlash: different aux layers, wider MLP, different head
    # grouping even though the K projection has the same physical shape.
    cfg = source.config.transformer_layer_config.to_dict()
    cfg.update(
        intermediate_size=48,
        head_dim=4,
        num_key_value_heads=2,
        architectures=["DFlashDraftModel"],
        dflash_config={"target_layer_ids": [1, 2]},
    )
    weights = {k.removeprefix("backbone."): v for k, v in source.state_dict().items()}
    for key in weights:
        if key.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight")):
            weights[key] = torch.randn(48, 16)
        if key.endswith(".mlp.down_proj.weight"):
            weights[key] = torch.randn(16, 48)
    saved_fc = target.backbone.fc.weight.detach().clone()
    saved_k = target.layers[0].self_attn.k_proj.weight.detach().clone()
    with pytest.raises(ValueError, match="fc.weight"):
        transfer_source(target, cfg, weights, allow_partial=False)
    transfer_source(target, cfg, weights, allow_partial=True)
    torch.testing.assert_close(target.backbone.fc.weight, saved_fc)
    torch.testing.assert_close(target.layers[0].self_attn.k_proj.weight, saved_k)
    for projection in ("gate_proj", "up_proj", "down_proj"):
        key = f"layers.0.mlp.{projection}.weight"
        torch.testing.assert_close(
            target.get_parameter(f"backbone.{key}"),
            weights[key][:32, :] if projection != "down_proj" else weights[key][:, :32],
        )


def test_packed_predictor_and_tail_stay_in_anchor_document():
    docs = torch.arange(3).repeat_interleave(7).unsqueeze(0)
    anchors, valid = select_anchors(torch.ones_like(docs), 32, 4, 2, 1, docs)
    anchors = anchors[valid]
    assert len(anchors) > 0
    assert torch.equal(docs[:, anchors - 1], docs[:, anchors + 3])


def test_partial_rope_preserves_tail():
    q, k = torch.randn(1, 2, 3, 8), torch.randn(1, 1, 7, 8)
    phase = torch.randn(1, 7, 2).repeat(1, 1, 2)
    qr, kr = apply_rotary_pos_emb(q, k, phase.cos(), phase.sin())
    for orig, rotated in ((q, qr), (k, kr)):
        torch.testing.assert_close(rotated[..., 4:], orig[..., 4:])
        half1, half2 = orig[..., :4].chunk(2, dim=-1)
        angle = phase[:, None, -orig.size(2) :]
        expected = (
            orig[..., :4] * angle.cos() + torch.cat((-half2, half1), -1) * angle.sin()
        )
        torch.testing.assert_close(rotated[..., :4], expected)
