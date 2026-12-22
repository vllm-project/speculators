"""DSpine training through the shared block pipeline and flat checkpoints."""

import hashlib
import math

import pytest
import torch
from safetensors.torch import load_file
from torch.nn import functional
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.components import BackboneOutput
from speculators.models.dflash.model_definitions import Qwen3DFlashDecoderLayer
from speculators.models.dspine import DSpineDraftModel, DSpineSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig


def make_model(model_class=DSpineDraftModel, *, block_size=4):
    config = DSpineSpeculatorConfig(
        transformer_layer_config=Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
        ),
        draft_vocab_size=32,
        block_size=block_size,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        transfer_dim=4,
        message_dim=4,
        transition_top_k=4,
        curriculum_layers=1,
        speculators_config=SpeculatorsConfig(
            algorithm="dspine",
            proposal_methods=[
                GreedyTokenProposalConfig(speculative_tokens=block_size - 1)
            ],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path="dummy", architectures=[]),
        ),
    )
    config.transformer_layer_config._attn_implementation = "eager"
    model = model_class(config).float()
    # Nonzero injection writes exercise the learned path, not just initialization.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            name = name.removeprefix("backbone.")
            offset = int(hashlib.sha256(name.encode()).hexdigest()[:4], 16)
            values = torch.sin(torch.arange(parameter.numel()).float() + offset)
            values = values.reshape(parameter.shape)
            parameter.copy_(1 + 0.02 * values if "norm" in name else 0.1 * values)
        model.verifier_lm_head.weight.copy_(model.lm_head.weight)
        model.transfer_embeddings.copy_(
            functional.normalize(torch.sin(torch.arange(128).float()).view(32, 4))
        )
    return model


def make_batch():
    return {
        "hidden_states": torch.cos(torch.arange(24 * 32).float()).view(1, 24, 32),
        "input_ids": (torch.arange(24).view(1, -1) * 7) % 32,
        "loss_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0] * 2]).float(),
        "verifier_last_hidden_states": torch.sin(torch.arange(24 * 16).float()).view(
            1, 24, 16
        ),
        "document_ids": torch.tensor([[0] * 12 + [1] * 12]),
        "position_ids": torch.tensor([list(range(12)) * 2]),
    }


@pytest.mark.parametrize("max_anchors", [3, 12])
@pytest.mark.parametrize(
    ("training", "global_step"), [(True, 20), (True, 250), (True, 500), (False, 20)]
)
def test_packed_forward_backward(training, global_step, max_anchors):
    model = make_model().train(training)
    torch.manual_seed(42)
    _, loss, metrics = model(
        **make_batch(),
        max_anchors=max_anchors,
        global_step=global_step,
        total_training_steps=1000,
    )
    assert torch.isfinite(loss)
    torch.testing.assert_close(metrics["loss_sum"], loss.detach())
    assert metrics["loss_total"] == metrics["full_acc_total"]
    assert all(torch.isfinite(value) for value in metrics.values())
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    prefix_sum = sum(metrics[f"acceptance_rate_pos_{i}_sum"] for i in range(1, 4))
    torch.testing.assert_close(metrics["eal_sum"], metrics["eal_total"] + prefix_sum)
    assert metrics["eal_total"] > 0
    assert metrics["eal_total"] <= max_anchors


def test_flat_checkpoint_roundtrip(tmp_path, monkeypatch):
    model = make_model()
    model.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    assert "layers.0.self_attn.q_proj.weight" in saved
    assert "injection.readouts.0.weight" in saved
    assert "transfer_embeddings" in saved
    assert not any(name.startswith("backbone.") for name in saved)
    fake_verifier = {
        "embed_tokens.weight": model.embed_tokens.weight.detach().clone(),
        "lm_head.weight": model.lm_head.weight.detach().clone(),
        "model.norm.weight": model.verifier_norm.weight.detach().clone(),
    }
    monkeypatch.setattr(
        "speculators.utils.loading.load_model_layers",
        lambda names, _: {name: fake_verifier[name] for name in names},
    )
    loaded = DSpineDraftModel.from_pretrained(tmp_path, local_files_only=True)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)
    for name, tensor in model.remap_checkpoint_keys_for_load(saved).items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)


@pytest.mark.parametrize("execution", ["checkpointed", "compiled"])
def test_training_execution_preserves_loss_and_gradients(execution):
    reference = make_model()
    candidate = make_model()
    if execution == "checkpointed":
        candidate.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        forward = candidate
    else:
        forward = torch.compile(candidate, backend="eager")

    results = []
    for call in (reference, forward):
        torch.manual_seed(42)
        _, loss, metrics = call(
            **make_batch(), max_anchors=3, global_step=500, total_training_steps=1000
        )
        loss.backward()
        results.append((loss, metrics))
    torch.testing.assert_close(results[0][0], results[1][0])
    for name, value in results[0][1].items():
        torch.testing.assert_close(value, results[1][1][name])
    for name, parameter in reference.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(
                parameter.grad, dict(candidate.named_parameters())[name].grad
            )


def test_all_masked_blocks_have_no_loss_or_acceptance():
    model = make_model()
    batch = make_batch()
    batch["loss_mask"].zero_()
    _, loss, metrics = model(**batch, max_anchors=3)
    assert loss.item() == 0
    assert metrics["loss_total"].item() == 0
    assert metrics["eal_total"].item() == 0
    assert metrics["full_acc_total"].item() == 0
    loss.backward()
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_backbone_matches_explicit_adjacent_injection():
    model = make_model()
    batch = make_batch()
    inputs, layout = model.prepare_backbone_inputs(
        batch["hidden_states"],
        batch["input_ids"],
        batch["loss_mask"],
        batch["document_ids"],
        batch["position_ids"],
        max_anchors=3,
    )
    block_tokens = batch["input_ids"][0, layout.block_positions].view(-1, 4)
    backbone = model.backbone
    output = backbone(
        *inputs,
        block_tokens=block_tokens,
        injection=model.injection,
        transfer_embeddings=model.transfer_embeddings,
        curriculum_probability=1.0,
        aux_outputs=model.aux_outputs,
    )

    hidden = inputs.token_embeddings
    target = backbone.hidden_norm(backbone.fc(inputs.target_hidden))
    positions = backbone.rotary_emb(inputs.target_hidden, inputs.position_ids)
    curriculum = torch.ones(len(block_tokens), dtype=torch.bool)
    for i, layer in enumerate(backbone.layers):
        assert isinstance(layer, Qwen3DFlashDecoderLayer)
        pre_injection = layer(
            hidden_states=hidden,
            target_hidden=target,
            position_ids=inputs.position_ids,
            position_embeddings=positions,
            attention_mask=inputs.full_attn_mask,
            use_cache=False,
        )
        hidden, features = model.injection(
            i,
            pre_injection,
            codebook=model.transfer_embeddings,
            block_tokens=block_tokens,
            curriculum_blocks=curriculum if i == 0 else None,
        )
        torch.testing.assert_close(output.aux["layer_features"][i], features)
    torch.testing.assert_close(output.aux["final_pre_injection"], pre_injection)
    torch.testing.assert_close(output.hidden, backbone.norm(hidden))


def test_checkpoint_recomputation_preserves_explicit_backbone_states():
    model = make_model()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    captured = []
    handle = model.backbone.register_forward_hook(
        lambda module, args, output: captured.append(output)
    )
    torch.manual_seed(42)
    _, loss, _ = model(
        **make_batch(), max_anchors=3, global_step=20, total_training_steps=1000
    )
    handle.remove()
    output = captured[0]
    assert isinstance(output, BackboneOutput)
    assert set(output.aux) == set(model.aux_outputs)
    features = output.aux["layer_features"]
    assert features.shape[0] == len(model.backbone.layers)
    before = features.detach().clone()
    loss.backward()
    torch.testing.assert_close(features, before)


@pytest.mark.parametrize("block_size", [4, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_refine_candidates_matches_dense_reference(block_size, dtype):
    model = make_model(block_size=block_size).to(dtype)
    block_tokens = torch.arange(2 * block_size).reshape(2, block_size) % 32
    pre_injection = (
        torch.cos(torch.arange(2 * block_size * 16).float())
        .reshape(1, 2 * block_size, 16)
        .to(dtype)
    )
    unary_logits = (
        torch.sin(torch.arange(2 * block_size * 32).float())
        .reshape(1, 2 * block_size, 32)
        .to(dtype)
    )
    candidate_ids = unary_logits.topk(4, dim=-1).indices

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        predecessor_features = model.transfer_embeddings[
            block_tokens[:, :-1]
        ].float() * math.sqrt(model.config.transfer_dim)
        successors = model.injection.last_write(pre_injection, predecessor_features)
        with torch.autocast("cpu", enabled=False):
            normalized = (
                successors
                / (
                    successors.square().mean(-1, keepdim=True)
                    + model.backbone.norm.variance_epsilon
                ).sqrt()
                * model.backbone.norm.weight.float()
            )
            # Dense vocabulary projection independently checks selected-row scoring.
            dense_logits = functional.linear(normalized, model.lm_head.weight.float())
        successor_scores = dense_logits.gather(
            -1, candidate_ids.reshape(2, block_size, 4)[:, 1:]
        )
        anchor_scores = unary_logits[:, ::block_size].gather(
            -1, candidate_ids[:, ::block_size]
        )
        expected = torch.cat(
            [anchor_scores.reshape(2, 1, 4).float(), successor_scores], dim=1
        ).reshape_as(candidate_ids)

        actual = model.injection.refine_candidates(
            unary_logits,
            candidate_ids,
            pre_injection,
            block_tokens,
            transfer_embeddings=model.transfer_embeddings,
            norm=model.backbone.norm,
            lm_head=model.lm_head,
        )

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
