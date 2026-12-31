"""Offline unit tests for EAGLE-4 Stage 1 dense drafter (PR1)."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from pydantic import ValidationError
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import LlamaConfig

from speculators import (
    SpeculatorModel,
    SpeculatorModelConfig,
    SpeculatorsConfig,
    VerifierConfig,
)
from speculators.losses import resolve_loss_config
from speculators.models.eagle3 import Eagle3DraftModel, Eagle3SpeculatorConfig
from speculators.models.eagle4 import (
    DEFAULT_EAGLE4_SLIDING_WINDOW,
    Eagle4DraftModel,
    Eagle4SpeculatorConfig,
)
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train import cli as train_cli
from speculators.train.config import TrainConfig

if TYPE_CHECKING:
    from pathlib import Path

VOCAB = 64
HIDDEN = 32
INTERMEDIATE = 64
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 8
NUM_AUX = 3
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_EAGER_LOSS = resolve_loss_config("kl_div", "eager")

_EXPECTED_TRAINABLE_KEYS = {
    "fc.weight",
    "fc_norm.0.weight",
    "fc_norm.1.weight",
    "fc_norm.2.weight",
    "layers.0.hidden_norm.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "layers.0.mlp.gate_proj.weight",
    "layers.0.mlp.up_proj.weight",
    "layers.0.mlp.down_proj.weight",
    "layers.0.self_attn.q_proj.weight",
    "layers.0.self_attn.k_proj.weight",
    "layers.0.self_attn.v_proj.weight",
    "layers.0.self_attn.o_proj.weight",
    "norm.weight",
}

_EXPECTED_FROZEN_KEYS = {
    "embed_tokens.weight",
    "lm_head.weight",
    "verifier_lm_head.weight",
    "verifier_norm.weight",
}


def _make_tl_config(**overrides) -> LlamaConfig:
    kwargs: dict = {
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 1,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
    }
    tl_config = LlamaConfig(**{**kwargs, **overrides})
    tl_config._attn_implementation = "eager"
    return tl_config


def _make_speculators_config(
    verifier_path: str | None = None,
    *,
    algorithm: str = "eagle4",
) -> SpeculatorsConfig:
    return SpeculatorsConfig(
        algorithm=algorithm,
        proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
        default_proposal_method="greedy",
        verifier=VerifierConfig(
            name_or_path=verifier_path,
            architectures=["Qwen3ForCausalLM"],
        ),
    )


def _make_model(
    *,
    seed: int = 0,
    sliding_window: int | None = None,
    verifier_path: str | None = None,
    embed_requires_grad: bool = False,
    model_cls: type[Eagle3DraftModel] = Eagle4DraftModel,
) -> Eagle3DraftModel:
    torch.manual_seed(seed)
    if model_cls is Eagle3DraftModel:
        config = Eagle3SpeculatorConfig(
            transformer_layer_config=_make_tl_config(
                sliding_window=2048, layer_types=["sliding_attention"]
            ),
            eagle_aux_hidden_state_layer_ids=[1, 3, 5],
            draft_vocab_size=VOCAB,
            norm_before_fc=True,
            norm_output=True,
            speculators_config=_make_speculators_config(algorithm="eagle3"),
        )
    else:
        config = Eagle4SpeculatorConfig(
            transformer_layer_config=_make_tl_config(sliding_window=sliding_window),
            eagle_aux_hidden_state_layer_ids=[1, 3, 5],
            embed_requires_grad=embed_requires_grad,
            speculators_config=_make_speculators_config(verifier_path),
        )
    model = model_cls(config)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(seed + 100)
        model.embed_tokens.weight.normal_(0.0, 0.1, generator=gen)
        lm_w = torch.randn(VOCAB, HIDDEN, generator=gen) * 0.1
        model.lm_head.weight.copy_(lm_w)
        model.verifier_lm_head.weight.copy_(lm_w)
        model.verifier_norm.weight.fill_(1.0)
    return model.to(_DEVICE)


def _make_batch(
    seq_len: int = 8,
    *,
    seed: int = 42,
    doc_ids: list[int] | None = None,
    loss_mask: list[bool] | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    hidden_states = torch.randn(1, seq_len, NUM_AUX * HIDDEN, generator=gen)
    input_ids = torch.randint(0, VOCAB, (1, seq_len), generator=gen)
    verifier_last = torch.randn(1, seq_len, HIDDEN, generator=gen)
    document_ids = (
        torch.tensor([doc_ids], dtype=torch.long)
        if doc_ids is not None
        else torch.zeros(1, seq_len, dtype=torch.long)
    )
    mask = (
        torch.tensor([loss_mask], dtype=torch.bool)
        if loss_mask is not None
        else torch.ones(1, seq_len, dtype=torch.bool)
    )
    return {
        key: value.to(_DEVICE)
        for key, value in {
            "hidden_states": hidden_states,
            "input_ids": input_ids,
            "document_ids": document_ids,
            "loss_mask": mask,
            "verifier_last_hidden_states": verifier_last,
        }.items()
    }


def _capture_first_step_logits(
    model: Eagle3DraftModel,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    captured: list[torch.Tensor] = []

    def _hook(_module, _inputs, output):
        captured.append(output.detach().clone())

    with model.lm_head.register_forward_hook(_hook), torch.no_grad():
        model(
            hidden_states=batch["hidden_states"],
            input_ids=batch["input_ids"],
            document_ids=batch["document_ids"],
            position_ids=batch.get("position_ids"),
            ttt_steps=1,
        )
    return torch.cat(captured, dim=1)


@pytest.fixture
def verifier_dir(tmp_path: Path) -> Path:
    path = tmp_path / "verifier"
    _make_tl_config(
        num_hidden_layers=8, architectures=["LlamaForCausalLM"]
    ).save_pretrained(path)
    gen = torch.Generator().manual_seed(7)
    weights = {
        "model.embed_tokens.weight": torch.randn(VOCAB, HIDDEN, generator=gen) * 0.1,
        "lm_head.weight": torch.randn(VOCAB, HIDDEN, generator=gen) * 0.1,
        "model.norm.weight": torch.ones(HIDDEN),
    }
    save_file(weights, path / "model.safetensors")
    return path


def test_eagle4_config_defaults_and_roundtrip(tmp_path: Path):
    layer_config = _make_tl_config()
    cfg = Eagle4SpeculatorConfig(
        transformer_layer_config=layer_config,
        speculators_config=_make_speculators_config(),
    )
    # Validation must not modify a caller-owned decoder configuration.
    assert getattr(layer_config, "layer_types", None) is None
    assert getattr(layer_config, "sliding_window", None) is None
    cfg.save_pretrained(tmp_path)
    for loaded in (
        cfg,
        SpeculatorModelConfig.from_dict(cfg.to_dict()),
        SpeculatorModelConfig.from_pretrained(tmp_path),
    ):
        assert isinstance(loaded, Eagle4SpeculatorConfig)
        assert loaded.speculators_model_type == "eagle4"
        assert loaded.fc_norm
        assert loaded.norm_output
        assert not loaded.norm_before_fc
        assert not loaded.embed_requires_grad
        assert loaded.draft_vocab_size == loaded.target_vocab_size == VOCAB
        layer = loaded.transformer_layer_config
        assert layer.sliding_window == DEFAULT_EAGLE4_SLIDING_WINDOW
        assert layer.use_sliding_window is True
        assert layer.layer_types == ["sliding_attention"]

    default_cfg = Eagle4SpeculatorConfig(speculators_config=_make_speculators_config())
    assert default_cfg.draft_vocab_size == default_cfg.target_vocab_size
    assert (
        default_cfg.transformer_layer_config.sliding_window
        == DEFAULT_EAGLE4_SLIDING_WINDOW
    )


@pytest.mark.parametrize(
    ("cfg_overrides", "match"),
    [
        ({"draft_vocab_size": VOCAB // 2}, "full vocabulary"),
        ({"norm_before_fc": True}, "mutually exclusive"),
    ],
)
def test_eagle4_config_rejects_invalid_inputs(cfg_overrides, match):
    with pytest.raises(ValidationError, match=match):
        Eagle4SpeculatorConfig(
            transformer_layer_config=_make_tl_config(),
            speculators_config=_make_speculators_config(),
            **cfg_overrides,
        )


def _expected_projection(model, batch):
    # Normalize over each layer independently, keeping the original capture order.
    x = batch["hidden_states"].unflatten(-1, (NUM_AUX, HIDDEN))
    weights = torch.stack([norm.weight for norm in model.fc_norm])
    eps = model.config.transformer_layer_config.rms_norm_eps
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weights
    return model.fc(normalized.flatten(-2))


def test_ttt_inputs_and_feedback():
    model = _make_model().train()
    layer = model.layers[0]
    batch = _make_batch(doc_ids=[0, 0, 0, 0, 1, 1, 1, -1])
    positions = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 0]], device=_DEVICE)
    inputs, rotations, outputs = [], [], []
    # Inspect the actual decoder inputs without tracing the hooks into the graph.
    with (
        torch.compiler.set_stance("force_eager"),
        layer.register_forward_pre_hook(lambda _, args: inputs.append(args[0])),
        model.rotary_emb.register_forward_pre_hook(
            lambda _, args: rotations.append(args[1])
        ),
        model.norm.register_forward_hook(lambda _, args, out: outputs.append(out)),
    ):
        model(**batch, position_ids=positions, ttt_steps=3, loss_config=_EAGER_LOSS)

    # Later steps must backpropagate through the post-norm feedback path.
    (grad,) = torch.autograd.grad(outputs[2][0, 0, 0], outputs[0])
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0

    hidden = _expected_projection(model, batch)
    for step in range(3):
        torch.testing.assert_close(rotations[step], positions + step)
        torch.testing.assert_close(inputs[step][..., HIDDEN:], hidden)
        for start, end in ((0, 4), (4, 7)):
            expected = model.embed_tokens(batch["input_ids"][:, start + step : end])
            torch.testing.assert_close(
                inputs[step][:, start : end - step, :HIDDEN], expected
            )
        hidden = outputs[step]


@torch.no_grad()
def test_first_layer_residual_and_masked_accuracy():
    model = _make_model().eval()
    batch = _make_batch(
        doc_ids=[0, 0, 0, 0, 1, 1, 1, -1],
        loss_mask=[False, True, True, True, False, True, True, False],
    )
    # Zero attention and MLP projections isolate the unnormalized residual. The
    # frozen teacher and draft heads share weights, so matching states must agree.
    layer = model.layers[0]
    layer.self_attn.o_proj.weight.zero_()
    layer.mlp.down_proj.weight.zero_()
    # A constant state makes every valid prediction correct except target 3.
    batch["hidden_states"] = batch["hidden_states"][:, :1].expand(-1, 8, -1)
    raw = _expected_projection(model, batch)
    batch["verifier_last_hidden_states"] = raw.clone()
    batch["verifier_last_hidden_states"][:, 3].neg_()
    residuals = []
    with (
        torch.compiler.set_stance("force_eager"),
        model.norm.register_forward_pre_hook(lambda _, args: residuals.append(args[0])),
    ):
        _, _, metrics = model(**batch, ttt_steps=3, loss_config=_EAGER_LOSS)
    torch.testing.assert_close(residuals[0], raw)
    for t, (hits, targets, prefixes) in enumerate([(4, 5, 5), (2, 5, 3), (0, 3, 1)]):
        assert metrics[f"full_acc_{t}_sum"].item() == hits
        assert metrics[f"full_acc_{t}_total"].item() == targets
        assert metrics[f"cond_acc_{t}_sum"].item() == hits
        assert metrics[f"cond_acc_{t}_total"].item() == prefixes


def test_sliding_window_is_causal():
    # At position 7 a window of four includes positions 4 through 7 only.
    model = _make_model(seed=2, sliding_window=4).eval()
    batch = _make_batch(seq_len=10, seed=22)
    baseline = _capture_first_step_logits(model, batch)[:, 7]
    for position in (3, 4, 8):
        changed = {k: v.clone() for k, v in batch.items()}
        changed["hidden_states"][:, position] += 10.0
        changed["input_ids"][:, position] = (
            batch["input_ids"][:, position] + 7
        ) % VOCAB
        actual = _capture_first_step_logits(model, changed)[:, 7]
        if position == 4:
            assert not torch.allclose(actual, baseline)
        else:
            torch.testing.assert_close(actual, baseline)


def test_padding_isolation_and_all_zero_loss_mask():
    model = _make_model(seed=3)
    batch = _make_batch(
        seq_len=8,
        seed=33,
        doc_ids=[0, 0, 0, 0, 0, -1, -1, -1],
        loss_mask=[True, True, True, True, True, False, False, False],
    )
    base_logits = _capture_first_step_logits(model, batch)
    _, base_loss, _ = model(**batch, ttt_steps=2, loss_config=_EAGER_LOSS)

    perturbed = {k: v.clone() for k, v in batch.items()}
    perturbed["hidden_states"][:, 5:, :] = 99.0
    perturbed["input_ids"][:, 5:] = (perturbed["input_ids"][:, 5:] + 13) % VOCAB
    perturbed["verifier_last_hidden_states"][:, 5:, :] = -77.0
    pert_logits = _capture_first_step_logits(model, perturbed)
    _, pert_loss, _ = model(**perturbed, ttt_steps=2, loss_config=_EAGER_LOSS)

    torch.testing.assert_close(pert_logits[:, :5, :], base_logits[:, :5, :])
    torch.testing.assert_close(pert_loss, base_loss)

    # All-zero loss mask must yield finite 0 loss and finite zero gradients (no NaN)
    zero_mask_batch = {
        **batch,
        "loss_mask": torch.zeros(1, 8, dtype=torch.bool, device=_DEVICE),
    }
    model.zero_grad(set_to_none=True)
    _, zero_loss, _ = model(**zero_mask_batch, ttt_steps=2, loss_config=_EAGER_LOSS)
    assert torch.isfinite(zero_loss)
    assert zero_loss.item() == pytest.approx(0.0, abs=1e-7)
    zero_loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
            assert torch.all(param.grad == 0), f"Expected zero grad for {name}"


def test_backward_gradients_and_optimizer_steps():
    model = _make_model(seed=5)
    batch = _make_batch(seq_len=8, seed=55)

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert trainable == _EXPECTED_TRAINABLE_KEYS
    assert frozen == _EXPECTED_FROZEN_KEYS

    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    # Weight decay alone must not count as a gradient-driven update.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(**batch, ttt_steps=2, loss_config=_EAGER_LOSS)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        loss.backward()
        for name, param in model.named_parameters():
            if name in frozen:
                assert param.grad is None, f"Frozen param {name} received gradient"
            else:
                assert param.grad is not None, f"Trainable param {name} missing grad"
                assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        optimizer.step()

    for name, param in model.named_parameters():
        if name in frozen:
            assert torch.equal(param.detach(), before[name]), (
                f"Frozen param {name} changed during optimization"
            )
        else:
            assert torch.isfinite(param).all()
            assert not torch.equal(param.detach(), before[name]), (
                f"Trainable param {name} did not update"
            )


@pytest.mark.parametrize("model_cls", [Eagle3DraftModel, Eagle4DraftModel])
def test_packed_ttt_matches_separate_documents(model_cls):
    model = _make_model(seed=4, model_cls=model_cls).eval()
    docs = [_make_batch(seq_len=5, seed=41), _make_batch(seq_len=4, seed=42)]
    packed = {k: torch.cat([doc[k] for doc in docs], dim=1) for k in docs[0]}
    # Both attention and TTT boundary masks must accept CPU document IDs.
    packed["document_ids"] = torch.tensor([[0] * 5 + [1] * 4])
    packed["position_ids"] = torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3, 4]], device=_DEVICE)
    logits = _capture_first_step_logits(model, packed)
    separate = torch.cat(
        [_capture_first_step_logits(model, doc) for doc in docs], dim=1
    )
    torch.testing.assert_close(logits, separate, atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        _, loss, metrics = model(**packed, ttt_steps=3, loss_config=_EAGER_LOSS)
        a, b = [model(**doc, ttt_steps=3, loss_config=_EAGER_LOSS) for doc in docs]
    assert [metrics[f"loss_{i}_total"].item() for i in range(3)] == [9, 7, 5]
    torch.testing.assert_close(loss, a[1] + b[1])
    for key, value in metrics.items():
        torch.testing.assert_close(value, a[2][key] + b[2][key], msg=key)


def test_chunked_head_matches_dense_loss_metrics_and_gradients():
    model = _make_model(seed=7)
    # Keep the EAGLE-4 architecture and swap only the scoring path.
    dense = Eagle3DraftModel(model.config).to(_DEVICE)
    dense.load_state_dict(model.state_dict())
    # Two documents with masked prompts, crossing the real 256-row chunk boundary.
    batch = _make_batch(
        seq_len=320,
        seed=37,
        doc_ids=[0] * 180 + [1] * 140,
        loss_mask=[False] * 35 + [True] * 145 + [False] * 22 + [True] * 118,
    )
    batch["position_ids"] = torch.tensor(
        [list(range(1, 181)) + list(range(1, 141))], device=_DEVICE
    )
    kwargs = {
        "ttt_steps": 3,
        "ttt_step_loss_decay": 0.8,
        "loss_config": resolve_loss_config('{"ce": 0.2, "kl_div": 0.8}', "eager"),
    }
    # Bound both vocabulary projections, including any backward recomputation.
    projected_rows = []

    def record_rows(module, inputs):
        projected_rows.append((module, inputs[0].size(1)))

    with (
        model.lm_head.register_forward_pre_hook(record_rows),
        model.verifier_lm_head.register_forward_pre_hook(record_rows),
    ):
        preds, loss, metrics = model(**batch, **kwargs)
        loss.backward()
    assert {head for head, _ in projected_rows} == {
        model.lm_head,
        model.verifier_lm_head,
    }
    assert max(size for _, size in projected_rows) <= 256
    dense_preds, dense_loss, dense_metrics = dense(**batch, **kwargs)
    with torch.no_grad():
        # Both models share the TTT loop, so check decay against unweighted steps.
        _, _, unweighted = model(
            **batch, ttt_steps=3, loss_config=kwargs["loss_config"]
        )
        for step in range(3):
            key = f"loss_{step}_sum"
            torch.testing.assert_close(metrics[key], unweighted[key] * 0.8**step)

        # The no-teacher path chunks independently. Check token order across the split.
        inference = model(
            **{
                k: v
                for k, v in batch.items()
                if k not in ("loss_mask", "verifier_last_hidden_states")
            },
            ttt_steps=3,
        )
    torch.testing.assert_close(inference, dense_preds)
    dense_loss.backward()
    torch.testing.assert_close(preds, dense_preds)
    torch.testing.assert_close(loss, dense_loss)
    torch.testing.assert_close(metrics, dense_metrics)
    for name, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, dense.get_parameter(name).grad, msg=name)


def test_embed_requires_grad_opt_in():
    model = _make_model(seed=6, embed_requires_grad=True)
    embedding = model.embed_tokens.weight
    batch = _make_batch(seq_len=5)
    _, loss, _ = model(**batch, ttt_steps=2, loss_config=_EAGER_LOSS)
    loss.backward()
    rows = batch["input_ids"].unique()
    before = embedding.detach()[rows].clone()
    assert embedding.grad is not None
    assert embedding.grad[rows].abs().sum() > 0
    torch.optim.SGD([embedding], lr=0.1).step()
    assert not torch.equal(before, embedding.detach()[rows])
    assert model.lm_head.weight.grad is None


def test_checkpoint_keys_and_save_load_equivalence(tmp_path: Path, verifier_dir: Path):
    model = _make_model(seed=7, verifier_path=str(verifier_dir))
    model.load_verifier_weights()
    model.eval()
    batch = _make_batch(seq_len=8, seed=77)
    orig_logits = _capture_first_step_logits(model, batch)
    with torch.no_grad():
        _, orig_loss, _ = model(**batch, ttt_steps=2, loss_config=_EAGER_LOSS)

    ckpt_dir = tmp_path / "eagle4_ckpt"
    model.save_pretrained(ckpt_dir)

    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as sf:
        saved_keys = set(sf.keys())

    assert saved_keys == _EXPECTED_TRAINABLE_KEYS | {
        "embed_tokens.weight",
        "lm_head.weight",
    }

    config = Eagle4SpeculatorConfig.from_pretrained(ckpt_dir)
    config.transformer_layer_config._attn_implementation = "eager"
    reloaded = SpeculatorModel.from_pretrained(ckpt_dir, config=config).to(_DEVICE)
    assert isinstance(reloaded, Eagle4DraftModel)
    assert {name for name, p in reloaded.named_parameters() if not p.requires_grad} == (
        _EXPECTED_FROZEN_KEYS
    )

    reloaded.eval()

    reloaded_logits = _capture_first_step_logits(reloaded, batch)
    with torch.no_grad():
        _, reloaded_loss, _ = reloaded(**batch, ttt_steps=2, loss_config=_EAGER_LOSS)
    torch.testing.assert_close(reloaded_logits, orig_logits)
    torch.testing.assert_close(reloaded_loss, orig_loss)


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_from_pretrained_forwards_trust_remote_code(
    tmp_path: Path, verifier_dir: Path, trust_remote_code
):
    model = _make_model(seed=8, verifier_path=str(verifier_dir))
    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(ckpt_dir)

    with patch(
        "speculators.models.eagle3.core.resolve_target_layer_ids",
        return_value=[1, 3, 5],
    ) as mock_resolve:
        args = argparse.Namespace(
            from_pretrained=str(ckpt_dir),
            verifier_name_or_path=str(verifier_dir),
            draft_attn_impl="eager",
            trust_remote_code=trust_remote_code,
        )
        train_cli.build_draft_model(args, Eagle4DraftModel, None, None, None)
        assert mock_resolve.call_args.kwargs["trust_remote_code"] is trust_remote_code


def test_train_config_eagle4_defaults_overrides_and_flex_alignment():
    flags = ["--verifier-name-or-path", "dummy-verifier", "--speculator-type", "eagle4"]
    cfg = TrainConfig.resolve(flags)
    flat = cfg.flatten()
    assert TrainConfig.from_flat(flat).flatten() == flat
    assert flat["norm_before_residual"] is False
    assert flat["fc_norm"] is True
    assert flat["sliding_window"] == DEFAULT_EAGLE4_SLIDING_WINDOW

    # Explicit overrides survive resolution and round-trip
    overridden = TrainConfig.resolve(
        [
            *flags,
            "--no-fc-norm",
            "--sliding-window",
            "1024",
            "--draft-attn-impl",
            "eager",
            "--total-seq-len",
            "200",
        ]
    )
    ov_flat = overridden.flatten()
    assert ov_flat["fc_norm"] is False
    assert ov_flat["sliding_window"] == 1024
    assert ov_flat["total_seq_len"] == 200

    norm_override = TrainConfig.resolve([*flags, "--norm-before-residual"])
    assert norm_override.flatten()["norm_before_residual"] is True

    # Unaligned total_seq_len with flex attention is rejected for eagle4
    with pytest.raises(SystemExit):
        TrainConfig.resolve([*flags, "--total-seq-len", "200"])


def test_train_cli_dry_run(tmp_path: Path, verifier_dir: Path):
    save_dir = tmp_path / "dry_run_out"
    flags = [
        "--verifier-name-or-path",
        str(verifier_dir),
        "--speculator-type",
        "eagle4",
        "--draft-attn-impl",
        "eager",
        "--hidden-states-dtype",
        "float32",
        "--mask-token-id",
        "0",
        "--save-path",
        str(save_dir),
        "--dry-run",
        "--target-layer-ids",
        "1",
        "8",
        "3",
    ]
    train_cli.main(TrainConfig.resolve(flags))

    reloaded = SpeculatorModel.from_pretrained(save_dir)
    SpeculatorModel.verify_training_compatible(reloaded)
    assert reloaded.target_layer_ids == [1, 8, 3]
    assert reloaded.config.fc_norm is True
    assert reloaded.config.norm_output is True
    assert reloaded.config.draft_vocab_size == VOCAB
    assert reloaded.sliding_window == DEFAULT_EAGLE4_SLIDING_WINDOW
    assert reloaded.sliding_window_indices == [0]


@pytest.mark.parametrize("targets", [[1, 3, 5], [1, 3, 8], [8, 1, 3], [1, 8, 3]])
def test_train_cli_offline_capture_layout(tmp_path: Path, verifier_dir: Path, targets):
    # The verifier has eight layers. Its final state can also be an FC input.
    data = tmp_path / "data"
    row = {"input_ids": [1, 2, 3], "loss_mask": [False, True, False], "seq_len": 3}
    Dataset.from_list([row, row]).with_format("torch").save_to_disk(data)
    flags = [
        "--speculator-type",
        "eagle4",
        "--verifier-name-or-path",
        str(verifier_dir),
        "--data-path",
        str(data),
        "--hidden-states-path",
        str(tmp_path),
        "--save-path",
        str(tmp_path / "checkpoints"),
        "--on-missing",
        "raise",
        "--mask-token-id",
        "0",
        "--num-workers",
        "0",
        "--total-seq-len",
        "128",
        "--target-layer-ids",
        *map(str, targets),
    ]
    with patch.object(train_cli, "Trainer") as trainer:
        train_cli.main(TrainConfig.resolve(flags))
    train, val = trainer.call_args.args[2:]

    def write(index, layers, *, tagged=True):
        ids = torch.tensor(layers)
        states = ids[:, None] + 10 * torch.arange(3)[:, None, None]
        payload = {
            "hidden_states": states.expand(-1, -1, HIDDEN).contiguous().float(),
            "token_ids": torch.tensor(row["input_ids"]),
        }
        if tagged:
            payload["layer_ids"] = ids
        save_file(payload, tmp_path / f"hs_{index}.safetensors")

    layers = list(targets)
    if 8 not in layers:
        layers.append(8)
    # vLLM writes untagged captures in execution order, not request order.
    write(0, sorted(layers), tagged=False)
    write(1, layers[::-1])
    for loader in (train, val):
        batch = next(iter(loader))
        assert batch["input_ids"][0, :2].tolist() == [2, 3]
        assert batch["loss_mask"][0, :2].tolist() == [True, False]
        assert batch["hidden_states"][0, 0, ::HIDDEN].tolist() == targets
        assert batch["verifier_last_hidden_states"][0, :2, 0].tolist() == [18, 28]

    write(0, layers[:-1], tagged=False)
    with pytest.raises(ValueError, match="capture.*final"):
        next(iter(train))
    write(1, [0, *layers[1:]])
    with pytest.raises(ValueError, match="layer IDs"):
        next(iter(val))
