"""Offline unit tests for EAGLE-4 Stage 1 dense drafter (PR1)."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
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
from speculators.models.eagle3.data import shift_batch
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
        "max_position_embeddings": 128,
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
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    captured: list[torch.Tensor] = []

    def _hook(_module, _inputs, output):
        captured.append(output.detach().clone())

    handle = model.lm_head.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            model(
                hidden_states=batch["hidden_states"],
                input_ids=batch["input_ids"],
                document_ids=batch["document_ids"],
                position_ids=position_ids,
                ttt_steps=1,
            )
    finally:
        handle.remove()
    assert len(captured) == 1
    return captured[0]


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


def test_eagle4_registration_and_training_compatibility():
    assert SpeculatorModelConfig.registry is not None
    assert SpeculatorModelConfig.registry["eagle4"] is Eagle4SpeculatorConfig
    assert SpeculatorModel.registry is not None
    assert SpeculatorModel.registry["eagle4"] is Eagle4DraftModel

    model = _make_model()
    SpeculatorModel.verify_training_compatible(model)
    assert len(model.layers) == 1
    assert model.uses_sliding_window_attn is True
    assert model.uses_full_attn is False
    assert model.sliding_window == DEFAULT_EAGLE4_SLIDING_WINDOW
    assert model.sliding_window_indices == [0]


def test_eagle4_config_defaults_and_roundtrip(tmp_path: Path):
    cfg = Eagle4SpeculatorConfig(
        transformer_layer_config=_make_tl_config(),
        speculators_config=_make_speculators_config(),
    )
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

    # Default transformer_layer_config (tl_raw is None) and dict-backed construction
    # both default draft_vocab_size to target_vocab_size.
    default_cfg = Eagle4SpeculatorConfig(speculators_config=_make_speculators_config())
    assert default_cfg.draft_vocab_size == default_cfg.target_vocab_size
    assert (
        default_cfg.transformer_layer_config.sliding_window
        == DEFAULT_EAGLE4_SLIDING_WINDOW
    )

    dict_cfg = Eagle4SpeculatorConfig.model_validate(
        {
            "transformer_layer_config": _make_tl_config().to_dict(),
            "speculators_config": _make_speculators_config(),
        }
    )
    assert dict_cfg.draft_vocab_size == VOCAB
    assert dict_cfg.transformer_layer_config.layer_types == ["sliding_attention"]

    # Validation must not mutate a caller-owned transformer_layer_config in place.
    caller_tl = _make_tl_config()
    assert getattr(caller_tl, "layer_types", None) is None
    assert getattr(caller_tl, "sliding_window", None) is None
    cfg_from_caller = Eagle4SpeculatorConfig(
        transformer_layer_config=caller_tl,
        speculators_config=_make_speculators_config(),
    )
    assert cfg_from_caller.transformer_layer_config is not caller_tl
    assert cfg_from_caller.transformer_layer_config.layer_types == ["sliding_attention"]
    assert getattr(caller_tl, "layer_types", None) is None
    assert getattr(caller_tl, "sliding_window", None) is None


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


def test_forward_shapes_inference_and_training():
    model = _make_model()
    batch = _make_batch(seq_len=8)

    # Inference path (no verifier_last_hidden_states)
    draft_tokens = model(
        hidden_states=batch["hidden_states"],
        input_ids=batch["input_ids"],
        document_ids=batch["document_ids"],
        ttt_steps=3,
    )
    assert len(draft_tokens) == 3
    for step_tokens in draft_tokens:
        assert step_tokens.shape == (1, 8)
        assert int(step_tokens.min()) >= 0
        assert int(step_tokens.max()) < VOCAB

    # Training path
    draft_tokens, loss, metrics = model(
        **batch,
        ttt_steps=2,
        loss_config=_EAGER_LOSS,
    )
    assert len(draft_tokens) == 2
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert {"loss_sum", "loss_total", "full_acc_0_sum", "full_acc_0_total"} <= set(
        metrics
    )


def test_decoder_gradient_checkpointing_is_not_supported():
    with pytest.raises(
        ValueError, match="does not support (gradient|activation) checkpointing"
    ):
        _make_model().gradient_checkpointing_enable()


def test_forward_rejects_wrong_hidden_width():
    batch = _make_batch()
    batch["hidden_states"] = batch["hidden_states"][..., :HIDDEN]
    with pytest.raises(
        ValueError,
        match=f"Expected hidden_states width {NUM_AUX * HIDDEN}, got {HIDDEN}",
    ):
        _make_model()(**batch)


def test_causal_mask_blocks_future_tokens():
    model = _make_model(seed=1)
    model.eval()
    batch = _make_batch(seq_len=8, seed=11)
    base_logits = _capture_first_step_logits(model, batch)

    perturbed = {k: v.clone() for k, v in batch.items()}
    perturbed["hidden_states"][:, 5:, :] += 5.0
    perturbed["input_ids"][:, 5:] = (perturbed["input_ids"][:, 5:] + 1) % VOCAB
    pert_logits = _capture_first_step_logits(model, perturbed)

    torch.testing.assert_close(pert_logits[:, :5, :], base_logits[:, :5, :])
    assert not torch.allclose(pert_logits[:, 5:, :], base_logits[:, 5:, :])


def test_sliding_window_boundary_in_and_out_of_window():
    window = 4
    model = _make_model(seed=2, sliding_window=window)
    model.eval()
    assert model.sliding_window == window
    assert model.uses_sliding_window_attn is True

    batch = _make_batch(seq_len=10, seed=22)
    base_logits = _capture_first_step_logits(model, batch)

    q_pos = 7
    # kv = q - window = 3 is strictly outside window [4, 7]
    outside = {k: v.clone() for k, v in batch.items()}
    outside["hidden_states"][:, q_pos - window, :] += 10.0
    outside["input_ids"][:, q_pos - window] = (
        outside["input_ids"][:, q_pos - window] + 7
    ) % VOCAB
    outside_logits = _capture_first_step_logits(model, outside)
    torch.testing.assert_close(outside_logits[:, q_pos, :], base_logits[:, q_pos, :])

    # kv = q - window + 1 = 4 is on the oldest edge inside window [4, 7]
    inside = {k: v.clone() for k, v in batch.items()}
    inside["hidden_states"][:, q_pos - window + 1, :] += 10.0
    inside["input_ids"][:, q_pos - window + 1] = (
        inside["input_ids"][:, q_pos - window + 1] + 7
    ) % VOCAB
    inside_logits = _capture_first_step_logits(model, inside)
    assert not torch.allclose(inside_logits[:, q_pos, :], base_logits[:, q_pos, :])


def test_shift_batch_document_level_alignment():
    raw_doc = {
        "input_ids": torch.tensor([10, 11, 12, 13, 14]),
        "hidden_states": torch.arange(5 * NUM_AUX * HIDDEN, dtype=torch.float32).view(
            5, NUM_AUX * HIDDEN
        ),
        "verifier_last_hidden_states": torch.arange(
            5 * HIDDEN, dtype=torch.float32
        ).view(5, HIDDEN),
        "loss_mask": torch.tensor([0, 1, 1, 0, 1], dtype=torch.bool),
        "lengths": torch.tensor([5]),
        "position_ids": torch.arange(5),
    }
    shifted = shift_batch(raw_doc)
    assert torch.equal(shifted["input_ids"], torch.tensor([11, 12, 13, 14]))
    assert torch.equal(shifted["hidden_states"], raw_doc["hidden_states"][:-1])
    assert torch.equal(
        shifted["verifier_last_hidden_states"],
        raw_doc["verifier_last_hidden_states"][1:],
    )
    assert torch.equal(
        shifted["loss_mask"], torch.tensor([1, 1, 0, 1], dtype=torch.bool)
    )
    assert torch.equal(shifted["lengths"], torch.tensor([4]))
    assert torch.equal(shifted["position_ids"], torch.tensor([1, 2, 3, 4]))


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


def test_packed_multi_document_matches_single_document_slices():
    model = _make_model(seed=4)
    model.eval()
    doc_a = _make_batch(seq_len=5, seed=41)
    doc_b = _make_batch(seq_len=4, seed=42)

    pos_a = torch.arange(1, 6, dtype=torch.long, device=_DEVICE).unsqueeze(0)
    pos_b = torch.arange(1, 5, dtype=torch.long, device=_DEVICE).unsqueeze(0)
    logits_a = _capture_first_step_logits(model, doc_a, position_ids=pos_a)
    logits_b = _capture_first_step_logits(model, doc_b, position_ids=pos_b)

    packed = {
        "hidden_states": torch.cat(
            [doc_a["hidden_states"], doc_b["hidden_states"]], dim=1
        ),
        "input_ids": torch.cat([doc_a["input_ids"], doc_b["input_ids"]], dim=1),
        "document_ids": torch.tensor(
            [[0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long, device=_DEVICE
        ),
    }
    packed_pos = torch.cat([pos_a, pos_b], dim=1)
    packed_logits = _capture_first_step_logits(model, packed, position_ids=packed_pos)

    torch.testing.assert_close(packed_logits[:, :5, :], logits_a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(packed_logits[:, 5:, :], logits_b, atol=1e-5, rtol=1e-5)


def test_backward_gradients_and_optimizer_steps():
    model = _make_model(seed=5)
    batch = _make_batch(seq_len=8, seed=55)

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert trainable == _EXPECTED_TRAINABLE_KEYS
    assert frozen == _EXPECTED_FROZEN_KEYS

    frozen_before = {
        n: p.detach().clone() for n, p in model.named_parameters() if n in frozen
    }
    trainable_before = {
        n: p.detach().clone() for n, p in model.named_parameters() if n in trainable
    }

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )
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
            assert torch.equal(param.detach(), frozen_before[name]), (
                f"Frozen param {name} changed during optimization"
            )
        else:
            assert torch.isfinite(param).all()
            assert not torch.equal(param.detach(), trainable_before[name]), (
                f"Trainable param {name} did not update"
            )


@pytest.mark.parametrize("model_cls", [Eagle3DraftModel, Eagle4DraftModel])
def test_packed_ttt_metrics_match_separate_documents(model_cls):
    model = _make_model(seed=4, model_cls=model_cls).eval()
    docs = [_make_batch(seq_len=5, seed=41), _make_batch(seq_len=4, seed=42)]
    packed = {k: torch.cat([doc[k] for doc in docs], dim=1) for k in docs[0]}
    packed["document_ids"][:, 5:] = 1
    packed["position_ids"] = torch.tensor(
        [[1, 2, 3, 4, 5, 1, 2, 3, 4]], device=_DEVICE
    )
    with torch.no_grad():
        _, loss, metrics = model(**packed, ttt_steps=3, loss_config=_EAGER_LOSS)
        a, b = [model(**doc, ttt_steps=3, loss_config=_EAGER_LOSS) for doc in docs]
    assert [metrics[f"loss_{i}_total"].item() for i in range(3)] == [9, 7, 5]
    torch.testing.assert_close(loss, a[1] + b[1])
    for key, value in metrics.items():
        torch.testing.assert_close(value, a[2][key] + b[2][key], msg=key)


def test_chunked_head_matches_dense_loss_metrics_and_gradients(monkeypatch):
    chunk_rows = 3
    monkeypatch.setattr("speculators.models.eagle4.core._HEAD_CHUNK_ROWS", chunk_rows)
    model = _make_model(seed=7)
    assert isinstance(model.config, Eagle4SpeculatorConfig)
    # Keep the EAGLE-4 architecture and swap only the scoring path.
    dense = Eagle3DraftModel(model.config).to(_DEVICE)
    dense.load_state_dict(model.state_dict())
    batch = _make_batch(
        seq_len=8,
        seed=37,
        loss_mask=[True, True, False, True, True, False, True, True],
    )
    kwargs = {
        "ttt_steps": 3,
        "ttt_step_loss_decay": 0.8,
        "loss_config": resolve_loss_config('{"ce": 0.2, "kl_div": 0.8}', "eager"),
    }
    rows = []

    def record_rows(_module, inputs):
        rows.append(inputs[0].size(1))

    with (
        model.lm_head.register_forward_pre_hook(record_rows),
        model.verifier_lm_head.register_forward_pre_hook(record_rows),
    ):
        preds, loss, metrics = model(**batch, **kwargs)
        loss.backward()
    assert rows
    assert max(rows) <= chunk_rows
    dense_preds, dense_loss, dense_metrics = dense(**batch, **kwargs)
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

    reloaded = SpeculatorModel.from_pretrained(ckpt_dir).to(_DEVICE)
    assert isinstance(reloaded, Eagle4DraftModel)
    assert {name for name, p in reloaded.named_parameters() if not p.requires_grad} == (
        _EXPECTED_FROZEN_KEYS
    )

    # Build a fresh model with eager attn explicitly passed via config
    reloaded_cfg = Eagle4SpeculatorConfig.from_pretrained(ckpt_dir)
    reloaded_cfg.transformer_layer_config._attn_implementation = "eager"
    reloaded_eager = SpeculatorModel.from_pretrained(ckpt_dir, config=reloaded_cfg).to(
        _DEVICE
    )
    assert isinstance(reloaded_eager, Eagle4DraftModel)
    reloaded_eager.eval()

    reloaded_logits = _capture_first_step_logits(reloaded_eager, batch)
    with torch.no_grad():
        _, reloaded_loss, _ = reloaded_eager(
            **batch, ttt_steps=2, loss_config=_EAGER_LOSS
        )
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
    direct_cfg = TrainConfig(speculator_type="eagle4")
    assert TrainConfig.from_flat(direct_cfg.flatten()) == direct_cfg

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


def test_train_cli_dry_run_and_shift_batch_wiring(tmp_path: Path, verifier_dir: Path):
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
    ]
    save_dir = tmp_path / "dry_run_out"
    train_cli.main(
        TrainConfig.resolve([*flags, "--save-path", str(save_dir), "--dry-run"])
    )

    assert (save_dir / "config.json").exists()
    assert (save_dir / "model.safetensors").exists()

    reloaded_cfg = Eagle4SpeculatorConfig.from_pretrained(save_dir)
    reloaded_cfg.transformer_layer_config._attn_implementation = "eager"
    reloaded = SpeculatorModel.from_pretrained(save_dir, config=reloaded_cfg)
    assert isinstance(reloaded, Eagle4DraftModel)
    assert reloaded.config.fc_norm is True
    assert reloaded.config.norm_output is True
    assert reloaded.config.draft_vocab_size == VOCAB
    assert reloaded.sliding_window == DEFAULT_EAGLE4_SLIDING_WINDOW
    assert reloaded.uses_sliding_window_attn is True

    # Verify non-dry-run train path wires preprocess=shift_batch for eagle4
    train_cfg = TrainConfig.resolve(
        [*flags, "--save-path", str(tmp_path / "train_out")]
    )
    with (
        patch.object(
            train_cli, "create_train_val_loaders", return_value=(None, None)
        ) as loaders,
        patch.object(train_cli, "Trainer") as trainer,
    ):
        train_cli.main(train_cfg)
        trainer.return_value.run_training.assert_called_once()
    assert loaders.call_args.kwargs["preprocess"] is shift_batch
