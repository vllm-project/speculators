"""Exactness tests for DFlash2 opt-in anchor-chunked forward."""

import logging
from typing import Any

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.losses import resolve_loss_config
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig


def _tiny_config(**overrides) -> DFlash2SpeculatorConfig:
    transformer_config = Qwen3Config(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=64,
    )
    transformer_config._attn_implementation = "eager"
    values: dict[str, Any] = {
        "transformer_layer_config": transformer_config,
        "draft_vocab_size": 64,
        "block_size": 4,
        "aux_hidden_state_layer_ids": [0, 1],
        "mask_token_id": 0,
        "conv_kernel_size": 2,
        "conv_group_size": 4,
        "selector_rank": 8,
        "selector_top_k": 4,
    }
    values.update(overrides)
    return DFlash2SpeculatorConfig(**values)


def _tiny_model(config: DFlash2SpeculatorConfig) -> DFlash2DraftModel:
    model = DFlash2DraftModel(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.isnan().any():
                torch.nn.init.normal_(parameter, std=0.02)
    return model


def _tiny_inputs(
    model: DFlash2DraftModel, *, valid_positions: tuple[int, ...]
) -> dict[str, torch.Tensor]:
    seq_len = 32
    hidden_size = model.config.transformer_layer_config.hidden_size
    loss_mask = torch.zeros(1, seq_len)
    loss_mask[0, list(valid_positions)] = 1
    return {
        "hidden_states": torch.randn(
            1,
            seq_len,
            len(model.config.aux_hidden_state_layer_ids) * hidden_size,
        ),
        "input_ids": torch.randint(0, model.verifier_vocab_size, (1, seq_len)),
        "loss_mask": loss_mask,
        "verifier_last_hidden_states": torch.randn(1, seq_len, hidden_size),
        "document_ids": torch.zeros(1, seq_len, dtype=torch.long),
    }


def _forward(
    model: DFlash2DraftModel,
    inputs: dict[str, torch.Tensor],
    *,
    seed: int,
    max_anchors: int,
    anchors_per_chunk: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    _, loss, metrics = model(
        **inputs,
        max_anchors=max_anchors,
        anchors_per_chunk=anchors_per_chunk,
        loss_config=resolve_loss_config("kl_div", "eager"),
    )
    return loss, {name: value.detach() for name, value in metrics.items()}


def _parameter_grads(model: DFlash2DraftModel) -> dict[str, torch.Tensor | None]:
    return {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }


@pytest.mark.parametrize("anchors_per_chunk", [1, 3, 5, 8, 24, 32])
def test_chunked_forward_matches_single_pass(anchors_per_chunk: int):
    """Trailing and all-padded chunks preserve loss, metrics, and gradients."""
    torch.manual_seed(0)
    config = _tiny_config()
    baseline = _tiny_model(config)
    chunked = _tiny_model(config)
    chunked.load_state_dict(baseline.state_dict())
    inputs = _tiny_inputs(baseline, valid_positions=(2, 5, 8, 11, 14, 17, 20, 23, 26))
    max_anchors = 24

    base_loss, base_metrics = _forward(
        baseline,
        inputs,
        seed=1234,
        max_anchors=max_anchors,
        anchors_per_chunk=0,
    )
    chunk_loss, chunk_metrics = _forward(
        chunked,
        inputs,
        seed=1234,
        max_anchors=max_anchors,
        anchors_per_chunk=anchors_per_chunk,
    )
    base_loss.backward()
    chunk_loss.backward()

    torch.testing.assert_close(
        chunk_loss.detach(), base_loss.detach(), rtol=1e-4, atol=1e-6
    )
    assert chunk_metrics.keys() == base_metrics.keys()
    for name in base_metrics:
        torch.testing.assert_close(
            chunk_metrics[name], base_metrics[name], rtol=1e-4, atol=1e-5
        )

    base_grads = _parameter_grads(baseline)
    chunk_grads = _parameter_grads(chunked)
    assert chunk_grads.keys() == base_grads.keys()
    for name, base_grad in base_grads.items():
        chunk_grad = chunk_grads[name]
        if base_grad is None:
            assert chunk_grad is None, name
        else:
            assert chunk_grad is not None, name
            torch.testing.assert_close(chunk_grad, base_grad, rtol=1e-4, atol=1e-5)


def test_chunked_forward_handles_no_valid_anchors():
    torch.manual_seed(0)
    model = _tiny_model(_tiny_config())
    inputs = _tiny_inputs(model, valid_positions=())

    loss, metrics = _forward(
        model,
        inputs,
        seed=1234,
        max_anchors=8,
        anchors_per_chunk=4,
    )

    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    for name, value in metrics.items():
        assert torch.isfinite(value.float()).all(), name
        assert value.item() == 0.0, name


def test_negative_anchor_chunk_size_is_rejected():
    model = _tiny_model(_tiny_config())
    inputs = _tiny_inputs(model, valid_positions=(2, 5))

    with pytest.raises(ValueError, match="anchors_per_chunk"):
        model(**inputs, max_anchors=8, anchors_per_chunk=-1)


def _dropout_model(dropout: float, *, training: bool) -> DFlash2DraftModel:
    torch.manual_seed(0)
    config = _tiny_config()
    config.transformer_layer_config.attention_dropout = dropout
    model = _tiny_model(config)
    if training:
        model.train()
    return model


def _dropout_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if "attention_dropout" in record.getMessage()
    ]


def test_chunked_training_with_dropout_warns_once(caplog: pytest.LogCaptureFixture):
    """Chunked training with dropout>0 drifts from single-pass; warn once."""
    model = _dropout_model(0.5, training=True)
    inputs = _tiny_inputs(model, valid_positions=(2, 5, 8, 11))

    with caplog.at_level(logging.WARNING):
        _forward(model, inputs, seed=1234, max_anchors=8, anchors_per_chunk=3)
        assert len(_dropout_warnings(caplog)) == 1
        caplog.clear()
        _forward(model, inputs, seed=1234, max_anchors=8, anchors_per_chunk=3)
        assert not _dropout_warnings(caplog)


@pytest.mark.parametrize(("dropout", "training"), [(0.0, True), (0.5, False)])
def test_chunked_forward_without_dropout_drift_does_not_warn(
    dropout: float, training: bool, caplog: pytest.LogCaptureFixture
):
    """No warning when dropout is off (training) or the model is in eval mode."""
    model = _dropout_model(dropout, training=training)
    inputs = _tiny_inputs(model, valid_positions=(2, 5, 8, 11))

    with caplog.at_level(logging.WARNING):
        _forward(model, inputs, seed=1234, max_anchors=8, anchors_per_chunk=3)
    assert not _dropout_warnings(caplog)
