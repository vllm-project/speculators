"""DFlash with ``anchor_chunk_size``: chunked vocab projections (RFC #1250).

A tiny DFlash model is run once through the materialized fused path and once
through the chunked path (neither the draft logits nor the verifier targets
are materialized over the full position range), both configured through
``get_trainer_kwargs`` as the trainer does. The loss, every metric and every
trainable parameter's gradient must agree.
"""

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel

pytestmark = pytest.mark.usefixtures("narrowest_tile")

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused losses need a CUDA or ROCm device"
)

HIDDEN = 64
VOCAB = 1000
BLOCK = 4
SEQ_LEN = 256
MAX_ANCHORS = 32  # N = MAX_ANCHORS * BLOCK = 128 loss rows


def _model(sample_from_anchor: bool, dtype: torch.dtype) -> DFlashDraftModel:
    tl_config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=VOCAB,
    )
    tl_config._attn_implementation = "eager"
    config = DFlashSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=VOCAB,
        block_size=BLOCK,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=sample_from_anchor,
    )
    torch.manual_seed(0)
    model = DFlashDraftModel(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.isnan().any():
                torch.nn.init.normal_(parameter, std=0.02)
        torch.nn.init.normal_(model.lm_head.weight, std=0.3)
        model.verifier_lm_head.weight.copy_(
            model.lm_head.weight + 0.1 * torch.randn_like(model.lm_head.weight)
        )
        torch.nn.init.ones_(model.verifier_norm.weight)
    return model.to(device="cuda", dtype=dtype).train()  # type: ignore[call-arg]


def _inputs(dtype: torch.dtype) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(1)
    loss_mask = torch.ones(1, SEQ_LEN, device="cuda")
    loss_mask[0, 40:70] = 0
    return {
        "hidden_states": torch.randn(
            1, SEQ_LEN, 2 * HIDDEN, device="cuda", generator=gen
        ).to(dtype),
        "input_ids": torch.randint(
            0, VOCAB, (1, SEQ_LEN), device="cuda", generator=gen
        ),
        "loss_mask": loss_mask,
        "verifier_last_hidden_states": torch.randn(
            1, SEQ_LEN, HIDDEN, device="cuda", generator=gen
        ).to(dtype),
        "document_ids": torch.zeros(1, SEQ_LEN, device="cuda", dtype=torch.long),
    }


def _step(model, inputs, spec, weighting, anchor_chunk_size):
    train_kwargs, _ = DFlashDraftModel.get_trainer_kwargs(
        loss_fn=spec,
        loss_implementation="fused",
        per_position_loss_weight=weighting,
        max_anchors=MAX_ANCHORS,
        anchor_chunk_size=anchor_chunk_size,
    )
    model.zero_grad(set_to_none=True)
    torch.manual_seed(2)  # anchor sampling
    _, loss, metrics = model(**inputs, **train_kwargs)
    loss.backward()
    grads = {
        name: p.grad.detach().float().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return loss.detach().float(), metrics, grads


def _compare(model, inputs, spec, weighting, anchor_chunk_size, loss_rtol, grad_rtol):
    loss, metrics, grads = _step(model, inputs, spec, weighting, 0)
    loss_c, metrics_c, grads_c = _step(
        model, inputs, spec, weighting, anchor_chunk_size
    )

    torch.testing.assert_close(loss_c, loss, rtol=loss_rtol, atol=1e-6)
    assert metrics_c.keys() == metrics.keys()
    for key, value in metrics.items():
        if key.endswith("_loss_sum") or key == "loss_sum":
            torch.testing.assert_close(
                metrics_c[key].float(), value.float(), rtol=loss_rtol, atol=1e-6
            )
        else:  # accuracy counts from the argmaxes
            torch.testing.assert_close(metrics_c[key], value, msg=key)
    assert grads_c.keys() == grads.keys()
    assert "lm_head.weight" not in grads  # frozen in both paths
    assert len(grads) > 5
    for name, grad in grads.items():
        atol = grad_rtol * float(grad.abs().max()) + 1e-12
        torch.testing.assert_close(
            grads_c[name], grad, rtol=grad_rtol, atol=atol, msg=name
        )


@requires_gpu
# Every spec, weighting and anchor mode at least once: masking and weighting
# run through the same chunked code on the reference path.
@pytest.mark.parametrize(
    ("spec", "weighting", "sample_from_anchor"),
    [
        ("kl_div", "fixed-exp-decay", False),
        ('{"kl_div": 0.5, "tv": 0.5}', "dpace", True),
        ("ce", "dpace", False),
        ("ce", "fixed-exp-decay", True),
    ],
)
def test_training_step_matches_fused(spec, weighting, sample_from_anchor):
    # 1-anchor chunks: the 128 loss rows span 32 chunks
    model = _model(sample_from_anchor, torch.float32)
    with torch.compiler.set_stance("force_eager"):
        _compare(model, _inputs(torch.float32), spec, weighting, 1, 1e-5, 1e-3)


@requires_gpu
def test_training_step_matches_fused_large_chunks(monkeypatch):
    # Chunks larger than the whole position range still agree (single chunk).
    monkeypatch.setenv("SPECULATORS_FUSED_LINEAR_BUDGET_MIB", "1")
    model = _model(False, torch.float32)
    with torch.compiler.set_stance("force_eager"):
        _compare(
            model,
            _inputs(torch.float32),
            '{"ce": 0.1, "tv": 0.9}',
            "dpace",
            64,
            1e-5,
            1e-3,
        )


def test_eager_implementation_rejects_chunking():
    with pytest.raises(ValueError, match="anchor-chunk-size requires a fused"):
        DFlashDraftModel.get_trainer_kwargs(
            loss_fn="kl_div",
            loss_implementation="eager",
            anchor_chunk_size=8,
        )
