"""DFlash2 with loss_implementation="fused_linear": one real training step.

A tiny DFlash2 model is run once through the materialized fused path and once
through fused_linear, both configured through ``get_trainer_kwargs`` as the
trainer does. The loss, every metric and every trainable parameter's gradient
must agree, including the candidate selector's, which fused_linear reaches
through the chunked selection ops instead of the materialized logits.
"""

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig

pytestmark = pytest.mark.usefixtures("narrowest_tile")

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused losses need a CUDA or ROCm device"
)


@pytest.fixture
def aot_eager_forward(monkeypatch):
    """Compile DFlash.forward (which DFlash2 calls) with aot_eager."""
    original = getattr(DFlashDraftModel.forward, "_torchdynamo_orig_callable", None)
    if original is not None:
        compiled = torch.compile(original, backend="aot_eager")
        monkeypatch.setattr(DFlashDraftModel, "forward", compiled)


HIDDEN = 64
VOCAB = 1000
BLOCK = 4
SEQ_LEN = 256
MAX_ANCHORS = 32  # N = MAX_ANCHORS * BLOCK = 128 loss rows
TOP_K = 8


def _model(sample_from_anchor: bool, dtype: torch.dtype) -> DFlash2DraftModel:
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
    config = DFlash2SpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=VOCAB,
        block_size=BLOCK,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=sample_from_anchor,
        selector_rank=16,
        selector_top_k=TOP_K,
    )
    torch.manual_seed(0)
    model = DFlash2DraftModel(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.isnan().any():
                torch.nn.init.normal_(parameter, std=0.02)
        # with the full vocab lm_head is the verifier head, as after
        # load_verifier_weights; the scale gives non-trivial softmaxes
        torch.nn.init.normal_(model.lm_head.weight, std=0.3)
        model.verifier_lm_head.weight.copy_(model.lm_head.weight)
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


def _step(model, inputs, spec, implementation, weighting, policy, **kwargs):
    train_kwargs, _ = DFlash2DraftModel.get_trainer_kwargs(
        loss_fn=spec,
        loss_implementation=implementation,
        per_position_loss_weight=weighting,
        selector_miss_policy=policy,
        max_anchors=kwargs.pop("max_anchors", MAX_ANCHORS),
        **kwargs,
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


def _compare(model, inputs, spec, weighting, policy, **kwargs):
    loss, metrics, grads = _step(
        model, inputs, spec, "fused", weighting, policy, **kwargs
    )
    loss_fl, metrics_fl, grads_fl = _step(
        model, inputs, spec, "fused_linear", weighting, policy, **kwargs
    )

    torch.testing.assert_close(loss_fl, loss, rtol=1e-5, atol=1e-6)
    assert metrics_fl.keys() == metrics.keys()
    for key, value in metrics.items():
        if value.is_floating_point():
            torch.testing.assert_close(
                metrics_fl[key].float(), value.float(), rtol=1e-5, atol=1e-6, msg=key
            )
        else:  # counts from the argmaxes and the candidate sets
            torch.testing.assert_close(metrics_fl[key], value, msg=key)
    assert grads_fl.keys() == grads.keys()
    assert "lm_head.weight" not in grads  # frozen in both paths
    assert any(name.startswith("candidate_selector.") for name in grads)
    for name, grad in grads.items():
        atol = 1e-3 * float(grad.abs().max()) + 1e-12
        torch.testing.assert_close(grads_fl[name], grad, rtol=1e-3, atol=atol, msg=name)


@requires_gpu
@pytest.mark.parametrize("policy", ["strict", "replace"])
@pytest.mark.parametrize(
    ("spec", "weighting", "sample_from_anchor"),
    [
        ("kl_div", "fixed-exp-decay", False),
        ('{"kl_div": 0.5, "tv": 0.5}', "dpace", True),
        ("ce", "fixed-exp-decay", False),
    ],
)
def test_training_step_matches_fused_eager(
    spec, weighting, sample_from_anchor, policy, monkeypatch
):
    # 1 MiB budget -> 64-row chunks: the 128 loss rows span several chunks
    monkeypatch.setenv("SPECULATORS_FUSED_LINEAR_BUDGET_MIB", "1")
    model = _model(sample_from_anchor, torch.float32)
    with torch.compiler.set_stance("force_eager"):
        _compare(model, _inputs(torch.float32), spec, weighting, policy)


@requires_gpu
def test_full_sequence_target_branch():
    """max_anchors * block == seq_len takes DFlash's full-sequence target branch."""
    model = _model(False, torch.float32)
    with torch.compiler.set_stance("force_eager"):
        _compare(
            model,
            _inputs(torch.float32),
            "kl_div",
            "fixed-exp-decay",
            "replace",
            max_anchors=SEQ_LEN // BLOCK,
        )


@requires_gpu
@pytest.mark.usefixtures("aot_eager_forward")
def test_training_step_matches_fused_compiled(monkeypatch):
    """DFlash.forward is torch.compile'd on GPU; the selector ops must trace."""
    monkeypatch.setenv("SPECULATORS_FUSED_LINEAR_BUDGET_MIB", "1")
    torch._dynamo.reset()
    model = _model(False, torch.float32)
    _compare(model, _inputs(torch.float32), "kl_div", "fixed-exp-decay", "replace")


@requires_gpu
@pytest.mark.usefixtures("aot_eager_forward")
@pytest.mark.parametrize(
    ("params", "compiled"),
    [(torch.float32, False), (torch.bfloat16, True)],
    ids=["fp32-params-eager", "bf16-params-compiled"],
)
def test_training_step_under_autocast(params, compiled):
    """As the trainer runs it: autocast(bf16) with fp32 params (DDP) or bf16
    params (FSDP param_dtype); the paths differ by bf16 rounding only."""
    if compiled:
        torch._dynamo.reset()
    model = _model(False, params)
    inputs = _inputs(torch.bfloat16)
    results = {}
    for implementation in ("fused", "fused_linear"):
        with (
            torch.compiler.set_stance("default" if compiled else "force_eager"),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            results[implementation] = _step(
                model, inputs, "kl_div", implementation, "fixed-exp-decay", "replace"
            )
    loss, _, grads = results["fused"]
    loss_fl, _, grads_fl = results["fused_linear"]
    torch.testing.assert_close(loss_fl, loss, rtol=1e-2, atol=1e-4)
    assert grads_fl.keys() == grads.keys()
    for name, grad in grads.items():
        assert torch.isfinite(grads_fl[name]).all(), name
        cosine = torch.nn.functional.cosine_similarity(
            grads_fl[name].flatten(), grad.flatten(), dim=0
        )
        assert cosine > 0.99, (name, float(cosine))
