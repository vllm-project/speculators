"""Qwen4 native multi-stream MTP with QSA sparse attention and indexer training."""

from __future__ import annotations

from typing import cast

import pytest
import torch
from torch import nn
from transformers.masking_utils import _create_varlen_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    select_compression_indices,
)

from speculators.models.mtp import MTPDraftModel
from speculators.models.mtp.qwen4 import build_qsa_compression_mask


def _make_qwen4_config(
    qwen4_mod,
    *,
    indexer_budget: int = 8,
    indexer_compress_ratio: int = 4,
    attn_implementation: str = "sdpa",
    use_legacy_mtp_field: bool = False,
):
    mtp_kwargs = (
        {"mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False}
        if use_legacy_mtp_field
        else {"num_mtp_layers": 1}
    )
    return qwen4_mod.Qwen4MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hc_count=4,
        hc_lowrank=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": 0.25,
        },
        attn_implementation=attn_implementation,
        **mtp_kwargs,
    )


def _make_qwen4_mtp_model(mtp_model_config, **config_kwargs):
    qwen4 = pytest.importorskip("transformers.models.qwen4_moe")
    torch.manual_seed(0)
    mtp_model_config.transformer_layer_config = _make_qwen4_config(
        qwen4, **config_kwargs
    )
    model = MTPDraftModel(mtp_model_config)
    # Native MoE expert tensors are empty until a checkpoint is loaded.
    for param in model.parameters():
        nn.init.normal_(param, std=0.02)
    return model


def test_build_qsa_compression_mask_matches_transformers_varlen():
    pytest.importorskip("transformers.models.qwen4_moe")
    # Two packed documents of lengths 5 and 7 (group_size=4)
    doc = torch.tensor([0] * 5 + [1] * 7, dtype=torch.long)
    cu_seqlens = cast("torch.IntTensor", torch.tensor([0, 5, 12], dtype=torch.long))
    dummy_embeds = torch.zeros(1, 12, 8)
    expected = _create_varlen_compression_mask(dummy_embeds, cu_seqlens, group_size=4)
    actual = build_qsa_compression_mask(doc, group_size=4)
    # Non-negative cumulative counts match exactly; negative prefix is the tight
    # capacity needed for the boundary gap (<= transformers' upper bound).
    assert torch.equal(actual[actual >= 0], expected[expected >= 0])
    assert actual[0] >= expected[0]
    scores = torch.randn(1, 12, (len(expected) - 1 + 3) // 4)
    actual_scores = scores[:, :, : (len(actual) - 1 + 3) // 4]
    assert torch.equal(
        select_compression_indices(actual_scores, actual, budget=8, group_size=4),
        select_compression_indices(scores, expected, budget=8, group_size=4),
    )


def test_build_qsa_compression_mask_with_padding():
    pytest.importorskip("transformers.models.qwen4_moe")
    # Packed docs with leading, middle, and trailing -1 padding
    doc = torch.tensor([-1, 0, 0, 0, 0, 0, -1, 1, 1, 1, -1, -1], dtype=torch.long)
    mask = build_qsa_compression_mask(doc, group_size=4)
    scores = torch.zeros(1, len(doc), (len(mask) - 1 + 3) // 4)
    selected = select_compression_indices(scores, mask, budget=8, group_size=4)
    assert selected.shape == (1, len(doc), 8 + 3)
    # Padding rows select nothing valid.
    for pad_idx in (0, 6, 10, 11):
        assert (selected[0, pad_idx] == -1).all()
    # Doc 0 tokens only attend inside doc 0 [1..5] and causally.
    for q in range(1, 6):
        valid = selected[0, q][selected[0, q] >= 0]
        assert ((valid >= 1) & (valid <= q)).all()
    # Doc 1 tokens only attend inside doc 1 [7..9] and causally.
    for q in range(7, 10):
        valid = selected[0, q][selected[0, q] >= 0]
        assert ((valid >= 7) & (valid <= q)).all()


@pytest.mark.parametrize("use_legacy_mtp_field", [False, True])
def test_qwen4_mtp_beyond_indexer_budget_trains_qsa(
    mtp_model_config, use_legacy_mtp_field
):
    model = _make_qwen4_mtp_model(
        mtp_model_config,
        indexer_budget=8,
        indexer_compress_ratio=4,
        use_legacy_mtp_field=use_legacy_mtp_field,
    )
    # Sequence length 24 is 3x larger than indexer_budget=8 (no 2048/budget cap).
    seq_len = 24
    ids = torch.arange(seq_len).unsqueeze(0) % 64
    states = torch.randn(1, seq_len, 128)
    doc = torch.zeros(1, seq_len, dtype=torch.long)

    drafts, loss, metrics = model(input_ids=ids, hidden_states=states, document_ids=doc)
    assert len(drafts) == model.config.num_speculative_steps
    assert torch.isfinite(loss)
    # Indexer runs on step 0 and later draft steps reuse its top-k indices.
    assert "indexer_loss_step_0" in metrics
    assert torch.isfinite(metrics["indexer_loss_step_0"])
    for step in range(1, model.config.num_speculative_steps):
        assert f"indexer_loss_step_{step}" not in metrics

    loss.backward()
    layer = model.mtp_layers[0]
    assert layer.fc_hidden.weight.grad.abs().sum() > 0
    assert layer.fc_embedding.weight.grad.abs().sum() > 0
    assert layer.self_attn.q_proj.weight.grad.abs().sum() > 0
    assert layer.self_attn.o_proj.weight.grad.abs().sum() > 0
    assert layer.hyper_connection_mixer.input_mix_weight_up.weight.grad.abs().sum() > 0
    # QSA indexer parameters must be trainable and receive non-zero gradients.
    indexer = layer.self_attn.indexer
    for name, param in indexer.named_parameters():
        assert param.requires_grad, f"indexer param {name} is unexpectedly frozen"
        assert param.grad is not None, f"indexer param {name} got no gradient"
        assert torch.isfinite(param.grad).all(), (
            f"indexer param {name} has non-finite grad"
        )
        assert param.grad.abs().sum() > 0, f"indexer param {name} got zero gradient"

    # Single-stream hidden states must still be rejected.
    with pytest.raises(ValueError, match="pre-mixer"):
        model(
            input_ids=ids,
            hidden_states=states[..., :32],
            document_ids=doc,
        )


def test_qwen4_indexer_kl_does_not_leak_to_main_qk(mtp_model_config):
    """On a single step with zero CE weight, indexer KL only trains the indexer."""
    mtp_model_config.speculators_config.proposal_methods[0].speculative_tokens = 1
    model = _make_qwen4_mtp_model(mtp_model_config, indexer_budget=8)
    ids = torch.arange(20).unsqueeze(0)
    states = torch.randn(1, 20, 128)
    doc = torch.zeros(1, 20, dtype=torch.long)

    _, loss, _ = model(
        input_ids=ids,
        hidden_states=states,
        document_ids=doc,
        step_weights=[0.0],
        indexer_loss_coef=1.0,
    )
    assert torch.isfinite(loss)
    loss.backward()
    layer = model.mtp_layers[0]
    assert layer.self_attn.indexer.index_qk_proj.weight.grad.abs().sum() > 0
    assert layer.self_attn.indexer.q_layernorm.weight.grad.abs().sum() > 0
    assert layer.self_attn.indexer.k_layernorm.weight.grad.abs().sum() > 0
    for proj in (
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
    ):
        assert proj.weight.grad is None or proj.weight.grad.abs().sum() == 0


def test_qwen4_reuses_step0_topk_indices_across_draft_steps(mtp_model_config):
    """Per arXiv:2608.30320v1, step 0 runs the QSA indexer and steps 1+ reuse it."""
    model = _make_qwen4_mtp_model(mtp_model_config, indexer_budget=8)
    ids = torch.arange(20).unsqueeze(0)
    states = torch.randn(1, 20, 128)
    doc = torch.zeros(1, 20, dtype=torch.long)

    calls = 0

    def _count_hook(_module, _inp, _out):
        nonlocal calls
        calls += 1

    handle = model.mtp_layers[0].self_attn.indexer.index_qk_proj.register_forward_hook(
        _count_hook
    )
    try:
        with torch.no_grad():
            drafts, loss, _ = model(
                input_ids=ids, hidden_states=states, document_ids=doc
            )
    finally:
        handle.remove()
    assert len(drafts) == model.config.num_speculative_steps
    assert torch.isfinite(loss)
    assert calls == 1


def test_qwen4_qsa_packed_document_isolation_and_padding(mtp_model_config):
    """Packed documents > indexer_budget stay isolated and padding stays NaN-free."""
    model = _make_qwen4_mtp_model(mtp_model_config, indexer_budget=8)
    model.eval()
    first, second, pad = 12, 12, 4
    seq_len = first + second + pad
    position_ids = torch.zeros(1, seq_len, dtype=torch.long)
    position_ids[0, : first + second] = torch.cat(
        [torch.arange(first), torch.arange(second)]
    )
    doc = torch.full((1, seq_len), -1, dtype=torch.long)
    doc[0, : first + second] = torch.cat(
        [torch.zeros(first, dtype=torch.long), torch.ones(second, dtype=torch.long)]
    )
    ids = torch.randint(0, 64, (1, seq_len))
    states = torch.randn(1, seq_len, 128)

    drafts1, loss1, _ = model(
        input_ids=ids,
        hidden_states=states,
        document_ids=doc,
        position_ids=position_ids,
    )
    assert torch.isfinite(loss1)
    loss1.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

    model.zero_grad()
    ids2, states2 = ids.clone(), states.clone()
    ids2[0, first : first + second] = (ids2[0, first : first + second] + 7) % 64
    states2[0, first : first + second] = torch.randn_like(
        states2[0, first : first + second]
    )
    with torch.no_grad():
        drafts2, _, _ = model(
            input_ids=ids2,
            hidden_states=states2,
            document_ids=doc,
            position_ids=position_ids,
        )
    for step in range(model.config.num_speculative_steps):
        keep = first - step - 2
        assert torch.equal(drafts1[step][:keep], drafts2[step][:keep])


def test_qwen4_sdpa_matches_eager_and_flex_falls_back(mtp_model_config):
    sdpa_model = _make_qwen4_mtp_model(
        mtp_model_config, indexer_budget=8, attn_implementation="sdpa"
    )
    eager_model = _make_qwen4_mtp_model(
        mtp_model_config, indexer_budget=8, attn_implementation="eager"
    )
    eager_model.load_state_dict(sdpa_model.state_dict())

    ids = torch.arange(20).unsqueeze(0)
    states = torch.randn(1, 20, 128)
    doc = torch.zeros(1, 20, dtype=torch.long)
    with torch.no_grad():
        d_sdpa, l_sdpa, _ = sdpa_model(
            input_ids=ids, hidden_states=states, document_ids=doc
        )
        d_eager, l_eager, _ = eager_model(
            input_ids=ids, hidden_states=states, document_ids=doc
        )
    torch.testing.assert_close(l_sdpa, l_eager, rtol=1e-4, atol=1e-4)
    for a, b in zip(d_sdpa, d_eager, strict=True):
        assert torch.equal(a, b)

    # Default simple_flex_attention resolves cleanly to sdpa for Qwen4 QSA.
    fallback_model = _make_qwen4_mtp_model(
        mtp_model_config,
        indexer_budget=8,
        attn_implementation="simple_flex_attention",
    )
    assert fallback_model._attn_impl == "sdpa"
    assert fallback_model.mtp_layers[0].config._attn_implementation == "sdpa"


def test_qwen4_mtp_gradient_checkpointing_matches_baseline(mtp_model_config):
    base = _make_qwen4_mtp_model(mtp_model_config, indexer_budget=8)
    ckpt = _make_qwen4_mtp_model(mtp_model_config, indexer_budget=8)
    ckpt.load_state_dict(base.state_dict())
    base.train()
    ckpt.train()
    ckpt.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    ids = torch.arange(20).unsqueeze(0)
    states = torch.randn(1, 20, 128)
    doc = torch.zeros(1, 20, dtype=torch.long)

    _, loss_base, _ = base(input_ids=ids, hidden_states=states, document_ids=doc)
    loss_base.backward()

    _, loss_ckpt, _ = ckpt(input_ids=ids, hidden_states=states, document_ids=doc)
    loss_ckpt.backward()

    torch.testing.assert_close(loss_ckpt, loss_base, rtol=1e-5, atol=1e-5)
    for (name, p_base), (_, p_ckpt) in zip(
        base.named_parameters(), ckpt.named_parameters(), strict=True
    ):
        if p_base.grad is None:
            assert p_ckpt.grad is None, f"Unexpected grad for {name}"
        else:
            assert p_ckpt.grad is not None, f"Missing grad under ckpt for {name}"
            torch.testing.assert_close(
                p_ckpt.grad, p_base.grad, rtol=1e-4, atol=1e-4, msg=name
            )
