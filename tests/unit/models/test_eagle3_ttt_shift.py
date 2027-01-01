"""Regression tests for Eagle3DraftModel TTT input shifting and mask extension."""

import pytest
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.eagle3.config import Eagle3SpeculatorConfig
from speculators.models.eagle3.core import Eagle3DraftModel
from speculators.proposals.greedy import GreedyTokenProposalConfig

_EAGER_LOSS = resolve_loss_config("kl_div", "eager")


def _make_eagle3_model(attn_impl: str = "eager") -> Eagle3DraftModel:
    torch.manual_seed(0)
    tl_config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
    )
    tl_config._attn_implementation = attn_impl
    config = Eagle3SpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        eagle_aux_hidden_state_layer_ids=[0, 1, 1],
        speculators_config=SpeculatorsConfig(
            algorithm="eagle3",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=5)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
    )
    model = Eagle3DraftModel(config)
    with torch.no_grad():
        model.fc.weight.normal_(std=0.02)
        model.lm_head.weight.normal_(std=0.02)
        model.verifier_lm_head.weight.normal_(std=0.02)
        model.embed_tokens.weight.normal_(std=0.02)
    return model


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_eagle3_forward_handles_ttt_steps_exceeding_seq_len(attn_impl: str) -> None:
    """Shifting input_ids past total_seq_len must keep shape [1, total_seq_len]."""
    model = _make_eagle3_model(attn_impl=attn_impl)
    seq_len = 3
    torch.manual_seed(42)
    input_ids = torch.randint(0, 64, (1, seq_len))
    hidden_states = torch.randn(1, seq_len, 3 * 32)
    verifier_hs = torch.randn(1, seq_len, 32)
    doc_ids = torch.zeros(1, seq_len, dtype=torch.long)

    base_tokens, base_loss, base_metrics = model(
        hidden_states,
        input_ids,
        doc_ids,
        verifier_last_hidden_states=verifier_hs,
        ttt_steps=seq_len,
        loss_config=_EAGER_LOSS,
    )

    draft_tokens, loss, metrics = model(
        hidden_states,
        input_ids,
        doc_ids,
        verifier_last_hidden_states=verifier_hs,
        ttt_steps=seq_len + 2,
        loss_config=_EAGER_LOSS,
    )

    assert len(draft_tokens) == seq_len + 2
    for step_tokens in draft_tokens:
        assert step_tokens.shape == (1, seq_len)
    for step in range(seq_len):
        assert torch.equal(draft_tokens[step], base_tokens[step])
        assert torch.equal(
            metrics[f"loss_{step}_sum"], base_metrics[f"loss_{step}_sum"]
        )
    for step in (seq_len, seq_len + 1):
        assert metrics[f"loss_{step}_sum"].item() == 0.0
        assert metrics[f"loss_{step}_total"].item() == 0
    assert metrics["loss_total"].item() == base_metrics["loss_total"].item()
    torch.testing.assert_close(loss.detach(), base_loss.detach())

    loss.backward()


def test_eagle3_forward_without_loss_handles_ttt_steps_exceeding_seq_len() -> None:
    """Inference-only path also handles ttt_steps > total_seq_len."""
    model = _make_eagle3_model(attn_impl="eager")
    seq_len = 2
    input_ids = torch.randint(0, 64, (1, seq_len))
    hidden_states = torch.randn(1, seq_len, 3 * 32)
    doc_ids = torch.zeros(1, seq_len, dtype=torch.long)

    with torch.no_grad():
        draft_tokens = model(
            hidden_states,
            input_ids,
            doc_ids,
            verifier_last_hidden_states=None,
            ttt_steps=4,
        )

    assert isinstance(draft_tokens, list)
    assert len(draft_tokens) == 4
    for step_tokens in draft_tokens:
        assert step_tokens.shape == (1, seq_len)


def test_eagle3_skips_mask_extension_after_final_ttt_step(monkeypatch) -> None:
    """Mask extension is only needed between TTT steps (ttt_steps - 1 calls)."""
    import speculators.models.eagle3.core as eagle3_core  # noqa: PLC0415

    calls = 0
    orig_extend = eagle3_core.extend_dense_mask_for_draft_tokens

    def spy_extend(mask, total_seq_len):
        nonlocal calls
        calls += 1
        return orig_extend(mask, total_seq_len)

    monkeypatch.setattr(eagle3_core, "extend_dense_mask_for_draft_tokens", spy_extend)

    model = _make_eagle3_model(attn_impl="eager")
    input_ids = torch.randint(0, 64, (1, 5))
    hidden_states = torch.randn(1, 5, 3 * 32)
    doc_ids = torch.zeros(1, 5, dtype=torch.long)

    with torch.no_grad():
        model(hidden_states, input_ids, doc_ids, ttt_steps=1)
    assert calls == 0

    calls = 0
    with torch.no_grad():
        model(hidden_states, input_ids, doc_ids, ttt_steps=3)
    assert calls == 2
