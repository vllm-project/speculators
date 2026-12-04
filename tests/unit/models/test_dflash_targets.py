import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel


def _tiny_model(sample_from_anchor: bool) -> DFlashDraftModel:
    tl_config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    config = DFlashSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=sample_from_anchor,
    )
    model = DFlashDraftModel(config)
    torch.nn.init.normal_(model.verifier_lm_head.weight)
    torch.nn.init.ones_(model.verifier_norm.weight)
    return model.eval()


@pytest.mark.parametrize("max_anchors", [5, 16])
@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_targets_match_full_sequence_roll(sample_from_anchor, max_anchors):
    torch.manual_seed(0)
    model = _tiny_model(sample_from_anchor)
    seq_len = 32
    hidden_states = torch.randn(1, seq_len, 2 * 16)
    verifier_last_hidden_states = torch.randn(1, seq_len, 16)
    input_ids = torch.randint(0, 64, (1, seq_len))
    loss_mask = torch.ones(1, seq_len)
    document_ids = torch.zeros(1, seq_len, dtype=torch.long)

    with torch.no_grad():
        _, layout = model.prepare_backbone_inputs(
            hidden_states,
            input_ids,
            loss_mask,
            document_ids,
            max_anchors=max_anchors,
        )

        anchored_block_indices = layout.block_positions
        targets = model._build_targets(
            verifier_last_hidden_states, anchored_block_indices
        )

        full_logits = model.verifier_lm_head(
            model.verifier_norm(verifier_last_hidden_states)
        )
        if not sample_from_anchor:
            full_logits = torch.roll(full_logits, 1, dims=1)
        expected = full_logits[:, anchored_block_indices]

    torch.testing.assert_close(targets, expected, atol=1e-5, rtol=0)


def test_unused_anchor_slots_are_trimmed_without_changing_loss():
    """Anchors beyond the valid-token count must not build synthetic tokens.

    ``max_anchors`` is an upper bound. When a sequence has fewer valid anchors,
    the padded slots carry a zero loss mask. Dropping them must leave the
    selected anchors and aligned loss mask identical to an explicit budget of
    exactly the valid-token count, while avoiding work for dead blocks.
    """
    torch.manual_seed(0)
    model = _tiny_model(sample_from_anchor=True)
    seq_len = 32
    block_size = model.block_size
    num_valid = seq_len - block_size
    hidden_states = torch.randn(1, seq_len, 2 * 16)
    input_ids = torch.randint(0, 64, (1, seq_len))
    loss_mask = torch.ones(1, seq_len)
    document_ids = torch.zeros(1, seq_len, dtype=torch.long)

    with torch.no_grad():
        torch.manual_seed(1)
        _, padded = model.prepare_backbone_inputs(
            hidden_states, input_ids, loss_mask, document_ids, max_anchors=64
        )
        torch.manual_seed(1)
        _, exact = model.prepare_backbone_inputs(
            hidden_states, input_ids, loss_mask, document_ids, max_anchors=num_valid
        )

    assert padded.anchor_positions.numel() == num_valid
    assert padded.block_positions.numel() == num_valid * block_size
    torch.testing.assert_close(
        padded.anchor_positions, exact.anchor_positions, atol=0, rtol=0
    )
    torch.testing.assert_close(
        padded.block_positions, exact.block_positions, atol=0, rtol=0
    )
    torch.testing.assert_close(padded.loss_mask, exact.loss_mask, atol=0, rtol=0)
