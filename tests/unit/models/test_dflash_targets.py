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
    )
    tl_config._attn_implementation = "eager"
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


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_equal_row_targets_match_full_projection(batch_size, sample_from_anchor):
    torch.manual_seed(0)
    model = _tiny_model(sample_from_anchor)
    hidden = torch.randn(batch_size, 32, 16)
    # Overlapping blocks include position zero to exercise roll wraparound.
    anchors = torch.tensor([0, 1, 5, 10, 12, 18, 23, 28])
    positions = (anchors[:, None] + torch.arange(4)).flatten()

    with torch.no_grad():
        logits = model.verifier_lm_head(model.verifier_norm(hidden))
        if not sample_from_anchor:
            logits = torch.roll(logits, 1, dims=1)
        expected = logits.index_select(1, positions)

    compiled = torch.compile(model._build_targets, backend="eager", fullgraph=True)
    assert torch.equal(model._build_targets(hidden, positions), expected)
    assert torch.equal(compiled(hidden, positions), expected)
