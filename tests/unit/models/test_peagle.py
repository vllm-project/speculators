from unittest.mock import patch

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, create_mask
from transformers import LlamaConfig

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.attention import create_float_mask
from speculators.models.peagle.attention import (
    create_peagle_block_mask,
    create_peagle_float_mask,
    create_peagle_mask,
    create_peagle_mask_mod,
)
from speculators.models.peagle.config import PEagleSpeculatorConfig
from speculators.models.peagle.core import PEagleDraftModel
from speculators.models.peagle.data import generate_cod_sample_indices
from speculators.proposals.greedy import GreedyTokenProposalConfig


def _make_packed_inputs(seq_len: int = 320):
    torch.manual_seed(0)
    doc_ids = torch.zeros((1, seq_len), dtype=torch.long)
    doc_ids[0, :32] = -1
    doc_ids[0, 32:160] = 0
    doc_ids[0, 160:208] = -1
    doc_ids[0, 208:] = 1

    loss_mask = torch.zeros((1, seq_len), dtype=torch.float32)
    loss_mask[0, doc_ids[0] != -1] = 1.0
    return doc_ids, loss_mask


def _block_mask_to_grids(bm, q_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    rf_idx = bm.full_kv_indices.reshape(-1, bm.full_kv_indices.shape[-1])
    rf_num = bm.full_kv_num_blocks.reshape(-1)
    rp_idx = bm.kv_indices.reshape(-1, bm.kv_indices.shape[-1])
    rp_num = bm.kv_num_blocks.reshape(-1)

    full_grid = torch.zeros((q_blocks, q_blocks), dtype=torch.bool)
    partial_grid = torch.zeros((q_blocks, q_blocks), dtype=torch.bool)
    for i in range(q_blocks):
        full_grid[i, rf_idx[i, : rf_num[i]]] = True
        partial_grid[i, rp_idx[i, : rp_num[i]]] = True
    return full_grid, partial_grid


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bool])
def test_generate_cod_sample_indices_invariants(dtype: torch.dtype):
    torch.manual_seed(11)
    seq_len = 256
    loss_mask = torch.zeros((1, seq_len), dtype=dtype)
    loss_mask[0, 24:140] = 1
    loss_mask[0, 160:240] = 1
    valid_set = set(
        torch.nonzero(loss_mask[0] == 1, as_tuple=False).squeeze(-1).tolist()
    )

    anchor_pos, depth = generate_cod_sample_indices(
        seq_length=seq_len,
        loss_mask=loss_mask,
        num_depths=6,
        down_sample_ratio=0.7,
        down_sample_ratio_min=0.2,
        filter_position_zero=True,
        max_anchors=48,
    )

    assert anchor_pos.shape == depth.shape
    assert anchor_pos.dtype == torch.long
    assert depth.dtype == torch.long
    assert torch.equal(anchor_pos[:seq_len], torch.arange(seq_len))
    assert torch.equal(depth[:seq_len], torch.zeros(seq_len, dtype=torch.long))

    counts = torch.bincount(depth)
    assert counts.shape[0] <= 6
    for d in range(1, counts.shape[0]):
        assert counts[d] <= counts[d - 1]
        d_anchors = anchor_pos[depth == d]
        d_targets = d_anchors + d
        assert torch.all(d_targets >= 0)
        assert torch.all(d_targets < seq_len)
        assert torch.all(d_targets != 0)
        assert all(int(t) in valid_set for t in d_targets.tolist())
        # Causal ordering preserved within each depth
        assert torch.all(d_anchors[1:] > d_anchors[:-1])


def test_generate_cod_sample_indices_edge_cases():
    empty_anchor, empty_depth = generate_cod_sample_indices(
        seq_length=0, loss_mask=torch.zeros((1, 0)), num_depths=4
    )
    assert empty_anchor.shape == (0,)
    assert empty_depth.shape == (0,)

    loss_mask = torch.ones((1, 32), dtype=torch.float32)
    a1, d1 = generate_cod_sample_indices(
        seq_length=32, loss_mask=loss_mask, num_depths=1
    )
    assert torch.equal(a1, torch.arange(32))
    assert torch.equal(d1, torch.zeros(32, dtype=torch.long))

    a_none, d_none = generate_cod_sample_indices(
        seq_length=32, loss_mask=torch.zeros((1, 32)), num_depths=4
    )
    assert torch.equal(a_none, torch.arange(32))
    assert torch.equal(d_none, torch.zeros(32, dtype=torch.long))

    # filter_position_zero=False allows position 0 as a candidate target
    torch.manual_seed(0)
    a_keep0, d_keep0 = generate_cod_sample_indices(
        seq_length=64,
        loss_mask=torch.ones((1, 64)),
        num_depths=4,
        filter_position_zero=False,
    )
    assert a_keep0.shape[0] >= 64
    assert torch.any((a_keep0 + d_keep0) == 0)


@pytest.mark.parametrize("sliding_window", [None, 64, 3, 1, 0])
@pytest.mark.parametrize("max_anchors", [None, 40])
def test_peagle_dense_and_float_mask_exact_parity(
    sliding_window: int | None, max_anchors: int | None
):
    torch.manual_seed(7)
    doc_ids, loss_mask = _make_packed_inputs(320)
    anchor_pos, depth = generate_cod_sample_indices(
        seq_length=320,
        loss_mask=loss_mask,
        num_depths=8,
        max_anchors=max_anchors,
    )
    n = anchor_pos.shape[0]
    doc_1d = doc_ids[0]

    mask_mod = create_peagle_mask_mod(anchor_pos, depth, doc_1d, sliding_window)
    ref_bool = create_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n)
    ref_float = create_float_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n)

    opt_bool = create_peagle_mask(anchor_pos, depth, doc_1d, sliding_window)
    opt_float = create_peagle_float_mask(anchor_pos, depth, doc_1d, sliding_window)

    assert torch.equal(opt_bool, ref_bool)
    assert torch.equal(opt_float, ref_float)


@pytest.mark.parametrize("sliding_window", [None, 64, 3, 1, 0])
@pytest.mark.parametrize("max_anchors", [None, 40])
def test_peagle_block_mask_exact_parity(
    sliding_window: int | None, max_anchors: int | None
):
    torch.manual_seed(13)
    doc_ids, loss_mask = _make_packed_inputs(320)
    anchor_pos, depth = generate_cod_sample_indices(
        seq_length=320,
        loss_mask=loss_mask,
        num_depths=8,
        max_anchors=max_anchors,
    )
    n = anchor_pos.shape[0]
    doc_1d = doc_ids[0]
    block_size = 32

    mask_mod = create_peagle_mask_mod(anchor_pos, depth, doc_1d, sliding_window)
    ref_bm = create_block_mask(
        mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, BLOCK_SIZE=block_size
    )
    opt_bm = create_peagle_block_mask(
        anchor_pos, depth, doc_1d, sliding_window=sliding_window, block_size=block_size
    )

    q_blocks = (n + block_size - 1) // block_size
    ref_full, ref_part = _block_mask_to_grids(ref_bm, q_blocks)
    opt_full, opt_part = _block_mask_to_grids(opt_bm, q_blocks)

    assert torch.equal(opt_full, ref_full)
    assert torch.equal(opt_full | opt_part, ref_full | ref_part)
    assert opt_bm.q_num_blocks is not None
    assert ref_bm.q_num_blocks is not None
    assert opt_bm.q_indices is not None
    assert ref_bm.q_indices is not None
    assert torch.equal(opt_bm.q_num_blocks, ref_bm.q_num_blocks)
    assert torch.equal(opt_bm.q_indices, ref_bm.q_indices)


def test_peagle_mask_non_canonical_and_fallback_paths():
    # Non-canonical layout (depth-0 is not arange(seq_len))
    doc_ids = torch.tensor([0, 0, 0, 0, 1, 1, -1, -1], dtype=torch.long)
    anchor_pos = torch.tensor([0, 1, 2, 3, 4, 0, 1, 4], dtype=torch.long)
    depth = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.long)
    n = anchor_pos.shape[0]

    mask_mod = create_peagle_mask_mod(anchor_pos, depth, doc_ids, sliding_window=4)
    ref_bool = create_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n)
    opt_bool = create_peagle_mask(anchor_pos, depth, doc_ids, sliding_window=4)
    assert torch.equal(opt_bool, ref_bool)

    ref_bm = create_block_mask(
        mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, BLOCK_SIZE=4
    )
    opt_bm = create_peagle_block_mask(
        anchor_pos, depth, doc_ids, sliding_window=4, block_size=4
    )
    ref_full, ref_part = _block_mask_to_grids(ref_bm, 2)
    opt_full, opt_part = _block_mask_to_grids(opt_bm, 2)
    assert torch.equal(opt_full, ref_full)
    assert torch.equal(opt_full | opt_part, ref_full | ref_part)

    # Fallback when num_docs > _MAX_ANALYTICAL_DOCS
    many_docs = torch.arange(200, dtype=torch.long)
    a_many = torch.cat([torch.arange(200), torch.tensor([0, 1, 2, 3])])
    d_many = torch.cat(
        [torch.zeros(200, dtype=torch.long), torch.ones(4, dtype=torch.long)]
    )
    bm_many = create_peagle_block_mask(a_many, d_many, many_docs, block_size=32)
    assert bm_many.shape == (1, 1, 204, 204)


def test_peagle_mask_mod_fullgraph_compile():
    torch.manual_seed(3)
    doc_ids, loss_mask = _make_packed_inputs(64)
    anchor_pos, depth = generate_cod_sample_indices(
        seq_length=64, loss_mask=loss_mask, num_depths=4, max_anchors=16
    )
    n = anchor_pos.shape[0]
    doc_1d = doc_ids[0]

    @torch.compile(fullgraph=True)
    def eval_mask(a: torch.Tensor, d: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
        mm = create_peagle_mask_mod(a, d, docs, sliding_window=16)
        return mm(
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.arange(n)[:, None],
            torch.arange(n)[None, :],
        )

    compiled = eval_mask(anchor_pos, depth, doc_1d)
    eager = create_peagle_mask(anchor_pos, depth, doc_1d, sliding_window=16)[0, 0]
    assert torch.equal(compiled, eager)


@pytest.mark.parametrize("attn_impl", ["simple_flex_attention", "sdpa", "eager"])
def test_peagle_draft_model_forward_backward_parity(attn_impl: str):
    torch.manual_seed(19)
    seq_len = 96
    hidden_size = 32
    vocab_size = 64
    tl_config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
    )
    tl_config._attn_implementation = attn_impl
    config = PEagleSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=vocab_size,
        eagle_aux_hidden_state_layer_ids=[0, 1, 2],
        mask_token_id=1,
        speculators_config=SpeculatorsConfig(
            algorithm="peagle",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=4)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path="dummy", architectures=["LlamaForCausalLM"]
            ),
        ),
    )
    model = PEagleDraftModel(config)
    torch.nn.init.normal_(model.embed_tokens.weight, 0.0, 0.02)
    torch.nn.init.normal_(model.lm_head.weight, 0.0, 0.02)
    model.verifier_lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    model.eval()

    doc_ids, loss_mask = _make_packed_inputs(seq_len)
    input_ids = torch.randint(2, vocab_size, (1, seq_len))
    hidden_states = torch.randn(1, seq_len, 3 * hidden_size)
    verifier_last = torch.randn(1, seq_len, hidden_size)
    loss_config = resolve_loss_config("kl_div", "eager")

    # Baseline reference mask_mod forced through _create_mask_fn
    def _ref_build(anchor_pos, depth, document_ids, sliding_window=None, **_kwargs):
        mm = create_peagle_mask_mod(
            anchor_pos, depth, document_ids, sliding_window=sliding_window
        )
        n = anchor_pos.shape[0]
        if attn_impl == "simple_flex_attention":
            return create_block_mask(mm, B=None, H=None, Q_LEN=n, KV_LEN=n)
        if attn_impl == "sdpa":
            return create_mask(mm, B=None, H=None, Q_LEN=n, KV_LEN=n)
        return create_float_mask(mm, B=None, H=None, Q_LEN=n, KV_LEN=n)

    grad_ctx = (
        torch.no_grad() if attn_impl == "simple_flex_attention" else torch.enable_grad()
    )
    with grad_ctx:
        torch.manual_seed(123)
        _, opt_loss, opt_metrics = model(
            hidden_states=hidden_states,
            input_ids=input_ids,
            document_ids=doc_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=verifier_last,
            loss_config=loss_config,
            max_anchors=24,
            num_depths=4,
        )

    with (
        grad_ctx,
        patch(
            "speculators.models.peagle.core.create_peagle_block_mask",
            side_effect=_ref_build,
        ),
        patch(
            "speculators.models.peagle.core.create_peagle_mask",
            side_effect=_ref_build,
        ),
        patch(
            "speculators.models.peagle.core.create_peagle_float_mask",
            side_effect=_ref_build,
        ),
    ):
        torch.manual_seed(123)
        _, ref_loss, ref_metrics = model(
            hidden_states=hidden_states,
            input_ids=input_ids,
            document_ids=doc_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=verifier_last,
            loss_config=loss_config,
            max_anchors=24,
            num_depths=4,
        )

    torch.testing.assert_close(opt_loss, ref_loss, rtol=1e-5, atol=1e-5)
    for key in ("loss_sum", "loss_total", "full_acc_sum", "full_acc_total"):
        torch.testing.assert_close(opt_metrics[key], ref_metrics[key])

    if attn_impl != "simple_flex_attention":
        model.train()
        _, train_loss, _ = model(
            hidden_states=hidden_states,
            input_ids=input_ids,
            document_ids=doc_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=verifier_last,
            loss_config=loss_config,
            max_anchors=24,
            num_depths=4,
        )
        train_loss.backward()
        assert model.fc.weight.grad is not None
        assert torch.isfinite(model.fc.weight.grad).all()
