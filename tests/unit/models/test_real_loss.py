"""Unit and integration tests for the REAL (Real Expected Acceptance Length) loss."""

import itertools
import math
from functools import partial

import pytest
import torch
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import (
    RealContext,
    compound_loss,
    compound_loss_from_hidden,
    compute_real_loss,
    dpace_loss_decay,
    real_loss,
    resolve_loss_config,
)
from speculators.losses.eager import ce_loss as eager_ce_loss
from speculators.losses.eager import tv_loss as eager_tv_loss
from speculators.losses.real import _gather_block_logp
from speculators.models.components import BlockLayout
from speculators.models.dflash import DFlashDraftModel, DFlashSpeculatorConfig
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.models.lilicorr import LiLiCorrDraftModel, LiLiCorrSpeculatorConfig
from speculators.models.xpress import XPressDraftModel, XPressSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.config.schema import DFlashArgs, LossArgs, TrainConfig


def _reference_real_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    valid: torch.Tensor,
    *,
    use_rb: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unchunked float64 reference on prediction-only slots [N, gamma, V]."""
    q = torch.softmax(logits.double(), dim=-1)
    p = torch.softmax(targets.double(), dim=-1)
    qy = q.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    py = p.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    b = torch.minimum(torch.ones_like(qy), qy / py)
    b = torch.where(valid, b, torch.ones_like(b))
    a = torch.minimum(p, q).sum(dim=-1)
    a = torch.where(valid, a, torch.zeros_like(a))
    w_prefix = torch.cumprod(b, dim=-1)
    if use_rb:
        w_prev = torch.cat([torch.ones_like(w_prefix[:, :1]), w_prefix[:, :-1]], dim=-1)
        j = (w_prev * a).sum(dim=-1)
    else:
        j = (w_prefix * valid.double()).sum(dim=-1)
    valid_len = valid.double().sum(dim=-1)
    block_valid = valid.any(dim=-1).double()
    return ((valid_len - j) * block_valid).sum(), j


def _make_model(
    recipe: str,
    *,
    vocab_size: int = 32,
    draft_vocab_size: int | None = None,
    sample_from_anchor: bool | None = None,
):
    recipes = {
        "dflash": (DFlashDraftModel, DFlashSpeculatorConfig, {}, False),
        "dspark": (
            DSparkDraftModel,
            DSparkSpeculatorConfig,
            {"markov_rank": 4},
            True,
        ),
        "dflash2": (
            DFlash2DraftModel,
            DFlash2SpeculatorConfig,
            {"conv_group_size": 4, "selector_rank": 4, "selector_top_k": 4},
            False,
        ),
        "xpress": (
            XPressDraftModel,
            XPressSpeculatorConfig,
            {"xpress_rank": 4},
            False,
        ),
        "lilicorr": (
            LiLiCorrDraftModel,
            LiLiCorrSpeculatorConfig,
            {
                "lilicorr_candidate_topk": 4,
                "lilicorr_hidden_size": 16,
                "lilicorr_factor_dim": 4,
                "lilicorr_num_layers": 1,
                "lilicorr_num_heads": 2,
            },
            False,
        ),
    }
    model_cls, cfg_cls, extra, default_sfa = recipes[recipe]
    sfa = default_sfa if sample_from_anchor is None else sample_from_anchor
    dvocab = vocab_size if draft_vocab_size is None else draft_vocab_size
    cfg = cfg_cls(
        transformer_layer_config=Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=vocab_size,
        ),
        draft_vocab_size=dvocab,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=sfa,
        speculators_config=SpeculatorsConfig(
            algorithm=recipe,
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
        **extra,
    )
    cfg.transformer_layer_config._attn_implementation = "eager"
    model = model_cls(cfg).float()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.1)
    return model


class TestRealMath:
    @pytest.mark.parametrize("use_rb", [True, False])
    def test_two_step_counterexample_unbiased_value_and_gradient(self, use_rb: bool):
        """Paper Eq. (6): exact EAL J_2 = 0.86 + 0.20*theta, dJ_2/dtheta = +0.20."""
        p1 = torch.tensor([0.4, 0.6], dtype=torch.float64)
        q1 = torch.tensor([0.8, 0.2], dtype=torch.float64)
        p2_branches = [
            torch.tensor([0.9, 0.1], dtype=torch.float64),
            torch.tensor([0.1, 0.9], dtype=torch.float64),
        ]

        theta_val = 0.5
        expected_j = 0.0
        expected_grad = 0.0
        grad_samples = []

        for y1, y2 in itertools.product((0, 1), repeat=2):
            prob = float(p1[y1] * p2_branches[y1][y2])
            theta = torch.tensor(theta_val, dtype=torch.float64, requires_grad=True)
            q2 = torch.stack([theta, 1.0 - theta])
            draft_logits = torch.stack([q1.log(), q2.log()]).unsqueeze(0)
            target_logits = torch.stack([p1.log(), p2_branches[y1].log()]).unsqueeze(0)
            token_ids = torch.tensor([[y1, y2]], dtype=torch.long)
            loss_mask = torch.ones((1, 2), dtype=torch.bool)

            # Use float64 TV so reference check matches to fp64 precision.
            q_full = torch.softmax(draft_logits, dim=-1)
            p_full = torch.softmax(target_logits, dim=-1)
            tv_fp64 = 1.0 - torch.minimum(p_full, q_full).sum(dim=-1)

            out = compute_real_loss(
                draft_logits,
                target_logits,
                token_ids,
                loss_mask,
                block_size=2,
                sample_from_anchor=True,
                use_rb=use_rb,
                tv=tv_fp64 if use_rb else None,
                implementation="eager",
            )
            j_hat = 2.0 - out.loss
            (grad_theta,) = torch.autograd.grad(j_hat, theta)
            expected_j += prob * float(j_hat.detach())
            expected_grad += prob * float(grad_theta)
            grad_samples.append((prob, float(grad_theta)))

        assert expected_j == pytest.approx(0.86 + 0.20 * theta_val, abs=1e-10)
        assert expected_grad == pytest.approx(0.20, abs=1e-10)
        var = sum(pr * (g - expected_grad) ** 2 for pr, g in grad_samples)
        assert var >= 0.0

    def test_rao_blackwell_reduces_gradient_variance_on_two_step_example(self):
        """RB branch estimator must have strictly lower gradient variance than path."""
        p1 = torch.tensor([0.4, 0.6], dtype=torch.float64)
        q1 = torch.tensor([0.8, 0.2], dtype=torch.float64)
        p2_branches = [
            torch.tensor([0.9, 0.1], dtype=torch.float64),
            torch.tensor([0.1, 0.9], dtype=torch.float64),
        ]

        variances = {}
        for use_rb in (True, False):
            samples = []
            for y1, y2 in itertools.product((0, 1), repeat=2):
                prob = float(p1[y1] * p2_branches[y1][y2])
                theta = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
                q2 = torch.stack([theta, 1.0 - theta])
                draft_logits = torch.stack([q1.log(), q2.log()]).unsqueeze(0)
                target_logits = torch.stack(
                    [p1.log(), p2_branches[y1].log()]
                ).unsqueeze(0)
                q_full = torch.softmax(draft_logits, dim=-1)
                p_full = torch.softmax(target_logits, dim=-1)
                tv_fp64 = 1.0 - torch.minimum(p_full, q_full).sum(dim=-1)
                out = compute_real_loss(
                    draft_logits,
                    target_logits,
                    torch.tensor([[y1, y2]]),
                    torch.ones((1, 2), dtype=torch.bool),
                    block_size=2,
                    sample_from_anchor=True,
                    use_rb=use_rb,
                    tv=tv_fp64 if use_rb else None,
                    implementation="eager",
                )
                (g,) = torch.autograd.grad(2.0 - out.loss, theta)
                samples.append((prob, float(g)))
            mean = sum(pr * g for pr, g in samples)
            variances[use_rb] = sum(pr * (g - mean) ** 2 for pr, g in samples)

        assert variances[True] < variances[False]

    @pytest.mark.parametrize("use_rb", [True, False])
    def test_three_step_tree_enumeration_matches_exact_eal_and_gradient(
        self, use_rb: bool
    ):
        """Enumerate all |V|^3 trajectories on a 3-step branching tree (|V|=3)."""
        torch.manual_seed(7)
        vocab = 3
        p1_logits = torch.randn(vocab, dtype=torch.float64)
        p2_logits = torch.randn(vocab, vocab, dtype=torch.float64)
        p3_logits = torch.randn(vocab, vocab, vocab, dtype=torch.float64)

        q1_base = torch.randn(vocab, dtype=torch.float64)
        q2_base = torch.randn(vocab, vocab, dtype=torch.float64)
        q3_base = torch.randn(vocab, vocab, vocab, dtype=torch.float64)

        # Exact tree enumeration of J_3 and its gradient.
        q1_ref = q1_base.clone().requires_grad_(True)
        q2_ref = q2_base.clone().requires_grad_(True)
        q3_ref = q3_base.clone().requires_grad_(True)
        p1 = torch.softmax(p1_logits, dim=-1)
        p2 = torch.softmax(p2_logits, dim=-1)
        p3 = torch.softmax(p3_logits, dim=-1)
        q1 = torch.softmax(q1_ref, dim=-1)
        q2 = torch.softmax(q2_ref, dim=-1)
        q3 = torch.softmax(q3_ref, dim=-1)
        m1 = torch.minimum(p1, q1)
        m2 = torch.minimum(p2, q2)
        m3 = torch.minimum(p3, q3)
        exact_j = (
            m1.sum()
            + (m1[:, None] * m2).sum()
            + (m1[:, None, None] * m2[:, :, None] * m3).sum()
        )
        exact_grads = torch.autograd.grad(exact_j, (q1_ref, q2_ref, q3_ref))

        # Expectation over y ~ p of compute_real_loss estimator.
        q1_est = q1_base.clone().requires_grad_(True)
        q2_est = q2_base.clone().requires_grad_(True)
        q3_est = q3_base.clone().requires_grad_(True)
        est_j = torch.zeros((), dtype=torch.float64)
        for y1, y2, y3 in itertools.product(range(vocab), repeat=3):
            prob = p1[y1] * p2[y1, y2] * p3[y1, y2, y3]
            d_lg = torch.stack([q1_est, q2_est[y1], q3_est[y1, y2]]).unsqueeze(0)
            t_lg = torch.stack([p1_logits, p2_logits[y1], p3_logits[y1, y2]]).unsqueeze(
                0
            )
            q_full = torch.softmax(d_lg, dim=-1)
            p_full = torch.softmax(t_lg, dim=-1)
            tv_fp64 = 1.0 - torch.minimum(p_full, q_full).sum(dim=-1)
            out = compute_real_loss(
                d_lg,
                t_lg,
                torch.tensor([[y1, y2, y3]]),
                torch.ones((1, 3), dtype=torch.bool),
                block_size=3,
                sample_from_anchor=True,
                use_rb=use_rb,
                tv=tv_fp64 if use_rb else None,
                implementation="eager",
            )
            est_j = est_j + prob * (3.0 - out.loss)
        est_grads = torch.autograd.grad(est_j, (q1_est, q2_est, q3_est))

        torch.testing.assert_close(est_j, exact_j, atol=1e-10, rtol=1e-10)
        for eg, xg in zip(est_grads, exact_grads, strict=True):
            torch.testing.assert_close(eg, xg, atol=1e-10, rtol=1e-10)

    @pytest.mark.parametrize("use_rb", [True, False])
    @pytest.mark.parametrize("sample_from_anchor", [False, True])
    @pytest.mark.parametrize("chunk_rows", [1, 2, 1024])
    def test_matches_reference_forward_and_backward(
        self, use_rb: bool, sample_from_anchor: bool, chunk_rows: int
    ):
        torch.manual_seed(11)
        num_blocks, block_size, vocab = 5, 4, 17
        seq_len = num_blocks * block_size
        start_pos = 0 if sample_from_anchor else 1

        logits_base = torch.randn(1, seq_len, vocab)
        targets = torch.randn(1, seq_len, vocab)
        token_ids = torch.randint(0, vocab, (1, seq_len))
        # Mix full, truncated, and empty blocks.
        mask = torch.ones(num_blocks, block_size, dtype=torch.bool)
        mask[1, 2] = False  # gap must stop slot 3 as well
        mask[2, :] = False  # completely masked block
        if not sample_from_anchor:
            mask[:, 0] = False
        loss_mask = mask.reshape(1, seq_len)

        logits = logits_base.clone().requires_grad_(True)
        out = compute_real_loss(
            logits,
            targets,
            token_ids,
            loss_mask,
            block_size=block_size,
            sample_from_anchor=sample_from_anchor,
            use_rb=use_rb,
            implementation="eager",
            chunk_rows=chunk_rows,
        )
        out.loss.backward()

        # Reference on prediction slots.
        logits_ref = logits_base.clone().requires_grad_(True)
        pred_valid = (
            loss_mask.reshape(num_blocks, block_size)[:, start_pos:]
            .float()
            .cumprod(dim=-1)
            .bool()
        )
        ref_loss, ref_j = _reference_real_loss(
            logits_ref.reshape(num_blocks, block_size, vocab)[:, start_pos:],
            targets.reshape(num_blocks, block_size, vocab)[:, start_pos:],
            token_ids.reshape(num_blocks, block_size)[:, start_pos:],
            pred_valid,
            use_rb=use_rb,
        )
        ref_loss.backward()

        torch.testing.assert_close(out.loss, ref_loss.float(), atol=1e-5, rtol=1e-5)
        assert logits.grad is not None
        assert logits_ref.grad is not None
        torch.testing.assert_close(logits.grad, logits_ref.grad, atol=1e-5, rtol=1e-5)
        # Prefix weights must receive gradients (not detached) on early slots.
        pred_grad = logits.grad.reshape(num_blocks, block_size, vocab)[0, start_pos:]
        assert pred_grad[0].abs().sum() > 0
        # Masked slots and truncated suffix slots receive zero gradient.
        assert (
            logits.grad.reshape(num_blocks, block_size, vocab)[1, 2:].abs().sum() == 0
        )
        assert logits.grad.reshape(num_blocks, block_size, vocab)[2].abs().sum() == 0
        # accept_len includes +1 verifier bonus token over valid blocks.
        valid_blocks = pred_valid.any(dim=-1)
        expected_al_sum = ((ref_j + 1.0) * valid_blocks.double()).sum().float()
        torch.testing.assert_close(
            out.accept_len_sum, expected_al_sum, atol=1e-5, rtol=1e-5
        )
        assert int(out.valid_blocks) == int(valid_blocks.sum())

    @pytest.mark.parametrize("start_pos", [0, 1])
    @pytest.mark.parametrize("trim_last", [False, True])
    def test_block_logp_float64_gradcheck(self, start_pos: int, trim_last: bool):
        """Finite-difference float64 gradcheck for custom_op _gather_block_logp."""
        torch.manual_seed(23)
        num_blocks, block_size, vocab = 3, 4, 7
        end_pos = block_size - 1 if trim_last else block_size
        logits = torch.randn(
            1, num_blocks * block_size, vocab, dtype=torch.float64, requires_grad=True
        )
        token_ids = torch.randint(0, vocab, (1, num_blocks * block_size))

        def fn(x: torch.Tensor) -> torch.Tensor:
            return _gather_block_logp(
                x,
                token_ids,
                block_size=block_size,
                start_pos=start_pos,
                end_pos=end_pos,
                chunk_rows=2,
            )

        assert torch.autograd.gradcheck(
            fn, (logits,), eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=False
        )

    @pytest.mark.parametrize("use_rb", [True, False])
    @pytest.mark.parametrize("sample_from_anchor", [False, True])
    def test_compute_real_loss_float64_gradcheck(
        self, use_rb: bool, sample_from_anchor: bool
    ):
        """Finite-difference float64 gradcheck for end-to-end compute_real_loss."""
        torch.manual_seed(29)
        num_blocks, block_size, vocab = 2, 3, 5
        seq_len = num_blocks * block_size
        targets = torch.randn(1, seq_len, vocab, dtype=torch.float64)
        logits = (
            targets + 0.7 * torch.randn(1, seq_len, vocab, dtype=torch.float64)
        ).requires_grad_(True)
        token_ids = torch.randint(0, vocab, (1, seq_len))
        mask = torch.ones(num_blocks, block_size, dtype=torch.bool)
        if not sample_from_anchor:
            mask[:, 0] = False
        mask[1, block_size - 1] = False
        loss_mask = mask.reshape(1, seq_len)

        def fn(x: torch.Tensor) -> torch.Tensor:
            tv_fp64 = None
            if use_rb:
                q_full = torch.softmax(x, dim=-1)
                p_full = torch.softmax(targets, dim=-1)
                tv_fp64 = 1.0 - torch.minimum(p_full, q_full).sum(dim=-1)
            return compute_real_loss(
                x,
                targets,
                token_ids,
                loss_mask,
                block_size=block_size,
                sample_from_anchor=sample_from_anchor,
                use_rb=use_rb,
                tv=tv_fp64,
                implementation="eager",
                chunk_rows=2,
            ).loss

        assert torch.autograd.gradcheck(
            fn, (logits,), eps=1e-6, atol=1e-4, rtol=1e-3, fast_mode=False
        )

    @pytest.mark.parametrize("sample_from_anchor", [False, True])
    def test_single_prediction_slot_rb_equals_tv_loss(self, sample_from_anchor: bool):
        """With gamma=1, REAL (RB=True) reduces identically to per-slot TV loss."""
        torch.manual_seed(3)
        block_size = 1 if sample_from_anchor else 2
        num_blocks, vocab = 4, 13
        seq_len = num_blocks * block_size
        logits_a = torch.randn(1, seq_len, vocab, requires_grad=True)
        logits_b = logits_a.detach().clone().requires_grad_(True)
        targets = torch.randn(1, seq_len, vocab)
        token_ids = torch.randint(0, vocab, (1, seq_len))
        loss_mask = torch.ones(1, seq_len)
        if not sample_from_anchor:
            loss_mask[:, ::block_size] = 0

        real_out = compute_real_loss(
            logits_a,
            targets,
            token_ids,
            loss_mask,
            block_size=block_size,
            sample_from_anchor=sample_from_anchor,
            use_rb=True,
            implementation="eager",
        )
        real_out.loss.backward()

        tv_sum = (eager_tv_loss(logits_b, targets) * loss_mask).sum()
        tv_sum.backward()

        torch.testing.assert_close(real_out.loss, tv_sum, atol=1e-6, rtol=1e-6)
        assert logits_a.grad is not None
        assert logits_b.grad is not None
        torch.testing.assert_close(logits_a.grad, logits_b.grad, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("use_rb", [True, False])
    def test_perfect_draft_has_zero_loss_even_with_truncation(self, use_rb: bool):
        torch.manual_seed(5)
        targets = torch.randn(1, 8, 12)
        logits = targets.clone().requires_grad_(True)
        token_ids = torch.randint(0, 12, (1, 8))
        # Block 0 full (3 pred slots), block 1 truncated to 2 pred slots.
        loss_mask = torch.tensor([[0, 1, 1, 1, 0, 1, 1, 0]], dtype=torch.float32)
        out = compute_real_loss(
            logits,
            targets,
            token_ids,
            loss_mask,
            block_size=4,
            sample_from_anchor=False,
            use_rb=use_rb,
            implementation="eager",
        )
        assert out.loss.item() == pytest.approx(0.0, abs=1e-6)
        # Valid lengths are 3 and 2 -> accept lengths with bonus are 4 and 3 -> sum 7.
        assert out.accept_len_sum.item() == pytest.approx(7.0, abs=1e-5)
        assert int(out.valid_blocks) == 2

    @pytest.mark.parametrize("use_rb", [True, False])
    @pytest.mark.parametrize(("block_size", "sfa"), [(4, False), (2, False), (1, True)])
    def test_empty_mask_keeps_backward_graph_with_zero_gradients(
        self, use_rb: bool, block_size: int, sfa: bool
    ):
        logits = torch.randn(1, block_size * 2, 11, requires_grad=True)
        targets = torch.randn(1, block_size * 2, 11)
        token_ids = torch.randint(0, 11, (1, block_size * 2))
        loss_mask = torch.zeros(1, block_size * 2)

        out = compute_real_loss(
            logits,
            targets,
            token_ids,
            loss_mask,
            block_size=block_size,
            sample_from_anchor=sfa,
            use_rb=use_rb,
            implementation="eager",
        )
        assert out.loss.item() == 0.0
        assert out.loss.requires_grad
        out.loss.backward()
        assert logits.grad is not None
        assert torch.count_nonzero(logits.grad) == 0
        assert int(out.valid_blocks) == 0

    def test_empty_sequence_zero_loss_keeps_grad(self):
        logits = torch.empty(1, 0, 8, requires_grad=True)
        targets = torch.empty(1, 0, 8)
        token_ids = torch.empty(1, 0, dtype=torch.long)
        loss_mask = torch.empty(1, 0)
        out = compute_real_loss(
            logits,
            targets,
            token_ids,
            loss_mask,
            block_size=4,
            implementation="eager",
        )
        assert out.loss.item() == 0.0
        out.loss.backward()
        assert logits.grad is not None


class TestTrajectoryAlignmentAndBoundaries:
    def test_block_layout_real_context_sample_from_anchor_false(self):
        # Two packed docs: doc 0 is indices 0..5, doc 1 is indices 6..11.
        input_ids = torch.arange(12).unsqueeze(0)
        seq_loss_mask = torch.ones(1, 12)
        document_ids = torch.tensor([[0] * 6 + [1] * 6])
        # Block 0 anchored at p=3 (spans 3,4,5,6 -> crosses doc at slot 3).
        # Block 1 is a padded anchor (loss_mask all zero).
        anchor_positions = torch.tensor([3, 0])
        block_positions = torch.tensor([3, 4, 5, 6, 0, 1, 2, 3])
        aligned_mask = torch.tensor([[0, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32)
        layout = BlockLayout(anchor_positions, block_positions, aligned_mask, 4, False)

        ctx = layout.real_context(input_ids, seq_loss_mask, document_ids, use_rb=True)
        assert ctx.token_ids.tolist() == [[3, 4, 5, 6, 0, 1, 2, 3]]
        assert ctx.slot_mask is not None
        assert ctx.slot_mask.tolist() == [
            [False, True, True, False, False, False, False, False]
        ]

    def test_block_layout_real_context_sfa_true_doc_boundary_after_anchor(self):
        # Doc 0 ends at index 5; doc 1 starts at index 6.
        input_ids = torch.arange(12).unsqueeze(0)
        seq_loss_mask = torch.ones(1, 12)
        document_ids = torch.tensor([[0] * 6 + [1] * 6])
        # Block 0: anchor at p=5 (slot 0 predicts p+1=6 in doc 1 -> all masked).
        # Block 1: anchor at p=3 (slots predict 4,5 in doc 0 and 6,7 in doc 1).
        # Block 2: padded anchor (layout.loss_mask all zero).
        anchor_positions = torch.tensor([5, 3, 0])
        block_positions = torch.tensor([5, 6, 7, 8, 3, 4, 5, 6, 0, 1, 2, 3])
        aligned_mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32
        )
        layout = BlockLayout(anchor_positions, block_positions, aligned_mask, 4, True)

        ctx = layout.real_context(input_ids, seq_loss_mask, document_ids, use_rb=False)
        assert ctx.use_rb is False
        assert ctx.token_ids.tolist() == [[6, 7, 8, 9, 4, 5, 6, 7, 1, 2, 3, 4]]
        assert ctx.slot_mask is not None
        assert ctx.slot_mask.tolist() == [
            [
                False,
                False,
                False,
                False,
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
            ]
        ]

    def test_compound_loss_combines_ce_and_real_with_shared_stopped_mask(self):
        torch.manual_seed(17)
        num_blocks, block_size, vocab = 3, 4, 15
        seq_len = num_blocks * block_size
        logits = torch.randn(1, seq_len, vocab, requires_grad=True)
        targets = torch.randn(1, seq_len, vocab)
        token_ids = torch.randint(0, vocab, (1, seq_len))
        # Gap at slot 2 of block 0 must stop slot 3 for BOTH real and auxiliary ce.
        loss_mask = torch.tensor(
            [[0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32
        )
        pos_idx = (torch.arange(seq_len) % block_size).unsqueeze(0)
        cfg = resolve_loss_config('{"ce": 0.1, "real": 0.9}', "eager")
        ctx = RealContext(
            token_ids=token_ids,
            block_size=block_size,
            sample_from_anchor=False,
            use_rb=True,
        )

        out = compound_loss(
            logits,
            targets,
            loss_mask,
            pos_idx,
            cfg,
            decay_fn=None,
            metric_terms=("tv",),
            with_ids=True,
            real_context=ctx,
        )

        expected_mask = torch.tensor(
            [[0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32
        )
        assert out.effective_loss_mask is not None
        torch.testing.assert_close(out.effective_loss_mask, expected_mask)
        assert int(out.token_count) == 4

        ce_expected = (eager_ce_loss(logits, targets) * expected_mask).sum()
        real_expected = compute_real_loss(
            logits,
            targets,
            token_ids,
            loss_mask,
            block_size=block_size,
            sample_from_anchor=False,
            use_rb=True,
            implementation="eager",
        )
        total_expected = 0.1 * ce_expected + 0.9 * real_expected.loss
        torch.testing.assert_close(out.loss, total_expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            out.term_loss_sums["ce_loss"], ce_expected.detach(), atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            out.term_loss_sums["real_loss"],
            real_expected.loss.detach(),
            atol=1e-5,
            rtol=1e-5,
        )
        assert "real_accept_len_sum" in out.extra_metrics
        assert "real_accept_len_total" in out.extra_metrics
        assert "tv" in out.metric_terms
        assert out.pred_ids.shape == (1, seq_len)

    def test_compound_loss_single_real_leaves_term_loss_sums_empty(self):
        torch.manual_seed(19)
        logits = torch.randn(1, 8, 10, requires_grad=True)
        targets = torch.randn(1, 8, 10)
        token_ids = torch.randint(0, 10, (1, 8))
        loss_mask = torch.tensor([[0, 1, 1, 1, 0, 1, 1, 1]], dtype=torch.float32)
        pos_idx = (torch.arange(8) % 4).unsqueeze(0)
        cfg = resolve_loss_config("real", "eager")
        ctx = RealContext(token_ids=token_ids, block_size=4, use_rb=False)

        out = compound_loss(
            logits, targets, loss_mask, pos_idx, cfg, with_ids=True, real_context=ctx
        )
        assert out.term_loss_sums == {}
        assert "real_accept_len_sum" in out.extra_metrics
        assert int(out.extra_metrics["real_accept_len_total"]) == 2

    def test_compound_loss_tv_plus_real_reuses_tv(self):
        torch.manual_seed(23)
        logits = torch.randn(1, 8, 10, requires_grad=True)
        targets = torch.randn(1, 8, 10)
        token_ids = torch.randint(0, 10, (1, 8))
        loss_mask = torch.ones(1, 8)
        pos_idx = (torch.arange(8) % 4).unsqueeze(0)
        cfg = resolve_loss_config('{"tv": 0.2, "real": 0.8}', "eager")
        ctx = RealContext(
            token_ids=token_ids, block_size=4, sample_from_anchor=True, use_rb=True
        )
        out = compound_loss(
            logits,
            targets,
            loss_mask,
            pos_idx,
            cfg,
            metric_terms=("tv",),
            real_context=ctx,
        )
        tv_sum = (eager_tv_loss(logits, targets) * loss_mask).sum()
        real_out = compute_real_loss(
            logits,
            targets,
            token_ids,
            loss_mask,
            block_size=4,
            sample_from_anchor=True,
            use_rb=True,
            implementation="eager",
        )
        torch.testing.assert_close(
            out.loss, 0.2 * tv_sum + 0.8 * real_out.loss, atol=1e-5, rtol=1e-5
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for fused kernels"
)
class TestRealFusedCudaParity:
    @pytest.mark.parametrize("use_rb", [True, False])
    @pytest.mark.parametrize("spec", ["real", '{"ce": 0.1, "real": 0.9}'])
    def test_fused_matches_eager_on_cuda(self, use_rb: bool, spec: str):
        torch.manual_seed(31)
        device = torch.device("cuda")
        logits_e = torch.randn(
            1, 16, 64, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        logits_f = logits_e.detach().clone().requires_grad_(True)
        targets = torch.randn(1, 16, 64, device=device, dtype=torch.bfloat16)
        token_ids = torch.randint(0, 64, (1, 16), device=device)
        loss_mask = torch.tensor(
            [[0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0]],
            device=device,
            dtype=torch.float32,
        )
        pos_idx = (torch.arange(16, device=device) % 4).unsqueeze(0)
        ctx = RealContext(token_ids=token_ids, block_size=4, use_rb=use_rb)

        out_e = compound_loss(
            logits_e,
            targets,
            loss_mask,
            pos_idx,
            resolve_loss_config(spec, "eager"),
            metric_terms=("tv",),
            with_ids=True,
            real_context=ctx,
        )
        out_f = compound_loss(
            logits_f,
            targets,
            loss_mask,
            pos_idx,
            resolve_loss_config(spec, "fused"),
            metric_terms=("tv",),
            with_ids=True,
            real_context=ctx,
        )
        out_e.loss.backward()
        out_f.loss.backward()

        torch.testing.assert_close(out_f.loss, out_e.loss, atol=2e-3, rtol=2e-3)
        assert logits_f.grad is not None
        assert logits_e.grad is not None
        torch.testing.assert_close(logits_f.grad, logits_e.grad, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(
            out_f.extra_metrics["real_accept_len_sum"],
            out_e.extra_metrics["real_accept_len_sum"],
            atol=2e-3,
            rtol=2e-3,
        )

    @pytest.mark.parametrize("use_rb", [True, False])
    @pytest.mark.parametrize("sample_from_anchor", [True, False])
    def test_compiled_matches_uncompiled_on_cuda(
        self, use_rb: bool, sample_from_anchor: bool
    ):
        torch.manual_seed(37)
        device = torch.device("cuda")
        w0 = torch.randn(32, 256, device=device, dtype=torch.bfloat16) * 0.02
        x = torch.randn(1, 28, 32, device=device, dtype=torch.bfloat16)
        targets = torch.randn(1, 28, 256, device=device, dtype=torch.bfloat16)
        token_ids = torch.randint(0, 256, (1, 28), device=device)
        loss_mask = torch.ones(1, 28, device=device, dtype=torch.float32)
        pos_idx = (torch.arange(28, device=device) % 7).unsqueeze(0)
        loss_cfg = resolve_loss_config('{"ce": 0.1, "real": 0.9}', "fused")
        ctx = RealContext(
            token_ids=token_ids,
            block_size=7,
            sample_from_anchor=sample_from_anchor,
            use_rb=use_rb,
            slot_mask=loss_mask.bool(),
        )

        w_uncompiled = w0.clone().detach().requires_grad_(True)
        loss_uncompiled = compound_loss(
            x @ w_uncompiled,
            targets,
            loss_mask,
            pos_idx,
            loss_cfg,
            metric_terms=("tv",),
            with_ids=True,
            chunk_rows=14,
            real_context=ctx,
        ).loss
        loss_uncompiled.backward()

        torch._dynamo.reset()

        @torch.compile
        def compiled_step(w: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
            return compound_loss(
                inp @ w,
                targets,
                loss_mask,
                pos_idx,
                loss_cfg,
                metric_terms=("tv",),
                with_ids=True,
                chunk_rows=14,
                real_context=ctx,
            ).loss

        w_compiled = w0.clone().detach().requires_grad_(True)
        loss_compiled = compiled_step(w_compiled, x)
        loss_compiled.backward()

        torch.testing.assert_close(loss_compiled, loss_uncompiled, atol=1e-4, rtol=1e-4)
        assert w_compiled.grad is not None
        assert w_uncompiled.grad is not None
        torch.testing.assert_close(
            w_compiled.grad, w_uncompiled.grad, atol=1e-3, rtol=1e-3
        )


class TestDFlashFamilyRealIntegration:
    @pytest.mark.parametrize(
        "recipe", ["dflash", "dspark", "dflash2", "xpress", "lilicorr"]
    )
    @pytest.mark.parametrize("real_rb", [True, False])
    def test_family_forward_backward_with_real(self, recipe: str, real_rb: bool):
        torch.manual_seed(42)
        model = _make_model(recipe)
        total_seq_len = 24
        batch = {
            "hidden_states": torch.randn(1, total_seq_len, 32),
            "input_ids": torch.randint(0, 32, (1, total_seq_len)),
            "loss_mask": torch.tensor(
                [[0, 0, 1, 1, 1, 1, 1, 1] * 3], dtype=torch.float32
            ),
            "verifier_last_hidden_states": torch.randn(1, total_seq_len, 16),
            "document_ids": torch.tensor([[0] * 12 + [1] * 12]),
            "position_ids": torch.tensor([list(range(12)) * 2]),
        }
        loss_config = resolve_loss_config('{"ce": 0.1, "real": 0.9}', "eager")
        _, loss, metrics = model(
            **batch,
            max_anchors=3,
            loss_config=loss_config,
            real_rb=real_rb,
        )
        assert torch.isfinite(loss)
        assert "real_loss_sum" in metrics
        assert "real_loss_total" in metrics
        assert "real_accept_len_sum" in metrics
        assert "real_accept_len_total" in metrics
        assert "ce_loss_sum" in metrics
        al = metrics["real_accept_len_sum"] / metrics["real_accept_len_total"].clamp(
            min=1
        )
        assert 1.0 <= float(al) <= 5.0

        loss.backward()
        trainable_grads = [
            p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
        ]
        assert trainable_grads
        assert all(torch.isfinite(g).all() for g in trainable_grads)
        assert any(g.abs().sum() > 0 for g in trainable_grads)

    @pytest.mark.parametrize("recipe", ["dflash", "dspark"])
    @pytest.mark.parametrize("real_rb", [True, False])
    def test_empty_loss_mask_model_backward_ddp_safe(self, recipe: str, real_rb: bool):
        torch.manual_seed(99)
        model = _make_model(recipe)
        total_seq_len = 16
        batch = {
            "hidden_states": torch.randn(1, total_seq_len, 32),
            "input_ids": torch.randint(0, 32, (1, total_seq_len)),
            "loss_mask": torch.zeros(1, total_seq_len),
            "verifier_last_hidden_states": torch.randn(1, total_seq_len, 16),
            "document_ids": torch.zeros(1, total_seq_len, dtype=torch.long),
        }
        loss_config = resolve_loss_config('{"ce": 0.1, "real": 0.9}', "eager")
        _, loss, _ = model(
            **batch, max_anchors=2, loss_config=loss_config, real_rb=real_rb
        )
        assert loss.item() == 0.0
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing grad for {name} on empty batch"
                assert torch.count_nonzero(p.grad) == 0


class TestRealValidationAndConfig:
    def test_direct_real_loss_call_raises(self):
        with pytest.raises(NotImplementedError, match="DFlash-family"):
            real_loss(torch.randn(1, 4, 8), torch.randn(1, 4, 8))

    def test_compound_loss_without_real_context_raises(self):
        cfg = resolve_loss_config("real", "eager")
        with pytest.raises(ValueError, match="DFlash-family"):
            compound_loss(
                torch.randn(1, 4, 8),
                torch.randn(1, 4, 8),
                torch.ones(1, 4),
                torch.arange(4).unsqueeze(0),
                cfg,
            )

    def test_fused_linear_rejects_real(self):
        with pytest.raises(ValueError, match="fused_linear"):
            DFlashDraftModel.get_trainer_kwargs(
                loss_fn="real", loss_implementation="fused_linear"
            )
        with pytest.raises(ValueError, match="fused_linear"):
            compound_loss_from_hidden(
                torch.randn(1, 4, 8),
                torch.randn(16, 8),
                torch.randn(1, 4, 16),
                torch.ones(1, 4),
                torch.arange(4).unsqueeze(0),
                resolve_loss_config("real", "fused"),
            )

    def test_reduced_draft_vocab_rejects_real(self):
        model = _make_model("dflash", vocab_size=32, draft_vocab_size=16)
        total_seq_len = 16
        with pytest.raises(ValueError, match="full verifier vocabulary"):
            model(
                hidden_states=torch.randn(1, total_seq_len, 32),
                input_ids=torch.randint(0, 32, (1, total_seq_len)),
                loss_mask=torch.ones(1, total_seq_len),
                verifier_last_hidden_states=torch.randn(1, total_seq_len, 16),
                document_ids=torch.zeros(1, total_seq_len, dtype=torch.long),
                max_anchors=2,
                loss_config=resolve_loss_config("real", "eager"),
            )

    @pytest.mark.parametrize(
        "spec_type", ["dflash", "dspark", "dflash2", "xpress", "lilicorr"]
    )
    def test_schema_accepts_dflash_family_and_round_trips(self, spec_type: str):
        cfg = TrainConfig(
            speculator_type=spec_type,
            loss=LossArgs(loss_fn='{"ce": 0.1, "real": 0.9}', real_rb=False),
        )
        assert cfg.loss.real_rb is False
        expected_weight = "dpace" if spec_type == "dflash" else "fixed-exp-decay"
        assert cfg.dflash.per_position_loss_weight == expected_weight
        assert TrainConfig.from_flat(cfg.flatten()) == cfg

        standalone = TrainConfig(
            speculator_type=spec_type,
            loss=LossArgs(loss_fn="real"),
        )
        assert standalone.dflash.per_position_loss_weight == "fixed-exp-decay"
        assert TrainConfig.from_flat(standalone.flatten()) == standalone

    @pytest.mark.parametrize("spec_type", ["dflash", "dspark"])
    def test_schema_allows_dpace_with_ce_and_real(self, spec_type: str):
        cfg = TrainConfig(
            speculator_type=spec_type,
            loss=LossArgs(loss_fn='{"ce": 0.1, "real": 0.9}'),
            dflash=DFlashArgs(per_position_loss_weight="dpace", dpace_alpha=0.5),
        )
        assert cfg.dflash.per_position_loss_weight == "dpace"

    def test_compound_loss_ce_real_with_dpace_uses_effective_mask(self):
        torch.manual_seed(17)
        block_size = 4
        logits = torch.randn(1, 8, 12, dtype=torch.float64, requires_grad=True)
        targets = torch.randn(1, 8, 12, dtype=torch.float64)
        token_ids = torch.randint(0, 12, (1, 8))
        # Mask slot 2 in block 0 so REAL's effective_mask also masks slot 3.
        loss_mask = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]])
        pos_idx = (torch.arange(8) % block_size).unsqueeze(0)
        real_ctx = RealContext(
            token_ids=token_ids,
            block_size=block_size,
            sample_from_anchor=False,
            use_rb=True,
        )
        decay_fn = partial(
            dpace_loss_decay,
            loss_mask=loss_mask,
            block_size=block_size,
            dpace_alpha=0.5,
        )
        out = compound_loss(
            logits,
            targets,
            loss_mask,
            pos_idx,
            resolve_loss_config('{"ce": 0.1, "real": 0.9}', "eager"),
            decay_fn=decay_fn,
            real_context=real_ctx,
        )
        assert out.effective_loss_mask is not None
        # Block 0 slot 3 must be masked out by REAL prefix contiguity.
        assert out.effective_loss_mask[0, 3].item() == 0.0

        # Exact reference: D-PACE weights on effective_loss_mask applied to CE only.
        ce_el = eager_ce_loss(logits.detach(), targets) * out.effective_loss_mask
        w = dpace_loss_decay(
            pos_idx.to(ce_el.dtype),
            loss_mask=out.effective_loss_mask,
            block_size=block_size,
            dpace_alpha=0.5,
            elementwise_loss=ce_el,
        )
        ref_ce = (ce_el * w).sum()
        ref_real = compute_real_loss(
            logits.detach(),
            targets,
            token_ids,
            loss_mask,
            block_size,
            sample_from_anchor=False,
            use_rb=True,
            implementation="eager",
        ).loss
        assert torch.allclose(out.loss, 0.1 * ref_ce + 0.9 * ref_real, atol=1e-12)
        out.loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_schema_real_rb_cli_flags(self):
        default_cfg = TrainConfig.from_sources(
            cli={
                "verifier_name_or_path": "m",
                "data_path": "d",
                "speculator_type": "dspark",
                "loss_fn": '{"ce": 0.1, "real": 0.9}',
            },
            argv=[],
        )
        assert default_cfg.loss.real_rb is True

        no_rb_cfg = TrainConfig.from_sources(
            cli={
                "verifier_name_or_path": "m",
                "data_path": "d",
                "speculator_type": "dspark",
                "loss_fn": "real",
                "real_rb": False,
            },
            argv=[],
        )
        assert no_rb_cfg.loss.real_rb is False

        resolved_cli = TrainConfig.resolve(
            [
                "--verifier-name-or-path",
                "m",
                "--data-path",
                "d",
                "--speculator-type",
                "dspark",
                "--loss-fn",
                "real",
                "--no-real-rb",
            ]
        )
        assert resolved_cli.loss.real_rb is False

    @pytest.mark.parametrize("loss_fn", ["real", '{"kl_div": 0.1, "real": 0.9}'])
    def test_schema_explicit_dpace_without_ce_only_real_rejected(self, loss_fn: str):
        with pytest.raises(ValueError, match="dpace requires --loss-fn=ce"):
            TrainConfig(
                speculator_type="dflash",
                loss=LossArgs(loss_fn=loss_fn),
                dflash=DFlashArgs(per_position_loss_weight="dpace"),
            )

    @pytest.mark.parametrize("spec_type", ["eagle3", "peagle", "mtp"])
    def test_schema_rejects_non_dflash_models(self, spec_type: str):
        with pytest.raises(ValueError, match="DFlash-family"):
            TrainConfig(
                speculator_type=spec_type,
                loss=LossArgs(loss_fn="real"),
            )

    def test_schema_rejects_fused_linear_with_real(self):
        with pytest.raises(ValueError, match="fused_linear"):
            TrainConfig(
                speculator_type="dflash",
                loss=LossArgs(loss_fn="real", loss_implementation="fused_linear"),
            )

    def test_compute_real_loss_invalid_inputs_raise(self):
        logits = torch.randn(1, 8, 10)
        targets = torch.randn(1, 8, 10)
        ids = torch.randint(0, 10, (1, 8))
        mask = torch.ones(1, 8)

        with pytest.raises(ValueError, match="prediction slot"):
            compute_real_loss(
                logits, targets, ids, mask, block_size=1, sample_from_anchor=False
            )
        with pytest.raises(ValueError, match="divisible"):
            compute_real_loss(logits, targets, ids, mask, block_size=3)
        with pytest.raises(ValueError, match="equal target and draft"):
            compute_real_loss(logits, torch.randn(1, 8, 6), ids, mask, block_size=4)
        with pytest.raises(ValueError, match="shared vocabulary"):
            compute_real_loss(
                logits, targets, torch.full((1, 8), 10), mask, block_size=4
            )
        assert math.isfinite(
            float(
                compute_real_loss(
                    logits, targets, ids, mask, block_size=4, implementation="eager"
                ).loss
            )
        )
