"""Tests for shared metrics primitives (speculators.models.metrics)."""

import math
from functools import partial

import pytest
import torch

from speculators import losses
from speculators.losses import (
    dflash_loss_decay,
    exp_loss_decay,
    loss_function,
    resolve_first_predicted_slot,
    resolve_loss_config,
)
from speculators.losses.eager import (
    ce_loss,
    js_div_loss,
    kl_div_loss,
    lk_hybrid_loss,
    neg_log_acceptance_loss,
    reverse_kl_div_loss,
    tv_loss,
)
from speculators.models.metrics import (
    compute_accuracy_single_step,
    compute_analytical_block_acceptance,
    compute_greedy_block_metrics,
)
from speculators.train.utils import normalize_counted_metrics


@pytest.mark.parametrize(
    ("name", "eager_fn"),
    [
        ("kl_div", kl_div_loss),
        ("rkl", reverse_kl_div_loss),
        ("jsd", js_div_loss),
        ("ce", ce_loss),
        ("tv", tv_loss),
        ("nla", neg_log_acceptance_loss),
        ("lk_hybrid", lk_hybrid_loss),
    ],
)
def test_resolve_eager_implementation(name, eager_fn):
    assert resolve_loss_config(name, "eager")[name][0] is eager_fn


class TestLossFunction:
    def test_decay_scales_loss(self):
        """Decay at different positions must scale the loss, not cancel out.

        This is the critical invariant for eagle3: exp_loss_decay applied
        at ttt_step=2 with gamma=0.5 should produce loss * 0.25 compared
        to ttt_step=0 (where decay=1.0).
        """
        B, T, V = 1, 16, 8
        torch.manual_seed(42)
        logits = torch.randn(B, T, V)
        targets = torch.randn(B, T, V)
        loss_mask = torch.ones(B, T)
        gamma = 0.5

        pos_idx_step0 = torch.zeros(B, T, dtype=torch.long)
        pos_idx_step2 = torch.full((B, T), 2, dtype=torch.long)

        loss_step0 = loss_function(
            logits,
            targets,
            loss_mask,
            pos_idx_step0,
            loss_fn=kl_div_loss,
            decay_fn=partial(exp_loss_decay, gamma=gamma),
        )
        loss_step2 = loss_function(
            logits,
            targets,
            loss_mask,
            pos_idx_step2,
            loss_fn=kl_div_loss,
            decay_fn=partial(exp_loss_decay, gamma=gamma),
        )

        assert torch.isclose(loss_step2, loss_step0 * gamma**2, rtol=1e-4)

    def test_loss_mask_zeros_out(self):
        """All-zero loss_mask must produce zero loss."""
        logits = torch.randn(1, 8, 5)
        targets = torch.randn(1, 8, 5)
        loss_mask = torch.zeros(1, 8)
        pos_idx = torch.zeros(1, 8, dtype=torch.long)

        loss = loss_function(logits, targets, loss_mask, pos_idx, loss_fn=kl_div_loss)
        assert loss.item() == pytest.approx(0.0, abs=1e-4)

    def test_no_decay_equals_masked_mean(self):
        """Without decay_fn, loss_function should equal masked mean of loss_fn."""
        torch.manual_seed(7)
        logits = torch.randn(1, 6, 4)
        targets = torch.randn(1, 6, 4)
        loss_mask = torch.tensor([[1, 0, 1, 1, 0, 1]], dtype=torch.float)
        pos_idx = torch.zeros(1, 6, dtype=torch.long)

        result = loss_function(logits, targets, loss_mask, pos_idx, loss_fn=kl_div_loss)

        elementwise = kl_div_loss(logits, targets)
        expected = (elementwise * loss_mask).sum() / (loss_mask.sum() + 1e-5)
        assert torch.isclose(result, expected)


class TestKLDivLoss:
    def test_identical_zero_and_random_nonnegative(self):
        """KL divergence of identical distributions is ~0; random inputs are >= 0."""
        x = torch.randn(1, 4, 8)
        loss_identical = kl_div_loss(x, x)
        assert loss_identical.sum().item() == pytest.approx(0.0, abs=1e-4)

        torch.manual_seed(0)
        loss_random = kl_div_loss(torch.randn(1, 4, 8), torch.randn(1, 4, 8))
        assert (loss_random >= -1e-6).all()


class TestReverseKLDivLoss:
    def test_identical_zero_and_random_nonnegative(self):
        """Reverse KL of identical distributions is ~0; random inputs are >= 0."""
        x = torch.randn(1, 4, 8)
        loss_identical = reverse_kl_div_loss(x, x)
        assert loss_identical.sum().item() == pytest.approx(0.0, abs=1e-4)

        torch.manual_seed(0)
        loss_random = reverse_kl_div_loss(torch.randn(1, 4, 8), torch.randn(1, 4, 8))
        assert (loss_random >= -1e-6).all()

    def test_equals_forward_kl_with_swapped_args(self):
        """KL(q||p) equals forward KL with draft and target swapped."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 8)
        targets = torch.randn(1, 4, 8)
        assert torch.allclose(
            reverse_kl_div_loss(logits, targets),
            kl_div_loss(targets, logits),
            atol=1e-6,
        )

    def test_resolve_rkl(self):
        """resolve_loss_config wires 'rkl' to the fused implementation."""
        assert resolve_loss_config("rkl")["rkl"][0] is losses.reverse_kl_div_loss


class TestJSDivLoss:
    def test_identical_zero_and_random_nonnegative(self):
        """JSD of identical distributions is ~0; random inputs are >= 0."""
        x = torch.randn(1, 4, 8)
        loss_identical = js_div_loss(x, x)
        assert loss_identical.sum().item() == pytest.approx(0.0, abs=1e-4)

        torch.manual_seed(0)
        loss_random = js_div_loss(torch.randn(1, 4, 8), torch.randn(1, 4, 8))
        assert (loss_random >= -1e-6).all()

    def test_symmetric_and_bounded_by_log2(self):
        """JSD(p, q) == JSD(q, p) and is bounded by log 2."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 8)
        targets = torch.randn(1, 4, 8)
        assert torch.allclose(
            js_div_loss(logits, targets),
            js_div_loss(targets, logits),
            atol=1e-6,
        )
        # near-disjoint point masses approach the log 2 bound
        disjoint_p = torch.full((1, 1, 4), -100.0)
        disjoint_p[0, 0, 0] = 100.0
        disjoint_q = torch.full((1, 1, 4), -100.0)
        disjoint_q[0, 0, 1] = 100.0
        loss = js_div_loss(disjoint_p, disjoint_q)
        assert loss.max().item() == pytest.approx(0.6931, abs=1e-3)

    def test_matches_manual_formula(self):
        """js_div_loss matches an independent JSD reference implementation."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 50)
        targets = torch.randn(1, 4, 50)
        out = js_div_loss(logits, targets)

        p = torch.softmax(targets, dim=-1)
        q = torch.softmax(logits, dim=-1)
        m = 0.5 * (p + q)
        kl_pm = (p * (p / m).log()).sum(dim=-1)
        kl_qm = (q * (q / m).log()).sum(dim=-1)
        expected = 0.5 * (kl_pm + kl_qm)

        assert out.shape == (1, 4)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_resolve_jsd(self):
        """resolve_loss_config wires 'jsd' to the fused implementation."""
        assert resolve_loss_config("jsd")["jsd"][0] is losses.js_div_loss


class TestTVLoss:
    def test_identical_is_zero(self):
        """TV distance between identical distributions is ~0."""
        x = torch.randn(1, 4, 50)
        loss = tv_loss(x, x)
        assert torch.allclose(loss, torch.zeros(1, 4), atol=1e-6)

    def test_matches_l1_form_shape_and_range(self):
        """Overlap form equals 0.5 * L1; output is [1, seq_len] within [0, 1]."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 50)
        targets = torch.randn(1, 4, 50)
        out = tv_loss(logits, targets)

        p = torch.softmax(targets, dim=-1)
        q = torch.softmax(logits, dim=-1)
        l1 = 0.5 * (p - q).abs().sum(dim=-1)

        assert out.shape == (1, 4)
        assert torch.allclose(out, l1, atol=1e-6)
        assert (out >= 0).all()
        assert (out <= 1).all()

    def test_resolve_tv(self):
        """resolve_loss_config wires 'tv' to the fused implementation."""
        assert resolve_loss_config("tv")["tv"][0] is losses.tv_loss


class TestNegLogAcceptanceLoss:
    def test_identical_is_zero(self):
        """Negative log-acceptance of identical distributions is ~0."""
        logits = torch.randn(1, 4, 50)
        loss = neg_log_acceptance_loss(logits, logits)
        assert torch.allclose(loss, torch.zeros(1, 4), atol=1e-5)

    def test_equals_neg_log_overlap_and_shape(self):
        """Loss equals -log(overlap); output is [1, seq_len] and non-negative."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 50)
        targets = torch.randn(1, 4, 50)
        out = neg_log_acceptance_loss(logits, targets)

        overlap = 1.0 - tv_loss(logits, targets)  # tv = 1 - alpha
        assert out.shape == (1, 4)
        assert torch.allclose(out, -torch.log(overlap.clamp_min(1e-5)), atol=1e-6)
        assert (out >= 0).all()

    def test_reduces_to_cross_entropy_at_point_mass_target(self):
        """At a point-mass target the loss reduces to cross-entropy."""
        torch.manual_seed(0)
        logits = torch.randn(1, 1, 50)
        targets = torch.full((1, 1, 50), -30.0)
        targets[0, 0, 7] = 30.0  # ~one-hot target
        assert torch.allclose(
            neg_log_acceptance_loss(logits, targets),
            ce_loss(logits, targets),
            atol=1e-3,
        )

    def test_finite_at_zero_overlap(self):
        """The _EPS floor keeps the loss finite when overlap collapses to ~0."""
        logits = torch.full((1, 1, 50), -30.0)
        logits[0, 0, 0] = 30.0
        targets = torch.full((1, 1, 50), -30.0)
        targets[0, 0, 1] = 30.0
        assert torch.isfinite(neg_log_acceptance_loss(logits, targets)).all()

    def test_resolve_nla(self):
        """resolve_loss_config wires 'nla' to the fused implementation."""
        assert resolve_loss_config("nla")["nla"][0] is losses.neg_log_acceptance_loss


class TestLKHybridLoss:
    def test_eta_zero_reduces_to_kl(self):
        """eta=0 gives lambda=1 everywhere, so the loss is pure KL."""
        torch.manual_seed(0)
        logits, targets = torch.randn(1, 4, 50), torch.randn(1, 4, 50)
        assert torch.allclose(
            lk_hybrid_loss(logits, targets, eta=0.0),
            kl_div_loss(logits, targets),
            atol=1e-6,
        )

    def test_large_eta_reduces_to_tv(self):
        """Large eta drives lambda->0, so the loss approaches pure TV."""
        torch.manual_seed(0)
        logits, targets = torch.randn(1, 4, 50), torch.randn(1, 4, 50)
        assert torch.allclose(
            lk_hybrid_loss(logits, targets, eta=1e6),
            tv_loss(logits, targets),
            atol=1e-5,
        )

    def test_shape_and_finite(self):
        """Output is [1, seq_len] and finite at the default blend setting."""
        torch.manual_seed(0)
        logits, targets = torch.randn(1, 4, 50), torch.randn(1, 4, 50)
        out = lk_hybrid_loss(logits, targets, eta=3.0)
        assert out.shape == (1, 4)
        assert torch.isfinite(out).all()

    def test_alpha_is_detached_in_weight(self):
        """The alpha inside lambda must be stop-gradient.

        Verify the impl's gradient matches the detached form, and that NOT
        detaching would differ.
        """
        torch.manual_seed(0)
        logits = torch.randn(1, 3, 40, requires_grad=True)
        targets = torch.randn(1, 3, 40)
        g_impl = torch.autograd.grad(
            lk_hybrid_loss(logits, targets, eta=3.0).sum(), logits
        )[0]

        def manual(detach):
            dp, tp = torch.softmax(logits, -1), torch.softmax(targets, -1)
            ov = torch.minimum(dp, tp).sum(-1)
            alpha = ov.detach() if detach else ov
            lam = torch.exp(-3.0 * alpha)
            return (lam * kl_div_loss(logits, targets) + (1 - lam) * (1 - ov)).sum()

        g_detached = torch.autograd.grad(manual(True), logits, retain_graph=True)[0]
        g_nodetach = torch.autograd.grad(manual(False), logits)[0]
        assert torch.allclose(g_impl, g_detached, atol=1e-5)
        assert not torch.allclose(g_detached, g_nodetach, atol=1e-4)

    def test_resolve_lk_hybrid(self):
        """resolve_loss_config wires 'lk_hybrid' to the fused implementation."""
        assert resolve_loss_config("lk_hybrid")["lk_hybrid"][0] is losses.lk_hybrid_loss


class TestComputeAccuracySingleStep:
    def test_prev_correct_chain(self):
        """Conditional accuracy across ttt steps tracks cumulative correctness.

        Step 0: positions [0,1,2] correct, [3] wrong → full=3/4
        Step 1: positions [0,1,3] correct, [2] wrong → only [0,1] still correct
        Conditional = 2 correct / 3 prev_correct
        prev_correct should be mutated to [T, T, F, F].
        """
        pred_step0 = torch.tensor([[1, 2, 3, 0]])
        tgt_step0 = torch.tensor([[1, 2, 3, 4]])
        prev_correct = torch.ones(1, 4, dtype=torch.bool)

        full_correct_0, full_total_0, cond_correct_0, cond_total_0 = (
            compute_accuracy_single_step(
                pred_step0,
                tgt_step0,
                loss_mask=None,
                prev_correct=prev_correct,
            )
        )
        assert full_correct_0.item() == pytest.approx(3, abs=1e-4)
        assert full_total_0.item() == pytest.approx(4, abs=1e-4)
        assert cond_correct_0.item() == pytest.approx(3, abs=1e-4)
        assert cond_total_0.item() == pytest.approx(4, abs=1e-4)
        assert prev_correct.tolist() == [[True, True, True, False]]

        pred_step1 = torch.tensor([[1, 2, 0, 4]])
        tgt_step1 = torch.tensor([[1, 2, 5, 4]])

        full_correct_1, full_total_1, cond_correct_1, cond_total_1 = (
            compute_accuracy_single_step(
                pred_step1,
                tgt_step1,
                loss_mask=None,
                prev_correct=prev_correct,
            )
        )
        # [0,1] correct on both steps, [2] was correct but now wrong,
        # [3] was already wrong
        assert prev_correct.tolist() == [[True, True, False, False]]
        assert full_correct_1.item() == pytest.approx(2, abs=1e-4)
        assert full_total_1.item() == pytest.approx(4, abs=1e-4)
        assert cond_correct_1.item() == pytest.approx(2, abs=1e-4)
        assert cond_total_1.item() == pytest.approx(3, abs=1e-4)

    @pytest.mark.parametrize("with_prev_correct", [False, True])
    def test_masked_counts_match_masked_select(self, with_prev_correct):
        """Masked counts match selecting the masked positions first.

        The mask is applied with a reduction instead of ``masked_select``,
        whose output size depends on the mask's values. The counts have to be
        the ones ``masked_select`` would have produced.
        """
        torch.manual_seed(0)
        pred = torch.randint(0, 4, (1, 64))
        target = torch.randint(0, 4, (1, 64))
        loss_mask = torch.randint(0, 2, (1, 64), dtype=torch.bool)
        prev_correct = (
            torch.randint(0, 2, (1, 64), dtype=torch.bool)
            if with_prev_correct
            else None
        )

        expected_correct = pred == target
        expected_cond_total = (
            prev_correct.sum().float().item()
            if prev_correct is not None
            else pred.numel()
        )
        if prev_correct is not None:
            expected_correct = torch.logical_and(prev_correct.clone(), expected_correct)
        expected_sum = torch.masked_select(expected_correct, loss_mask).sum().item()

        full_correct, full_total, cond_correct, cond_total = (
            compute_accuracy_single_step(pred, target, loss_mask, prev_correct)
        )

        assert full_correct.item() == pytest.approx(expected_sum)
        assert full_total.item() == pytest.approx(loss_mask.sum().item())
        assert cond_correct.item() == pytest.approx(expected_sum)
        assert cond_total.item() == pytest.approx(expected_cond_total)

    def test_empty_mask_counts_zero(self):
        """A mask selecting nothing gives zero counted positions, not a crash."""
        pred = torch.tensor([[1, 2, 3]])
        target = torch.tensor([[1, 2, 3]])
        loss_mask = torch.zeros(1, 3, dtype=torch.bool)

        full_correct, full_total, _cond_correct, _cond_total = (
            compute_accuracy_single_step(pred, target, loss_mask, prev_correct=None)
        )

        assert full_correct.item() == 0.0
        assert full_total.item() == 0.0

    def test_totals_are_separate_tensors(self):
        """``full_total`` and ``cond_total`` are not the same tensor.

        Callers put both in a metrics dict and reduce them; sharing one storage
        would make a single in-place reduction count twice.
        """
        pred = torch.tensor([[1, 2, 3]])
        target = torch.tensor([[1, 2, 0]])

        _full_correct, full_total, _cond_correct, cond_total = (
            compute_accuracy_single_step(
                pred, target, loss_mask=None, prev_correct=None
            )
        )

        assert full_total is not cond_total
        full_total.add_(1)
        assert cond_total.item() == 3.0


class TestDecayFunctions:
    def test_dflash_anchor_zero_and_exp_values(self):
        """dflash pos=0 has zero weight; exp_loss_decay matches gamma^pos_idx."""
        pos = torch.arange(4, dtype=torch.float)
        dflash = dflash_loss_decay(pos, gamma=4.0)
        assert dflash[0].item() == 0.0
        assert dflash[1].item() == pytest.approx(1.0)
        assert dflash[2].item() < dflash[1].item()

        assert exp_loss_decay(torch.tensor(2.0), gamma=0.5).item() == pytest.approx(
            0.25
        )
        assert exp_loss_decay(torch.tensor(0.0), gamma=0.5).item() == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, [0.0, 1.0, math.exp(-1 / 4), math.exp(-2 / 4)]),
            (
                {"sample_from_anchor": True},
                [1.0, *(math.exp(-k / 4) for k in (1, 2, 3))],
            ),
            (
                {"first_predicted_slot": 1},
                [0.0, 1.0, math.exp(-1 / 4), math.exp(-2 / 4)],
            ),
            ({"first_predicted_slot": 2}, [0.0, 0.0, 1.0, math.exp(-1 / 4)]),
        ],
    )
    def test_dflash_decay_starts_at_first_predicted_slot(self, kwargs, expected):
        pos = torch.arange(8, dtype=torch.float) % 4
        weights = dflash_loss_decay(pos, gamma=4.0, **kwargs)
        assert weights.tolist() == pytest.approx(expected * 2)

    def test_dflash_decay_rejects_late_start_when_sampling_from_anchor(self):
        with pytest.raises(ValueError):
            dflash_loss_decay(
                torch.arange(4.0), 4.0, sample_from_anchor=True, first_predicted_slot=1
            )


class TestResolveFirstPredictedSlot:
    @pytest.mark.parametrize(
        ("sample_from_anchor", "first_predicted_slot", "expected"),
        [(False, None, 1), (True, None, 0), (False, 2, 2), (True, 0, 0)],
    )
    def test_resolves_slot(self, sample_from_anchor, first_predicted_slot, expected):
        assert (
            resolve_first_predicted_slot(
                sample_from_anchor, first_predicted_slot, block_size=4
            )
            == expected
        )

    @pytest.mark.parametrize(
        ("sample_from_anchor", "first_predicted_slot", "block_size"),
        [
            (False, -1, None),
            (False, 0, None),
            (True, 1, None),
            (False, 4, 4),
            (False, 5, 4),
        ],
    )
    def test_rejects_illegal_slot(
        self, sample_from_anchor, first_predicted_slot, block_size
    ):
        with pytest.raises(ValueError):
            resolve_first_predicted_slot(
                sample_from_anchor, first_predicted_slot, block_size=block_size
            )


class TestDualAnchorBlockMetrics:
    _LOSS_MASK = torch.tensor([[0, 0, 1, 1, 0, 0, 1, 1]])

    def test_greedy_metrics_count_from_first_predicted_slot(self):
        correct = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 1]], dtype=torch.bool)
        metrics = compute_greedy_block_metrics(
            correct, self._LOSS_MASK, 4, False, first_predicted_slot=2
        )
        assert {k: v.item() for k, v in metrics.items()} == {
            "full_acc_sum": 3,
            "full_acc_total": 4,
            "eal_sum": (2 + 1) + (0 + 1),
            "eal_total": 2,
            "position_2_acc_sum": 1,
            "position_2_acc_total": 2,
            "position_3_acc_sum": 2,
            "position_3_acc_total": 2,
        }

    def test_analytical_acceptance_counts_from_first_predicted_slot(self):
        probabilities = torch.tensor([[0.9, 0.9, 0.5, 0.5, 0.9, 0.9, 1.0, 0.25]])
        metrics, accept_prefix, draft_mask = compute_analytical_block_acceptance(
            probabilities, self._LOSS_MASK, 4, False, first_predicted_slot=2
        )
        assert accept_prefix.tolist() == [[0.5, 0.25], [1.0, 0.25]]
        assert draft_mask.tolist() == [[1.0, 1.0], [1.0, 1.0]]
        expected_accept_len_sum = (1.0 + 0.5 + 0.25) + (1.0 + 1.0 + 0.25)
        assert metrics["accept_len_sum"].item() == pytest.approx(
            expected_accept_len_sum
        )
        assert metrics["accept_len_total"].item() == 2
        assert metrics["accept_rate_sum"].item() == pytest.approx(2.25)
        assert metrics["accept_rate_total"].item() == 4


class TestBf16GradientPrecision:
    """Guards the float32 softmax in the divergence losses.

    These tests FAIL if the losses take their softmax in the logits' dtype
    (bf16 under training): the gradients come out 8-23% wrong. They PASS with
    the float32 upcast, which brings the error under 0.2%. Removing
    ``dtype=torch.float32`` from any divergence loss turns them red.

    ``ce_loss`` is excluded on purpose -- it is accurate in bf16 either way, so
    a test over it would guard nothing.
    """

    @staticmethod
    def _grad(loss_fn, logits_bf16, targets_bf16, dtype):
        """Gradient from identical bf16 inputs, differing only in compute dtype."""
        logits = logits_bf16.to(dtype).detach().clone().requires_grad_(True)
        loss_fn(logits, targets_bf16.to(dtype)).sum().backward()
        return logits.grad.double()

    @pytest.mark.parametrize(
        "loss_fn",
        [
            kl_div_loss,
            reverse_kl_div_loss,
            js_div_loss,
            tv_loss,
            neg_log_acceptance_loss,
            lk_hybrid_loss,
        ],
    )
    def test_divergence_loss_gradient_accurate_in_bf16(self, loss_fn):
        """The bf16 gradient must stay within 2% of an exact float64 reference.

        Same bf16 logits into both paths, so the only variable is the dtype the
        loss computes in. With a bf16 softmax this asserts at 8-23% error
        (kl_div 8.1, rkl 9.3, jsd 15.1, tv 23.2, nla 23.1, lk_hybrid 23.0);
        with the float32 softmax every loss lands under 0.2%.
        """
        torch.manual_seed(0)
        vocab_size, seq_len = 4096, 8
        # a draft that already agrees closely with the target -- the regime where
        # p ~= q and the bf16 cancellation is worst
        targets = (torch.randn(1, seq_len, vocab_size) * 2).bfloat16()
        logits = (
            targets.float() + torch.randn(1, seq_len, vocab_size) * 0.10
        ).bfloat16()

        exact = self._grad(loss_fn, logits, targets, torch.float64)
        actual = self._grad(loss_fn, logits, targets, torch.bfloat16)

        rel_err = ((actual - exact).norm() / exact.norm()).item()
        assert rel_err < 0.02, f"{loss_fn.__name__} bf16 gradient error {rel_err:.1%}"


def test_analytical_acceptance_ignores_empty_batches_when_normalized():
    probabilities = torch.tensor([[0.5, 0.5]])
    empty, _, _ = compute_analytical_block_acceptance(
        probabilities, torch.zeros_like(probabilities), 2, True
    )
    populated, _, _ = compute_analytical_block_acceptance(
        probabilities, torch.ones_like(probabilities), 2, True
    )

    assert all(value.item() == 0 for value in empty.values())
    pooled = {key: (value + populated[key]).item() for key, value in empty.items()}
    assert normalize_counted_metrics(pooled) == {
        "accept_rate": 0.5,
        "accept_len": 1.75,
    }


@pytest.mark.parametrize("mask", [[True, False, True], [False, False, False]])
def test_masked_loss_reporting_stats(mask):
    logits = torch.tensor([[2.0, 100.0, 6.0]], requires_grad=True)
    mask = torch.tensor([mask])
    positions = torch.arange(3).unsqueeze(0)

    def per_token_loss(logits, targets):
        return logits

    def decay(pos_idx, **kwargs):
        return pos_idx + 1

    result = losses.compound_loss(
        logits, logits, mask, positions, {"test": (per_token_loss, 1.0)}, decay
    )
    expected_sum = 20.0 if mask.any() else 0.0
    assert result.token_count.dtype == torch.int64
    assert result.token_count.item() == mask.sum().item()
    assert result.loss.item() == expected_sum
    result.loss.backward()
    torch.testing.assert_close(logits.grad, (mask * (positions + 1)).float())

    compound = losses.compound_loss(
        logits,
        logits,
        mask,
        positions,
        {"first": (per_token_loss, 0.5), "second": (per_token_loss, 2.0)},
        decay,
    )
    assert compound.token_count.item() == result.token_count.item()
    assert compound.loss.item() == 2.5 * expected_sum
    assert {k: v.item() for k, v in compound.term_loss_sums.items()} == {
        "first_loss": expected_sum,
        "second_loss": expected_sum,
    }


def test_normalize_counted_metrics_only_averages_unpaired_scalars():
    metrics = {"loss_sum": 240.0, "loss_total": 110.0, "scalar": 18.0}
    assert normalize_counted_metrics(metrics, world_size=3, num_batches=2) == {
        "loss": 240.0 / 110.0,
        "scalar": 3.0,
    }
