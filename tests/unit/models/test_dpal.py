"""D-PAL position weights (arXiv 2610.28355): Eq. 6 and its wiring into DFlash."""

from types import SimpleNamespace

import pytest
import torch

from speculators.losses import dpal_loss_decay, eager, resolve_loss_config
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.metrics import compute_metrics

BLOCK = 4
ALPHA = 0.3
# Slot 0 is the anchor; the other rows cover a gap, a short block and an empty one.
MASK = torch.tensor([[0, 1, 1, 1], [0, 1, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0]])


def _eq6_weights(acceptance: torch.Tensor) -> torch.Tensor:
    """Eq. 6 written out: w_t = sum_{k >= t} prod_{i <= k} s_i over valid slots."""
    weights = torch.zeros(MASK.shape)
    for block, row in enumerate(MASK.bool()):
        slots = row.nonzero().flatten().tolist()
        s = [ALPHA + (1 - ALPHA) * float(acceptance[block, j]) for j in slots]
        for t, slot in enumerate(slots):
            weights[block, slot] = sum(
                torch.tensor(s[: k + 1]).prod() for k in range(t, len(s))
            )
    return weights


def test_weights_match_the_paper_and_are_detached():
    torch.manual_seed(0)
    acceptance = torch.rand(MASK.shape, requires_grad=True)
    weights = dpal_loss_decay(
        torch.empty(0),
        loss_mask=MASK.reshape(1, -1),
        block_size=BLOCK,
        dpal_alpha=ALPHA,
        metric_terms={"tv": 1.0 - acceptance.reshape(1, -1)},
    )
    assert not weights.requires_grad
    torch.testing.assert_close(weights.view(MASK.shape), _eq6_weights(acceptance))


def test_losses_match_the_paper():
    """Renyi-1/2 (Eq. 8) and LA against their formulas in probability space."""
    torch.manual_seed(1)
    logits, targets = torch.randn(2, 1, 8, 13)
    q, p = logits.softmax(-1), targets.softmax(-1)
    renyi = -2 * (p * q).sqrt().sum(-1).log()
    la = -torch.minimum(p, q).sum(-1).log()
    torch.testing.assert_close(eager.renyi_half_loss(logits, targets), renyi)
    torch.testing.assert_close(eager.dpal_nla_loss(logits, targets), la)


@pytest.mark.parametrize("spec", ["renyi_half", '{"ce": 0.1, "tv": 0.9}'])
def test_dflash_loss_and_gradient(spec):
    """The overlap weights multiply every term and are constant in backward."""
    torch.manual_seed(2)
    logits = torch.randn(1, MASK.numel(), 13, requires_grad=True)
    targets = torch.randn(1, MASK.numel(), 13)
    config = resolve_loss_config(spec, "eager")

    overlap = torch.minimum(logits.softmax(-1), targets.softmax(-1)).sum(-1)
    weights = _eq6_weights(overlap.detach().view(MASK.shape)).view(1, -1)
    expected = torch.stack(
        [coeff * (weights * fn(logits, targets)).sum() for fn, coeff in config.values()]
    ).sum()
    (expected_grad,) = torch.autograd.grad(expected, logits)

    loss, metrics = compute_metrics(
        logits,
        targets,
        MASK.reshape(1, -1),
        block_size=BLOCK,
        loss_config=config,
        per_position_loss_weight="dpal",
        dpal_alpha=ALPHA,
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], expected_grad)
    assert metrics["loss_total"] == MASK.sum()


def test_reduced_draft_vocabulary_is_rejected():
    with pytest.raises(ValueError, match="full verifier vocabulary"):
        DFlashDraftModel.compute_loss_and_metrics(
            SimpleNamespace(use_draft_vocab=True),  # type: ignore[arg-type]
            logits=None,
            targets=None,
            layout=None,  # type: ignore[arg-type]
            correction=None,
            loss_config=None,
            gamma=4.0,
            per_position_loss_weight="dpal",
            dpace_alpha=0.5,
            dpal_alpha=ALPHA,
        )
