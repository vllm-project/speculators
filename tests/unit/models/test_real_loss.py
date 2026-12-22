"""Unit and integration tests for the REAL (Real Expected Acceptance Length) loss."""

from functools import partial
from typing import Any

import pytest
import torch
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import (
    RealLossFn,
    compound_loss,
    compound_loss_from_hidden,
    compute_real_loss,
    dpace_loss_decay,
    real_loss,
    resolve_loss_config,
)
from speculators.losses.eager import ce_loss as eager_ce_loss
from speculators.losses.eager import tv_loss as eager_tv_loss
from speculators.losses.real import align_block_targets_for_real
from speculators.models.dflash import DFlashDraftModel, DFlashSpeculatorConfig
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.models.lilicorr import LiLiCorrDraftModel, LiLiCorrSpeculatorConfig
from speculators.models.xpress import XPressDraftModel, XPressSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.config.schema import DFlashArgs, LossArgs, TrainConfig


def _make_model(
    spec_type: str, vocab_size: int = 32, draft_vocab_size: int | None = None
):
    recipes: dict[str, tuple[type, type, dict[str, Any], bool]] = {
        "dflash": (DFlashDraftModel, DFlashSpeculatorConfig, {}, False),
        "dspark": (
            DSparkDraftModel,
            DSparkSpeculatorConfig,
            {"markov_rank": 4, "enable_confidence_head": True},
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
    model_cls, cfg_cls, extra, sample_from_anchor = recipes[spec_type]
    cfg = cfg_cls(
        transformer_layer_config=Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        ),
        draft_vocab_size=draft_vocab_size or vocab_size,
        aux_hidden_state_layer_ids=[0, 1],
        block_size=4,
        mask_token_id=0,
        sample_from_anchor=sample_from_anchor,
        speculators_config=SpeculatorsConfig(
            algorithm=spec_type,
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


@pytest.mark.parametrize("use_rb", [True, False])
def test_two_step_exact_unbiasedness_and_gradient(use_rb: bool):
    """Verify paper Eq. 6: E[J_REAL] and E[grad J_REAL] match exact EAL."""
    p1 = torch.tensor([0.5, 0.5], dtype=torch.float64)
    p2 = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float64)
    theta1 = torch.tensor([0.8, -0.3], dtype=torch.float64, requires_grad=True)
    theta2 = torch.tensor(
        [[0.6, -0.4], [-0.5, 0.7]], dtype=torch.float64, requires_grad=True
    )

    q1 = torch.softmax(theta1, dim=-1)
    q2 = torch.softmax(theta2, dim=-1)
    exact_eal = (
        torch.minimum(p1, q1).sum()
        + (torch.minimum(p1, q1) * torch.minimum(p2, q2).sum(dim=-1)).sum()
    )
    exact_g1, exact_g2 = torch.autograd.grad(exact_eal, (theta1, theta2))

    # Enumerate all 4 target trajectories (y1, y2) weighted by p1(y1) * p2(y2 | y1).
    est_val = torch.zeros((), dtype=torch.float64)
    est_g1 = torch.zeros_like(theta1)
    est_g2 = torch.zeros_like(theta2)
    for y1 in (0, 1):
        for y2 in (0, 1):
            prob = p1[y1] * p2[y1, y2]
            t1 = theta1.detach().clone().requires_grad_(True)
            t2 = theta2[y1].detach().clone().requires_grad_(True)
            logits = torch.stack([t1, t2], dim=0).unsqueeze(0)
            targets = torch.stack([p1.log(), p2[y1].log()], dim=0).unsqueeze(0)
            ids = torch.tensor([[y1, y2]], dtype=torch.long)
            out = compute_real_loss(
                logits,
                targets,
                ids,
                torch.ones(1, 2),
                block_size=2,
                sample_from_anchor=True,
                use_rb=use_rb,
                implementation="eager",
            )
            j_hat = 2.0 - out.loss
            g1_y, g2_y = torch.autograd.grad(j_hat, (t1, t2))
            est_val = est_val + prob * j_hat.detach()
            est_g1 = est_g1 + prob * g1_y
            est_g2[y1] = est_g2[y1] + prob * g2_y

    assert torch.allclose(est_val, exact_eal, atol=1e-12)
    assert torch.allclose(est_g1, exact_g1, atol=1e-12)
    assert torch.allclose(est_g2, exact_g2, atol=1e-12)


def test_rao_blackwell_reduces_gradient_variance():
    """RB branch estimator has strictly lower gradient variance than path estimator."""
    p1 = torch.tensor([0.5, 0.5], dtype=torch.float64)
    p2 = torch.tensor([[0.85, 0.15], [0.15, 0.85]], dtype=torch.float64)
    theta1 = torch.tensor([0.4, -0.2], dtype=torch.float64)
    theta2 = torch.tensor([[0.5, -0.3], [-0.4, 0.6]], dtype=torch.float64)

    def grad_variance(use_rb: bool) -> float:
        grads, probs = [], []
        for y1 in (0, 1):
            for y2 in (0, 1):
                t1 = theta1.clone().requires_grad_(True)
                t2 = theta2[y1].clone().requires_grad_(True)
                out = compute_real_loss(
                    torch.stack([t1, t2]).unsqueeze(0),
                    torch.stack([p1.log(), p2[y1].log()]).unsqueeze(0),
                    torch.tensor([[y1, y2]]),
                    torch.ones(1, 2),
                    block_size=2,
                    sample_from_anchor=True,
                    use_rb=use_rb,
                    implementation="eager",
                )
                g1, g2 = torch.autograd.grad(out.loss, (t1, t2))
                full_g = torch.zeros(6, dtype=torch.float64)
                full_g[:2] = g1
                full_g[2 + 2 * y1 : 4 + 2 * y1] = g2
                grads.append(full_g)
                probs.append(float(p1[y1] * p2[y1, y2]))
        g_stack = torch.stack(grads)
        w = torch.tensor(probs, dtype=torch.float64).unsqueeze(-1)
        mean = (w * g_stack).sum(dim=0, keepdim=True)
        return float((w * (g_stack - mean).pow(2)).sum())

    assert grad_variance(True) < grad_variance(False)


@pytest.mark.parametrize("use_rb", [True, False])
@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_compute_real_loss_float64_gradcheck(use_rb: bool, sample_from_anchor: bool):
    """Finite-difference gradcheck through the REAL objective."""
    torch.manual_seed(7)
    block_size = 3
    logits = torch.randn(1, 6, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.randn(1, 6, 5, dtype=torch.float64)
    token_ids = torch.randint(0, 5, (1, 6))
    loss_mask = torch.ones(1, 6, dtype=torch.float64)

    def fn(draft_logits: torch.Tensor) -> torch.Tensor:
        tv_fp64 = (
            1.0
            - torch.minimum(
                torch.softmax(draft_logits, dim=-1),
                torch.softmax(targets, dim=-1),
            ).sum(dim=-1)
            if use_rb
            else None
        )
        return compute_real_loss(
            draft_logits,
            targets,
            token_ids,
            loss_mask,
            block_size=block_size,
            sample_from_anchor=sample_from_anchor,
            use_rb=use_rb,
            tv=tv_fp64,
            implementation="eager",
        ).loss

    assert torch.autograd.gradcheck(fn, (logits,), eps=1e-6, atol=1e-5, fast_mode=False)


@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_identities_truncation_and_ddp_safety(sample_from_anchor: bool):
    torch.manual_seed(11)
    # 1. Single prediction slot (gamma = 1): REAL with RB equals TV loss identically.
    block_size = 1 if sample_from_anchor else 2
    logits = torch.randn(1, 3 * block_size, 8, dtype=torch.float32)
    targets = torch.randn(1, 3 * block_size, 8, dtype=torch.float32)
    ids = torch.randint(0, 8, (1, 3 * block_size))
    mask = torch.ones(1, 3 * block_size)
    if not sample_from_anchor:
        mask[:, ::block_size] = 0.0
    out_g1 = compute_real_loss(
        logits,
        targets,
        ids,
        mask,
        block_size,
        sample_from_anchor=sample_from_anchor,
        use_rb=True,
        implementation="eager",
    )
    assert torch.allclose(
        out_g1.loss, (eager_tv_loss(logits, targets) * mask).sum(), atol=1e-6
    )

    # 2. Perfect draft (logits == targets) yields zero loss under prefix truncation.
    mask_trunc = torch.tensor([[0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]])
    if sample_from_anchor:
        mask_trunc[0, 0] = 1.0
    perfect = torch.randn(1, 8, 8, dtype=torch.float64, requires_grad=True)
    out_perf = compute_real_loss(
        perfect,
        perfect.detach(),
        torch.randint(0, 8, (1, 8)),
        mask_trunc,
        4,
        sample_from_anchor=sample_from_anchor,
        use_rb=True,
        implementation="eager",
    )
    assert torch.allclose(out_perf.loss, torch.zeros_like(out_perf.loss), atol=1e-6)
    assert out_perf.valid_mask[0, 3].item() is False  # truncated after masked slot 2

    # 3. Empty sequence and all-zero mask keep backward graph connected (DDP-safe).
    for seq_len in (0, 8):
        lg = torch.randn(1, seq_len, 8, requires_grad=True)
        out_empty = compute_real_loss(
            lg,
            torch.randn(1, seq_len, 8),
            torch.zeros(1, seq_len, dtype=torch.long),
            torch.zeros(1, seq_len),
            4,
            sample_from_anchor=sample_from_anchor,
            use_rb=True,
            implementation="eager",
        )
        assert out_empty.loss.item() == 0.0
        assert out_empty.valid_blocks.item() == 0
        out_empty.loss.backward()
        assert lg.grad is not None
        assert torch.all(lg.grad == 0)


def test_align_block_targets_for_real_and_doc_boundaries():
    input_ids = torch.arange(10, 22).unsqueeze(0)
    seq_mask = torch.ones(1, 12)
    doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    anchors = torch.tensor([1, 4])
    positions = torch.tensor([1, 2, 3, 4, 4, 5, 6, 7])

    # DFlash (sample_from_anchor=False): slot 0 masked, doc boundary at pos 3 truncated.
    mask_df, ids_df = align_block_targets_for_real(
        anchors,
        positions,
        torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]]),
        input_ids,
        seq_mask,
        doc_ids,
        block_size=4,
        sample_from_anchor=False,
    )
    assert ids_df.tolist() == [[11, 12, 13, 14, 14, 15, 16, 17]]
    assert mask_df.tolist() == [[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]

    # DSpark (sample_from_anchor=True): predicts p+1..p+4; doc boundary truncates.
    mask_ds, ids_ds = align_block_targets_for_real(
        anchors,
        positions,
        torch.ones(1, 8),
        input_ids,
        seq_mask,
        doc_ids,
        block_size=4,
        sample_from_anchor=True,
    )
    assert ids_ds.tolist() == [[12, 13, 14, 15, 15, 16, 17, 18]]
    assert mask_ds.tolist() == [[1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]]


def test_compound_loss_mixed_ce_real_and_dpace():
    torch.manual_seed(17)
    block_size = 4
    logits = torch.randn(1, 8, 12, dtype=torch.float64, requires_grad=True)
    targets = torch.randn(1, 8, 12, dtype=torch.float64)
    token_ids = torch.randint(0, 12, (1, 8))
    loss_mask = torch.tensor([[0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    pos_idx = (torch.arange(8) % block_size).unsqueeze(0)

    metrics_out: dict[str, torch.Tensor] = {}
    cfg = resolve_loss_config('{"ce": 0.1, "real": 0.9}', "eager", real_rb=True)
    real_fn, w = cfg["real"]
    assert isinstance(real_fn, RealLossFn)
    cfg["real"] = (
        real_fn.bind(
            token_ids,
            block_size=block_size,
            sample_from_anchor=False,
            metrics_out=metrics_out,
        ),
        w,
    )
    decay_fn = partial(
        dpace_loss_decay, loss_mask=loss_mask, block_size=block_size, dpace_alpha=0.5
    )
    out = compound_loss(logits, targets, loss_mask, pos_idx, cfg, decay_fn=decay_fn)

    ce_el = eager_ce_loss(logits.detach(), targets) * loss_mask
    dpace_w = dpace_loss_decay(
        pos_idx.to(ce_el.dtype),
        loss_mask=loss_mask,
        block_size=block_size,
        dpace_alpha=0.5,
        elementwise_loss=ce_el,
    )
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
    assert torch.allclose(
        out.loss, 0.1 * (ce_el * dpace_w).sum() + 0.9 * ref_real, atol=1e-12
    )
    assert set(out.term_loss_sums) == {"ce_loss", "real_loss"}
    assert "real_accept_len_sum" in metrics_out
    assert metrics_out["real_accept_len_total"].item() == 2
    out.loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("loss_spec", ['{"ce": 0.1, "real": 0.9}', "real"])
@pytest.mark.parametrize("use_rb", [True, False])
@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_cuda_fused_and_compile_gradient_parity(
    loss_spec: str, use_rb: bool, sample_from_anchor: bool
):
    """Single-pass Triton log_ratio+TV and fullgraph compile match eager on CUDA."""
    torch.manual_seed(29)
    device = torch.device("cuda")
    block_size = 4
    logits_base = torch.randn(1, 16, 64, device=device, dtype=torch.float32)
    targets = torch.randn(1, 16, 64, device=device, dtype=torch.float32)
    token_ids = torch.randint(0, 64, (1, 16), device=device)
    loss_mask = torch.ones(1, 16, device=device)
    if not sample_from_anchor:
        loss_mask[:, ::block_size] = 0.0
    pos_idx = (torch.arange(16, device=device) % block_size).unsqueeze(0)
    decay_fn = (
        partial(
            dpace_loss_decay,
            loss_mask=loss_mask,
            block_size=block_size,
            dpace_alpha=0.5,
        )
        if "ce" in loss_spec
        else None
    )

    def run(impl: str, compile_fn: bool) -> tuple[torch.Tensor, torch.Tensor]:
        lg = logits_base.clone().requires_grad_(True)
        cfg = resolve_loss_config(loss_spec, impl, real_rb=use_rb)
        rfn, rw = cfg["real"]
        assert isinstance(rfn, RealLossFn)
        cfg["real"] = (
            rfn.bind(
                token_ids, block_size=block_size, sample_from_anchor=sample_from_anchor
            ),
            rw,
        )

        def step(x: torch.Tensor) -> torch.Tensor:
            return compound_loss(
                x,
                targets,
                loss_mask,
                pos_idx,
                cfg,
                decay_fn=decay_fn,
                metric_terms=("tv",),
                with_ids=True,
            ).loss

        loss = torch.compile(step, fullgraph=True)(lg) if compile_fn else step(lg)
        loss.backward()
        assert lg.grad is not None
        return loss.detach(), lg.grad.detach()

    loss_eager, grad_eager = run("eager", False)
    loss_fused, grad_fused = run("fused", False)
    loss_comp, grad_comp = run("fused", True)

    assert torch.allclose(loss_fused, loss_eager, rtol=1e-4, atol=1e-4)
    assert torch.allclose(grad_fused, grad_eager, rtol=1e-3, atol=1e-4)
    assert torch.allclose(loss_comp, loss_fused, rtol=1e-5, atol=1e-5)
    assert torch.allclose(grad_comp, grad_fused, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_standalone_fused_and_empty_sequence():
    """Standalone compute_real_loss(fused) matches eager and handles T=0 on CUDA."""
    torch.manual_seed(31)
    device = torch.device("cuda")
    for block_size in (1, 4):
        lg_e = torch.randn(1, 2 * block_size, 64, device=device, requires_grad=True)
        lg_f = lg_e.detach().clone().requires_grad_(True)
        tgt = torch.randn_like(lg_e)
        ids = torch.randint(0, 64, (1, 2 * block_size), device=device)
        mask = torch.ones(1, 2 * block_size, device=device)
        out_e = compute_real_loss(
            lg_e,
            tgt,
            ids,
            mask,
            block_size,
            sample_from_anchor=True,
            implementation="eager",
        )
        out_f = compute_real_loss(
            lg_f,
            tgt,
            ids,
            mask,
            block_size,
            sample_from_anchor=True,
            implementation="fused",
        )
        out_e.loss.backward()
        out_f.loss.backward()
        assert torch.allclose(out_f.loss, out_e.loss, rtol=1e-4, atol=1e-4)
        assert lg_e.grad is not None
        assert lg_f.grad is not None
        assert torch.allclose(lg_f.grad, lg_e.grad, rtol=1e-3, atol=1e-4)

    empty = torch.randn(1, 0, 64, device=device, requires_grad=True)
    out_empty = compute_real_loss(
        empty,
        torch.randn_like(empty),
        torch.zeros(1, 0, device=device, dtype=torch.long),
        torch.zeros(1, 0, device=device),
        4,
        implementation="fused",
    )
    out_empty.loss.backward()
    assert out_empty.loss.item() == 0.0
    assert empty.grad is not None
    assert empty.grad.shape == empty.shape


@pytest.mark.parametrize(
    "spec_type", ["dflash", "dspark", "dflash2", "xpress", "lilicorr"]
)
@pytest.mark.parametrize("real_rb", [True, False])
def test_dflash_family_models_with_real(spec_type: str, real_rb: bool):
    torch.manual_seed(3)
    model = _make_model(spec_type)
    train_kwargs, _ = model.get_trainer_kwargs(
        loss_fn='{"ce": 0.1, "real": 0.9}',
        loss_implementation="eager",
        real_rb=real_rb,
        max_anchors=3,
    )
    _, loss, metrics = model(
        hidden_states=torch.randn(1, 20, 32),
        input_ids=torch.randint(0, 32, (1, 20)),
        loss_mask=torch.ones(1, 20),
        verifier_last_hidden_states=torch.randn(1, 20, 16),
        document_ids=torch.zeros(1, 20, dtype=torch.long),
        **train_kwargs,
    )
    assert torch.isfinite(loss)
    assert "real_loss_sum" in metrics
    assert "real_accept_len_sum" in metrics
    assert "real_accept_len_total" in metrics
    loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_validation_and_schema_rules():
    # Direct sentinel / unbound compound_loss / fused_linear / draft vocab rejections.
    with pytest.raises(NotImplementedError, match="DFlash-family"):
        real_loss(torch.randn(1, 4, 8), torch.randn(1, 4, 8))
    with pytest.raises(ValueError, match="DFlash-family"):
        compound_loss(
            torch.randn(1, 4, 8),
            torch.randn(1, 4, 8),
            torch.ones(1, 4),
            torch.arange(4).unsqueeze(0),
            resolve_loss_config("real", "eager"),
        )
    with pytest.raises(ValueError, match="fused_linear"):
        compound_loss_from_hidden(
            torch.randn(1, 4, 8),
            torch.randn(8, 8),
            torch.randn(1, 4, 8),
            torch.ones(1, 4),
            torch.arange(4).unsqueeze(0),
            resolve_loss_config("real", "fused"),
        )
    reduced = _make_model("dflash", vocab_size=32, draft_vocab_size=16)
    with pytest.raises(ValueError, match="full verifier vocabulary"):
        reduced(
            hidden_states=torch.randn(1, 16, 32),
            input_ids=torch.randint(0, 32, (1, 16)),
            loss_mask=torch.ones(1, 16),
            verifier_last_hidden_states=torch.randn(1, 16, 16),
            document_ids=torch.zeros(1, 16, dtype=torch.long),
            max_anchors=2,
            loss_config=resolve_loss_config("real", "eager"),
        )

    # Schema & CLI: --real-rb defaults True; D-PACE allowed with ce+real.
    cfg_ce_real = TrainConfig(
        speculator_type="dflash", loss=LossArgs(loss_fn='{"ce": 0.1, "real": 0.9}')
    )
    assert cfg_ce_real.loss.real_rb is True
    assert cfg_ce_real.dflash.per_position_loss_weight == "dpace"
    assert TrainConfig.from_flat(cfg_ce_real.flatten()) == cfg_ce_real

    cfg_no_rb = TrainConfig.resolve(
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
    assert cfg_no_rb.loss.real_rb is False

    for bad_loss in ("real", '{"kl_div": 0.1, "real": 0.9}'):
        with pytest.raises(ValueError, match="dpace requires --loss-fn=ce"):
            TrainConfig(
                speculator_type="dflash",
                loss=LossArgs(loss_fn=bad_loss),
                dflash=DFlashArgs(per_position_loss_weight="dpace"),
            )
    for bad_spec in ("eagle3", "peagle", "mtp"):
        with pytest.raises(ValueError, match="DFlash-family"):
            TrainConfig(speculator_type=bad_spec, loss=LossArgs(loss_fn="real"))
    with pytest.raises(ValueError, match="fused_linear"):
        TrainConfig(
            speculator_type="dflash",
            loss=LossArgs(loss_fn="real", loss_implementation="fused_linear"),
        )


def test_fused_log_ratio_contract_guards():
    fused = pytest.importorskip("speculators.losses.fused")
    fused_linear = pytest.importorskip("speculators.losses.fused_linear")
    assert "log_ratio" in fused.TERM_SLOTS
    assert "log_ratio" in fused.TERM_BITS
    assert "log_ratio" in fused.LOSS_TERMS
    logits = torch.randn(1, 4, 8)
    targets = torch.randn(1, 4, 8)
    with pytest.raises(ValueError, match="requires token_ids"):
        fused.fused_terms(logits, targets, ("log_ratio",))
    with pytest.raises(ValueError, match="requires token_ids"):
        fused.fused_compound(logits, targets, ("log_ratio",))
    with pytest.raises(ValueError, match="requires token_ids"):
        fused.fused_compound(logits, targets, ("ce",), metric_terms=("log_ratio",))
    with pytest.raises(ValueError, match="requires token_ids"):
        fused._FusedLoss.apply(
            logits,
            targets,
            fused.TERM_BITS["log_ratio"],
            fused.TERM_BITS["log_ratio"],
            None,
        )
    with pytest.raises(ValueError, match="token_ids must match"):
        fused.fused_compound(
            logits,
            targets,
            ("ce", "log_ratio"),
            token_ids=torch.zeros(1, 3, dtype=torch.long),
        )
    with pytest.raises(ValueError, match="log_ratio"):
        fused_linear.fused_linear_compound(
            torch.randn(1, 4, 4),
            torch.randn(8, 4),
            targets,
            ("log_ratio",),
        )
    with pytest.raises(ValueError, match="log_ratio"):
        fused_linear.fused_linear_compound(
            torch.randn(1, 4, 4),
            torch.randn(8, 4),
            targets,
            ("ce",),
            metric_terms=("log_ratio",),
        )
