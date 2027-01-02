"""LongSpark training, reference checkpoint and kernel parity tests."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from speculators import LongSparkConfig, LongSparkDraftModel, SpeculatorModel
from speculators.models.longspark.capture import capture_target_features
from speculators.models.longspark.context import (
    GlobalMemory,
    TargetContext,
    _grouped_attention_single_layer,
)
from speculators.models.longspark.kernels import recent_window_attention
from speculators.models.longspark.sampling import has_trainable_block, sample_anchors
from speculators.models.longspark.training import (
    FrozenFinalNorm,
    LongSparkTrainingModel,
    objective,
)
from speculators.train import longspark
from speculators.train.cli import main
from speculators.train.config import TrainConfig
from tests.conftest import requires_multi_gpu


def tiny_model():
    config = LongSparkConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=48,
        target_layer_ids=[0, 2],
        mask_token_id=47,
        markov_rank=4,
        gradient_checkpointing=False,
    )
    return LongSparkTrainingModel(
        LongSparkDraftModel(config),
        nn.Embedding(48, 16),
        nn.Linear(16, 48, bias=False),
        FrozenFinalNorm(torch.ones(16), 1e-6),
        num_anchors=3,
        ce_weight=0.1,
        l1_weight=0.9,
        gamma=4.0,
    )


def test_config():
    config = LongSparkConfig()
    assert (
        config.block_size,
        config.global_memory_slots,
        config.recent_kv_window,
        config.markov_rank,
        config.gradient_checkpointing,
    ) == (7, 16, 256, 256, False)
    for bad in (
        {"block_size": 0},
        {"target_layer_ids": [0] * 5},
        {"markov_rank": -1},
        {"num_key_value_heads": 3},
    ):
        with pytest.raises(ValueError):
            LongSparkConfig(**bad)


@pytest.mark.parametrize("checkpointing", [True, False])
def test_capture_train_and_reload(tmp_path, checkpointing):
    config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_hidden_layers=5,
        vocab_size=48,
    )
    target = Qwen3ForCausalLM(config).eval().requires_grad_(False)
    ids = torch.randint(0, 48, (2, 17))
    layers = list(range(5))
    features = capture_target_features(target, ids, layers)
    reference = target.model(ids, output_hidden_states=True, use_cache=True)
    torch.testing.assert_close(
        features["hidden_states"], torch.cat(reference.hidden_states[1:], -1)
    )
    torch.testing.assert_close(
        features["target_last_hidden_states"], reference.last_hidden_state
    )
    for i, cache in enumerate(reference.past_key_values.layers):
        torch.testing.assert_close(
            features["target_keys"][:, :, i], cache.keys.transpose(1, 2)
        )
        torch.testing.assert_close(
            features["target_values"][:, :, i], cache.values.transpose(1, 2)
        )
    draft = LongSparkDraftModel.from_training_args(
        config,
        target_layer_ids=layers,
        mask_token_id=47,
        markov_rank=4,
        gradient_checkpointing=checkpointing,
    )
    assert (
        SpeculatorModel.registered_model_class_from_config(draft.config)
        is LongSparkDraftModel
    )
    opts, _ = draft.get_trainer_kwargs(max_anchors=3)
    model = LongSparkTrainingModel(
        draft, target.model.embed_tokens, target.lm_head, target.model.norm, **opts
    )
    optimizer = torch.optim.AdamW(draft.parameters())
    before = draft.global_memory.queries.detach().clone()
    num, den, _ = model(ids, torch.ones_like(ids), **features)
    (num / den).backward()
    for name, p in draft.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    assert all(p.grad is None for p in target.parameters())
    optimizer.step()
    assert not torch.equal(before, draft.global_memory.queries)
    draft.save_pretrained(tmp_path)
    restored = SpeculatorModel.from_pretrained(tmp_path)
    torch.testing.assert_close(restored.state_dict(), draft.state_dict())


def test_multiple_sources_duplicate_and_non_prefix():
    memory = GlobalMemory(num_layers=1, num_heads=2, num_slots=3, head_dim=4)
    keys, values = torch.randn(2, 2, 1, 1, 6, 4)
    sources = torch.tensor([1, 0, 1])
    masks = torch.tensor(
        [[1, 0, 1, 0, 1, 1], [1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 1, 1]], dtype=torch.bool
    )
    ctx = TargetContext(
        global_memory=memory,
        keys=keys,
        values=values,
        prefix_mask=masks,
        source_indices=sources,
        window=2,
    )
    expected = memory.read(
        query=ctx.global_queries,
        keys=keys[sources],
        values=values[sources],
        prefix_mask=masks,
    ).output()
    torch.testing.assert_close(ctx.memory.output(), expected)
    torch.testing.assert_close(expected[0], expected[2])
    query = torch.randn(3, 2, 2, 4)
    k, v = torch.randn(2, 3, 1, 2, 4)
    actual = ctx.attend(
        layer_index=0,
        query=query,
        block_keys=k,
        block_values=v,
        block_attention_mask=torch.ones(3, 2, 2, dtype=torch.bool),
    )
    for row, src in enumerate(sources):
        recent = masks[row].nonzero().flatten()[-2:]
        full_k = torch.cat(
            [
                ctx.global_queries[row, 0],
                keys[src, 0, :, recent].expand(2, -1, -1),
                k[row].expand(2, -1, -1),
            ],
            1,
        )
        full_v = torch.cat(
            [
                expected[row, 0],
                values[src, 0, :, recent].expand(2, -1, -1),
                v[row].expand(2, -1, -1),
            ],
            1,
        )
        torch.testing.assert_close(
            actual[row],
            torch.nn.functional.scaled_dot_product_attention(
                query[row], full_k, full_v
            ),
        )


class TestLongSpark:
    def test_anchor_offsets_and_reproducible_random_draws(self):
        ids = torch.arange(30)[None, :]
        mask = torch.zeros_like(ids)
        mask[:, 8:21] = 1
        a, b = [
            sample_anchors(
                ids,
                mask,
                block_size=7,
                num_anchors=4,
                generator=torch.Generator().manual_seed(9),
            )
            for _ in range(2)
        ]
        assert torch.equal(a.positions, b.positions)
        assert a.positions.unique().numel() == 4
        assert torch.all(a.positions >= 7)
        assert torch.all(a.positions <= 13)
        assert torch.equal(a.current_tokens, a.positions)
        assert torch.equal(a.labels, a.positions[:, None] + torch.arange(1, 8)[None, :])
        assert has_trainable_block(mask, 7)
        assert not has_trainable_block(torch.tensor([1] * 8), 7)

    def test_objective_uses_full_vocab_l1_and_hard_regen_labels(self):
        draft = torch.randn(2, 7, 13, requires_grad=True)
        teacher = torch.randn_like(draft)
        labels = torch.randint(0, 13, (2, 7))
        numerator, denominator, _ = objective(
            draft, teacher, labels, ce_weight=0.1, l1_weight=0.9, gamma=4.0
        )
        ce = torch.nn.functional.cross_entropy(
            draft.flatten(0, 1), labels.flatten(), reduction="none"
        ).reshape(2, 7)
        l1 = (draft.softmax(-1) - teacher.softmax(-1)).abs().sum(-1)
        weights = torch.exp(-torch.arange(7) / 4)[None, :].expand(2, -1)
        torch.testing.assert_close(numerator, ((0.1 * ce + 0.9 * l1) * weights).sum())
        torch.testing.assert_close(denominator, weights.sum())
        (numerator / denominator).backward()
        assert draft.grad is not None
        assert torch.isfinite(draft.grad).all()
        # Without loss_decay_gamma, positions are weighted uniformly.
        numerator, denominator, _ = objective(
            draft, teacher, labels, ce_weight=0.1, l1_weight=0.9, gamma=None
        )
        torch.testing.assert_close(numerator, (0.1 * ce + 0.9 * l1).sum())
        torch.testing.assert_close(denominator, torch.tensor(14.0))

    @pytest.mark.parametrize("gamma", [2.0, 4.0])
    def test_equal_scalar_losses_do_not_hide_missing_position_decay(self, gamma):
        # Identical per-position examples have identical scalar means under
        # uniform and decayed weights. Their gradients must still differ.
        torch.manual_seed(17)
        draft = torch.randn(2, 1, 13).repeat(1, 7, 1).requires_grad_()
        teacher = torch.randn(2, 1, 13).repeat(1, 7, 1)
        labels = torch.randint(0, 13, (2, 1)).repeat(1, 7)
        numerator, denominator, _ = objective(
            draft, teacher, labels, ce_weight=0.1, l1_weight=0.9, gamma=gamma
        )
        grad = torch.autograd.grad(numerator / denominator, draft)[0]
        relative = grad.abs().sum(dim=(0, 2))
        relative = relative / relative[0]
        expected = torch.exp(-torch.arange(7).float() / gamma)
        torch.testing.assert_close(relative, expected)
        assert not torch.allclose(relative, torch.ones(7))

    def test_reference_checkpoint_names_load_into_the_draft(self):
        draft = tiny_model().draft_model
        legacy = {
            "global_memory.queries": (
                "global16_raw256_reference.global_query_generator.learned_query"
            ),
            "state_encoder.": "draft_state_encoder.",
            "block_input.": "parallel_shifted_input.",
            "layers.": "parallel_qwen_layers.",
            "markov_head.": "parallel_markov_head.",
        }
        state = {}
        for key, value in draft.state_dict().items():
            for current, old in legacy.items():
                if key.startswith(current):
                    key = old + key[len(current) :]
                    break
            state[key] = value.clone() + 1
        restored = tiny_model().draft_model
        restored.load_state_dict(state, strict=True)
        for key, value in draft.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value + 1)

    def test_checkpointed_loss_reduces_partial_final_chunk(self):
        torch.manual_seed(3)
        model = tiny_model()
        states = torch.randn(131, 7, 16, requires_grad=True)
        teacher = torch.randn_like(states)
        previous = torch.randint(0, 48, (131, 7))
        labels = torch.randint(0, 48, (131, 7))
        actual = model.chunked_loss(states, previous, teacher, labels)
        logits = model.draft_model.project_logits(
            states,
            target_final_norm=model.final_norm,
            target_lm_head=model.lm_head,
            previous_token_ids=previous,
        )
        expected = objective(
            logits,
            model.lm_head(teacher),
            labels,
            ce_weight=model.ce_weight,
            l1_weight=model.l1_weight,
            gamma=model.gamma,
        )
        torch.testing.assert_close(actual, expected)
        inputs = (states, model.draft_model.markov_head.markov_w2.weight)
        torch.testing.assert_close(
            torch.autograd.grad(actual[0] / actual[1], inputs),
            torch.autograd.grad(expected[0] / expected[1], inputs),
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cuda_global_prefix_scan_matches_general_read(self):

        device = torch.device("cuda")
        torch.manual_seed(0)
        sources, layers, kv_heads, q_heads, length, dim, slots = (
            2,
            2,
            2,
            4,
            140,
            128,
            16,
        )
        keys = torch.randn(sources, layers, kv_heads, length, dim, device=device)
        values = torch.randn(sources, layers, kv_heads, length, dim, device=device)
        lengths = torch.tensor([1, 33, 137, 33, 64, 140], device=device)
        source_indices = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
        lengths = lengths.repeat(3)
        source_indices = source_indices.repeat(3)
        prefix_mask = torch.arange(length, device=device)[None, :] < lengths[:, None]
        upstream = torch.randn(
            lengths.numel(), layers, q_heads, slots, dim, device=device
        )

        gm_opt = GlobalMemory(
            num_layers=layers, num_heads=q_heads, num_slots=slots, head_dim=dim
        ).to(device)
        gm_ref = GlobalMemory(
            num_layers=layers, num_heads=q_heads, num_slots=slots, head_dim=dim
        ).to(device)
        gm_ref.load_state_dict(gm_opt.state_dict())

        with patch.object(
            TargetContext, "_general_read", side_effect=AssertionError("scan bypassed")
        ):
            ctx_opt = TargetContext(
                global_memory=gm_opt,
                keys=keys,
                values=values,
                prefix_mask=prefix_mask,
                source_indices=source_indices,
                window=32,
            )
        out_opt = ctx_opt.memory.output()
        (out_opt * upstream).sum().backward()

        with patch.object(TargetContext, "_shared_prefix", return_value=None):
            ctx_ref = TargetContext(
                global_memory=gm_ref,
                keys=keys,
                values=values,
                prefix_mask=prefix_mask,
                source_indices=source_indices,
                window=32,
            )
        out_ref = ctx_ref.memory.output()
        (out_ref * upstream).sum().backward()

        torch.testing.assert_close(out_opt, out_ref, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(
            gm_opt.queries.grad, gm_ref.queries.grad, atol=5e-5, rtol=1e-4
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cuda_tiled_recent_window_matches_dense_reference(self):

        device = torch.device("cuda")
        torch.manual_seed(1)
        anchors, q_heads, kv_heads, rows, dim, length, window = (
            6,
            8,
            2,
            7,
            128,
            300,
            256,
        )
        query = torch.randn(
            anchors, q_heads, rows, dim, device=device, dtype=torch.bfloat16
        )
        query_ref = query.clone().detach().requires_grad_(True)
        query_opt = query.clone().detach().requires_grad_(True)
        keys = torch.randn(
            2, kv_heads, length, dim, device=device, dtype=torch.bfloat16
        )
        values = torch.randn(
            2, kv_heads, length, dim, device=device, dtype=torch.bfloat16
        )
        source_indices = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
        prefix_lengths = torch.tensor([1, 17, 255, 256, 257, 300], device=device)

        out_opt, lse_opt = recent_window_attention(
            query=query_opt,
            keys=keys,
            values=values,
            source_indices=source_indices,
            prefix_lengths=prefix_lengths,
            window=window,
            scale=dim**-0.5,
        )
        pos = torch.arange(length, device=device)[None, :]
        win_mask = (pos < prefix_lengths[:, None]) & (
            pos >= (prefix_lengths - window).clamp_min(0)[:, None]
        )
        out_ref, lse_ref = _grouped_attention_single_layer(
            query=query_ref,
            keys=keys[source_indices],
            values=values[source_indices],
            attention_mask=win_mask[:, None, :].expand(-1, rows, -1),
        ).normalized()

        grad_out = torch.randn_like(out_opt)
        grad_lse = torch.randn_like(lse_opt)
        ((out_opt * grad_out).sum() + (lse_opt * grad_lse).sum()).backward()
        ((out_ref * grad_out).sum() + (lse_ref * grad_lse).sum()).backward()

        torch.testing.assert_close(out_opt, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse_opt, lse_ref, atol=2e-2, rtol=2e-2)
        assert query_opt.grad is not None
        assert query_ref.grad is not None
        cos = torch.nn.functional.cosine_similarity(
            query_opt.grad.float().flatten(),
            query_ref.grad.float().flatten(),
            dim=0,
        )
        assert cos.item() > 0.999

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cuda_chunked_fused_ce_l1_matches_eager_objective(self):

        device = torch.device("cuda")
        torch.manual_seed(2)
        model_opt = tiny_model().to(device=device, dtype=torch.bfloat16)
        model_ref = tiny_model().to(device=device, dtype=torch.bfloat16)
        model_ref.load_state_dict(model_opt.state_dict())
        anchors = 131
        block_size = model_opt.draft_model.config.block_size
        hidden = model_opt.draft_model.config.hidden_size
        vocab = model_opt.draft_model.config.vocab_size

        states = torch.randn(
            anchors, block_size, hidden, device=device, dtype=torch.bfloat16
        )
        states_opt = states.clone().detach().requires_grad_(True)
        states_ref = states.clone().detach().requires_grad_(True)
        teacher_hidden = torch.randn(
            anchors, block_size, hidden, device=device, dtype=torch.bfloat16
        )
        previous = torch.randint(0, vocab, (anchors, block_size), device=device)
        labels = torch.randint(0, vocab, (anchors, block_size), device=device)

        with patch(
            "speculators.models.longspark.training.objective",
            side_effect=AssertionError("fused loss bypassed"),
        ):
            num_opt, den_opt, ratios_opt = model_opt.chunked_loss(
                states_opt, previous, teacher_hidden, labels
            )
        (num_opt / den_opt).backward()

        draft_logits = model_ref.draft_model.project_logits(
            states_ref,
            target_final_norm=model_ref.final_norm,
            target_lm_head=model_ref.lm_head,
            previous_token_ids=previous,
        )
        teacher_logits = torch.nn.functional.linear(
            teacher_hidden, model_ref.lm_head.weight
        ).float()
        num_ref, den_ref, ratios_ref = objective(
            draft_logits,
            teacher_logits,
            labels,
            ce_weight=0.1,
            l1_weight=0.9,
            gamma=4.0,
        )
        (num_ref / den_ref).backward()

        torch.testing.assert_close(num_opt, num_ref, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(den_opt, den_ref)
        torch.testing.assert_close(
            ratios_opt["hard_ce"][0], ratios_ref["hard_ce"][0], atol=1e-3, rtol=1e-4
        )
        torch.testing.assert_close(
            ratios_opt["probability_l1"][0],
            ratios_ref["probability_l1"][0],
            atol=1e-3,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            states_opt.grad, states_ref.grad, atol=1e-3, rtol=1e-2
        )

        for name in ("markov_w1", "markov_w2"):
            opt = getattr(model_opt.draft_model.markov_head, name)
            ref = getattr(model_ref.draft_model.markov_head, name)
            torch.testing.assert_close(
                opt.weight.grad, ref.weight.grad, atol=1e-3, rtol=1e-2
            )


def test_prefix_scan_range_guard():
    memory = GlobalMemory(num_layers=1, num_heads=1, num_slots=1, head_dim=4)
    with torch.no_grad():
        memory.queries.fill_(1)
    keys = (
        torch.tensor([1000.0, -1000.0]).reshape(1, 1, 1, 2, 1).expand(-1, -1, -1, -1, 4)
    )
    values = torch.randn_like(keys)
    ctx = TargetContext(
        global_memory=memory,
        keys=keys,
        values=values,
        prefix_mask=torch.ones(1, 2, dtype=torch.bool),
        source_indices=torch.tensor([0]),
        window=1,
    )
    assert ctx._shared_prefix() is None
    torch.testing.assert_close(ctx.memory.output(), values[:, :, :, :1])


def test_recent_cpu_matches_dense_gradient():
    q = torch.randn(3, 4, 2, 8, requires_grad=True)
    k, v = torch.randn(2, 2, 2, 9, 8)
    sources = torch.tensor([1, 0, 1])
    lengths = torch.tensor([7, 1, 7])
    result = recent_window_attention(
        query=q,
        keys=k,
        values=v,
        source_indices=sources,
        prefix_lengths=lengths,
        window=3,
    )
    distance = lengths[:, None] - torch.arange(9)
    mask = (distance > 0) & (distance <= 3)
    expected = _grouped_attention_single_layer(
        query=q,
        keys=k[sources],
        values=v[sources],
        attention_mask=mask[:, None].expand(-1, 2, -1),
    ).normalized()
    torch.testing.assert_close(result, expected)
    upstream = tuple(torch.randn_like(x) for x in result)
    torch.testing.assert_close(
        torch.autograd.grad(result, q, upstream),
        torch.autograd.grad(expected, q, upstream),
    )


def test_document_shards(tmp_path, monkeypatch):
    """Filter before sharding and drop the unmatched final document."""
    path = tmp_path / "train.jsonl"
    with path.open("w") as stream:
        for i in range(6):
            row = {"input_ids": [i] * 9, "loss_mask": [int(i != 1)] * 9}
            stream.write(json.dumps(row) + "\n")

    data = SimpleNamespace(data_path=path, total_seq_len=9)
    draft = SimpleNamespace(block_size=7, target_layer_ids=[0])
    target = SimpleNamespace(device="cpu")
    monkeypatch.setattr(longspark, "get_dp_size", lambda: 2)
    monkeypatch.setattr(longspark, "capture_target_features", lambda *_: {})
    for rank, expected in enumerate(([0, 3], [2, 4])):
        monkeypatch.setattr(longspark, "get_dp_rank", lambda r=rank: r)
        docs = longspark._Documents(SimpleNamespace(data=data), draft, target)
        assert len(docs) == len(expected)
        assert [doc["input_ids"][0, 0].item() for doc in docs] == expected


@pytest.fixture
def online_config(tmp_path):
    """Run the shipped recipe against a tiny local verifier."""
    recipe = (
        Path(__file__).resolve().parents[3] / "examples/train/longspark_qwen3_8b.yaml"
    )
    target_path = tmp_path / "target"
    output = tmp_path / "output"
    data = tmp_path / "train.jsonl"
    data.write_text(
        json.dumps({"input_ids": list(range(17)), "loss_mask": [1] * 17}) + "\n"
    )
    target = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            num_hidden_layers=5,
            vocab_size=48,
        )
    )
    target.save_pretrained(target_path)
    return TrainConfig.resolve(
        [
            "--config",
            str(recipe),
            "--verifier-name-or-path",
            str(target_path),
            "--target-layer-ids",
            "0",
            "1",
            "2",
            "3",
            "4",
            "--mask-token-id",
            "47",
            "--data-path",
            str(data),
            "--save-path",
            str(output),
            "--scheduler-type",
            "cosine",
            "--scheduler-total-steps",
            "2",
            "--hidden-states-dtype",
            "float32",
        ]
    )


def test_online_training_cli(online_config):
    """The shipped recipe should work without hidden-state files or a server."""
    cfg = online_config
    output = Path(cfg.trainer.save_path)
    options, _ = LongSparkDraftModel.get_trainer_kwargs(**cfg.flatten())
    assert options["ce_weight"] == 0.1
    assert options["l1_weight"] == 0.9
    assert options["gamma"] == 4.0
    main(cfg)
    assert (
        json.loads((output / "0/training_state.json").read_text())["global_step"] == 1
    )
    assert (output / "0/optimizer_state_dict.pt").is_file()
    for name in (
        "run.yaml",
        "train_command.txt",
        "speculators.patch",
        "model.safetensors",
    ):
        assert (output / name).is_file()
    draft = SpeculatorModel.from_pretrained(output)
    assert isinstance(draft, LongSparkDraftModel)
    assert all(torch.isfinite(p).all() for p in draft.parameters())

    # Resume through Trainer, including its scheduler and optimizer state.
    resumed = TrainConfig.resolve([*cfg.argv[1:], "--epochs", "2", "--max-steps", "2"])
    main(resumed)
    assert (
        json.loads((output / "1/training_state.json").read_text())["global_step"] == 2
    )
    assert (output / "1/scheduler_state_dict.pt").is_file()


@requires_multi_gpu
def test_online_training_ddp(online_config):
    """Five documents should produce two synchronized updates and one export."""
    data = Path(online_config.data.data_path)
    data.write_text(data.read_text() * 5)
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "speculators.train",
            *online_config.argv[1:],
        ],
        check=True,
        timeout=180,
    )
    output = Path(online_config.trainer.save_path)
    state = json.loads((output / "0/training_state.json").read_text())
    assert state["global_step"] == 2
    assert (output / "model.safetensors").is_file()
