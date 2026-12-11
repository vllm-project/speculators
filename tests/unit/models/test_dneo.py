"""Unit tests for the DNeo drafter's components and training forward."""

from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators import SpeculatorModelConfig, SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.dflash.model_definitions import Qwen3DFlashAttention
from speculators.models.dneo import DNeoDraftModel, DNeoSpeculatorConfig
from speculators.models.dneo.model_definitions import (
    DNeoCausalHead,
    FeatureEncoder,
    Qwen3DNeoAttention,
    Qwen3DNeoDecoderLayer,
    create_prefix_only_mask_mod,
    dneo_target_layer_ids,
)
from speculators.proposals import GreedyTokenProposalConfig
from speculators.train.config.schema import TrainConfig
from speculators.train.optimizers import split_named_params_for_muon


def test_mofa_weights_are_a_distribution_over_layers():
    encoder = FeatureEncoder(4, 8)
    x = torch.randn(2, 4, 8)
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt()  # unit RMS: the norms are no-ops
    # equal logits: the mean of the layers
    torch.testing.assert_close(encoder(x.view(2, 32)), x.mean(1), atol=1e-5, rtol=0)


def test_encoder_normalizes_each_layer_with_its_own_gain():
    torch.manual_seed(0)
    encoder = FeatureEncoder(3, 8, eps=1e-6)
    with torch.no_grad():
        encoder.input_norm_weight.normal_()
        encoder.layer_logits.normal_()
    x = torch.randn(5, 3, 8) * 50.0  # residual-stream scale
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    weights = encoder.layer_logits.softmax(-1)[:, None]
    want = (normed * encoder.input_norm_weight * weights).sum(1)
    torch.testing.assert_close(encoder(x.view(5, 24)), want)
    # frozen verifier weights: a buffer, saved but never trained
    assert "input_norm_weight" in encoder.state_dict()
    assert all(n != "input_norm_weight" for n, _ in encoder.named_parameters())


def test_dneo_protocol_ids():
    # the reference release's Qwen3-4B layers: the inputs of layers 0, 17..35
    assert dneo_target_layer_ids(36, 7) == [0, 17, 21, 24, 28, 31, 35]
    assert dneo_target_layer_ids(36, 6) == [0, 17, 22, 26, 30, 35]
    assert dneo_target_layer_ids(36, 2) == [0, 35]  # the last layer, not the middle
    ids = dneo_target_layer_ids(93, 6)
    assert ids[0] == 0
    assert ids[1] == 45
    assert ids[-1] == 92
    assert len(ids) == 6
    assert ids == sorted(set(ids))
    with pytest.raises(ValueError, match="second half"):
        dneo_target_layer_ids(4, 6)
    with pytest.raises(ValueError, match="num_features"):
        dneo_target_layer_ids(36, 1)


def test_prefix_only_mask_sees_context_before_the_anchor_and_its_slot():
    document_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    anchors = torch.tensor([2, 6])
    mask_mod, q_len, kv_len = create_prefix_only_mask_mod(
        document_ids, 8, anchors, block_size=2
    )
    # keys: 8 context positions, then one anchor slot per block
    assert (q_len, kv_len) == (4, 10)
    allowed = mask_mod(0, 0, torch.arange(q_len)[:, None], torch.arange(kv_len)[None])
    expected = torch.zeros(4, 10, dtype=torch.bool)
    expected[0:2, 0:2] = True  # anchor 2, document 0: positions 0 and 1
    expected[2:4, 4:6] = True  # anchor 6, document 1: positions 4 and 5
    expected[0:2, 8] = True  # block 0's anchor slot
    expected[2:4, 9] = True  # block 1's anchor slot
    assert torch.equal(allowed, expected)


def test_prefix_only_mask_has_no_empty_rows():
    # anchor 0 (a padding slot or a document start) and anchor 4 (document start)
    document_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    anchors = torch.tensor([0, 4, 6])
    mask_mod, q_len, kv_len = create_prefix_only_mask_mod(
        document_ids, 8, anchors, block_size=2
    )
    allowed = mask_mod(0, 0, torch.arange(q_len)[:, None], torch.arange(kv_len)[None])
    assert allowed.any(-1).all()
    assert allowed[0].nonzero().flatten().tolist() == [8]
    assert allowed[2].nonzero().flatten().tolist() == [9]
    assert allowed[4].nonzero().flatten().tolist() == [4, 5, 10]


def test_prefix_only_mask_gives_each_block_its_own_memory():
    document_ids = torch.tensor([0] * 8)
    anchors = torch.tensor([3, 6])
    # memory rows 0, 1 belong to block 0, row 2 to block 1, row 3 to none
    memory_blocks = torch.tensor([0, 0, 1, -1])
    mask_mod, q_len, kv_len = create_prefix_only_mask_mod(
        document_ids, 8, anchors, block_size=2, memory_blocks=memory_blocks
    )
    # keys: 8 context positions, 4 memory rows, 2 anchor slots
    assert (q_len, kv_len) == (4, 14)
    allowed = mask_mod(0, 0, torch.arange(q_len)[:, None], torch.arange(kv_len)[None])
    expected = torch.zeros(4, 14, dtype=torch.bool)
    expected[0:2, 0:3] = True  # block 0: context before position 3
    expected[2:4, 0:6] = True  # block 1: context before position 6
    expected[0:2, 8:10] = True  # block 0's memory rows
    expected[2:4, 10] = True  # block 1's memory row
    expected[0:2, 12] = True  # anchor slots
    expected[2:4, 13] = True
    assert torch.equal(allowed, expected)


def test_prefix_only_attention_equals_dflash_attention_seeing_only_anchor_slots():
    torch.manual_seed(0)
    config = _transformer_config()
    dflash = Qwen3DFlashAttention(config, layer_idx=0)
    dneo = Qwen3DNeoAttention(config, layer_idx=0)
    dneo.block_size = 2
    dneo.load_state_dict(dflash.state_dict())
    ctx_len, q_len, head_dim = 6, 4, config.head_dim
    context = torch.randn(1, ctx_len, config.hidden_size)
    draft = torch.randn(1, q_len, config.hidden_size)
    positions = torch.randn(1, ctx_len + q_len, head_dim)
    embeddings = (positions.cos(), positions.sin())
    visible = torch.rand(q_len, ctx_len) > 0.3
    # DFlash sees every draft key; allow only each block's first slot
    draft_visible = torch.zeros(q_len, q_len, dtype=torch.bool)
    draft_visible[0:2, 0] = draft_visible[2:4, 2] = True
    anchor_visible = draft_visible[:, ::2]

    def additive(allowed):
        return torch.zeros(1, 1, *allowed.shape).masked_fill(~allowed, float("-inf"))

    want, _ = dflash(
        draft, context, embeddings, additive(torch.cat([visible, draft_visible], -1))
    )
    got, _ = dneo(
        draft, context, embeddings, additive(torch.cat([visible, anchor_visible], -1))
    )
    torch.testing.assert_close(got, want)


def test_causal_head_folds_both_terms_and_scales_the_base():
    torch.manual_seed(0)
    head = DNeoCausalHead(
        verifier_vocab_size=10,
        draft_vocab_size=10,
        hidden_size=6,
        rank=4,
        block_size=3,
    )
    a, b = torch.tensor([1.0, 2.0, 0.5]), torch.tensor([0.0, 1.0, 3.0])
    with torch.no_grad():
        head.markov_scale.copy_(a)
        head.context_scale.copy_(b)
    prev = torch.tensor([[1, 2, 3]])
    hidden = torch.randn(1, 3, 6)
    base = torch.randn(1, 3, 10)
    dspark = head.markov_w1(prev)
    df2 = head.latent_projection(
        head.predecessor_codebook(prev) * head.hidden_projection(hidden)
    )
    latent = a[:, None] * dspark + b[:, None] * df2
    torch.testing.assert_close(head.latent(prev, hidden), latent)
    want = (a + b)[:, None] * base + head.markov_w2(latent)
    torch.testing.assert_close(head(prev, hidden, base), want)


def test_causal_head_starts_as_a_dspark_head():
    head = DNeoCausalHead(
        verifier_vocab_size=10, draft_vocab_size=10, hidden_size=6, rank=4, block_size=3
    )
    assert torch.equal(head.markov_scale, torch.ones(3))
    assert torch.equal(head.context_scale, torch.zeros(3))
    prev, base = torch.tensor([[1, 2, 3]]), torch.randn(1, 3, 10)
    want = base + head.markov_w2(head.markov_w1(prev))
    torch.testing.assert_close(head(prev, torch.randn(1, 3, 6), base), want)


def test_causal_head_reads_target_predecessors_and_writes_draft_logits():
    """A pruned draft vocabulary: predecessors are target-vocabulary ids (some
    past the draft vocabulary), logits are in draft-vocabulary order."""
    torch.manual_seed(0)
    head = DNeoCausalHead(
        verifier_vocab_size=20, draft_vocab_size=8, hidden_size=6, rank=4, block_size=3
    )
    with torch.no_grad():
        head.context_scale.fill_(0.5)
    prev = torch.tensor([[17, 19, 3]])  # 17 and 19 are past the draft vocabulary
    hidden, base = torch.randn(1, 3, 6), torch.randn(1, 3, 8)
    got = head(prev, hidden, base)
    assert got.shape == (1, 3, 8)
    want = 1.5 * base + head.markov_w2(head.latent(prev, hidden))
    torch.testing.assert_close(got, want)
    # the predecessor tables are indexed by target id, not draft id
    torch.testing.assert_close(
        head.latent(prev, hidden)[0, 0],
        head.latent(torch.tensor([[17]]), hidden[:, :1])[0, 0],
    )


def test_cpu_forward_backward_with_a_pruned_draft_vocabulary():
    torch.manual_seed(0)
    model = _fake_verifier_weights(DNeoDraftModel(_tiny_config(draft_vocab_size=16)))
    # a non-identity mapping: draft id j is target id 4 * j + 1
    targets = torch.arange(16) * 4 + 1
    t2d = torch.zeros(64, dtype=torch.bool)
    t2d[targets] = True
    model.load_vocab_mappings(t2d, targets - torch.arange(16))
    inputs = _inputs(model, "cpu", torch.float32)
    # predecessors past the draft vocabulary
    assert (inputs["input_ids"] >= 16).any()
    _, loss, _ = model(
        **inputs, max_anchors=8, loss_config=resolve_loss_config("kl_div", "eager")
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.causal_head.markov_w2.weight.shape[0] == 16
    seen = inputs["input_ids"].unique()
    seen = seen[seen >= 16]
    grads = model.causal_head.markov_w1.weight.grad[seen]
    assert torch.count_nonzero(grads)


def _transformer_config(hidden_size=16, head_dim=8) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=hidden_size,
        intermediate_size=2 * hidden_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        vocab_size=64,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )


def _tiny_config(hidden_size=16, head_dim=8, **overrides) -> DNeoSpeculatorConfig:
    values: dict[str, Any] = {
        "transformer_layer_config": _transformer_config(hidden_size, head_dim),
        "draft_vocab_size": 64,
        "block_size": 4,
        "aux_hidden_state_layer_ids": [1, 2, 3],
        "mask_token_id": 0,
        "conv_kernel_size": 2,
        "conv_group_size": 4,
        "causal_head_rank": 8,
    }
    values.update(overrides)
    return DNeoSpeculatorConfig(**values)


def test_checkpoint_keys_and_config_round_trip(tmp_path):
    config = _tiny_config(
        speculators_config=SpeculatorsConfig(
            algorithm="dneo",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path="Qwen/Qwen3-4B", architectures=["Qwen3ForCausalLM"]
            ),
        ),
    )
    # the saved checkpoint keeps the flat names vLLM's dneo model loads
    DNeoDraftModel(config).save_pretrained(tmp_path / "model")
    state = load_file(tmp_path / "model" / "model.safetensors")
    # not DFlash's dense fc.weight key: a DFlash loader must not take it
    assert "fc.weight" not in state
    # one shared gate over the target layers (3)
    assert state["fc.layer_logits"].shape == (3,)
    assert state["fc.input_norm_weight"].shape == (3, 16)
    # the encoder's inputs are normalized: no norm after it
    assert not any(k.startswith("hidden_norm.") for k in state)
    assert "causal_head.latent_projection.weight" in state
    assert "layers.0.attention_conv.base_kernel" in state
    assert "causal_head.markov_w2.weight" in state
    assert "causal_head.markov_scale" in state

    config.save_pretrained(tmp_path)
    loaded = SpeculatorModelConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, DNeoSpeculatorConfig)
    assert loaded.architectures == ["DNeoDraftModel"]
    assert loaded.prefix_only_attention
    assert loaded.causal_head_rank == 8


def test_convolutions_start_as_identity():
    model = DNeoDraftModel(_tiny_config())
    for layer in model.layers:
        assert isinstance(layer, Qwen3DNeoDecoderLayer)
        for conv in (layer.attention_conv, layer.mlp_conv):
            assert torch.count_nonzero(conv.kernel_projection.weight) == 0
            first_tap = conv.base_kernel[:, 0]
            assert torch.equal(first_tap, torch.ones_like(first_tap))
            assert torch.count_nonzero(conv.base_kernel[:, 1:]) == 0


def test_muon_takes_only_linear_maps():
    model = DNeoDraftModel(_tiny_config())
    muon, adamw = split_named_params_for_muon(model)
    muon_names = {n for n, _ in muon}
    adamw_names = {n for n, _ in adamw}
    for name in (
        "causal_head.markov_w1.weight",
        "causal_head.markov_w2.weight",
        "causal_head.predecessor_codebook.weight",
    ):
        assert name in adamw_names
    assert "causal_head.hidden_projection.weight" in muon_names
    assert "causal_head.latent_projection.weight" in muon_names
    assert not any(n.startswith("fc.") for n in muon_names)


def test_train_config_registers_dneo():
    flat = TrainConfig(speculator_type="dneo").flatten()
    assert flat["prefix_only_attention"] is True
    assert flat["causal_head_rank"] == 256
    assert flat["num_target_layers"] == 7
    assert flat["dneo_conv_kernel_size"] == 2
    assert flat["dneo_conv_group_size"] == 16
    assert flat["num_layers"] == 5


def _inputs(model, device, dtype, seq_len=32, documents=1):
    hidden_size = model.config.transformer_layer_config.hidden_size
    positions = torch.arange(seq_len, device=device)
    document_ids = (positions * documents // seq_len).view(1, -1)
    return {
        "hidden_states": torch.randn(
            1, seq_len, 3 * hidden_size, device=device, dtype=dtype
        ),
        "input_ids": torch.randint(
            0, model.verifier_vocab_size, (1, seq_len), device=device
        ),
        "loss_mask": torch.ones(1, seq_len, device=device),
        "verifier_last_hidden_states": torch.randn(
            1, seq_len, hidden_size, device=device, dtype=dtype
        ),
        "document_ids": document_ids,
    }


def _fake_verifier_weights(model):
    """Stand-ins for the tensors ``load_verifier_weights`` copies from the verifier
    (allocated uninitialized); every other parameter must initialize finite."""
    verifier_owned = (
        "embed_tokens.weight",
        "lm_head.weight",
        "verifier_lm_head.weight",
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in verifier_owned:
                torch.nn.init.normal_(p, std=0.02)
            else:
                assert torch.isfinite(p).all(), f"non-finite init of {name}"
    return model


def _assert_new_parameters_train(model):
    fragments = ("fc.", "attention_conv", "mlp_conv", "causal_head", "self_attn")
    new = {
        n: p
        for n, p in model.named_parameters()
        if any(f in n for f in fragments) and p.requires_grad
    }
    assert new
    for name, p in new.items():
        assert p.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"
    # prefix-only attention computes keys and values from the context only, so
    # every projection still trains
    assert torch.count_nonzero(model.layers[0].self_attn.k_proj.weight.grad)
    assert torch.count_nonzero(model.causal_head.context_scale.grad)


@pytest.mark.parametrize("prefix_only", [True, False])
def test_cpu_forward_backward(prefix_only):
    torch.manual_seed(0)
    model = _fake_verifier_weights(
        DNeoDraftModel(_tiny_config(prefix_only_attention=prefix_only))
    )
    # every position a candidate anchor (document starts included) and more anchor
    # slots than positions to fill (padding anchors)
    _, loss, _ = model(
        **_inputs(model, "cpu", torch.float32, documents=3),
        max_anchors=40,
        loss_config=resolve_loss_config("kl_div", "eager"),
    )
    assert torch.isfinite(loss)
    loss.backward()
    _assert_new_parameters_train(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_tiny_gpu_forward_backward_with_flex_attention():
    torch.manual_seed(0)
    # flex attention needs a head dimension of at least 16
    config = _tiny_config(hidden_size=32, head_dim=16)
    layer_config = config.transformer_layer_config
    layer_config._attn_implementation = "simple_flex_attention"
    model = _fake_verifier_weights(DNeoDraftModel(config)).to(
        device="cuda", dtype=torch.bfloat16
    )
    _, loss, _ = model(
        **_inputs(model, "cuda", torch.bfloat16, documents=3),
        max_anchors=40,
        loss_config=resolve_loss_config("kl_div", "eager"),
    )
    assert torch.isfinite(loss)
    loss.backward()
    _assert_new_parameters_train(model)


@pytest.mark.parametrize(
    ("ids", "want"),
    [
        # id 4 of a 4-layer verifier is the final hidden state: the final norm
        ([0, 2, 4], [2.0, 3.0, 5.0]),
        # id 3 is the last layer's input
        ([0, 2, 3], [2.0, 3.0, 3.5]),
    ],
)
def test_load_verifier_weights_reads_each_target_layers_input_norm(
    monkeypatch, ids, want
):
    import speculators.models.dneo.core as dneo_core  # noqa: PLC0415
    from speculators.models.dflash.core import DFlashDraftModel  # noqa: PLC0415

    config = _tiny_config(
        aux_hidden_state_layer_ids=ids,
        speculators_config=SpeculatorsConfig(
            algorithm="dneo",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path="verifier", architectures=["Qwen3ForCausalLM"]
            ),
        ),
    )
    model = DNeoDraftModel(config)
    # a 4-layer verifier
    verifier = {
        **{
            f"layers.{i}.input_layernorm.weight": torch.full((16,), 2.0 + i / 2)
            for i in range(4)
        },
        "model.norm.weight": torch.full((16,), 5.0),
    }

    def fake_load(names, path):
        return {n: verifier[n] for n in names if n in verifier}

    monkeypatch.setattr(DFlashDraftModel, "load_verifier_weights", lambda self: None)
    monkeypatch.setattr(dneo_core, "uses_gemma_style_final_norm", lambda _: False)
    monkeypatch.setattr(dneo_core, "load_model_layers", fake_load)
    model.load_verifier_weights()
    assert isinstance(model.backbone.fc, FeatureEncoder)
    torch.testing.assert_close(
        model.backbone.fc.input_norm_weight[:, 0], torch.tensor(want)
    )


def test_load_verifier_weights_rejects_missing_norms(monkeypatch):
    import speculators.models.dneo.core as dneo_core  # noqa: PLC0415
    from speculators.models.dflash.core import DFlashDraftModel  # noqa: PLC0415

    config = _tiny_config(
        aux_hidden_state_layer_ids=[0, 2, 4],
        speculators_config=SpeculatorsConfig(
            algorithm="dneo",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path="verifier", architectures=["Qwen3ForCausalLM"]
            ),
        ),
    )
    model = DNeoDraftModel(config)
    present = {"layers.0.input_layernorm.weight", "model.norm.weight"}
    monkeypatch.setattr(DFlashDraftModel, "load_verifier_weights", lambda self: None)
    monkeypatch.setattr(dneo_core, "uses_gemma_style_final_norm", lambda _: False)
    monkeypatch.setattr(
        dneo_core,
        "load_model_layers",
        lambda names, path: {n: torch.ones(16) for n in names if n in present},
    )
    with pytest.raises(ValueError, match=r"layers\.2\.input_layernorm"):
        model.load_verifier_weights()


def test_cpu_forward_backward_with_rejection_memory():
    torch.manual_seed(0)
    model = _fake_verifier_weights(DNeoDraftModel(_tiny_config()))
    inputs = _inputs(model, "cpu", torch.float32, documents=1)
    hidden_size = model.config.transformer_layer_config.hidden_size
    # two served blocks, anchored at 9 and 17, with 3 and 2 rejected rows
    memory_anchors = torch.tensor([9, 9, 9, 17, 17])
    memory_positions = torch.tensor([[9, 10, 11, 17, 18]])
    memory = torch.randn(1, 5, 3 * hidden_size, requires_grad=True)
    _, loss, _ = model(
        **inputs,
        max_anchors=8,
        loss_config=resolve_loss_config("kl_div", "eager"),
        memory_hidden_states=memory,
        memory_positions=memory_positions,
        memory_anchors=memory_anchors,
    )
    assert torch.isfinite(loss)
    loss.backward()
    # the memory's features reach the loss
    assert memory.grad is not None
    assert torch.count_nonzero(memory.grad)
    assert model._memory is None


def _eval_model():
    torch.manual_seed(0)
    model = _fake_verifier_weights(DNeoDraftModel(_tiny_config()))
    with torch.no_grad():
        model.causal_head.context_scale.normal_()  # both head terms on
    return model.eval()


def test_causal_head_steps_are_forward_at_one_slot():
    head = _eval_model().causal_head
    n, b, h, v = 5, 4, 16, 64
    prev = torch.randint(0, v, (n, b))
    hidden, base = torch.randn(n, b, h), torch.randn(n, b, v)
    full = head(prev, hidden, base)
    for k in range(b):
        latent = head.step_latent(prev[:, k], hidden[:, k], k)
        step = head.base_scale(k) * base[:, k] + head.markov_w2(latent)
        torch.testing.assert_close(step, full[:, k])


def test_greedy_drafts_are_the_causal_heads_own_argmax_chain():
    model = _eval_model()
    inputs = _inputs(model, "cpu", torch.float32, seq_len=32)
    args = [
        inputs[k]
        for k in (
            "hidden_states",
            "input_ids",
            "loss_mask",
            "document_ids",
        )
    ]
    drafted, drafts = model.greedy_drafts(*args, torch.tensor([5, 11, 20]))
    assert drafted.tolist() == [5, 11, 20]
    b = model.block_size
    assert drafts.shape == (3, b - 1)
    # with the rollout continuing as the drafts, teacher forcing (training's
    # previous tokens) sees the same tokens: its argmax is the drafts again
    ids = inputs["input_ids"].clone()
    for a, d in zip(drafted.tolist(), drafts, strict=True):
        ids[0, a + 1 : a + b] = d
    with torch.no_grad():
        model._forced_anchors = drafted
        backbone_inputs, layout = model.prepare_backbone_inputs(
            args[0], ids, *args[2:], max_anchors=3
        )
        model._forced_anchors = None
        hidden = model.backbone(*backbone_inputs)
        logits, idx = model.lm_head(hidden), layout.block_positions
        corrected = model.causal_head(
            layout.predecessor_ids(ids),
            hidden.view(3, b, -1),
            logits.view(3, b, -1),
        )
    by_anchor = dict(
        zip(idx.view(3, b)[:, 0].tolist(), corrected.argmax(-1)[:, 1:], strict=True)
    )
    for a, d in zip(drafted.tolist(), drafts, strict=True):
        assert torch.equal(by_anchor[a], d)


def test_greedy_drafts_of_a_few_anchors_use_a_full_chunk():
    model = _eval_model()
    inputs = _inputs(model, "cpu", torch.float32, seq_len=32)
    args = [
        inputs[k]
        for k in (
            "hidden_states",
            "input_ids",
            "loss_mask",
            "document_ids",
        )
    ]
    full_anchors, full = model.greedy_drafts(*args, torch.tensor([5, 11, 20]), chunk=3)
    # one anchor in a chunk of 8: filler anchors, only the requested one back
    one_anchor, one = model.greedy_drafts(*args, torch.tensor([11]), chunk=8)
    assert one_anchor.tolist() == [11]
    torch.testing.assert_close(one[0], full[full_anchors.tolist().index(11)])


def test_greedy_drafts_teacher_forcing_and_select_are_exact():
    model = _eval_model()
    inputs = _inputs(model, "cpu", torch.float32, seq_len=40)
    keys = (
        "hidden_states",
        "input_ids",
        "loss_mask",
        "document_ids",
    )
    args = [inputs[k] for k in keys]
    anchors = torch.tensor([5, 11, 20])
    _, drafts = model.greedy_drafts(*args, anchors)
    # a rollout continuing anchor 11's drafts for a few tokens, then leaving them:
    # drafts are computed teacher-forced up to there, then from their own tokens
    ids = inputs["input_ids"].clone()
    ids[0, 12:14] = drafts[1, :2]
    ids[0, 14] = (drafts[1, 2] + 1) % model.config.draft_vocab_size
    args[1] = ids
    _, full = model.greedy_drafts(*args, anchors)
    torch.testing.assert_close(full[1], drafts[1])
    seen: dict[int, int] = {}

    def select(at, accepted):
        seen.update(zip(at.tolist(), accepted.tolist(), strict=True))
        return at == 11

    _, part = model.greedy_drafts(*args, anchors, select=select)
    assert seen[11] == 2
    torch.testing.assert_close(part[1], full[1])
    # the others stop at their first draft that differs from the rollout
    for row, a in ((0, 5), (2, 20)):
        k = seen[a] + 1
        torch.testing.assert_close(part[row, :k], full[row, :k])
        assert (part[row, k:] == -1).all()


def test_rejection_memory_is_a_config_field():
    assert _tiny_config(rejection_memory=True).to_dict()["rejection_memory"] is True
    assert _tiny_config().to_dict()["rejection_memory"] is False


def test_greedy_drafts_with_a_pruned_draft_vocabulary():
    torch.manual_seed(0)
    model = _fake_verifier_weights(DNeoDraftModel(_tiny_config(draft_vocab_size=16)))
    # a non-identity mapping: draft id j is target id 4 * j + 1
    targets = torch.arange(16) * 4 + 1
    t2d = torch.zeros(64, dtype=torch.bool)
    t2d[targets] = True
    model.load_vocab_mappings(t2d, targets - torch.arange(16))
    with torch.no_grad():
        model.causal_head.context_scale.normal_()
    model.eval()
    inputs = _inputs(model, "cpu", torch.float32, seq_len=32)
    args = [inputs[k] for k in ("hidden_states", "input_ids", "loss_mask")]
    args.append(inputs["document_ids"])
    anchors = torch.tensor([5, 11, 20])
    drafted, drafts = model.greedy_drafts(*args, anchors)
    assert drafted.tolist() == anchors.tolist()
    # an independent chain: draft-vocabulary argmax, mapped to target ids, which
    # are the next slot's predecessors
    head, b = model.causal_head, model.block_size
    with torch.no_grad():
        model._forced_anchors = anchors
        backbone_inputs, layout = model.prepare_backbone_inputs(*args, max_anchors=3)
        model._forced_anchors = None
        hidden = model.backbone(*backbone_inputs).view(3, b, -1)
        at = layout.block_positions.view(3, b)[:, 0]
        for row, anchor in enumerate(anchors.tolist()):
            r = at.tolist().index(anchor)
            # the block's predecessors: the anchor, then each slot's own draft
            prev = inputs["input_ids"][0, anchor].repeat(1, b)
            for k in range(1, b):
                logits = head(prev, hidden[r][None], model.lm_head(hidden[r])[None])
                token = logits[0, k].argmax()
                prev[0, k:] = token + model.d2t[token]
                assert drafts[row, k - 1] == prev[0, k]
    assert set(drafts.flatten().tolist()) <= set(targets.tolist())


def test_greedy_drafts_skip_a_requested_anchor_the_mask_rejects():
    model = _eval_model()
    inputs = _inputs(model, "cpu", torch.float32, seq_len=32)
    # few trainable positions, so the chunk is filled with padding blocks
    inputs["loss_mask"].zero_()
    inputs["loss_mask"][0, [0, 5]] = 1
    args = [inputs[k] for k in ("hidden_states", "input_ids", "loss_mask")]
    args.append(inputs["document_ids"])
    # anchor 0 has no context (prefix-only attention); padding blocks repeat it
    drafted, drafts = model.greedy_drafts(*args, torch.tensor([0, 5]), chunk=8)
    assert drafted.tolist() == [5]
    assert drafts.shape == (1, model.block_size - 1)


def test_unsorted_target_layer_ids_are_rejected():
    with pytest.raises(ValueError, match="sorted target layer ids"):
        DNeoDraftModel.from_training_args(
            _tiny_config().transformer_layer_config, target_layer_ids=[2, 0, 3]
        )
