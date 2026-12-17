"""Tests for training CLI vocabulary-mapping resolution and caching."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from speculators.train import cli as train_cli

DRAFT_VOCAB_SIZE = 32000


def _args(
    data_path: Path,
    draft_vocab_size: int | None,
    *,
    from_pretrained: str = "",
    save_path: str | None = None,
    no_resume_from_checkpoint: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        d2t_path=None,
        t2d_path=None,
        data_path=str(data_path),
        token_freq_path=None,
        draft_vocab_size=draft_vocab_size,
        verifier_name_or_path="dummy-verifier",
        trust_remote_code=False,
        from_pretrained=from_pretrained,
        save_path=save_path,
        no_resume_from_checkpoint=no_resume_from_checkpoint,
        draft_attn_impl="sdpa",
    )


def _write_mappings(directory: Path, stem: str, draft_vocab_size: int) -> None:
    np.save(directory / f"d2t{stem}.npy", np.zeros(draft_vocab_size, dtype=np.int64))
    np.save(directory / f"t2d{stem}.npy", np.zeros(16, dtype=np.bool_))


def test_load_mappings_accepts_matching_draft_vocab_size(tmp_path: Path):
    _write_mappings(tmp_path, "", DRAFT_VOCAB_SIZE)

    d2t, t2d, draft_vocab_size = train_cli._load_mappings(
        tmp_path / "d2t.npy",
        tmp_path / "t2d.npy",
        DRAFT_VOCAB_SIZE,
    )

    assert d2t.shape == (DRAFT_VOCAB_SIZE,)
    assert t2d.shape == (16,)
    assert draft_vocab_size == DRAFT_VOCAB_SIZE


def test_load_mappings_reports_actual_and_requested_sizes(tmp_path: Path):
    _write_mappings(tmp_path, "", DRAFT_VOCAB_SIZE)

    with pytest.raises(
        ValueError,
        match=(
            r"Vocab mapping d2t has size 32000, but "
            r"--draft-vocab-size requires 151936\."
        ),
    ):
        train_cli._load_mappings(
            tmp_path / "d2t.npy",
            tmp_path / "t2d.npy",
            151936,
        )


def test_parse_vocab_mappings_uses_size_keyed_default_files(tmp_path: Path):
    _write_mappings(tmp_path, f"-{DRAFT_VOCAB_SIZE}", DRAFT_VOCAB_SIZE)
    _write_mappings(tmp_path, "", 151936)

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(
        _args(tmp_path, DRAFT_VOCAB_SIZE)
    )

    assert d2t.shape == (DRAFT_VOCAB_SIZE,)
    assert t2d.shape == (16,)
    assert draft_vocab_size == DRAFT_VOCAB_SIZE


def test_parse_vocab_mappings_ignores_legacy_default_files(tmp_path: Path):
    # Unsized d2t.npy/t2d.npy are not loaded, so with no token frequencies there
    # is nothing to build the requested mapping from.
    _write_mappings(tmp_path, "", DRAFT_VOCAB_SIZE)

    with pytest.raises(ValueError, match=r"--draft-vocab-size 32000 needs"):
        train_cli.parse_vocab_mappings(_args(tmp_path, DRAFT_VOCAB_SIZE))


def test_parse_vocab_mappings_refuses_requested_size_without_token_freq(
    tmp_path: Path,
):
    # prepare-data skips token_freq.pt by default; training must not then fall
    # back to the full verifier vocab while --draft-vocab-size says otherwise.
    with pytest.raises(ValueError, match=r"--no-skip-token-freq"):
        train_cli.parse_vocab_mappings(_args(tmp_path, DRAFT_VOCAB_SIZE))

    assert not (tmp_path / f"d2t-{DRAFT_VOCAB_SIZE}.npy").exists()


def test_parse_vocab_mappings_rank_zero_broadcasts_error_before_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Raising before the broadcast would leave the other ranks waiting in it.
    monkeypatch.setattr(train_cli, "get_rank", lambda: 0)
    monkeypatch.setattr(train_cli, "is_distributed", lambda: True)
    broadcast = Mock()
    monkeypatch.setattr(train_cli.dist, "broadcast_object_list", broadcast)

    with pytest.raises(ValueError, match=r"--no-skip-token-freq"):
        train_cli.parse_vocab_mappings(_args(tmp_path, DRAFT_VOCAB_SIZE))

    broadcast.assert_called_once()
    result, error = broadcast.call_args.args[0]
    assert result is None
    assert "--no-skip-token-freq" in error


def test_parse_vocab_mappings_nonzero_rank_raises_broadcast_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(train_cli, "get_rank", lambda: 1)
    monkeypatch.setattr(train_cli, "is_distributed", lambda: True)

    def broadcast(payload, src):
        payload[:] = [None, "error from rank 0"]

    monkeypatch.setattr(
        train_cli.dist, "broadcast_object_list", Mock(side_effect=broadcast)
    )

    with pytest.raises(ValueError, match=r"error from rank 0"):
        train_cli.parse_vocab_mappings(_args(tmp_path, DRAFT_VOCAB_SIZE))


def test_parse_vocab_mappings_uses_full_vocab_without_draft_vocab_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        train_cli.AutoConfig,
        "from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(vocab_size=151936),
    )

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, None))

    assert d2t is None
    assert t2d is None
    assert draft_vocab_size == 151936


def test_parse_vocab_mappings_caches_generated_files_by_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.save({0: 3, 1: 2, 2: 1}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: []
    )

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert d2t.shape == (4,)
    assert t2d.shape == (8,)
    assert draft_vocab_size == 4
    assert (tmp_path / "d2t-4.npy").exists()
    assert (tmp_path / "t2d-4.npy").exists()
    assert not (tmp_path / "d2t.npy").exists()
    assert not (tmp_path / "t2d.npy").exists()


def test_parse_vocab_mappings_preserves_verifier_reserved_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: [6, 7]
    )

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert draft_vocab_size == 4
    assert (torch.arange(4, dtype=torch.long) + d2t).tolist() == [0, 1, 6, 7]
    assert t2d[6].item() is True
    assert t2d[7].item() is True


def test_get_reserved_token_ids_loads_verifier_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_tokenizer = SimpleNamespace(
        all_special_ids=[1],
        chat_template="<tool_call>{}</tool_call>",
        added_tokens_decoder={
            6: SimpleNamespace(content="<tool_call>", special=False),
            7: SimpleNamespace(content="</tool_call>", special=False),
        },
    )
    monkeypatch.setattr(train_cli, "load_processor", lambda *_a, **_kw: fake_tokenizer)
    monkeypatch.setattr(train_cli, "get_tokenizer", lambda proc: proc)

    assert train_cli._get_reserved_token_ids("dummy-verifier", 8) == [1, 6, 7]


def test_parse_vocab_mappings_regenerates_stale_cache_missing_reserved_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Pre-existing legacy cache covers [0, 1, 2, 3] and omits reserved IDs [6, 7].
    np.save(tmp_path / "d2t-4.npy", np.zeros(4, dtype=np.int64))
    stale_t2d = np.array([True, True, True, True, False, False, False, False])
    np.save(tmp_path / "t2d-4.npy", stale_t2d)
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: [6, 7]
    )

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert draft_vocab_size == 4
    assert (torch.arange(4, dtype=torch.long) + d2t).tolist() == [0, 1, 6, 7]
    assert t2d[6].item() is True
    assert t2d[7].item() is True
    reloaded_d2t = torch.from_numpy(np.load(tmp_path / "d2t-4.npy"))
    reloaded_t2d = torch.from_numpy(np.load(tmp_path / "t2d-4.npy"))
    assert torch.equal(reloaded_d2t, d2t)
    assert torch.equal(reloaded_t2d, t2d)


def test_parse_vocab_mappings_reuses_valid_cache_without_regenerating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    np.save(tmp_path / "d2t-4.npy", np.array([0, 0, 4, 4], dtype=np.int64))
    valid_t2d = np.array([True, True, False, False, False, False, True, True])
    np.save(tmp_path / "t2d-4.npy", valid_t2d)
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: [6, 7]
    )
    regen = Mock(side_effect=AssertionError("valid cache should not regenerate"))
    monkeypatch.setattr(train_cli, "_generate_vocab_mappings", regen)

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert draft_vocab_size == 4
    assert (torch.arange(4, dtype=torch.long) + d2t).tolist() == [0, 1, 6, 7]
    assert t2d[6].item() is True
    regen.assert_not_called()


def test_parse_vocab_mappings_regenerates_cache_with_smaller_target_vocab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    np.save(tmp_path / "d2t-4.npy", np.zeros(4, dtype=np.int64))
    np.save(tmp_path / "t2d-4.npy", np.array([True, True, True, True, False, False]))
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: [7]
    )

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert draft_vocab_size == 4
    assert t2d.shape == (8,)
    assert (torch.arange(4, dtype=torch.long) + d2t).tolist() == [0, 1, 2, 7]


def test_parse_vocab_mappings_regenerates_mismatched_cache_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # t2d has reserved ID 7, but d2t points to [0, 1, 2, 3] instead of [0, 1, 2, 7].
    np.save(tmp_path / "d2t-4.npy", np.zeros(4, dtype=np.int64))
    np.save(
        tmp_path / "t2d-4.npy",
        np.array([True, True, True, False, False, False, False, True]),
    )
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: [7]
    )

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert draft_vocab_size == 4
    assert (torch.arange(4, dtype=torch.long) + d2t).tolist() == [0, 1, 2, 7]
    assert t2d[7].item() is True


def test_parse_vocab_mappings_warns_and_reuses_cache_without_token_freq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    _write_mappings(tmp_path, "-4", 4)
    reserved_mock = Mock(side_effect=AssertionError("should not load tokenizer"))
    monkeypatch.setattr(train_cli, "_get_reserved_token_ids", reserved_mock)

    with caplog.at_level("WARNING"):
        d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert draft_vocab_size == 4
    assert d2t.shape == (4,)
    assert t2d.shape == (16,)
    reserved_mock.assert_not_called()
    assert "skipping reserved-token validation" in caplog.text


def test_parse_vocab_mappings_rank_zero_broadcasts_tokenizer_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.save({0: 3, 1: 2, 2: 1}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli,
        "_get_reserved_token_ids",
        Mock(side_effect=OSError("missing tokenizer")),
    )
    monkeypatch.setattr(train_cli, "get_rank", lambda: 0)
    monkeypatch.setattr(train_cli, "is_distributed", lambda: True)
    broadcast = Mock()
    monkeypatch.setattr(train_cli.dist, "broadcast_object_list", broadcast)

    with pytest.raises(ValueError, match=r"OSError: missing tokenizer"):
        train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    broadcast.assert_called_once()
    result, error = broadcast.call_args.args[0]
    assert result is None
    assert "OSError: missing tokenizer" in error


def test_parse_vocab_mappings_rank_zero_writes_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.save({0: 3, 1: 2, 2: 1}, tmp_path / "token_freq.pt")
    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(train_cli, "get_rank", lambda: 0)
    monkeypatch.setattr(train_cli, "is_distributed", lambda: True)
    broadcast = Mock()
    monkeypatch.setattr(train_cli.dist, "broadcast_object_list", broadcast)

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert d2t.shape == (4,)
    assert t2d.shape == (8,)
    assert draft_vocab_size == 4
    assert (tmp_path / "d2t-4.npy").exists()
    assert (tmp_path / "t2d-4.npy").exists()
    broadcast.assert_called_once()


def test_parse_vocab_mappings_broadcasts_to_nonzero_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(train_cli, "get_rank", lambda: 1)
    monkeypatch.setattr(train_cli, "is_distributed", lambda: True)

    expected = (
        torch.arange(4, dtype=torch.long),
        torch.ones(8, dtype=torch.bool),
        4,
    )

    def broadcast(payload, src):
        assert src == 0
        payload[0] = expected

    broadcast_mock = Mock(side_effect=broadcast)
    monkeypatch.setattr(train_cli.dist, "broadcast_object_list", broadcast_mock)

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(_args(tmp_path, 4))

    assert torch.equal(d2t, expected[0])
    assert torch.equal(t2d, expected[1])
    assert draft_vocab_size == 4
    assert not (tmp_path / "d2t-4.npy").exists()
    assert not (tmp_path / "t2d-4.npy").exists()
    broadcast_mock.assert_called_once()


def test_parse_vocab_mappings_preserves_pretrained_checkpoint_over_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    stale_d2t = np.zeros(4, dtype=np.int64)
    stale_t2d = np.array([True, True, True, True, False, False, False, False])
    np.save(data_dir / "d2t-4.npy", stale_d2t)
    np.save(data_dir / "t2d-4.npy", stale_t2d)
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, data_dir / "token_freq.pt")

    ckpt_dir = tmp_path / "pretrained_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}")
    (ckpt_dir / "model.safetensors").write_bytes(b"")

    regen = Mock(side_effect=AssertionError("checkpoint load must not regenerate"))
    monkeypatch.setattr(train_cli, "_generate_vocab_mappings", regen)

    args = _args(data_dir, 4, from_pretrained=str(ckpt_dir))
    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(args)

    assert d2t is None
    assert t2d is None
    assert draft_vocab_size == 4
    regen.assert_not_called()
    assert np.array_equal(np.load(data_dir / "d2t-4.npy"), stale_d2t)
    assert np.array_equal(np.load(data_dir / "t2d-4.npy"), stale_t2d)

    captured: dict[str, object] = {}

    class _FakeModel:
        config_class = SimpleNamespace(
            from_pretrained=lambda _path: SimpleNamespace(
                draft_vocab_size=4,
                transformer_layer_config=SimpleNamespace(_attn_implementation=None),
            )
        )

        @classmethod
        def from_pretrained(cls, path, *, config, t2d, d2t, verifier):
            captured["path"] = path
            captured["t2d"] = t2d
            captured["d2t"] = d2t
            captured["verifier"] = verifier
            return "LOADED_MODEL"

    built = train_cli.build_draft_model(
        args,
        _FakeModel,  # type: ignore[arg-type]
        t2d,
        d2t,
        draft_vocab_size,
    )
    assert built == "LOADED_MODEL"
    assert captured["t2d"] is None
    assert captured["d2t"] is None


def test_build_draft_model_rejects_mismatched_draft_vocab_size_for_pretrained(
    tmp_path: Path,
):
    ckpt_dir = tmp_path / "pretrained_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}")
    (ckpt_dir / "model.safetensors").write_bytes(b"")

    class _FakeModel:
        config_class = SimpleNamespace(
            from_pretrained=lambda _path: SimpleNamespace(
                draft_vocab_size=8,
                transformer_layer_config=SimpleNamespace(_attn_implementation=None),
            )
        )

    args = _args(tmp_path, 4, from_pretrained=str(ckpt_dir))
    with pytest.raises(ValueError, match=r"draft_vocab_size=8.*--draft-vocab-size=4"):
        train_cli.build_draft_model(
            args,
            _FakeModel,  # type: ignore[arg-type]
            None,
            None,
            4,
        )


def test_parse_vocab_mappings_refreshes_stale_cache_for_config_only_from_pretrained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.save(data_dir / "d2t-4.npy", np.zeros(4, dtype=np.int64))
    np.save(
        data_dir / "t2d-4.npy",
        np.array([True, True, True, True, False, False, False, False]),
    )
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, data_dir / "token_freq.pt")

    config_only_dir = tmp_path / "config_only"
    config_only_dir.mkdir()
    (config_only_dir / "config.json").write_text("{}")

    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: [6, 7]
    )

    args = _args(data_dir, 4, from_pretrained=str(config_only_dir))
    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(args)

    assert draft_vocab_size == 4
    assert (torch.arange(4, dtype=torch.long) + d2t).tolist() == [0, 1, 6, 7]
    assert t2d[6].item() is True
    assert t2d[7].item() is True


def test_parse_vocab_mappings_keeps_stale_cache_when_resuming_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    stale_d2t = np.zeros(4, dtype=np.int64)
    stale_t2d = np.array([True, True, True, True, False, False, False, False])
    np.save(data_dir / "d2t-4.npy", stale_d2t)
    np.save(data_dir / "t2d-4.npy", stale_t2d)
    torch.save({0: 100, 1: 80, 2: 60, 3: 40}, data_dir / "token_freq.pt")

    save_dir = tmp_path / "checkpoints"
    epoch_dir = save_dir / "0"
    epoch_dir.mkdir(parents=True)
    # Non-resumable entries must be ignored when selecting the latest epoch.
    (save_dir / "interrupted").mkdir()
    (save_dir / "notes").mkdir()
    (save_dir / "checkpoint_best").symlink_to(epoch_dir)

    ckpt_d2t = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    ckpt_t2d = torch.tensor([True, True, True, True, False, False, False, False])
    save_file({"d2t": ckpt_d2t, "t2d": ckpt_t2d}, str(epoch_dir / "model.safetensors"))

    monkeypatch.setattr(train_cli, "get_target_vocab_size", lambda *_args, **_kwargs: 8)
    monkeypatch.setattr(
        train_cli, "_get_reserved_token_ids", lambda *_args, **_kwargs: [6, 7]
    )

    # Even if the disk cache is stale or deleted, resume reuses the checkpoint buffers.
    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(
        _args(data_dir, 4, save_path=str(save_dir))
    )
    assert draft_vocab_size == 4
    assert torch.equal(d2t, ckpt_d2t)
    assert torch.equal(t2d, ckpt_t2d)
    assert np.array_equal(np.load(data_dir / "d2t-4.npy"), stale_d2t)

    (data_dir / "d2t-4.npy").unlink()
    (data_dir / "t2d-4.npy").unlink()
    d2t_missing, t2d_missing, _ = train_cli.parse_vocab_mappings(
        _args(data_dir, 4, save_path=str(save_dir))
    )
    assert torch.equal(d2t_missing, ckpt_d2t)
    assert torch.equal(t2d_missing, ckpt_t2d)

    # Opting out of resume allows fresh regeneration with reserved tokens.
    d2t_fresh, t2d_fresh, _ = train_cli.parse_vocab_mappings(
        _args(
            data_dir,
            4,
            save_path=str(save_dir),
            no_resume_from_checkpoint=True,
        )
    )
    assert (torch.arange(4, dtype=torch.long) + d2t_fresh).tolist() == [0, 1, 6, 7]
    assert t2d_fresh[6].item() is True
    assert t2d_fresh[7].item() is True


def test_parse_vocab_mappings_explicit_paths_override_pretrained_checkpoint(
    tmp_path: Path,
):
    ckpt_dir = tmp_path / "pretrained_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}")
    (ckpt_dir / "model.safetensors").write_bytes(b"")

    custom_d2t = np.array([0, 0, 4, 4], dtype=np.int64)
    custom_t2d = np.array([True, True, False, False, False, False, True, True])
    np.save(tmp_path / "custom_d2t.npy", custom_d2t)
    np.save(tmp_path / "custom_t2d.npy", custom_t2d)

    args = _args(tmp_path, 4, from_pretrained=str(ckpt_dir))
    args.d2t_path = str(tmp_path / "custom_d2t.npy")
    args.t2d_path = str(tmp_path / "custom_t2d.npy")

    d2t, t2d, draft_vocab_size = train_cli.parse_vocab_mappings(args)

    assert draft_vocab_size == 4
    assert torch.equal(d2t, torch.from_numpy(custom_d2t))
    assert torch.equal(t2d, torch.from_numpy(custom_t2d))


def test_parse_vocab_mappings_resumed_checkpoint_rejects_mismatched_size(
    tmp_path: Path,
):
    save_dir = tmp_path / "checkpoints"
    epoch_dir = save_dir / "0"
    epoch_dir.mkdir(parents=True)
    save_file(
        {
            "d2t": torch.zeros(4, dtype=torch.long),
            "t2d": torch.tensor([True, True, True, True, False, False, False, False]),
        },
        str(epoch_dir / "model.safetensors"),
    )

    with pytest.raises(ValueError, match=r"d2t size 4.*--draft-vocab-size requires 8"):
        train_cli.parse_vocab_mappings(_args(tmp_path, 8, save_path=str(save_dir)))
