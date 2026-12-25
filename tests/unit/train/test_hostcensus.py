from types import SimpleNamespace

import pytest
import torch

from speculators.train import hostcensus
from speculators.train.hostcensus import GcCensus, host_census_probe


def test_probe_prints_node_leader_snapshot(monkeypatch, capsys):
    monkeypatch.setenv(hostcensus._ENABLE_ENV, "1")
    monkeypatch.setattr(
        hostcensus,
        "_read_smaps_rollup",
        lambda: {"Rss": "1234", "Anonymous": "1000", "Private_Dirty": "750"},
    )
    monkeypatch.setattr(
        hostcensus,
        "_collect_gc_census",
        lambda: GcCensus(
            tensor_count=2,
            tensor_mb=3.5,
            top_types=[("Tensor", 2)],
        ),
    )

    host_census_probe(SimpleNamespace(local_rank=0), step=1)

    output = capsys.readouterr().out
    assert "[HOSTCENSUS] step=1" in output
    assert "rss_kb=1234" in output
    assert "anon_kb=1000" in output
    assert "privdirty_kb=750" in output
    assert "tensors=2 tensor_mb=3.5" in output
    assert "top_types=[('Tensor', 2)]" in output
    assert "storages=" not in output
    assert "numpy=" not in output


def test_collect_gc_census_counts_parameters_and_tensors():
    parameters = [torch.nn.Parameter(torch.zeros(8, 8)) for _ in range(20)]
    tensor = torch.zeros(4, 4)

    census = hostcensus._collect_gc_census()

    expected_mb = (sum(p.numel() for p in parameters) + tensor.numel()) * 4 / 1e6
    assert census.tensor_count >= 21
    assert census.tensor_mb >= expected_mb


@pytest.mark.parametrize(("local_rank", "step"), [(1, 1), (0, 2), (0, 0)])
def test_probe_skips_non_leader_ranks_and_off_interval_steps(
    monkeypatch, capsys, local_rank, step
):
    def unexpected_call():
        raise AssertionError("probe should not sample")

    monkeypatch.setenv(hostcensus._ENABLE_ENV, "1")
    monkeypatch.setattr(hostcensus, "_read_smaps_rollup", unexpected_call)
    monkeypatch.setattr(hostcensus, "_collect_gc_census", unexpected_call)

    host_census_probe(SimpleNamespace(local_rank=local_rank), step=step)

    assert capsys.readouterr().out == ""


def test_probe_skips_when_disabled(monkeypatch, capsys):
    def unexpected_call():
        raise AssertionError("probe should not sample")

    monkeypatch.delenv(hostcensus._ENABLE_ENV, raising=False)
    monkeypatch.setattr(hostcensus, "_read_smaps_rollup", unexpected_call)
    monkeypatch.setattr(hostcensus, "_collect_gc_census", unexpected_call)

    host_census_probe(SimpleNamespace(local_rank=0), step=1)

    assert capsys.readouterr().out == ""


def test_probe_swallows_sampling_errors(monkeypatch, capsys):
    def fail():
        raise RuntimeError("boom")

    monkeypatch.setenv(hostcensus._ENABLE_ENV, "1")
    monkeypatch.setattr(hostcensus, "_read_smaps_rollup", fail)

    host_census_probe(SimpleNamespace(local_rank=0), step=1)

    assert "[HOSTCENSUS] probe error: boom" in capsys.readouterr().out
