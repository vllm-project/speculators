"""Help and argument-parsing tests for ``generate-agentic-traces``.

The Docker SDK loads only when a task runs, so these tests exercise just the CLI
surface, with no docker, network, or model downloads.
"""

import json
from pathlib import Path
from threading import Event
from typing import Any

import click
import httpx
import pytest
import typer
from typer.testing import CliRunner

import speculators.cli.generate_agentic_traces as gat
from speculators.cli import app
from speculators.data_generation import render_client

runner = CliRunner(env={"COLUMNS": "200"})


def unstyled_output(result):
    return click.unstyle(result.output)


def run_generate(
    tmp_path, monkeypatch, *, on_generate=None, post=None, results=None, **overrides
):
    output = Path(overrides.pop("output", tmp_path / "out.jsonl"))
    params: dict[str, Any] = {
        "model": "Qwen/Qwen3-32B",
        "data": ["tasks.jsonl"],
        "output": str(output),
        "render_endpoint": "http://localhost:8000",
        "pi_runtime": "pi-runtime",
        "pi_endpoint": "http://localhost:8000/v1",
        "pi_provider": "vllm",
        "pi_model": None,
        "workers": 1,
        "timeout": 10,
        "seq_length": 128,
        "limit": None,
        "max_samples": None,
        "tools": "read",
        "trace_dir": None,
        "keep_traces": True,
    }
    params.update(overrides)

    monkeypatch.setattr(gat, "validate_pi_runtime", Path)
    monkeypatch.setattr(gat, "verify_pi_runtime_in_images", lambda *a: None)
    monkeypatch.setattr(
        gat,
        "load_trace_tasks",
        lambda data: [
            {
                "instance_id": "task-1",
                "image_name": "fixture",
                "problem_statement": "Fix it",
            }
        ],
    )
    monkeypatch.setattr(gat, "load_processor", lambda model: object())
    monkeypatch.setattr(
        render_client,
        "_post",
        post or (lambda *a, **kw: httpx.Response(200, json={"token_ids": [1]})),
    )

    def fake_convert(trace_path, *, primary_id, **kwargs):
        if primary_id == "bad-trace":
            raise ValueError("broken trace")
        return [] if primary_id == "empty-trace" else [{"id": "row"}]

    monkeypatch.setattr(gat, "rows_from_pi_trace", fake_convert)
    calls = []

    def fake_generate(tasks, *, out_dir, **kwargs):
        calls.append({"out_dir": Path(out_dir), **kwargs})
        if on_generate is not None:
            on_generate(Path(out_dir))
        if results is not None:
            return results
        return [
            {
                "instance_id": "task-1",
                "trace_path": str(Path(out_dir) / "task-1" / "pi.jsonl"),
                "error": None,
            }
        ]

    monkeypatch.setattr(gat, "generate_traces", fake_generate)
    gat._run_generate(**params)
    return calls, output


class TestGenerateAgenticTracesCommand:
    def test_help(self):
        result = runner.invoke(app, ["generate-agentic-traces", "--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        for flag in (
            "--model",
            "--data",
            "--output",
            "--render-endpoint",
            "--pi-runtime",
            "--pi-endpoint",
            "--pi-provider",
            "--pi-model",
            "--workers",
            "--timeout",
            "--seq-length",
            "--limit",
            "--max-samples",
            "--tools",
            "--trace-dir",
            "--incremental-render",
            "--verify-branches",
            "--resume-from",
            "--keep-traces",
        ):
            assert flag in output
        assert "#prepare-the-pi-runtime" in output

    def test_missing_required_args(self):
        result = runner.invoke(app, ["generate-agentic-traces"])
        assert result.exit_code != 0
        assert "Missing option" in unstyled_output(result)

    def test_missing_single_required_arg(self):
        result = runner.invoke(
            app,
            [
                "generate-agentic-traces",
                "--model",
                "some/model",
                "--data",
                "tasks.jsonl",
                "--output",
                "out.jsonl",
                "--render-endpoint",
                "http://localhost:8000",
            ],
        )
        assert result.exit_code != 0
        assert "--pi-runtime" in unstyled_output(result)
        assert gat.PI_SETUP_DOCS in unstyled_output(result)


def test_incremental_render_flushes_before_slow_trace_finishes(tmp_path):
    slow_started = Event()
    release_slow = Event()
    first = {"instance_id": "first", "trace_path": "first.jsonl"}
    second = {"instance_id": "second", "trace_path": "second.jsonl"}
    partial_path = tmp_path / "out.jsonl.partial.jsonl"

    def render(result):
        if result is first:
            slow_started.set()
            assert release_slow.wait(timeout=5)
        return [{"id": result["instance_id"]}]

    with gat._render_pipeline(render, partial_path) as (submit, get_rows):
        assert submit is not None
        submit(second)  # Finishes first, despite being second in the input.
        submit(first)
        try:
            assert slow_started.wait(timeout=5)
            assert json.loads(partial_path.read_text()) == {"id": "second"}
        finally:
            release_slow.set()
        rows, count = gat._convert_traces([first, second], get_rows, max_samples=1)
    assert rows == [{"id": "first"}]
    assert count == 1


class TestGenerateAgenticTracesRun:
    @pytest.mark.parametrize("row_mode", ["per_turn", "per_trace"])
    def test_render_preflight_uses_render_route_before_rollouts(
        self, tmp_path, monkeypatch, row_mode
    ):
        probes = []

        def post(url, *, json, timeout):
            assert url == "http://localhost:8000/v1/chat/completions/render"
            assert json["truncate_prompt_tokens"] == 128
            assert json["add_generation_prompt"] is True
            assert timeout == 5.0
            probes.append(url)
            return httpx.Response(200, json={"token_ids": [1]})

        def on_generate(_):
            assert len(probes) == 1

        run_generate(
            tmp_path, monkeypatch, post=post, on_generate=on_generate, row_mode=row_mode
        )

    @pytest.mark.parametrize(
        ("response", "message"),
        [
            (
                httpx.Response(403, text="Start vLLM with --enable-scale-out"),
                "--enable-scale-out",
            ),
            (httpx.Response(200, json={"token_ids": []}), "no token IDs"),
            (httpx.ConnectError("connection refused"), "connection refused"),
        ],
    )
    def test_failed_render_probe_stops_rollouts(
        self, tmp_path, monkeypatch, caplog, response, message
    ):
        def post(*args, **kwargs):
            if isinstance(response, Exception):
                raise response
            return response

        def on_generate(_):
            pytest.fail("rollouts started after preflight failed")

        with pytest.raises(typer.Exit) as exc:
            run_generate(tmp_path, monkeypatch, post=post, on_generate=on_generate)
        assert exc.value.exit_code == 1
        assert message in caplog.text

    def test_no_tasks_skips_render_preflight(self, tmp_path, monkeypatch):
        def post(*args, **kwargs):
            pytest.fail("render probe ran without tasks")

        with pytest.raises(typer.Exit):
            run_generate(tmp_path, monkeypatch, post=post, limit=0)

    def test_conversion_summary_counts_only_contributing_traces(
        self, tmp_path, monkeypatch, caplog
    ):
        results = [
            {"instance_id": task, "trace_path": "trace.jsonl"}
            for task in ("bad-trace", "empty-trace", "good-trace", "skipped-trace")
        ]
        results.extend(
            {
                "instance_id": f"bad-rollout-{index}",
                "error": "failed",
                "error_kind": kind,
            }
            for index, kind in enumerate(("checkout", "timeout", "checkout"))
        )
        with caplog.at_level("INFO"):
            run_generate(tmp_path, monkeypatch, results=results, max_samples=1)
        assert "Rollouts: 4 succeeded, 3 failed (2 checkout, 1 timeout)" in caplog.text
        assert (
            "Conversion: 1 produced rows, 1 failed, 1 produced no rows, 1 skipped"
            in caplog.text
        )
        assert "Wrote 1 row(s) from 1 trace(s)" in caplog.text

    def test_failed_tasks_manifest_can_be_retried(self, tmp_path, monkeypatch):
        trace_dir = tmp_path / "traces"
        failed = [
            {"instance_id": "task-1", "error": "Pi timed out", "error_kind": "timeout"}
        ]
        with pytest.raises(typer.Exit):
            run_generate(
                tmp_path, monkeypatch, results=failed, trace_dir=str(trace_dir)
            )

        manifest = trace_dir / "failed_tasks.jsonl"
        row = json.loads(manifest.read_text())
        assert row["error"] == "Pi timed out"
        assert row["error_kind"] == "timeout"
        assert gat.load_trace_tasks([str(manifest)]) == [
            {
                "instance_id": "task-1",
                "image_name": "fixture",
                "problem_statement": "Fix it",
            }
        ]
        run_generate(tmp_path, monkeypatch, trace_dir=str(trace_dir))
        assert not manifest.exists()

    def test_pi_model_defaults_to_target_model(self, tmp_path, monkeypatch):
        calls, _ = run_generate(tmp_path, monkeypatch)

        assert calls[0]["pi_model"] == "Qwen/Qwen3-32B"

    def test_explicit_pi_model_is_preserved(self, tmp_path, monkeypatch):
        calls, _ = run_generate(tmp_path, monkeypatch, pi_model="served-name")

        assert calls[0]["pi_model"] == "served-name"

    @pytest.mark.parametrize(
        ("option", "value"),
        [("limit", -1), ("max_samples", -1)],
    )
    def test_negative_limits_are_rejected(self, tmp_path, monkeypatch, option, value):
        with pytest.raises(typer.BadParameter, match=f"--{option.replace('_', '-')}"):
            run_generate(tmp_path, monkeypatch, **{option: value})

    @pytest.mark.parametrize(
        ("option", "value"), [("row_mode", "unknown"), ("seq_length", 0)]
    )
    def test_invalid_row_settings_fail_before_preflight(
        self, tmp_path, monkeypatch, option, value
    ):
        def post(*args, **kwargs):
            pytest.fail("render probe ran with invalid row settings")

        with pytest.raises(typer.BadParameter, match=f"--{option.replace('_', '-')}"):
            run_generate(tmp_path, monkeypatch, post=post, **{option: value})

    @pytest.mark.parametrize("missing", [{}, {"task-image": ["task-1", "task-2"]}])
    def test_branch_preflight(self, tmp_path, monkeypatch, caplog, missing):
        checked: list[str] = []

        def find_missing(tasks):
            checked.extend(task["instance_id"] for task in tasks)
            return missing

        def on_generate(_):
            assert checked == ["task-1"]
            assert not missing, "rollouts started despite missing branches"

        monkeypatch.setattr(gat, "find_missing_branches", find_missing)
        kwargs = {"verify_branches": True, "on_generate": on_generate}
        if missing:
            with pytest.raises(typer.Exit) as exc:
                run_generate(tmp_path, monkeypatch, **kwargs)
            assert exc.value.exit_code == 1
            assert "task-image: task-1, task-2" in caplog.text
        else:
            run_generate(tmp_path, monkeypatch, **kwargs)

    def test_resume_file_is_forwarded(self, tmp_path, monkeypatch):
        resume_from = tmp_path / "progress.json"
        calls, _ = run_generate(tmp_path, monkeypatch, resume_from=resume_from)
        assert calls[0]["resume_from"] == resume_from

    def test_resume_requires_retaining_traces(self, tmp_path, monkeypatch):
        with pytest.raises(typer.BadParameter, match="--keep-traces"):
            run_generate(
                tmp_path,
                monkeypatch,
                resume_from=tmp_path / "progress.json",
                keep_traces=False,
            )

    def test_no_keep_traces_removes_only_created_dirs(self, tmp_path, monkeypatch):
        trace_dir = tmp_path / "traces"
        trace_dir.mkdir()
        (trace_dir / "notes.txt").write_text("keep")

        def on_generate(out_dir):
            (out_dir / "task-1").mkdir(parents=True)
            (out_dir / "task-1" / "pi.jsonl").write_text("{}")

        run_generate(
            tmp_path,
            monkeypatch,
            trace_dir=str(trace_dir),
            keep_traces=False,
            on_generate=on_generate,
        )

        assert trace_dir.is_dir()
        assert (trace_dir / "notes.txt").read_text() == "keep"
        assert not (trace_dir / "task-1").exists()

    def test_no_keep_traces_keeps_output_under_trace_dir(self, tmp_path, monkeypatch):
        trace_dir = tmp_path / "traces"
        trace_dir.mkdir()
        output = trace_dir / "out.jsonl"

        def on_generate(out_dir):
            (out_dir / "task-1").mkdir(parents=True)

        run_generate(
            tmp_path,
            monkeypatch,
            output=output,
            trace_dir=str(trace_dir),
            keep_traces=False,
            on_generate=on_generate,
        )

        assert output.is_file()

    def test_no_keep_traces_removes_new_trace_dir(self, tmp_path, monkeypatch):
        trace_dir = tmp_path / "traces"

        def on_generate(out_dir):
            (out_dir / "task-1").mkdir(parents=True)

        run_generate(
            tmp_path,
            monkeypatch,
            trace_dir=str(trace_dir),
            keep_traces=False,
            on_generate=on_generate,
        )

        assert not trace_dir.exists()


@pytest.mark.parametrize("bad_runtime", ["missing", "broken"])
def test_failed_pi_preflight_links_docs_and_stops_rollouts(
    tmp_path, monkeypatch, bad_runtime
):
    runtime = tmp_path / "pi-runtime"
    if bad_runtime == "broken":
        bin_dir = runtime / "bin"
        bin_dir.mkdir(parents=True)
        for name in ("node", "pi", "rg"):
            executable = bin_dir / name
            executable.touch(mode=0o755)

    def fail_probe(path, tasks):
        assert path == runtime
        assert tasks == [{"image_name": "task-image"}]
        raise RuntimeError("Exec format error")

    def unexpected(*args, **kwargs):
        pytest.fail("rollouts started after Pi preflight failed")

    monkeypatch.setattr(gat, "_preflight_render", lambda *a: None)
    monkeypatch.setattr(
        gat, "load_trace_tasks", lambda _: [{"image_name": "task-image"}]
    )
    monkeypatch.setattr(gat, "verify_pi_runtime_in_images", fail_probe)
    monkeypatch.setattr(gat, "generate_traces", unexpected)
    monkeypatch.setattr(gat, "load_processor", unexpected)
    output = tmp_path / "out.jsonl"
    result = runner.invoke(
        app,
        [
            "generate-agentic-traces",
            "--model",
            "some/model",
            "--data",
            "tasks.jsonl",
            "--output",
            str(output),
            "--render-endpoint",
            "http://localhost:8000",
            "--pi-runtime",
            str(runtime),
        ],
    )
    assert result.exit_code == 1
    assert gat.PI_SETUP_DOCS in unstyled_output(result)
    assert ("not a directory" if bad_runtime == "missing" else "Exec format error") in (
        unstyled_output(result)
    )
    assert not output.exists()
