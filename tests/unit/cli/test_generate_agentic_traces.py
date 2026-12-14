"""Help and argument-parsing tests for ``generate-agentic-traces``.

The Docker SDK loads only when a task runs, so these tests exercise just the CLI
surface, with no docker, network, or model downloads.
"""

import hashlib
import io
import json
import os
import tarfile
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


def fake_which(name, path=None):
    return "/usr/bin/npm" if name == "npm" else None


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
        assert "setup-pi" in output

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


class TestSetupPiCommand:
    def test_help(self):
        result = runner.invoke(app, ["generate-agentic-traces", "setup-pi", "--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        for flag in ("--path", "-p", "--node-version", "--force", "--yes"):
            assert flag in output


class TestSetupPiConfirmation:
    def test_defaults_to_no(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            gat, "_install_pi", lambda *a: pytest.fail("should not install")
        )
        result = runner.invoke(
            app,
            ["generate-agentic-traces", "setup-pi", "--path", str(tmp_path / "rt")],
            input="n\n",
        )
        assert result.exit_code != 0
        assert "Aborted." in unstyled_output(result)

    def test_yes_skips_prompt(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(gat, "_install_pi", lambda *a: calls.append(a))
        result = runner.invoke(
            app,
            [
                "generate-agentic-traces",
                "setup-pi",
                "--path",
                str(tmp_path / "rt"),
                "--yes",
            ],
        )
        assert result.exit_code == 0
        assert calls


class TestInstallPi:
    def test_installed_runtime_is_left_alone(self, tmp_path, monkeypatch):
        pi_launcher = tmp_path / "bin" / "pi"
        pi_launcher.parent.mkdir()
        pi_launcher.touch()
        monkeypatch.setattr(
            gat, "_download_node", lambda *a: pytest.fail("should not download")
        )
        monkeypatch.setattr(
            gat.subprocess,
            "run",
            lambda *a, **k: gat.subprocess.CompletedProcess(a[0], 0, "1.0.0", ""),
        )

        gat._install_pi(tmp_path, "v24.22.2", force=False)

        assert pi_launcher.exists()

    def test_unusable_installed_runtime_exits(self, tmp_path, monkeypatch):
        pi_launcher = tmp_path / "bin" / "pi"
        pi_launcher.parent.mkdir()
        pi_launcher.touch()
        monkeypatch.setattr(
            gat.subprocess,
            "run",
            lambda *a, **k: gat.subprocess.CompletedProcess(a[0], 1, "", "boom"),
        )

        with pytest.raises(typer.Exit):
            gat._install_pi(tmp_path, "v24.22.2", force=False)

    def test_non_runtime_directory_requires_force(self, tmp_path):
        (tmp_path / "notes.txt").write_text("keep me")

        with pytest.raises(typer.BadParameter, match="--force"):
            gat._install_pi(tmp_path, "v24.22.2", force=False)

        assert (tmp_path / "notes.txt").exists()

    def test_force_replaces_directory_and_links_pi(self, tmp_path, monkeypatch):
        (tmp_path / "old.txt").write_text("old")

        def fake_download(version, destination):
            (destination / "bin").mkdir()
            (destination / "bin" / "node").touch()

        monkeypatch.setattr(gat, "_download_node", fake_download)
        monkeypatch.setattr(gat.shutil, "which", fake_which)
        monkeypatch.setattr(
            gat, "_install_ripgrep", lambda dest: dest.write_bytes(b"rg")
        )
        monkeypatch.setattr(
            gat.subprocess,
            "run",
            lambda *a, **k: gat.subprocess.CompletedProcess(a[0], 0, "", ""),
        )

        gat._install_pi(tmp_path, "v24.22.2", force=True)

        assert not (tmp_path / "old.txt").exists()
        launcher = tmp_path / "bin" / "pi"
        assert launcher.is_symlink()
        assert launcher.readlink().as_posix() == "../node_modules/.bin/pi"
        assert (tmp_path / "bin" / "rg").read_bytes() == b"rg"

    @pytest.mark.parametrize("valid", [True, False])
    def test_installs_only_checksum_verified_ripgrep(
        self, tmp_path, monkeypatch, valid
    ):
        release = f"ripgrep-{gat.RIPGREP_VERSION}-x86_64-unknown-linux-musl"
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            member = tarfile.TarInfo(f"{release}/rg")
            member.size = 2
            tar.addfile(member, io.BytesIO(b"rg"))
        data = archive.getvalue()
        sha256 = hashlib.sha256(data).hexdigest() if valid else "0" * 64

        def download(url, *, timeout):
            assert url.endswith(f"/{gat.RIPGREP_VERSION}/{release}.tar.gz")
            return io.BytesIO(data)

        monkeypatch.setattr(gat, "_node_platform", lambda: "linux-x64")
        monkeypatch.setitem(gat._RIPGREP_ASSETS, "linux-x64", ("x86_64", sha256))
        monkeypatch.setattr(gat.urllib.request, "urlopen", download)
        rg = tmp_path / "rg"
        if valid:
            gat._install_ripgrep(rg)
            assert rg.read_bytes() == b"rg"
            assert os.access(rg, os.X_OK)
        else:
            with pytest.raises(typer.BadParameter, match="SHA-256 mismatch"):
                gat._install_ripgrep(rg)
            assert not rg.exists()

    def test_version_failure_exits(self, tmp_path, monkeypatch):
        def fake_download(version, destination):
            (destination / "bin").mkdir()

        commands = []

        def fake_run(command, *args, **kwargs):
            commands.append(command)
            returncode = 0 if "--version" not in command else 1
            return gat.subprocess.CompletedProcess(command, returncode, "", "boom")

        monkeypatch.setattr(gat, "_download_node", fake_download)
        monkeypatch.setattr(gat.shutil, "which", fake_which)
        monkeypatch.setattr(gat, "_install_ripgrep", lambda dest: None)
        monkeypatch.setattr(gat.subprocess, "run", fake_run)

        with pytest.raises(typer.Exit):
            gat._install_pi(tmp_path, "v24.22.2", force=False)

        assert commands[0][-1] == "@earendil-works/pi-coding-agent@1.5.0"
        assert "--version" in commands[1]
