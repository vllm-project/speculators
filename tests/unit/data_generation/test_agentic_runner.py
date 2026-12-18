import json
import shlex
import subprocess
import sys
import types
from pathlib import Path

import pytest

from speculators.data_generation import agentic_runner
from speculators.data_generation.agentic_runner import (
    build_pi_prompt,
    generate_traces,
    load_trace_tasks,
    run_pi_trace,
)

PROBLEM_STATEMENT = "Fix the bug."
VALID = {
    "instance_id": "acme__pkg.abc123.1",
    "image_name": "acme-pkg:latest",
    "problem_statement": PROBLEM_STATEMENT,
    "repo": "acme/pkg",
    "FAIL_TO_PASS": ["tests/test_x.py::test_x"],
}


def test_load_trace_tasks_from_json_skips_malformed(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            [
                VALID,
                {"instance_id": "no-image", "problem_statement": "x"},
                {"image_name": "img", "problem_statement": "x"},
            ]
        )
    )

    tasks = load_trace_tasks([str(path)])

    assert tasks == [VALID]


def test_load_trace_tasks_from_jsonl_and_directory(tmp_path):
    valid = {**VALID, "instance_id": "other"}
    (tmp_path / "a.jsonl").write_text(
        json.dumps(VALID) + "\n" + "{not json}\n" + json.dumps(valid) + "\n"
    )

    tasks = load_trace_tasks([str(tmp_path)])

    assert [t["instance_id"] for t in tasks] == [VALID["instance_id"], "other"]
    assert tasks[0]["FAIL_TO_PASS"] == VALID["FAIL_TO_PASS"]


def test_load_trace_tasks_from_hf_spec(monkeypatch):
    captured: dict[str, str | None] = {}

    def fake_load_dataset(
        hf_id: str, name: str | None = None, split: str | None = None
    ):
        captured.update(hf_id=hf_id, name=name, split=split)
        return [dict(VALID)]

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(load_dataset=fake_load_dataset),
    )

    tasks = load_trace_tasks(["hf:org/data:subset:validation"])

    assert tasks == [VALID]
    assert captured == {"hf_id": "org/data", "name": "subset", "split": "validation"}


def test_load_trace_tasks_skips_duplicate_instance_ids(tmp_path):
    duplicate = {**VALID, "problem_statement": "A different bug."}
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([VALID, duplicate]))

    tasks = load_trace_tasks([str(path)])

    assert tasks == [VALID]


@pytest.mark.parametrize(
    "instance_id",
    ["/etc/passwd", "../escape", "a/b", "a\\b", ".", "..", "", "trailing/"],
)
def test_load_trace_tasks_skips_unsafe_instance_ids(tmp_path, instance_id):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([{**VALID, "instance_id": instance_id}, VALID]))

    tasks = load_trace_tasks([str(path)])

    assert tasks == [VALID]


def test_load_trace_tasks_keeps_swe_smith_instance_id(tmp_path):
    task = {
        **VALID,
        "instance_id": "pytest-dev__iniconfig.16793ead.combine_file__abc123",
    }
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([task]))

    assert load_trace_tasks([str(path)]) == [task]


@pytest.mark.parametrize("problem", [None, "missing", "not_executable", "external"])
def test_validate_pi_runtime(tmp_path, problem):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("node", "rg"):
        (bin_dir / name).touch(mode=0o755)
    launcher = bin_dir / "pi"
    if problem == "external":
        launcher.symlink_to("/usr/bin/env")
    elif problem == "not_executable":
        launcher.touch(mode=0o644)
    elif problem is None:
        package_launcher = tmp_path / "node_modules" / ".bin" / "pi"
        package_launcher.parent.mkdir(parents=True)
        package_launcher.touch(mode=0o755)
        launcher.symlink_to("../node_modules/.bin/pi")

    if problem is None:
        assert agentic_runner.validate_pi_runtime(tmp_path) == tmp_path
    else:
        with pytest.raises(ValueError, match="bin/pi"):
            agentic_runner.validate_pi_runtime(tmp_path)


@pytest.mark.parametrize("broken", [False, True])
def test_verify_pi_runtime_checks_each_image_once(tmp_path, monkeypatch, broken):
    images = []

    def run(argv, **kwargs):
        assert "--platform=linux/amd64" in argv
        assert "--network=none" in argv
        assert f"--volume={tmp_path}:/opt/pi-runtime:ro" in argv
        image = argv[argv.index("--") + 1]
        images.append(image)
        for name in ("node", "pi", "rg"):
            assert f"/opt/pi-runtime/bin/{name} --version" in argv[-1]
        if broken:
            return subprocess.CompletedProcess(argv, 126, "", "Exec format error")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(agentic_runner, "_require_docker_cli", lambda: "/bin/docker")
    monkeypatch.setattr(agentic_runner.subprocess, "run", run)
    tasks = [{"image_name": name} for name in ("a", "a", "b")]
    if broken:
        with pytest.raises(RuntimeError, match="in a .*Exec format error"):
            agentic_runner.verify_pi_runtime_in_images(tmp_path, tasks)
        assert images == ["a"]
    else:
        agentic_runner.verify_pi_runtime_in_images(tmp_path, tasks)
        assert images == ["a", "b"]


def test_find_missing_branches_checks_each_image_once(monkeypatch):
    calls = []
    refs = {
        "image-a": "refs/heads/task-1\nrefs/heads/task-20\n",
        "image-b": "refs/heads/task-3\n",
    }

    def run(argv, **kwargs):
        image = argv[argv.index("--") + 1]
        calls.append(image)
        assert argv[-5:] == [
            "-C",
            "/testbed",
            "for-each-ref",
            "--format=%(refname)",
            "refs/heads/",
        ]
        return subprocess.CompletedProcess(argv, 0, refs[image], "")

    monkeypatch.setattr(agentic_runner.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(agentic_runner.subprocess, "run", run)
    tasks = [
        {"image_name": "image-a", "instance_id": "task-1"},
        {"image_name": "image-a", "instance_id": "task-2"},
        {"image_name": "image-b", "instance_id": "task-3"},
    ]
    assert agentic_runner.find_missing_branches(tasks) == {"image-a": ["task-2"]}
    assert calls == ["image-a", "image-b"]


def test_build_pi_prompt_includes_problem_and_workdir():
    prompt = build_pi_prompt(VALID)

    assert "/testbed" in prompt
    assert PROBLEM_STATEMENT in prompt


class _FakeContainer:
    def __init__(self):
        self.started = False
        self.removed = False

    def start(self):
        self.started = True

    def remove(self, force=False):
        self.removed = force


class _FakeContainers:
    def __init__(self, container):
        self.container = container
        self.create_kwargs = None

    def create(self, **kwargs):
        self.create_kwargs = kwargs
        return self.container


def _fake_docker(monkeypatch):
    container = _FakeContainer()
    containers = _FakeContainers(container)
    module = types.SimpleNamespace(
        from_env=lambda: types.SimpleNamespace(containers=containers)
    )
    monkeypatch.setitem(sys.modules, "docker", module)
    monkeypatch.setattr(agentic_runner.shutil, "which", lambda _: "/usr/bin/docker")
    return container, containers


def _run_kwargs(tmp_path, **overrides):
    runtime = tmp_path / "runtime"
    runtime.mkdir(exist_ok=True)
    kwargs = {
        "pi_runtime": runtime,
        "out_dir": tmp_path / "out",
        "pi_endpoint": "http://host.docker.internal:8000/v1",
        "pi_provider": "vllm",
        "pi_model": "test-model",
        "tools": "read,bash,edit,write",
        "timeout": 10,
    }
    kwargs.update(overrides)
    return kwargs


_GOOD_TRACE = (
    b'{"type":"agent_end","messages":'
    b'[{"role":"assistant","stopReason":"stop","responseId":"reply"}]}\n'
)
_GOOD_CAPTURE = (
    b'{"id":"reply","prompt_token_ids":[1,2]}\n'
    b'{"id":"reply","token_ids":[3],"finish_reason":"stop"}\n'
)


def _fake_exec(container_name, argv, *, timeout=None):
    if argv[0] == "cat":
        outputs = {
            "/tmp/pi.jsonl": _GOOD_TRACE,
            "/tmp/pi.err": b"",
            "/tmp/pi.rc": b"0\n",
            "/tmp/speculators-token-ids.jsonl": _GOOD_CAPTURE,
        }
        return subprocess.CompletedProcess(argv, 0, outputs[argv[1]], b"")
    if argv[:2] == ["git", "-C"] and "diff" in argv:
        return subprocess.CompletedProcess(argv, 0, b"diff --git a/f b/f\n", b"")
    return subprocess.CompletedProcess(argv, 0, b"", b"")


def test_run_pi_trace_without_docker(tmp_path, monkeypatch):
    container, containers = _fake_docker(monkeypatch)
    monkeypatch.setattr(agentic_runner, "_docker_exec", _fake_exec)

    result = run_pi_trace(VALID, **_run_kwargs(tmp_path))

    run_dir = tmp_path / "out" / VALID["instance_id"]
    assert result["error"] is None
    assert result["instance_id"] == VALID["instance_id"]
    assert (run_dir / "prompt.txt").read_text() == build_pi_prompt(VALID)
    models = json.loads((run_dir / "pi-home" / "models.json").read_text())
    provider = models["providers"]["vllm"]
    assert provider["baseUrl"] == "http://host.docker.internal:8000/v1"
    assert provider["models"][0]["id"] == "test-model"
    settings = json.loads((run_dir / "pi-home" / "settings.json").read_text())
    assert settings["defaultProjectTrust"] == "always"
    assert settings["defaultTools"] == ["read", "bash", "edit", "write"]
    assert settings["compaction"] == {"enabled": False}
    assert (run_dir / "pi.jsonl").read_bytes() == _GOOD_TRACE
    assert (run_dir / "token_ids.jsonl").read_bytes() == _GOOD_CAPTURE
    assert result["patch_path"] == str(run_dir / "patch.diff")
    assert (run_dir / "patch.diff").read_text() == "diff --git a/f b/f\n"
    assert container.started
    assert container.removed
    assert containers.create_kwargs["extra_hosts"] == {
        "host.docker.internal": "host-gateway"
    }


def test_bundled_ripgrep_takes_precedence_over_cached_copy(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)
    monkeypatch.setattr(agentic_runner, "_docker_exec", _fake_exec)
    kwargs = _run_kwargs(tmp_path)
    runtime_bin = kwargs["pi_runtime"] / "bin"
    runtime_bin.mkdir()
    (runtime_bin / "rg").touch()
    managed_bin = kwargs["out_dir"] / VALID["instance_id"] / "pi-home" / "bin"
    managed_bin.mkdir(parents=True)
    (managed_bin / "rg").touch()
    (managed_bin / "fd").touch()

    assert run_pi_trace(VALID, **kwargs)["error"] is None
    assert not (managed_bin / "rg").exists()
    assert (managed_bin / "fd").exists()


def test_run_pi_trace_requires_docker_cli(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)
    monkeypatch.setattr(agentic_runner.shutil, "which", lambda _: None)

    with pytest.raises(RuntimeError, match="docker.*not on PATH"):
        run_pi_trace(VALID, **_run_kwargs(tmp_path))


@pytest.mark.parametrize(
    "instance_id", ["/etc/passwd", "../escape", "a/b", "a\\b", ".", "..", ""]
)
def test_run_pi_trace_rejects_unsafe_instance_id(tmp_path, monkeypatch, instance_id):
    container, containers = _fake_docker(monkeypatch)
    monkeypatch.setattr(agentic_runner, "_docker_exec", _fake_exec)
    task = {**VALID, "instance_id": instance_id}
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="instance_id"):
        run_pi_trace(task, **_run_kwargs(tmp_path))

    assert containers.create_kwargs is None
    assert not container.started
    assert not out_dir.exists()


def test_run_pi_trace_quotes_shell_arguments(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)
    calls = []

    def recording_exec(container_name, argv, *, timeout=None):
        calls.append(argv)
        return _fake_exec(container_name, argv, timeout=timeout)

    monkeypatch.setattr(agentic_runner, "_docker_exec", recording_exec)

    run_pi_trace(
        VALID,
        **_run_kwargs(
            tmp_path,
            pi_provider="my provider",
            pi_model="model; rm -rf /",
            tools="read, bash",
        ),
    )

    pi_cmd = next(argv[-1] for argv in calls if argv[:2] == ["/bin/sh", "-lc"])
    tokens = shlex.split(pi_cmd)
    assert "my provider" in tokens
    assert "model; rm -rf /" in tokens
    assert tokens[tokens.index("--tools") + 1] == "read, bash"
    assert "@/run-input/prompt.txt" in tokens
    assert tokens[tokens.index("--extension") + 1] == "/run-input/capture-token-ids.mjs"
    assert "/opt/pi-runtime/bin/pi" in tokens
    assert pi_cmd.startswith("cd /testbed && PATH=/opt/pi-runtime/bin:")
    assert pi_cmd.count("> /tmp/pi.jsonl") == 1


def test_run_pi_trace_captures_staged_and_unstaged_changes(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)
    calls = []

    def recording_exec(container_name, argv, *, timeout=None):
        calls.append(argv)
        return _fake_exec(container_name, argv, timeout=timeout)

    monkeypatch.setattr(agentic_runner, "_docker_exec", recording_exec)

    run_pi_trace(VALID, **_run_kwargs(tmp_path))

    diff_calls = [argv for argv in calls if argv[3:4] == ["diff"]]
    assert diff_calls == [["git", "-C", "/testbed", "diff", "HEAD"]]


def test_run_pi_trace_classifies_checkout_failure(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)

    def missing_branch(name, argv, **kwargs):
        assert argv == [
            "git",
            "-C",
            "/testbed",
            "switch",
            "--no-guess",
            "--",
            VALID["instance_id"],
        ]
        return subprocess.CompletedProcess(argv, 1, b"", b"missing branch")

    monkeypatch.setattr(agentic_runner, "_docker_exec", missing_branch)
    result = run_pi_trace(VALID, **_run_kwargs(tmp_path))
    assert result["error_kind"] == "checkout"
    assert (
        f"git switch {VALID['instance_id']} failed: missing branch" in result["error"]
    )


def test_run_pi_trace_sets_error_on_nonzero_rc(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)

    def failing_exec(container_name, argv, *, timeout=None):
        if argv[0] == "cat" and argv[1] == "/tmp/pi.rc":
            return subprocess.CompletedProcess(argv, 0, b"3\n", b"")
        return _fake_exec(container_name, argv, timeout=timeout)

    monkeypatch.setattr(agentic_runner, "_docker_exec", failing_exec)

    result = run_pi_trace(VALID, **_run_kwargs(tmp_path))

    assert result["error"] == "Pi exited with code 3"
    assert result["error_kind"] == "pi"
    assert (tmp_path / "out" / VALID["instance_id"] / "pi.rc").read_text() == "3\n"


@pytest.mark.parametrize(
    ("artifact", "content", "error"),
    [
        ("pi.jsonl", None, "Missing or empty Pi trace"),
        ("pi.jsonl", b"", "Missing or empty Pi trace"),
        ("pi.rc", None, "Missing or invalid Pi exit status"),
        ("pi.rc", b"not a status", "Missing or invalid Pi exit status"),
    ],
)
def test_run_pi_trace_requires_fresh_artifacts(
    tmp_path, monkeypatch, artifact, content, error
):
    _fake_docker(monkeypatch)
    run_dir = tmp_path / "out" / VALID["instance_id"]
    run_dir.mkdir(parents=True)
    old_artifact = run_dir / artifact
    old_artifact.write_bytes(
        b"0\n" if artifact == "pi.rc" else b'{"type":"agent_end"}\n'
    )

    def missing_artifact(container_name, argv, *, timeout=None):
        if argv == ["cat", f"/tmp/{artifact}"]:
            return subprocess.CompletedProcess(argv, int(content is None), content, b"")
        return _fake_exec(container_name, argv, timeout=timeout)

    monkeypatch.setattr(agentic_runner, "_docker_exec", missing_artifact)
    result = run_pi_trace(VALID, **_run_kwargs(tmp_path))

    assert error in result["error"]
    assert result["error_kind"] == "artifact"
    if content is None:
        assert not old_artifact.exists()
    else:
        assert old_artifact.read_bytes() == content


def test_missing_capture_does_not_reuse_stale_ids(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)
    kwargs = _run_kwargs(tmp_path)
    prior = kwargs["out_dir"] / VALID["instance_id"] / "token_ids.jsonl"
    prior.parent.mkdir(parents=True)
    prior.write_bytes(_GOOD_CAPTURE)

    def without_capture(name, argv, *, timeout=None):
        if argv == ["cat", "/tmp/speculators-token-ids.jsonl"]:
            return subprocess.CompletedProcess(argv, 1, b"", b"not found")
        return _fake_exec(name, argv, timeout=timeout)

    monkeypatch.setattr(agentic_runner, "_docker_exec", without_capture)
    resume = tmp_path / "resume.json"
    (result,) = generate_traces([VALID], workers=1, resume_from=resume, **kwargs)
    assert result["error_kind"] == "token_ids"
    assert not prior.exists()
    assert json.loads(resume.read_text()) == {}


@pytest.mark.parametrize("stop_reason", ["error", "aborted", None])
def test_zero_exit_does_not_checkpoint_failed_response(
    tmp_path, monkeypatch, stop_reason
):
    _fake_docker(monkeypatch)
    messages = [{"role": "assistant", "stopReason": stop_reason}] if stop_reason else []
    trace = (json.dumps({"type": "agent_end", "messages": messages}) + "\n").encode()

    def fake_exec(container_name, argv, *, timeout=None):
        if argv == ["cat", "/tmp/pi.jsonl"]:
            return subprocess.CompletedProcess(argv, 0, trace, b"")
        return _fake_exec(container_name, argv, timeout=timeout)

    monkeypatch.setattr(agentic_runner, "_docker_exec", fake_exec)
    resume = tmp_path / "resume.json"
    kwargs = _run_kwargs(tmp_path)
    (result,) = generate_traces([VALID], workers=1, resume_from=resume, **kwargs)

    assert result["error_kind"] == "pi"
    assert (
        f"stopReason={stop_reason!r}" if stop_reason else "No assistant response"
    ) in result["error"]
    assert Path(result["trace_path"]).read_bytes() == trace
    assert json.loads(resume.read_text()) == {}


def test_run_pi_trace_keeps_timeout_error_on_nonzero_rc(tmp_path, monkeypatch):
    _fake_docker(monkeypatch)

    def timed_out_exec(container_name, argv, *, timeout=None):
        if argv[:2] == ["/bin/sh", "-lc"]:
            raise subprocess.TimeoutExpired(argv, timeout)
        return _fake_exec(container_name, argv, timeout=timeout)

    monkeypatch.setattr(agentic_runner, "_docker_exec", timed_out_exec)

    result = run_pi_trace(VALID, **_run_kwargs(tmp_path))

    assert result["error"] == "TimeoutExpired: Pi exceeded 10s"
    assert result["error_kind"] == "timeout"


def test_generate_traces_isolates_failures(tmp_path, monkeypatch, caplog):
    def fake_run(task, **kwargs):
        if task["instance_id"] == "boom":
            raise RuntimeError("container failed")
        return {"instance_id": task["instance_id"], "error": None}

    monkeypatch.setattr(agentic_runner, "run_pi_trace", fake_run)
    monkeypatch.setattr(agentic_runner, "as_completed", reversed)
    tasks = [VALID, {**VALID, "instance_id": "boom"}]

    completed = []

    def on_result(result):
        assert (tmp_path / result["instance_id"] / "result.json").is_file()
        completed.append(result["instance_id"])

    with caplog.at_level("INFO"):
        results = generate_traces(
            tasks, out_dir=tmp_path, workers=2, timeout=1, on_result=on_result
        )

    assert completed == ["boom", VALID["instance_id"]]
    assert "Trace 1/2 completed: boom" in caplog.text
    assert f"Trace 2/2 completed: {VALID['instance_id']}" in caplog.text
    assert [r["instance_id"] for r in results] == [VALID["instance_id"], "boom"]
    by_id = {r["instance_id"]: r for r in results}
    assert by_id[VALID["instance_id"]]["error"] is None
    assert "container failed" in by_id["boom"]["error"]
    assert by_id["boom"]["error_kind"] == "setup"
    for task in tasks:
        assert (tmp_path / task["instance_id"] / "result.json").exists()


def test_generate_traces_resumes_only_successful_rollouts(tmp_path, monkeypatch):
    resume_from = tmp_path / "progress.json"
    out_dir = tmp_path / "out"
    tasks = [{**VALID, "instance_id": name} for name in ("done", "failed", "pending")]

    def result_for(name, error=None):
        if not error:
            capture = out_dir / name / "token_ids.jsonl"
            capture.parent.mkdir(parents=True, exist_ok=True)
            capture.write_bytes(_GOOD_CAPTURE)
            capture.with_name("pi.jsonl").write_bytes(_GOOD_TRACE)
        return {
            "instance_id": name,
            "trace_path": str(out_dir / name / "pi.jsonl"),
            "error": error,
        }

    def interrupted_run(task, **kwargs):
        name = task["instance_id"]
        if name == "pending":
            assert set(json.loads(resume_from.read_text())) == {"done"}
            raise KeyboardInterrupt
        return result_for(name, "Pi failed" if name == "failed" else None)

    monkeypatch.setattr(agentic_runner, "run_pi_trace", interrupted_run)
    with pytest.raises(KeyboardInterrupt):
        generate_traces(tasks, out_dir=out_dir, workers=1, resume_from=resume_from)

    def finish_run(task, **kwargs):
        assert task["instance_id"] != "done"
        return result_for(task["instance_id"])

    monkeypatch.setattr(agentic_runner, "run_pi_trace", finish_run)
    results = generate_traces(
        tasks, out_dir=out_dir, workers=2, resume_from=resume_from
    )

    assert [r["instance_id"] for r in results] == ["done", "failed", "pending"]
    assert set(json.loads(resume_from.read_text())) == {"done", "failed", "pending"}
    assert results[0]["trace_path"] == str(out_dir / "done" / "pi.jsonl")


def test_resume_reruns_trace_from_before_token_capture(tmp_path, monkeypatch):
    trace = tmp_path / "pi.jsonl"
    trace.write_bytes(_GOOD_TRACE)
    resume = tmp_path / "progress.json"
    resume.write_text(json.dumps({VALID["instance_id"]: {"trace_path": str(trace)}}))
    calls = []

    def run(task, **kwargs):
        calls.append(task["instance_id"])
        return {"instance_id": task["instance_id"], "error": "simulated failure"}

    monkeypatch.setattr(agentic_runner, "run_pi_trace", run)
    generate_traces([VALID], out_dir=tmp_path, workers=1, resume_from=resume)
    assert calls == [VALID["instance_id"]]


def test_generate_traces_reports_result_write_failure(tmp_path, monkeypatch):
    def fake_run(task, **kwargs):
        return {"instance_id": task["instance_id"], "error": None}

    monkeypatch.setattr(agentic_runner, "run_pi_trace", fake_run)
    blocked = tmp_path / VALID["instance_id"]
    blocked.write_text("not a directory")
    other = {**VALID, "instance_id": "other"}

    results = generate_traces([VALID, other], out_dir=tmp_path, workers=1, timeout=1)

    by_id = {r["instance_id"]: r for r in results}
    assert "result.json" in by_id[VALID["instance_id"]]["error"]
    assert by_id[VALID["instance_id"]]["error_kind"] == "result_write"
    assert by_id["other"]["error"] is None
    assert (tmp_path / "other" / "result.json").exists()
