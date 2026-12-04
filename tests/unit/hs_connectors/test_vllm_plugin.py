"""hs_connectors' vLLM plugin is inert unless the server opts in to branch prefill.

vLLM loads general plugins in every process of every server, so each check runs in
a fresh interpreter: what the plugin imports and registers there is what a server
gets."""

import os
import subprocess
import sys

import pytest
from hs_connectors.vllm_plugin import BRANCH_PREFILL_ENV


def _run(code: str, opt_in: bool) -> str:
    env = {k: v for k, v in os.environ.items() if k != BRANCH_PREFILL_ENV}
    if opt_in:
        env[BRANCH_PREFILL_ENV] = "1"
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(  # noqa: S603 (this test's own code)
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    return result.stdout.strip().splitlines()[-1]


def test_plugin_is_inert_by_default():
    code = (
        "import sys\n"
        "from hs_connectors.vllm_plugin import register\n"
        "register()\n"
        "print(any(m == 'vllm' or m.startswith('vllm.') for m in sys.modules))"
    )
    assert _run(code, opt_in=False) == "False"


def test_plugin_registers_branch_prefill_when_asked():
    pytest.importorskip("vllm")
    code = (
        "from hs_connectors.vllm_plugin import register\n"
        "from vllm import ModelRegistry\n"
        "register()\n"
        "print('Qwen3ForBranchPrefill' in ModelRegistry.get_supported_archs())"
    )
    assert _run(code, opt_in=True) == "True"
    assert _run(code.replace("register()\n", ""), opt_in=False) == "False"
