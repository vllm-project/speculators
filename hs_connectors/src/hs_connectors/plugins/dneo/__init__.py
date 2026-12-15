"""DNeo plugin: server-side support for DNeo rejection-memory training.

With ``HS_CONNECTORS_BRANCH_PREFILL=1`` in the server's environment it registers
``Qwen3ForBranchPrefill``, the branch prefill of masked extraction
(``--memory-masked``). Without it, it imports nothing and leaves vLLM's model
registry untouched."""

import os

BRANCH_PREFILL_ENV = "HS_CONNECTORS_BRANCH_PREFILL"


def register() -> None:
    if os.environ.get(BRANCH_PREFILL_ENV) != "1":
        return
    from vllm import ModelRegistry  # noqa: PLC0415

    if "Qwen3ForBranchPrefill" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "Qwen3ForBranchPrefill",
            "hs_connectors.plugins.dneo.branch_prefill:Qwen3ForBranchPrefill",
        )
