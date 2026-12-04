"""vLLM plugin (entry point group ``vllm.general_plugins``): registers this
package's models with vLLM in every vLLM process."""


def register() -> None:
    from vllm import ModelRegistry  # noqa: PLC0415

    if "Qwen3ForBranchPrefill" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "Qwen3ForBranchPrefill",
            "hs_connectors.branch_prefill:Qwen3ForBranchPrefill",
        )
