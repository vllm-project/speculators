"""vLLM plugins of hs_connectors, one package per speculator algorithm that needs
server-side support. Each is a ``vllm.general_plugins`` entry point, so vLLM loads
it in every process of every server where hs_connectors is installed: a plugin
must do nothing unless the server opts in (an environment variable), and import
nothing from vLLM until then."""
