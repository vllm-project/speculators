# generate-agentic-traces

Generates agentic execution traces with [Pi](https://github.com/earendil-works/pi) and converts them into speculator-format training rows.

For each task in a SWE-smith-style dataset, a Pi agent runs inside the task container against a vLLM-served target model and records its tool calls and observations as a raw trace. The command then renders and tokenizes each trace into rows with `input_ids` and `loss_mask` for `speculators train`.

The generated Pi settings disable automatic context compaction. Long rollouts may hit the model's context limit instead of compacting and continuing. If Pi does compact (for example, because of a project setting), conversion skips the trace rather than rendering a history different from the one the model saw.

```mermaid
flowchart LR
    A["--data\nSWE-smith tasks"] --> B["Pi agent in task container\nagainst vLLM endpoint"]
    B -- "raw traces" --> C["render + tokenize\n(--render-endpoint, --model)"]
    C -- "JSONL rows" --> D["--output\ntraces.jsonl"]
```

## Prerequisites

- The optional Docker dependency: `pip install 'speculators[agentic]'`. The command imports the Docker SDK only when a task runs, so `--help` and argument parsing work without the extra.
- The Docker CLI on `PATH`. The command checks for it before starting a container and fails if it is missing.
- A running vLLM server serving the target model, reachable from the host (used for rendering and tokenization) and from inside the task container (used by the agent). Start the server with `--enable-scale-out`, because the render step calls `/v1/chat/completions/render`, which otherwise returns `403` with `"Scale-out endpoints are disabled. Restart vllm serve with --enable-scale-out to enable them."`.
- A prepared Pi runtime directory (`--pi-runtime`). The next section shows how to install it.
- A container runtime able to start the SWE-smith task images. Missing task images are pulled on first use. Each image must have Git 2.23 or newer and a local branch named after the task's `instance_id`.

## Prepare the Pi runtime

Install the runtime with the built-in installer:

```bash
speculators generate-agentic-traces setup-pi --path ./pi-runtime
```

The installer downloads the pinned Node.js release, installs `@earendil-works/pi-coding-agent@1.5.0`, and bundles a checksum-verified static ripgrep 15.2.0 as `bin/rg`. It does not depend on `rg` being present on your PATH. It then runs `bin/pi --version` to check that the launcher starts. Point `--pi-runtime` at the resulting directory.

Options:

- `--path` / `-p` (default: `./pi-runtime`) Target directory.
- `--node-version` (default: `v24.22.2`) Node.js version to download.
- `--force` Replace an existing installation. Without it the installer leaves an existing directory alone, and it refuses to write into a non-empty directory that is not a Pi runtime.
- `--yes` / `-y` Skip the confirmation prompt. The prompt defaults to No and lists the Node, Pi, and ripgrep versions and whether an existing directory will be replaced.

The installer builds a runtime for the Linux host architecture (x86_64 or arm64). The runtime must match the task container architecture; the current SWE-smith runner uses x86_64 containers. Use `--force` to replace an older runtime. If you build one by hand, download Node, install the Pi package with `npm install --prefix`, symlink `bin/pi` to `../node_modules/.bin/pi`, and put a matching `rg` in `bin/`.

## Basic usage

```bash
speculators generate-agentic-traces setup-pi --path ./pi-runtime

speculators generate-agentic-traces \
  --model Qwen/Qwen3-32B \
  --data ./swe_smith_tasks.jsonl \
  --render-endpoint http://localhost:8000 \
  --pi-runtime ./pi-runtime \
  --output ./traces.jsonl
```

## Arguments

### Data arguments

- **`--model`** (str, required) HuggingFace model ID or local path for the target model. Used to load the tokenizer/processor that converts traces into rows.

- **`--data`** (str, repeatable, required) SWE-smith-style task datasets: a local JSON/JSONL file, a directory of them, a HuggingFace dataset id, or a `hf:` prefixed id.

- **`--limit`** (int, default: `None`) Run at most N tasks. Rejects negative values.

- **`--max-samples`** (int, default: `None`) Write at most N output rows. Rejects negative values.

### Agent arguments

- **`--pi-runtime`** (str, required) Path to the prepared Pi runtime. The directory must contain `bin/pi` and the Pi Node dependencies.

- **`--pi-endpoint`** (str, default: `http://host.docker.internal:8000/v1`) OpenAI-compatible endpoint as seen from inside the task container.

- **`--pi-provider`** (str, default: `vllm`) Pi provider name.

- **`--pi-model`** (str, default: `--model`) Model name exposed to Pi by that endpoint.

- **`--tools`** (str, default: `read,bash,edit,write`) Comma-separated list of tools enabled for the agent.

- **`--workers`** (int, default: `4`) Number of tasks run concurrently.

- **`--timeout`** (int, default: `900`) Per-task timeout in seconds.

- **`--verify-branches`** (flag) Before starting any rollouts, check for an exact local branch named after each selected task's `instance_id`. This pulls missing images and runs one Git ref listing per image. If any branches are missing, the command reports them by image and exits without generating traces.

### Rendering and output arguments

- **`--render-endpoint`** (str, required) Base URL of the vLLM server used to render traces (e.g. `http://localhost:8000`).

- **`--seq-length`** (int, default: `32768`) Positive maximum sequence length of an output row, used for the render probe and both row modes.

- **`--row-mode`** (`per_turn` or `per_trace`, default: `per_turn`) `per_turn` writes one row per assistant turn. `per_trace` merges the turn loss masks into one row when each rendered turn is a token prefix of the last rendered turn, avoiding repeated history. If a template rewrites earlier turns, the command keeps separate rows and marks them `per_turn_fallback`. Only supervised tokens within `--seq-length` are retained.

- **`--incremental-render`** (flag) Render completed traces in one background worker while other rollouts continue. Rows are appended to `<output>.partial.jsonl` in completion order and are readable during the run. The preview is uncapped; `--max-samples` and input ordering still apply to the final `--output`. The preview is removed after a successful write and reset when the next incremental run starts.

- **`--output`** (str, required) Output JSONL path, e.g. `traces.jsonl`. Parent directories are created.

- **`--trace-dir`** (str, default: `<output>.traces`) Directory holding the raw traces.

- **`--keep-traces` / `--no-keep-traces`** (default: keep) Keep the raw trace directory after conversion. With `--no-keep-traces`, the command removes only the per-task trace directories it created. It leaves the output file and unrelated entries in place.

## Retry failed rollouts

If any rollouts fail, the command writes `<trace-dir>/failed_tasks.jsonl` after the rollout phase, even if no training rows are produced. It contains the original task fields plus `error` and `error_kind` and can be passed directly to `--data` to retry those tasks. The rollout summary counts failures by cause, such as checkout, timeout, or Pi errors. A rollout requires both a zero Pi exit status and a completed assistant response without an error or abort; a zero exit status alone is not enough. Use a different `--output` for a retry-only run if you want to preserve the original rows. The manifest does not include conversion failures, and a rollout batch with no failures removes any previous manifest in the same trace directory.

## Resume rollouts

Add `--resume-from rollout-progress.json` to the initial command and reuse that file when restarting. The command saves successful rollout results there as they finish. On restart it matches them by `instance_id`, runs the remaining tasks, and rebuilds the output JSONL from both old and new traces. Rendering starts over, even if the interrupted run had already started conversion.

Resume requires `--keep-traces` (the default) and a checkpoint path distinct from `--output`. Use the checkpoint only with compatible tasks and rollout settings, and keep the original raw traces in place: the command trusts saved results and does not verify their configuration or trace contents. Without `--resume-from`, all selected tasks run as usual.

To resume a run that did not use this option, you can build a checkpoint from its successful per-task `result.json` files: use a JSON object keyed by `instance_id`, with the result record as the value and an absolute `trace_path` in each record.

## Output format

Rows are in speculator format, one row per training segment of a trace:

```json
{
  "id": "instance-abc_0",
  "primary_id": "instance-abc",
  "input_ids": [151644, 872, ...],
  "loss_mask": [0, 0, ..., 1, 1],
  "text": "<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...",
  "metadata": {}
}
```

- `primary_id` is the task's instance id; `id` is unique per output row.
- `loss_mask` is `0` over prompt/environment observation tokens and `1` over tokens generated by the target model.
- `text` is a human-readable decode of `input_ids`, for review only.

Before starting rollouts, the command probes the render endpoint and loads the processor. During rollouts it logs completed tasks, then reports rollout and conversion outcomes separately. It skips failed tasks and unconvertible traces and writes the remaining rows. If it produces no rows, it exits with a non-zero status.

The output file can be passed directly to `speculators train`, alongside hidden states generated with `speculators generate-offline-data`.
