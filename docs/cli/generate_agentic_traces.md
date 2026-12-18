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
- A prepared Pi runtime directory (`--pi-runtime`). Follow [Prepare the Pi runtime](#prepare-the-pi-runtime) before running generation.
- A container runtime able to start the SWE-smith task images. Missing task images are pulled on first use. Each image must have Git 2.23 or newer and a local branch named after the task's `instance_id`.

## Prepare the Pi runtime

Speculators does not install [Pi](https://github.com/earendil-works/pi), Node.js, or ripgrep. It mounts the directory you supply via `--pi-runtime` read-only at `/opt/pi-runtime` in each task container. A host-global `pi`, `node`, or `rg` is not used in place of the bundled executables.

The task containers run as **Linux x86_64 (`linux/amd64`)**, regardless of your host architecture. Use Linux x86_64 binaries and install the Pi npm dependencies in a Linux x86_64 environment. On an ARM host you can prepare the runtime on a Linux x86_64 machine and copy it over, preserving symlinks and executable permissions. Docker on the rollout host must still be able to run `linux/amd64` images (for example, using emulation).

### Install Node.js, Pi, and ripgrep

Run this in Bash on a Linux x86_64 machine with `curl`, `tar` (including xz support), `sha256sum`, and internet access. Start with a new directory. The example pins Node.js, Pi, and ripgrep to the versions used by this workflow.

```bash
set -euo pipefail
mkdir ./pi-runtime
runtime=$(cd ./pi-runtime && pwd)
node_version=v24.22.2
node_archive="node-${node_version}-linux-x64.tar.xz"
node_url="https://nodejs.org/dist/${node_version}"
rg_version=15.2.0
rg_release="ripgrep-${rg_version}-x86_64-unknown-linux-musl"

(
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  cd "$tmp"

  curl -fsSLO "${node_url}/${node_archive}"
  curl -fsSLO "${node_url}/SHASUMS256.txt"
  grep -F "  ${node_archive}" SHASUMS256.txt | sha256sum --check
  tar -xJf "$node_archive" --strip-components=1 -C "$runtime"

  curl -fsSLO "https://github.com/BurntSushi/ripgrep/releases/download/${rg_version}/${rg_release}.tar.gz"
  printf '%s  %s\n' \
    '33e15bcf1624b25cdd2a55813a47a2f95dbe126268203e76aa6a585d1e7b149c' \
    "${rg_release}.tar.gz" | sha256sum --check
  tar -xzf "${rg_release}.tar.gz" "${rg_release}/rg"
  install -m 0755 "${rg_release}/rg" "$runtime/bin/rg"
)

PATH="$runtime/bin:$PATH" "$runtime/bin/npm" install --prefix "$runtime" \
  --ignore-scripts --save-exact @earendil-works/pi-coding-agent@1.5.0
ln -s ../node_modules/.bin/pi "$runtime/bin/pi"
```

Pass the runtime root, not its `bin/` directory or the Pi executable. It should contain the following (plus other files from the installation):

```text
pi-runtime/
├── bin/
│   ├── node
│   ├── pi -> ../node_modules/.bin/pi
│   └── rg
└── node_modules/
    ├── .bin/pi
    └── @earendil-works/pi-coding-agent/
```

### Verify the runtime

Use an `image_name` from your dataset in place of `YOUR_TASK_IMAGE`. This checks the binaries with the same read-only mount and architecture used for rollouts, without making any model requests:

```bash
docker run --rm --platform linux/amd64 --network none \
  -v "$(pwd)/pi-runtime:/opt/pi-runtime:ro" \
  -e HOME=/tmp -e PI_CODING_AGENT_DIR=/tmp/pi-agent \
  --workdir /tmp --entrypoint /bin/sh YOUR_TASK_IMAGE -ec '
    export PATH=/opt/pi-runtime/bin:$PATH
    node --version
    pi --version
    rg --version
  '
```

Generation checks the runtime files before loading tasks and repeats the version checks in each distinct selected task image before launching any rollouts. Docker may pull missing images during this check. A missing or unusable runtime stops the command with a nonzero exit status and a link to this section.

- **Missing or not executable:** Check that `--pi-runtime` points to the runtime root, that `bin/pi` is a relative symlink to `../node_modules/.bin/pi`, and that the bundle has executable files and intact npm dependencies. Rebuild in a fresh directory if a prior install stopped partway through.
- **`Exec format error`:** Check that you downloaded the Linux x86_64 builds and that Docker can run `linux/amd64` task images.
- **`GLIBC_* not found` or another loader error:** The Node binary must be compatible with the task image's Linux userspace. Check inside the task image, not just on the host.

## Basic usage

```bash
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

- **`--pi-runtime`** (str, required) Path to the [prepared Pi runtime](#prepare-the-pi-runtime). The directory must contain executable `bin/node`, `bin/pi`, and `bin/rg` and the Pi Node dependencies.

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
