# prepare-data

Converts on-policy target-model data into the format consumed by speculator training. It accepts either:

1. Natural-language conversations whose assistant responses were produced by the target model.
2. Speculator-format rows that already contain `input_ids` and `loss_mask`.

For natural-language conversations, `prepare_data.py` asks the target model's vLLM `/render` endpoint to apply the serving chat template, tokenize each assistant turn, and derive its loss mask. Rendering only converts the data's representation: it does not generate responses or turn an arbitrary dataset into on-policy data.

The output is ready for online training or offline hidden-state generation.

## Basic Usage

Given a natural-language JSONL file such as:

```json
{"conversations":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hello! How can I help?"}]}
```

where the assistant response came from the target model:

```bash
speculators prepare-data \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --data ./on_policy_conversations.jsonl \
  --render-endpoint http://localhost:8000 \
  --output ./training_data \
  --max-samples 5000
```

`--render-endpoint` is not needed when every input row already contains `input_ids` and `loss_mask`. For conversation inputs, launch the rendering vLLM server with `--max-model-len` greater than `prepare-data --seq-length` so the render endpoint has room for an output token. If the server reports `max_tokens must be at least 1`, increase `--max-model-len`, relaunch vLLM, and rerun `prepare-data`.

### Rendering without a vLLM server

Rendering only applies the serving chat template and tokenizes -- it never runs the model. Pass `--render-endpoint local` to do that in-process with the target model's own tokenizer, no vLLM server required:

```bash
speculators prepare-data \
  --model /path/to/target-model \
  --data ./on_policy_conversations.jsonl \
  --render-endpoint local \
  --output ./training_data
```

vLLM's `/render` endpoint applies the same template with the same tokenizer files. The in-process path mirrors vLLM message normalization for text conversations (tool-call argument parsing, developer-to-system conversion when the template lacks developer support, and text-part joining for string-format templates while preserving content-part lists for templates that iterate over `message.content`); prefer a served `/render` endpoint when exact parity for multimodal or custom server-side normalization is required. Multimodal conversations (images, video, audio) still require a vLLM server, since the in-process path has no multimodal processor.

## Arguments

### Model Arguments

- **`--model`** (str, required) HuggingFace model ID or local path for the target model.

  Example: `meta-llama/Llama-3.1-8B-Instruct`

- **`--trust-remote-code`** (flag) Allow executing code from HF Hub when loading the target model's processor.

### Data Arguments

- **`--data`** (str, required, repeatable) On-policy target-model data. Use a local JSON/JSONL file or directory, or an `hf:` dataset spec. Use multiple times to combine datasets.

  Example: `--data ./target_responses.jsonl --data hf:my-org/more-target-responses`

  Natural-language input uses a `conversations` or `messages` column and requires `--render-endpoint`. Assistant responses must already have been produced by the target model. Sources mixing the two column formats must be passed as separate `--data` arguments. Tool-calling datasets may also include a separate `tools` column. Speculator-format input uses `input_ids` and `loss_mask`.

- **`--seq-length`** (int, default: `8192`) Maximum sequence length for each sample. Longer samples will be truncated.

- **`--max-samples`** (int, default: `None`) Maximum number of samples to process. If `None`, processes all samples.

- **`--token-freq-path`** (str, default: `{output}/token_freq.pt`) Path to save token frequency distribution. Defaults to `token_freq.pt` in the output directory.

- **`--skip-token-freq` / `--no-skip-token-freq`** (default: skip) Whether to skip computing the token frequency distribution. Pass `--no-skip-token-freq` if you will train with a reduced draft vocab (`speculators train --draft-vocab-size`), which builds its vocab mapping from this file.

- **`--render-endpoint`** (str, default: `None`) Base URL of the target model's running vLLM server (e.g. `http://localhost:8000`), or `local` to render in-process with the target model's tokenizer without starting a server (text-only). The instance launched for hidden-state extraction ([launch_vllm.py](launch_vllm.md)) serves this too, so no second server is needed. Pass the base URL only: `/v1/chat/completions/render` is appended to it, so the `/v1`-suffixed form that [data_generation_offline.py](data_generation_offline.md) `--endpoint` takes will 404. Required for natural-language conversations; omit it when every input already contains `input_ids` and `loss_mask`.

- **`--minimum-valid-tokens`** (int, default: `None`) Drop samples whose loss mask contains fewer than this many trainable tokens.

### Output Arguments

- **`--output`** (str, default: `./output`) Directory to save the processed dataset.

- **`--overwrite`** (flag) Forcibly rerun preprocessing and overwrite existing content in output directory.

- **`--allow-empty-output`** (flag) Allow writing an empty preprocessed dataset. By default raises when normalization or filtering removes every sample.

### Processing Arguments

- **`--seed`** (int, default: `0`) Random seed for reproducibility. Must match the seed used in other scripts.

- **`--num-preprocessing-workers`** (int, default: a shared render budget using 75% of available CPUs, at most `128`) Number of CPU processes for dataset preprocessing. Each worker blocks on one render call at a time, so for natural-language input this is also the render concurrency. The default assumes roughly four CPUs per preprocessing worker, including the vLLM front end and native runtime threads.

  [launch_vllm.py](launch_vllm.md) derives a matching front end from the same affinity-aware CPU count. On the standard 384-CPU H100 node, the defaults resolve to `72` workers and `18` API servers with `2` renderer threads each, leaving headroom for native runtime threads and other application work. Smaller hosts scale down automatically.

## Full Example

```bash
speculators prepare-data \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --data ./target_responses_part1.jsonl \
  --data ./target_responses_part2.jsonl \
  --render-endpoint http://localhost:8000 \
  --output ./prepared_data \
  --seq-length 4096 \
  --max-samples 10000 \
  --num-preprocessing-workers 16
```
