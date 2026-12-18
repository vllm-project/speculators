<div align="center">

![Speculators logo](./docs/assets/branding/speculators-logo-white.svg#gh-dark-mode-only) ![Speculators logo](./docs/assets/branding/speculators-logo-black.svg#gh-light-mode-only)

[![License](https://img.shields.io/github/license/vllm-project/speculators.svg)](https://github.com/vllm-project/speculators/blob/main/LICENSE) [![Python Versions](https://img.shields.io/badge/Python-3.11--3.13-orange)](https://pypi.org/project/speculators/) [![docs](https://img.shields.io/badge/docs-Speculators-blue)](https://docs.vllm.ai/projects/speculators/en/latest/) [![dashboard](https://img.shields.io/badge/dashboard-Speculators-blueviolet)](https://neuralmagic.github.io/speculators-dashboard/) [![PyPI](https://img.shields.io/pypi/v/speculators.svg)](https://pypi.org/project/speculators/) [![tests](https://badge.buildkite.com/ec24a960c7238e18953364f4e7117a5301185b37e60283b5b0.svg?branch=main)](https://buildkite.com/vllm/speculators)

</div>

<p align="center">
  <b>English</b> · <a href="https://github.com/vllm-project/speculators/blob/main/README.zh.md">简体中文</a>
</p>

## Overview

Speculators is a library for training speculative decoding draft models that deploy directly to LLM inference engines like vLLM. Speculative decoding is a lossless technique that speeds up LLM inference by using a smaller, faster draft model (i.e. "the speculator") to propose tokens, which are then verified by the larger base model, reducing latency without compromising output quality. The speculator intelligently drafts multiple tokens ahead of time, and the base model verifies them in a single forward pass. This approach boosts performance without sacrificing output quality, as every accepted token is guaranteed to match what the main model would have generated on its own.

Speculators standardizes this process by providing a productionized end-to-end framework to train draft models with reusable formats and tools. Trained models can seamlessly run in vLLM, enabling the deployment of speculative decoding in production-grade inference servers.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/speculators/main/docs/assets/branding/speculators-user-flow-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/vllm-project/speculators/main/docs/assets/branding/speculators-user-flow-light.svg" />
    <img alt="Speculators user flow diagram" src="https://raw.githubusercontent.com/vllm-project/speculators/main/docs/assets/branding/speculators-user-flow-light.svg" />
  </picture>
</p>

______________________________________________________________________

💬 Join us on the [vLLM Community Slack](https://inviter.co/vllm-slack) and share your questions, thoughts, or ideas in:

- `#speculators`
- `#feat-spec-decode`

🎥 Watch our Office Hours presentation: [Video](https://www.youtube.com/live/2ISAr_JVGLs) | [Slides](https://docs.google.com/presentation/d/1s4eAb7v-rdZt8smyULBJWGXjJXrgFTZWnwqYa2-h1l4/edit?slide=id.g3365e070742_6_0#slide=id.g3365e070742_6_0)

______________________________________________________________________

## Find a Trained Speculator

Looking for a ready-to-use speculator? Browse trained models and their evaluation results on the [Speculators Dashboard](https://neuralmagic.github.io/speculators-dashboard/).

## 🚀 What's New!

Big updates have landed in Speculators! To get a more in-depth look, check out the [Speculators documentation](https://docs.vllm.ai/projects/speculators/en/latest/).

Some of the exciting new features include:

- **[LiLiCorr Training Support](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/lilicorr/)**: Added the LiLiCorr algorithm, which reuses the DFlash backbone and adds only a candidate-lattice reranker head that scores each block's per-slot top-k candidates jointly, so serving commits a consistent greedy path instead of independent per-position top-1 tokens. Select it with `--speculator-type lilicorr`; it requires the full verifier vocabulary. ([#1391](https://github.com/vllm-project/speculators/pull/1391))
- **Modular DFlash Architecture**: Refactored the DFlash family into a shared backbone class, unified block layouts and forward logic across DFlash-style algorithms, combined block metrics, and added a `BackboneOutput` contract. New algorithms like LiLiCorr now inherit the backbone and supply only their head, losses, and metrics. ([#1431](https://github.com/vllm-project/speculators/pull/1431), [#1433](https://github.com/vllm-project/speculators/pull/1433), [#1435](https://github.com/vllm-project/speculators/pull/1435), [#1549](https://github.com/vllm-project/speculators/pull/1549))
- **GLM-5 Dense MLA Drafts**: `--draft-arch dense_mla` trains DFlash or DSpark drafts with a Dense MLA decoder whose compressed KV cache layout matches GLM-5.x verifiers, which is what decode-context parallelism shards. The algorithm is unchanged; only the attention implementation and export contract differ. ([#1053](https://github.com/vllm-project/speculators/pull/1053))
- **Memory-Efficient Fused Losses**: The `fused_linear` loss computes draft and verifier logits in chunks instead of materializing full token-by-vocabulary tensors, cutting peak memory several-fold on large vocabularies. Drafts that share the verifier's output head can also compute logit differences directly, and async data loading keeps the GPU fed. ([#1389](https://github.com/vllm-project/speculators/pull/1389), [#1390](https://github.com/vllm-project/speculators/pull/1390), [#1424](https://github.com/vllm-project/speculators/pull/1424), [#1310](https://github.com/vllm-project/speculators/pull/1310))
- **AIPerf-Based Evaluation**: Acceptance and speedup evaluation now runs on AIPerf, with native dataset loading, concurrency sweeps, speculative-decoding metrics, and plotting. Baseline throughput and sweep runs without speculative decoding are also supported. ([#1322](https://github.com/vllm-project/speculators/pull/1322), [#1220](https://github.com/vllm-project/speculators/pull/1220))

______________________________________________________________________

## Key Features

- **Offline Training Data Generation using vLLM:** Enable the generation of hidden states using vLLM. Data samples are saved to disk and can be used for draft model training.
- **Draft Model Training Support:** E2E training support of single and multi-layer draft models. Training is supported for MoE, non-MoE, and Vision Language models.
- **Standardized, Extensible Format:** Provides a Hugging Face-compatible format for defining speculative models, with tools to convert from external research repositories into a standard speculators format for easy adoption.
- **Seamless vLLM Integration:** Built for direct deployment into vLLM, enabling low-latency, production-grade inference with minimal overhead.

> [!TIP]
> Read more about Speculators features in this [vLLM blog post](https://blog.vllm.ai/2025/12/13/speculators-v030.html).

## vLLM Inference

Models trained through Speculators can run seamlessly in vLLM using a simple `vllm serve <speculator_model>` command. This will run the model in vLLM using default arguments, defined in the `speculator_config` of the model's config.json.

```bash
vllm serve RedHatAI/Qwen3-8B-speculator.eagle3
```

### Performance Benchmarking

Served models can then be benchmarked using [GuideLLM](https://github.com/vllm-project/guidellm), enabled by the benchmarking tooling in [`scripts/evaluate`](https://github.com/vllm-project/speculators/tree/main/scripts/evaluate). Below, we show sample benchmark results for [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) with a trained DSpark speculator, [RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark), and show further optimization by combining it with the quantized FP8 verifier, [RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8), on Hopper GPUs.

<p align="center">
  <img alt="HumanEval benchmark results comparing DSpark and FP8+DSpark speculative decoding" src="docs/assets/humaneval_dspark_fp8_dspark.png" width=180%>
</p>

<p align="center">
  <img alt="Math reasoning benchmark results comparing DSpark and FP8+DSpark speculative decoding" src="docs/assets/math_reasoning_dspark_fp8_dspark.png" width=180%>
</p>

## Additional Utility Scripts

- [Regenerate responses to enhance your training data](https://github.com/vllm-project/speculators/tree/main/scripts/response_regeneration)

## Getting Started

### Installation

#### Prerequisites

Before installing, ensure you have the following:

- **Operating System:** Linux or macOS
- **Python:** 3.11 or higher
- **Package Manager:** pip (recommended) or conda

#### Install from PyPI (Recommended)

Install the latest stable release from PyPI:

```bash
pip install speculators
```

#### Install from Source

For the latest development version or to contribute to the project:

```bash
git clone https://github.com/vllm-project/speculators.git
cd speculators

pip install -e .
```

For development with additional tools:

```bash
pip install -e ".[dev]"
```

#### Verify Installation

You can verify your installation by checking the version:

```bash
speculators --version
```

Or by importing the package in Python:

```python
import speculators

print(speculators.__version__)
```

## License

Speculators is licensed under the [Apache License 2.0](https://github.com/vllm-project/speculators/blob/main/LICENSE).

## Cite

If you find Speculators helpful in your research or projects, please consider citing it:

```bibtex
@misc{speculators2025,
  title={Speculators: A Unified Library for Speculative Decoding Algorithms in LLM Serving},
  author={Red Hat},
  year={2025},
  howpublished={\url{https://github.com/vllm-project/speculators}},
}
```
