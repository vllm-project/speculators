#!/usr/bin/env bash
set -euo pipefail

TEST_TYPE="${1:?Usage: run-tests.sh <unit|integration|smoke|e2e|regression|multi_gpu>}"

PYTEST_EXTRA_ARGS=()
case "${TEST_TYPE}" in
  unit)       TEST_PATH="tests/unit" ;;
  integration) TEST_PATH="tests/integration" ;;
  smoke)      TEST_PATH="tests/e2e/smoke" ;;
  e2e)        TEST_PATH="tests/e2e"; PYTEST_EXTRA_ARGS+=(-m "not regression") ;;
  regression) TEST_PATH="tests/e2e"; PYTEST_EXTRA_ARGS+=(-m "regression") ;;
  multi_gpu)  TEST_PATH="tests/e2e"; PYTEST_EXTRA_ARGS+=(-m "multi_gpu") ;;
  *) echo "Unknown test type: ${TEST_TYPE}" >&2; exit 1 ;;
esac

echo "~~~ :computer: System info"
cat /etc/issue
df -h

export TQDM_DISABLE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

SETUP_START=${SECONDS}

echo "--- :package: Installing system packages"
git fetch --tags --unshallow 2>/dev/null || git fetch --tags
apt-get update -qq > /dev/null 2>&1 && apt-get install -y -qq curl g++ gcc make python3-dev
curl -LsSf https://astral.sh/uv/install.sh | sh

export LD_LIBRARY_PATH=/usr/local/nvidia/lib64
export PATH="$HOME/.local/bin:/usr/local/nvidia/bin:$PATH"

echo "~~~ GPU info"
nvidia-smi

echo "--- :python: Setting up Python environment"
export UV_NO_PROGRESS=1
export UV_CACHE_DIR="$PWD/.uv-cache"
uv venv testvenv --python "${PYTHON_VERSION}"
source testvenv/bin/activate

export UV_TORCH_BACKEND=cu130
export HF_HOME=/model-cache
uv pip install .[dev]

# Keep the one-hour Hugging Face credential fresh for long-running test jobs.
export HF_TOKEN_PATH="${TMPDIR:-/tmp}/hf-token-${BUILDKITE_JOB_ID:-$$}"
unset HF_TOKEN
.buildkite/scripts/refresh-hf-token.sh once
.buildkite/scripts/refresh-hf-token.sh loop &
HF_TOKEN_REFRESH_PID=$!

# shellcheck disable=SC2317  # Invoked indirectly by the EXIT trap.
cleanup_hf_auth() {
  kill "${HF_TOKEN_REFRESH_PID}" 2>/dev/null || true
  wait "${HF_TOKEN_REFRESH_PID}" 2>/dev/null || true
  rm -f -- "${HF_TOKEN_PATH}" "${HF_TOKEN_PATH}.tmp"
}
trap cleanup_hf_auth EXIT

# The refresh process inherited the resource; test processes should use only
# the rotated token file instead of attempting another exchange themselves.
unset HF_OIDC_ID_TOKEN HF_OIDC_RESOURCE

if [ -n "${TRANSFORMERS_VERSION:-}" ] && [ "${TRANSFORMERS_VERSION}" != "latest" ]; then
  if [ "${TRANSFORMERS_VERSION}" = "main" ]; then
    uv pip install --reinstall "transformers @ git+https://github.com/huggingface/transformers.git@main"
  else
    uv pip install --reinstall "transformers${TRANSFORMERS_VERSION}"
  fi
fi

if [[ "${TEST_TYPE}" =~ ^(smoke|e2e|regression|multi_gpu)$ ]]; then
  echo "--- :zap: Setting up vLLM environment"
  uv venv vllm_venv --python "${PYTHON_VERSION}"
  VLLM_VENV_PYTHON="$PWD/vllm_venv/bin/python"

  # vllm/torch require setuptools but don't explicitly depend on it for Python <= 3.11
  if [[ "${PYTHON_VERSION}" =~ 3.1[01] ]]; then
    uv pip install --python "${VLLM_VENV_PYTHON}" setuptools
  fi

  # Keep nvcc/cccl aligned with cu130 until vLLM bumps past humming-kernels 0.1.19 (vllm-project/vllm#72692)
  CUDA_TOOLCHAIN_PIN="cuda-toolkit[cudart,cccl,nvcc,nvrtc]==13.0.*"
  if [ "${VLLM_VERSION:-}" = "latest" ]; then
    UV_TORCH_BACKEND=cu130 uv pip install --python "${VLLM_VENV_PYTHON}" vllm \
      "${CUDA_TOOLCHAIN_PIN}"
  else
    UV_TORCH_BACKEND=cu130 uv pip install --python "${VLLM_VENV_PYTHON}" vllm \
      "${CUDA_TOOLCHAIN_PIN}" \
      --extra-index-url https://wheels.vllm.ai/nightly/cu130
  fi

  if [ "${TEST_TYPE}" = "e2e" ]; then
    echo "--- :link: Installing hs_connectors dependencies"
    apt-get install -y -qq libibverbs1 ibverbs-providers libnuma1
    uv pip install .[mooncake-cuda13]
    uv pip install --python "${VLLM_VENV_PYTHON}" mooncake-transfer-engine-cuda13 ./hs_connectors
  fi

  echo "~~~ :page_facing_up: Speculators environment"
  uv pip freeze

  echo "~~~ :page_facing_up: vLLM environment"
  uv pip freeze --python "${VLLM_VENV_PYTHON}"

  export VLLM_PYTHON="${VLLM_VENV_PYTHON}"
  export VLLM_USE_FLASHINFER_SAMPLER=0
fi

SETUP_ELAPSED=$(( SECONDS - SETUP_START ))

echo "--- :mag: Installed versions"
echo "Python:        $(python --version 2>&1)"
echo "Speculators:   $(python -c 'from importlib.metadata import version; print(version("speculators"))' 2>/dev/null || echo 'N/A')"
echo "Transformers:  $(python -c 'import transformers; print(transformers.__version__)' 2>/dev/null || echo 'N/A')"
echo "PyTorch:       $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'N/A')"
if [ -n "${VLLM_PYTHON:-}" ]; then
  echo "vLLM:          $("${VLLM_PYTHON}" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo 'N/A')"
fi
echo "Setup time:    ${SETUP_ELAPSED}s"

echo "+++ :test_tube: Running ${TEST_TYPE} tests"
if [ -n "${VLLM_PYTHON:-}" ]; then
  VLLM_BIN_DIR="$(dirname "${VLLM_PYTHON}")"
  export PATH="$PATH:${VLLM_BIN_DIR}"
fi
PYTEST_EXIT=0
python -m pytest -ra "${TEST_PATH}" "${PYTEST_EXTRA_ARGS[@]}" || PYTEST_EXIT=$?

if [ "${PYTEST_EXIT}" -ne 0 ]; then
  echo "^^^ +++ :rotating_light: ${TEST_TYPE} tests failed"
fi

if [ -n "${SPECULATORS_METRICS_DIR:-}" ] && [ -d "${SPECULATORS_METRICS_DIR}" ]; then
  echo "--- :bar_chart: Pushing CI metrics"
  python scripts/ci/push_metrics.py push-dir "${SPECULATORS_METRICS_DIR}" --target metrics.json \
    || echo "warning: metrics push failed (exit $?), continuing"
fi

TOTAL_ELAPSED=${SECONDS}

# Post a build annotation summarizing test results
if command -v buildkite-agent &>/dev/null; then
  if [ "${PYTEST_EXIT}" -eq 0 ]; then
    STYLE="success"
    ICON="✅"
  else
    STYLE="error"
    ICON="❌"
  fi
  JOB_ID="${BUILDKITE_JOB_ID:-local}"
  buildkite-agent annotate --style "${STYLE}" --context "test-results-${JOB_ID}" <<EOF || true
${ICON} **${TEST_TYPE} tests** (py${PYTHON_VERSION}) — exit code ${PYTEST_EXIT} (setup ${SETUP_ELAPSED}s, total ${TOTAL_ELAPSED}s)
EOF
fi

exit "${PYTEST_EXIT}"
