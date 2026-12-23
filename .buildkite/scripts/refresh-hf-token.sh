#!/usr/bin/env bash
set -euo pipefail

: "${HF_OIDC_RESOURCE:?HF_OIDC_RESOURCE must be set}"
: "${HF_TOKEN_PATH:?HF_TOKEN_PATH must be set}"

refresh_token() {
  local oidc_token hf_token token_tmp

  oidc_token="$(buildkite-agent oidc request-token --audience https://huggingface.co)"
  hf_token="$(
    HF_OIDC_ID_TOKEN="${oidc_token}" \
      HF_OIDC_RESOURCE="${HF_OIDC_RESOURCE}" \
      hf auth token
  )"

  token_tmp="${HF_TOKEN_PATH}.tmp"
  umask 077
  printf '%s' "${hf_token}" > "${token_tmp}"
  mv -f -- "${token_tmp}" "${HF_TOKEN_PATH}"
}

case "${1:-}" in
  once)
    refresh_token
    ;;
  loop)
    while sleep "${HF_TOKEN_REFRESH_INTERVAL_SECONDS:-2700}"; do
      refresh_token || echo "warning: Hugging Face token refresh failed; retrying later" >&2
    done
    ;;
  *)
    echo "Usage: $0 <once|loop>" >&2
    exit 2
    ;;
esac
