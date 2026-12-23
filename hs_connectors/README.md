# hs_connectors

`hs_connectors` is a lightweight package that enables the transfer of hidden states between vLLM and Speculators training processes during both online and offline training. It provides a pluggable backend system where each backend registers itself via `@HiddenStatesBackend.register(name)` and exposes hooks for CLI argument injection and configuration, so that training and serving scripts can discover and configure backends without hardcoding.

The package should be installed alongside Speculators as well as within the same environment as vLLM.

## Backends

### Filesystem

The filesystem backend enables the transfer of hidden states between vLLM and Speculators on a single node with a shared filesystem. Hidden states are serialized as safetensors files with file-lock synchronization to prevent partial reads. Cached samples are stored by index and can be reused across training runs.

Large hidden-state pools can put significant pressure on the host page cache. Set `HS_FADVISE_DONTNEED=1` to issue `POSIX_FADV_DONTNEED` when a sample is loaded. Because safetensors' default mmap backend returns lazy views, this hint evicts pages that are already resident at load time (for example from an earlier epoch); pages faulted in later while consuming the returned tensors may remain cached. For per-sample eviction after the tensors are released, use the opt-in read-only views loader, which issues the hint from its mapping finalizer. Files smaller than 64 MiB are skipped; override the threshold with `HS_FADVISE_MIN_BYTES`.

### Mooncake

The Mooncake backend enables multi-node training by transferring hidden states between vLLM and Speculators across nodes over TCP, RDMA, or Ascend, without requiring a shared filesystem. It uses a Mooncake distributed key-value store where each sample is written as a single object under a sanitized request ID; the put is atomic, so the object becoming visible means the sample is complete and ready for consumption. This follows a similar pattern to disaggregated prefill and decode.

When using this backend, install the Mooncake transfer engine separately: `mooncake-transfer-engine` for CUDA, `mooncake-transfer-engine-cuda13` for CUDA 13.x, or `mooncake-transfer-engine-npu` for Ascend NPUs.
