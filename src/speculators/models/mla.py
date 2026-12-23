"""Configuration and verifier adaptation for dense MLA decoder layers."""

from typing import Any


def mla_kwargs_from_verifier(verifier_config: Any, num_layers: int) -> dict[str, Any]:
    """Copy dense MLA ranks/head dims from a GLM-5 / DeepSeek-style verifier.

    ``verifier_config`` is duck-typed (``PretrainedConfig`` or a namespace
    with the same attributes). Returns ``DeepseekV3Config`` kwargs;
    ``qk_head_dim`` is derived by the config.
    """
    required = (
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
    )
    missing = [
        name for name in required if getattr(verifier_config, name, None) is None
    ]
    if missing:
        raise ValueError(
            "--draft-arch dense_mla requires verifier MLA fields "
            f"{missing}. Use a GLM-5 / DeepSeek-style verifier, "
            "or --draft-arch qwen3."
        )
    qk_nope = int(verifier_config.qk_nope_head_dim)
    qk_rope = int(verifier_config.qk_rope_head_dim)
    qk_head_dim = getattr(verifier_config, "qk_head_dim", None)
    if qk_head_dim is None:
        qk_head_dim = qk_nope + qk_rope
    else:
        qk_head_dim = int(qk_head_dim)
        # Some transformers versions (e.g. 5.5.x GlmMoe) clobber
        # ``qk_rope_head_dim`` with ``head_dim`` / ``qk_nope``. Recover from
        # the qk_head_dim invariant: qk_head = nope + rope.
        if qk_nope + qk_rope != qk_head_dim:
            qk_rope = qk_head_dim - qk_nope
    v_head_dim = getattr(verifier_config, "v_head_dim", None)
    if v_head_dim is None:
        v_head_dim = qk_head_dim
    return {
        "first_k_dense_replace": num_layers,
        "n_routed_experts": 0,
        "n_shared_experts": 0,
        "num_experts_per_tok": 0,
        "moe_intermediate_size": 0,
        "n_group": None,
        "topk_group": None,
        "norm_topk_prob": False,
        "routed_scaling_factor": 1.0,
        "num_mtp_layers": 0,
        "q_lora_rank": int(verifier_config.q_lora_rank),
        "kv_lora_rank": int(verifier_config.kv_lora_rank),
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": int(v_head_dim),
        "rope_interleave": bool(getattr(verifier_config, "rope_interleave", True)),
    }
