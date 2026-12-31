"""MTP checkpoint converter.

Extracts only the MTP layer weights from a checkpoint with native MTP
layers and saves a Speculators checkpoint that loads with
``MTPDraftModel.from_pretrained(path)``.

Only the ``mtp.*`` subtree is extracted from the (potentially sharded)
safetensors file; the rest of the model is never loaded.  The embed_tokens
and lm_head are loaded from the verifier at runtime via
``load_verifier_weights()``.
"""

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open
from transformers import PretrainedConfig

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.utils import (
    ensure_checkpoint_is_local,
    load_checkpoint_config,
)
from speculators.models.mtp import MTPDraftModel, MTPSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.utils.loading import list_checkpoint_keys

__all__ = ["MTPConverter"]

_MTP_PREFIX = "mtp."

_GLM_LAYER_KEY_PATTERN = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

GLM_MTP_EXACT_REMAP: dict[str, str] = {
    "eh_proj.weight": "mtp_layers.0.input_proj.weight",
    "enorm.weight": "mtp_layers.0.token_layernorm.weight",
    "hnorm.weight": "mtp_layers.0.hidden_layernorm.weight",
    "shared_head.norm.weight": "mtp_layers.0.final_layernorm.weight",
}
# The shared LM head is frozen and loaded from the verifier at runtime.
_GLM_FROZEN_SUFFIXES = ("shared_head.head.",)

MTP_EXACT_REMAP: dict[str, str] = {
    "mtp.fc.weight": "mtp_layers.0.input_proj.weight",
    "mtp.norm.weight": "mtp_layers.0.final_layernorm.weight",
}

MTP_PREFIX_REMAP: list[tuple[str, str]] = [
    ("mtp.pre_fc_norm_hidden.", "mtp_layers.0.hidden_layernorm."),
    ("mtp.pre_fc_norm_embedding.", "mtp_layers.0.token_layernorm."),
    ("mtp.layers.0.", "mtp_layers.0."),
]

_EXPERT_PATTERN = re.compile(
    r"^(.+\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def find_glm_mtp_layer_index(keys: Iterable[str]) -> int | None:
    """Return the GLM decoder layer index that holds the native MTP head.

    GLM-MoE-DSA stores its MTP head on the extra decoder layer after the main
    stack (``model.layers.{num_hidden_layers}.*``) using DeepSeek-style names
    (``eh_proj``, ``enorm``, ``hnorm``, ``shared_head.norm``) rather than a
    ``mtp.`` prefix.
    """
    markers = set(GLM_MTP_EXACT_REMAP)
    found: dict[int, set[str]] = {}
    for key in keys:
        match = _GLM_LAYER_KEY_PATTERN.match(key)
        if match is None or match.group(2) not in markers:
            continue
        found.setdefault(int(match.group(1)), set()).add(match.group(2))
    complete = sorted(index for index, seen in found.items() if seen == markers)
    if not complete:
        return None
    if len(complete) > 1:
        raise ValueError(
            "Multiple GLM MTP layers found at indices "
            f"{complete}; expected a single MTP head."
        )
    return complete[0]


class MTPConverter:
    """Extract the MTP head from a checkpoint with native MTP layers.

    Reads only the MTP layer, embed_tokens, and lm_head from the source
    checkpoint.  Sharded safetensors files are handled transparently via
    the weight index -- the main transformer stack is never loaded.
    """

    def convert_to_state_dict(
        self,
        input_path: str | Path,
        cache_dir: str | Path | None = None,
    ) -> dict[str, torch.Tensor]:
        """Extract native MTP weights and return them as a state dict.

        Performs the full pipeline (download/locate → verify → extract →
        remap → fuse MoE experts) without writing anything to disk.
        """
        logger.info(f"Extracting native MTP weights from {input_path}")

        local_path = ensure_checkpoint_is_local(input_path, cache_dir)
        all_keys = list_checkpoint_keys(local_path)
        source = self._verify_mtp_format(all_keys)

        weights = self._extract_weights(local_path, all_keys, source)
        weights = self._fuse_moe_experts(weights)
        logger.info(f"Extracted {len(weights)} MTP weight tensors")
        return weights

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path,
        base_model: str,
        num_speculative_steps: int = 3,
        validate: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        logger.info(f"Converting MTP checkpoint: {input_path}")

        weights = self.convert_to_state_dict(input_path, cache_dir)

        local_path = ensure_checkpoint_is_local(input_path, cache_dir)
        source_config = load_checkpoint_config(local_path)

        if "text_config" in source_config:
            source_config = source_config["text_config"]

        config = self._build_config(source_config, base_model, num_speculative_steps)
        saved_path = self._save(config, weights, output_path)
        logger.success(f"Saved to: {saved_path}")

        if validate:
            self._validate(saved_path)

    def _verify_mtp_format(self, keys: list[str]) -> tuple[str, int | None]:
        if any(k.startswith(_MTP_PREFIX) for k in keys):
            return "mtp", None
        glm_index = find_glm_mtp_layer_index(keys)
        if glm_index is not None:
            return "glm", glm_index
        raise ValueError(
            f"No keys with prefix '{_MTP_PREFIX}' found and no GLM-MoE-DSA "
            "MTP layer found. This converter requires checkpoints with native "
            "MTP layers (e.g. Qwen3-Next, Qwen3.5, Qwen3.5-MoE, or a "
            "GLM-MoE-DSA checkpoint whose extra decoder layer has "
            f"{sorted(GLM_MTP_EXACT_REMAP)})."
        )

    @staticmethod
    def _remap_key(key: str, *, glm_layer_index: int | None = None) -> str:
        if glm_layer_index is not None:
            prefix = f"model.layers.{glm_layer_index}."
            if key.startswith(prefix):
                suffix = key[len(prefix) :]
                if suffix in GLM_MTP_EXACT_REMAP:
                    return GLM_MTP_EXACT_REMAP[suffix]
                return f"mtp_layers.0.{suffix}"
        if key in MTP_EXACT_REMAP:
            return MTP_EXACT_REMAP[key]
        for src, dst in MTP_PREFIX_REMAP:
            if key.startswith(src):
                return dst + key[len(src) :]
        return key

    @staticmethod
    def _fuse_moe_experts(
        weights: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Fuse individual expert weights into packed tensors.

        MoE checkpoints (e.g. Qwen3-Next) store per-expert weights as
        separate keys (``experts.{N}.gate_proj``), but the transformers
        model uses fused 3D tensors (``experts.gate_up_proj``).
        """
        groups: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        non_expert: dict[str, torch.Tensor] = {}

        for key, tensor in weights.items():
            m = _EXPERT_PATTERN.match(key)
            if m:
                prefix = m.group(1)
                idx = int(m.group(2))
                proj = m.group(3)
                groups.setdefault(prefix, {}).setdefault(idx, {})[proj] = tensor
            else:
                non_expert[key] = tensor

        if not groups:
            return weights

        for prefix, experts_by_idx in groups.items():
            num_experts = max(experts_by_idx.keys()) + 1
            expected = set(range(num_experts))
            if set(experts_by_idx.keys()) != expected:
                raise ValueError(
                    f"Non-contiguous expert indices at {prefix}: "
                    f"found {sorted(experts_by_idx.keys())}, "
                    f"expected 0..{num_experts - 1}"
                )

            for i in range(num_experts):
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    if proj_name not in experts_by_idx[i]:
                        raise ValueError(
                            f"Expert {i} at {prefix} missing {proj_name} weight"
                        )

            gate_list = [experts_by_idx[i]["gate_proj"] for i in range(num_experts)]
            up_list = [experts_by_idx[i]["up_proj"] for i in range(num_experts)]
            down_list = [experts_by_idx[i]["down_proj"] for i in range(num_experts)]

            gate_up = torch.stack(
                [
                    torch.cat([g, u], dim=0)
                    for g, u in zip(gate_list, up_list, strict=True)
                ]
            )
            down = torch.stack(down_list)

            non_expert[f"{prefix}.gate_up_proj"] = gate_up
            non_expert[f"{prefix}.down_proj"] = down
            logger.debug(
                f"Fused {num_experts} experts at {prefix}: "
                f"gate_up_proj={gate_up.shape}, "
                f"down_proj={down.shape}"
            )

        return non_expert

    def _extract_weights(
        self,
        checkpoint_dir: Path,
        all_keys: list[str],
        source: tuple[str, int | None] = ("mtp", None),
    ) -> dict[str, torch.Tensor]:
        layout, glm_layer_index = source
        if layout == "mtp":
            needed = {k for k in all_keys if k.startswith(_MTP_PREFIX)}
        else:
            prefix = f"model.layers.{glm_layer_index}."
            needed = {
                k
                for k in all_keys
                if k.startswith(prefix)
                and not k[len(prefix) :].startswith(_GLM_FROZEN_SUFFIXES)
            }

        def remap(key: str) -> str:
            return self._remap_key(
                key,
                glm_layer_index=glm_layer_index if layout == "glm" else None,
            )

        index_path = checkpoint_dir / "model.safetensors.index.json"
        if index_path.exists():
            return self._extract_from_shards(
                checkpoint_dir, index_path, needed, remap=remap
            )

        single = checkpoint_dir / "model.safetensors"
        if single.exists():
            weights: dict[str, torch.Tensor] = {}
            with safe_open(str(single), framework="pt") as f:
                for key in needed & set(f.keys()):
                    weights[remap(key)] = f.get_tensor(key)
            return weights

        raise FileNotFoundError(
            f"No safetensors checkpoint found at {checkpoint_dir}. "
            "Expected model.safetensors.index.json or model.safetensors."
        )

    def _extract_from_shards(
        self,
        checkpoint_dir: Path,
        index_path: Path,
        needed_keys: set[str],
        *,
        remap: Callable[[str], str] | None = None,
    ) -> dict[str, torch.Tensor]:
        with index_path.open() as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]

        shard_to_keys: dict[str, list[str]] = {}
        for key in needed_keys:
            if shard := weight_map.get(key):
                shard_to_keys.setdefault(shard, []).append(key)

        weights: dict[str, torch.Tensor] = {}
        for shard_filename, keys in shard_to_keys.items():
            shard_path = checkpoint_dir / shard_filename
            logger.debug(f"Reading {len(keys)} key(s) from shard {shard_filename}")
            with safe_open(str(shard_path), framework="pt") as f:
                for key in keys:
                    weights[remap(key) if remap else self._remap_key(key)] = (
                        f.get_tensor(key)
                    )

        return weights

    def _build_config(
        self,
        source_config: dict,
        base_model: str,
        num_speculative_steps: int,
    ) -> MTPSpeculatorConfig:
        verifier_config_dict, _ = PretrainedConfig.get_config_dict(base_model)

        source_hidden = source_config.get("hidden_size")
        target_hidden = verifier_config_dict.get("hidden_size")
        if source_hidden and target_hidden and source_hidden != target_hidden:
            raise ValueError(
                f"Architecture mismatch: source MTP checkpoint has "
                f"hidden_size={source_hidden} but base_model '{base_model}' "
                f"has hidden_size={target_hidden}. Dimensions must match."
            )

        speculators_config = SpeculatorsConfig(
            algorithm="mtp",
            proposal_methods=[
                GreedyTokenProposalConfig(speculative_tokens=num_speculative_steps)
            ],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=base_model,
                architectures=verifier_config_dict.get("architectures", []),
            ),
        )
        config = MTPSpeculatorConfig(
            transformer_layer_config=source_config,  # type: ignore[arg-type]
            speculators_config=speculators_config,
        )
        # transformers does not serialize ``_attn_implementation``; set the
        # GLM default here so conversion and later loads construct the layer
        # with a backend it accepts (see MTPDraftModel.__init__ for reload).
        tlc = config.transformer_layer_config
        if (
            getattr(tlc, "model_type", None) == "glm_moe_dsa"
            and tlc._attn_implementation is None  # noqa: SLF001
        ):
            tlc._attn_implementation = "sdpa"  # noqa: SLF001
        return config

    def _save(
        self,
        config: MTPSpeculatorConfig,
        weights: dict[str, torch.Tensor],
        output_path: str | Path,
    ) -> Path:
        model = MTPDraftModel(config)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if unexpected:
            raise ValueError(
                "Unexpected keys in extracted weights -- the "
                "checkpoint structure does not match the model "
                "architecture. This may indicate a wrong layer_idx "
                "(full_attention vs linear_attention). "
                f"Unexpected keys: {unexpected}"
            )
        if missing:
            critical_missing = [k for k in missing if k.startswith("mtp_layers.")]
            if critical_missing:
                raise ValueError(
                    "Critical MTP layer weights missing after extraction. "
                    "The checkpoint may be incompatible or use an "
                    "unsupported format. "
                    f"Missing keys: {critical_missing}"
                )
            logger.debug(
                f"Keys not in extracted weights (loaded from verifier at runtime): "
                f"{missing}"
            )

        float_dtypes = {t.dtype for t in weights.values() if t.is_floating_point()}
        if float_dtypes:
            if len(float_dtypes) > 1:
                logger.warning(
                    f"Mixed float dtypes in checkpoint: {float_dtypes}. "
                    "Using first encountered dtype."
                )
            model.to(dtype=next(iter(float_dtypes)))  # type: ignore[call-arg]

        model.save_pretrained(str(output_path))
        return Path(output_path)

    def _validate(self, output_path: Path) -> None:
        logger.info("Validating converted checkpoint...")
        try:
            MTPDraftModel.from_pretrained(str(output_path))
            logger.success("Validation succeeded")
        except (OSError, ValueError, RuntimeError) as exc:
            logger.error(f"Validation failed: {exc}")
            raise
