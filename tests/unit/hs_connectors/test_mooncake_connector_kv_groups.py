"""The Mooncake connector finds the hidden-states KV cache group in vLLM's config.

Built from vLLM's own KV cache classes, so a change of their API fails here
instead of at vLLM startup.
"""

import pytest
import torch

pytest.importorskip("vllm.v1.kv_cache_interface")

from hs_connectors.mooncake_hidden_states_connector import (
    MooncakeHiddenStatesConnector,
)
from vllm.v1 import kv_cache_interface
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
)


def test_finds_hidden_states_group_and_its_block_size():
    config = _kv_cache_config(attention_block_size=32, hidden_states_block_size=16)

    group_id = MooncakeHiddenStatesConnector._find_cache_kv_group_id(config)
    block_size = MooncakeHiddenStatesConnector._get_cache_block_size(
        None, config, group_id
    )

    assert group_id == 1
    assert block_size == 16


def _kv_cache_config(
    attention_block_size: int, hidden_states_block_size: int
) -> KVCacheConfig:
    """A verifier attention group, then the hidden-states group."""
    attention = AttentionSpec(
        block_size=attention_block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
    )
    hidden_states = HiddenStateCacheSpec(
        block_size=hidden_states_block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
    )
    specs = {"attn": attention, "hidden_states": hidden_states}
    if hasattr(kv_cache_interface, "KVCacheGroup"):
        groups = [
            kv_cache_interface.KVCacheGroup.from_layers(
                {name: FullAttentionManager.layer_config(spec)}
            )
            for name, spec in specs.items()
        ]
    else:
        groups = [
            kv_cache_interface.KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)
            for name, spec in specs.items()
        ]
    return KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=groups)
