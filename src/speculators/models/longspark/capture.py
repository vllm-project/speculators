"""One-pass, in-process HF capture for unpadded Qwen3 sequences."""

from contextlib import ExitStack

import torch


@torch.no_grad()
def capture_target_features(
    target, input_ids: torch.Tensor, target_layer_ids: list[int]
):
    """Capture selected decoder outputs and post-RoPE K/V without computing logits.

    Layer IDs are zero based. The final layer contributes its post-norm output.
    Run on the input device with the frozen verifier in evaluation mode.
    """
    decoder = target.model
    layers = decoder.layers
    if target.training:
        raise ValueError("capture requires target.eval()")
    if not target_layer_ids or any(i < 0 or i >= len(layers) for i in target_layer_ids):
        raise ValueError("invalid target layer selection")
    hidden = {}

    def record(layer, _args, output):
        hidden[layer] = output[0] if isinstance(output, tuple) else output

    with ExitStack() as hooks:
        for i in target_layer_ids:
            if i != len(layers) - 1:
                hooks.callback(layers[i].register_forward_hook(record).remove)
        output = decoder(input_ids=input_ids, use_cache=True, return_dict=True)
    hidden[layers[-1]] = output.last_hidden_state
    # HF stores rotated keys and unrotated values as [B, Hkv, T, D].
    cache = output.past_key_values.layers
    return {
        "hidden_states": torch.cat(
            [hidden[layers[i]] for i in target_layer_ids], dim=-1
        ),
        "target_last_hidden_states": output.last_hidden_state,
        "target_keys": torch.stack(
            [cache[i].keys.transpose(1, 2) for i in target_layer_ids], dim=2
        ),
        "target_values": torch.stack(
            [cache[i].values.transpose(1, 2) for i in target_layer_ids], dim=2
        ),
    }
