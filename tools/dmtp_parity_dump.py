"""Train-side golden dump for DMTP(2) train/inference parity debugging.

Runs the training forward of a trained D-MTP(2) checkpoint on one packed
sample with a FORCED anchor position and saves every intermediate tensor
that inference must reproduce. Compare each tensor (in order) against the
same quantities dumped from the inference engine; the first divergence is
the train/inference mismatch.

Dump keys, in causal order:
  00_input_ids            [1, L]       packed sample token ids
  01_hidden_states        [1, L, K*H]  concat'd target aux hidden (draft input)
  02_verifier_last_hidden [1, L, H]    target last hidden (MTP + targets input)
  03_mtp_hidden           [1, 1, H]    MTP hidden that predicted T1 (row anchor-1)
  04_t1_embedding         [1, 1, H]    raw embed(T1)
  05_slot1_fused          [1, 1, H]    fusion(e_T1, h_MTP) written into block slot 1
  06_noise_embedding      [1, B, H]    block input embeds [A, T1_fused, MASK..]
  07_fused_target_hidden  [1, L, H]    hidden_norm(fc(hidden_states)) context stream
  08_block_position_ids   [B]          absolute positions of the block slots
  09_draft_hidden         [1, B, H]    post-norm draft output for the block
  10_unary_logits         [1, B, V]    draft lm_head logits per slot
  11_unary_top16          [1, B, 16]   top-16 candidate ids per slot
  12_targets              [1, B, V]    verifier teacher logits per slot
  13_selector_scores      [1, B, 16]   selector logits over the top-16 (dmtp2 only)

Usage:
  python tools/dmtp_parity_dump.py \
      --checkpoint /path/to/dmtp2_ckpt \
      --sample /path/to/sample.pt \
      --anchor 1000 \
      --output ./parity_train_dump

``--sample`` is a torch.save'd dict with input_ids [1, L], hidden_states
[1, L, K*H], verifier_last_hidden_states [1, L, H] -- e.g. one row of your
training data. All tensors are saved in fp32 on CPU.
"""
# ruff: noqa: T201  (CLI tool: prints are the user interface)

import argparse
from pathlib import Path

import torch

from speculators.model import SpeculatorModel
from speculators.models.dflash import utils as dflash_utils


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--anchor", type=int, required=True)
    parser.add_argument("--output", default="./parity_train_dump")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--causal-block",
        action="store_true",
        help=(
            "Force causal in-block masking (sliding_window_non_causal=False), "
            "emulating an inference backend whose SWA kernel is causal-only "
            "(e.g. Ascend FIA sparse_mode=4 with next_tokens=0). Dump once "
            "without and once with this flag and diff the two 09_draft_hidden "
            "to quantify how much of the inference gap the mask semantics "
            "alone explain."
        ),
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample = torch.load(args.sample, map_location=device)
    input_ids = sample["input_ids"].to(device)
    hidden_states = sample["hidden_states"].to(device, dtype)
    verifier_last = sample["verifier_last_hidden_states"].to(device, dtype)
    seq_len = input_ids.shape[1]

    model = SpeculatorModel.from_pretrained(args.checkpoint)
    model = model.to(device=device, dtype=dtype).eval()
    if args.causal_block:
        model.config.sliding_window_non_causal = False
        if hasattr(model, "sliding_window_non_causal"):
            model.sliding_window_non_causal = False
    block_size = model.block_size
    anchor = args.anchor
    if not 1 <= anchor < seq_len - block_size:
        raise ValueError(f"anchor must be in [1, {seq_len - block_size}), got {anchor}")

    dump: dict[str, torch.Tensor] = {
        "00_input_ids": input_ids,
        "01_hidden_states": hidden_states,
        "02_verifier_last_hidden": verifier_last,
    }

    # Force the single requested anchor (valid) instead of random sampling.
    def forced_select_anchors(_loss_mask, num_anchors, _block_size, **_kw):
        anchors = torch.zeros(num_anchors, dtype=torch.long, device=device)
        valid = torch.zeros(num_anchors, dtype=torch.bool, device=device)
        anchors[0] = anchor
        valid[0] = True
        return anchors, valid

    captured: dict[str, torch.Tensor] = {}

    orig_select = dflash_utils.select_anchors
    orig_compute_mtp = model._compute_mtp_hidden  # noqa: SLF001
    orig_fusion = model.fusion.forward

    def capture_mtp(*a, **kw):
        out = orig_compute_mtp(*a, **kw)
        captured["03_mtp_hidden"] = out[:, :1]
        return out

    def capture_fusion(t1_embeddings, mtp_hidden, *a, **kw):
        captured["04_t1_embedding"] = t1_embeddings[:, :1]
        out = orig_fusion(t1_embeddings, mtp_hidden, *a, **kw)
        captured["05_slot1_fused"] = out[:, :1]
        return out

    def capture_fuse_target(_module, _inputs, output):
        captured["07_fused_target_hidden"] = output

    # The core-model forward path is reused verbatim; only anchor sampling and
    # tensor taps are patched in.
    dflash_utils.select_anchors = forced_select_anchors
    import speculators.models.dflash.core as dflash_core  # noqa: PLC0415

    orig_core_select = dflash_core.select_anchors
    dflash_core.select_anchors = forced_select_anchors
    model._compute_mtp_hidden = capture_mtp  # noqa: SLF001
    model.fusion.forward = capture_fusion
    tap = model.backbone.hidden_norm.register_forward_hook(capture_fuse_target)

    try:
        with torch.no_grad():
            hidden, logits, targets, aligned_mask, layout = model._backbone_forward(  # noqa: SLF001
                hidden_states,
                input_ids,
                torch.ones(1, seq_len, device=device),
                verifier_last,
                torch.zeros(1, seq_len, dtype=torch.long, device=device),
                None,
                max_anchors=1,
            )
    finally:
        dflash_utils.select_anchors = orig_select
        dflash_core.select_anchors = orig_core_select
        model._compute_mtp_hidden = orig_compute_mtp  # noqa: SLF001
        model.fusion.forward = orig_fusion
        tap.remove()

    block_indices = layout.block_positions
    block = slice(0, block_size)
    # Rebuild the exact block input the model saw: slot 0 = anchor token,
    # slot 1 = fused T1, slots 2+ = the mask token (NOT the ground-truth
    # tokens -- reconstructing from input_ids made 06 incomparable with the
    # inference side, which feeds mask embeddings in those slots).
    block_token_ids = input_ids[:, block_indices[:block_size]].clone()
    block_token_ids[:, 2:] = model.mask_token_id
    noise_embed = model.embed_tokens(block_token_ids).clone()
    noise_embed[:, 1] = captured["05_slot1_fused"][:, 0]
    dump["06_noise_embedding"] = noise_embed
    dump["08_block_position_ids"] = block_indices[:block_size]
    dump["09_draft_hidden"] = hidden[:, block]
    dump["10_unary_logits"] = logits[:, block]
    dump["11_unary_top16"] = logits[:, block].topk(16, dim=-1).indices
    dump["12_targets"] = targets[:, block]
    dump.update(captured)

    if hasattr(model, "candidate_selector"):
        candidate_ids = dump["11_unary_top16"]
        predecessor_ids = layout.predecessor_ids(input_ids)[:1]
        with torch.no_grad():
            dump["13_selector_scores"] = model.candidate_selector.score_candidates(
                logits[:, block],
                hidden[:, block],
                predecessor_ids.reshape(1, -1)[:, :block_size],
                candidate_ids,
            )

    for key, value in dump.items():
        torch.save(value.detach().float().cpu(), out_dir / f"{key}.pt")
    print(f"anchor={anchor} T1={input_ids[0, anchor + 1].item()}")
    print(f"saved {len(dump)} tensors to {out_dir}")
    print("Compare against inference-side dumps in key order; the first")
    print("diverging tensor (rel err > ~1e-2 in fp16/bf16) is the mismatch.")


if __name__ == "__main__":
    main()
