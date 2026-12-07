"""Compare train-side and inference-side DMTP parity dumps.

Usage:
  python tools/dmtp_parity_compare.py ./parity_train_dump ./parity_infer_dump

Walks the numbered tensors in key order and reports, for each key present in
BOTH directories: max abs diff, max relative diff, and cosine similarity.
Stops highlighting at the first divergence (rel err > --tol, default 1e-2,
appropriate for bf16) -- that tensor is the train/inference mismatch.
Shape mismatches are reported as divergence too.
"""
# ruff: noqa: T201  (CLI tool: prints are the user interface)

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_dir")
    parser.add_argument("infer_dir")
    parser.add_argument("--tol", type=float, default=1e-2)
    args = parser.parse_args()

    train_dir, infer_dir = Path(args.train_dir), Path(args.infer_dir)
    keys = sorted(p.stem for p in train_dir.glob("*.pt"))
    first_divergence = None

    for key in keys:
        infer_path = infer_dir / f"{key}.pt"
        if not infer_path.exists():
            print(f"{key:28s}  SKIP (no inference dump)")
            continue
        a = torch.load(train_dir / f"{key}.pt", map_location="cpu").float().squeeze()
        b = torch.load(infer_path, map_location="cpu").float().squeeze()
        if a.shape != b.shape:
            print(f"{key:28s}  DIVERGED: shape {tuple(a.shape)} vs {tuple(b.shape)}")
            first_divergence = first_divergence or key
            continue
        if a.dtype in (torch.long, torch.int64, torch.int32) or key.endswith(
            ("input_ids", "top16", "position_ids")
        ):
            mismatch = (a != b).float().mean().item()
            status = "OK" if mismatch == 0 else f"DIVERGED: {mismatch:.1%} ids differ"
            print(f"{key:28s}  {status}")
            if mismatch and not first_divergence:
                first_divergence = key
            continue
        diff = (a - b).abs()
        # Normalize by the tensor's magnitude, not element-wise: element-wise
        # relative error explodes on near-zero entries and flags bf16 noise.
        scale = a.abs().max().clamp_min(1e-6)
        rel = (diff.max() / scale).item()
        cos = torch.nn.functional.cosine_similarity(
            a.flatten(), b.flatten(), dim=0
        ).item()
        status = "OK" if rel <= args.tol else "DIVERGED"
        print(
            f"{key:28s}  {status}: max_abs={diff.max().item():.3e} "
            f"max_rel={rel:.3e} cos={cos:.6f}"
        )
        if status == "DIVERGED" and not first_divergence:
            first_divergence = key

    print()
    if first_divergence:
        print(f"FIRST DIVERGENCE: {first_divergence}")
    else:
        print("All compared tensors match within tolerance.")


if __name__ == "__main__":
    main()
