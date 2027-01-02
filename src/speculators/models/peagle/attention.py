"""Flex attention mask functions for P-EAGLE parallel group prediction."""

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, create_mask

# Packed training batches typically contain 1-16 documents and <= 16 COD depths.
_MAX_ANALYTICAL_DOCS = 128
_MAX_ANALYTICAL_DOC_BLOCKS = 65536
_MAX_ROLLOUT_CHAIN_LEN = 64
_DENSE_MASK_ROW_CHUNK = 256


def create_peagle_mask_mod(
    anchor_pos: torch.Tensor,  # shape: [total_sampled]
    depth: torch.Tensor,  # shape: [total_sampled]
    document_ids: torch.Tensor,  # shape: [total_seq_len]
    sliding_window: int | None = None,
):
    """
    Create a flex attention mask modifier for P-EAGLE parallel groups.

    P-EAGLE uses COD (Conditional-On-Distribution) sampling to create parallel
    prediction groups. Each group (depth) has progressively fewer positions.

    This function creates a mask where each element can attend to only to previous
    elements in the same sampling chain/rollout and previous context in the base sample.
    Padding elements attend only to themselves, so that no row is fully masked: eager
    attention turns a fully masked row into NaN, which reaches the loss.


    Args:
        anchor_pos: The starting position in the original sequence the current
            sampling chain started from.
        depth: Which COD sampling round each element belongs to
        document_ids: Maps each position to its document index, -1 for padding

    Args example:

    Given a sequnce of length 6.
    Original positions: [0,1,2,3,4,5]
    Apply COD sampling:
    Round 1: sample locations [0, 1, 3, 4]
    Round 2: sample locations [0, 3]
    Round 3: sample locations [0]
    anchor_pos: [0,1,2,3,4,5,0,1,3,4,0,3,0]
    depth: [0,0,0,0,0,0,1,1,1,1,2,2,3]
    reference positions (e.g. for target) = anchor_pos + depth
    [0,1,2,3,4,5,1,2,4,5,2,5,3]


    Returns:
        A mask_mod function compatible with flex_attention create_block_mask
    """

    def peagle_mask_mod(_b, _h, q_idx, kv_idx):
        q_anchor_pos = anchor_pos[q_idx]
        kv_anchor_pos = anchor_pos[kv_idx]
        q_doc = document_ids[q_anchor_pos]
        kv_doc = document_ids[kv_anchor_pos]
        same_doc_valid = (q_doc == kv_doc) & (q_doc != -1)

        q_depth = depth[q_idx]
        kv_depth = depth[kv_idx]
        same_rollout_in_order = (q_anchor_pos == kv_anchor_pos) & (q_depth >= kv_depth)

        if sliding_window is not None:
            kv_depth0_causal = (
                (kv_depth == 0)
                & (kv_anchor_pos <= q_anchor_pos)
                & (kv_anchor_pos > q_anchor_pos + q_depth - sliding_window)
            )
        else:
            kv_depth0_causal = (kv_depth == 0) & (kv_anchor_pos <= q_anchor_pos)

        return (q_idx == kv_idx) | (
            same_doc_valid & (kv_depth0_causal | same_rollout_in_order)
        )

    return peagle_mask_mod


def _has_canonical_depth0_prefix(
    anchor_pos: torch.Tensor,
    depth: torch.Tensor,
    seq_len: int,
) -> bool:
    if seq_len == 0 or anchor_pos.shape[0] < seq_len:
        return False
    expected = torch.arange(seq_len, device=anchor_pos.device, dtype=anchor_pos.dtype)
    return bool((anchor_pos[:seq_len] == expected).all() & (depth[:seq_len] == 0).all())


def _scatter_bounds(
    flat_idx: torch.Tensor,
    values: torch.Tensor,
    num_slots: int,
    inf: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mins = torch.full((num_slots,), inf, dtype=torch.long, device=values.device)
    maxs = torch.full((num_slots,), -1, dtype=torch.long, device=values.device)
    mins.scatter_reduce_(0, flat_idx, values, reduce="amin", include_self=True)
    maxs.scatter_reduce_(0, flat_idx, values, reduce="amax", include_self=True)
    return mins, maxs


def _fill_dense_depth0_quadrant(
    m2d: torch.Tensor,
    q_doc: torch.Tensor,
    q_valid: torch.Tensor,
    seq_len: int,
    sliding_window: int | None,
) -> None:
    if seq_len == 0:
        return
    if sliding_window is not None and sliding_window <= 0:
        m2d[:seq_len, :seq_len].fill_diagonal_(True)
        return

    device = q_doc.device
    idx = torch.arange(seq_len, device=device)
    for start in range(0, seq_len, _DENSE_MASK_ROW_CHUNK):
        end = min(start + _DENSE_MASK_ROW_CHUNK, seq_len)
        rel_diag = torch.arange(end - start, device=device)
        lo = max(0, start - sliding_window + 1) if sliding_window is not None else 0
        block = (
            q_valid[start:end, None]
            & (q_doc[start:end, None] == q_doc[None, lo:end])
            & (idx[None, lo:end] <= idx[start:end, None])
        )
        if sliding_window is not None:
            block = block & (idx[None, lo:end] > idx[start:end, None] - sliding_window)
        block[rel_diag, rel_diag + (start - lo)] = True
        m2d[start:end, lo:end] = block


def _fill_dense_tail_quadrants(
    m2d: torch.Tensor,
    anchor_pos: torch.Tensor,
    depth: torch.Tensor,
    q_doc: torch.Tensor,
    q_valid: torch.Tensor,
    seq_len: int,
    sliding_window: int | None,
) -> None:
    device = anchor_pos.device
    n = anchor_pos.shape[0]
    m = seq_len
    idx = torch.arange(m, device=device)
    q_a_tail = anchor_pos[m:]

    if sliding_window is None or sliding_window > 0:
        q_e_tail = q_a_tail + depth[m:] if sliding_window is not None else None
        for start in range(0, n - m, _DENSE_MASK_ROW_CHUNK):
            end = min(start + _DENSE_MASK_ROW_CHUNK, n - m)
            hi = min(m, int(q_a_tail[start:end].max().item()) + 1)
            if sliding_window is not None and q_e_tail is not None:
                min_end = int(q_e_tail[start:end].min().item())
                lo = max(0, min_end - sliding_window + 1)
                if lo < hi:
                    in_win = (
                        idx[None, lo:hi] > q_e_tail[start:end, None] - sliding_window
                    )
                    m2d[m + start : m + end, lo:hi] = (
                        q_valid[m + start : m + end, None]
                        & (q_doc[m + start : m + end, None] == q_doc[None, lo:hi])
                        & (idx[None, lo:hi] <= q_a_tail[start:end, None])
                        & in_win
                    )
            elif hi > 0:
                m2d[m + start : m + end, :hi] = (
                    q_valid[m + start : m + end, None]
                    & (q_doc[m + start : m + end, None] == q_doc[None, :hi])
                    & (idx[None, :hi] <= q_a_tail[start:end, None])
                )

    # Every valid tail query also attends to its own depth-0 anchor via same_rollout,
    # even when depth >= sliding_window disables the depth-0 window branch.
    tail_rows = torch.arange(m, n, device=device)
    tail_in_d0 = q_valid[m:] & (q_a_tail >= 0) & (q_a_tail < m)
    if bool(tail_in_d0.any()):
        m2d[tail_rows[tail_in_d0], q_a_tail[tail_in_d0]] = True

    tail_anchor = anchor_pos[m:]
    tail_depth = depth[m:]
    tail_valid = q_valid[m:]
    m_tail = tail_anchor.shape[0]
    if m_tail > 0 and bool(tail_valid.any()):
        tail_anchor_l = tail_anchor.to(torch.long)
        tail_depth_l = tail_depth.to(torch.long)
        stride = int(tail_depth_l.max().item()) + 1
        order = torch.argsort(tail_anchor_l * stride + tail_depth_l)
        sorted_anchor = tail_anchor_l[order]
        sorted_pos = order + m
        sorted_valid = tail_valid[order]
        is_new = torch.ones(m_tail, dtype=torch.bool, device=device)
        is_new[1:] = sorted_anchor[1:] != sorted_anchor[:-1]
        group_id = torch.cumsum(is_new, dim=0) - 1
        counts = torch.bincount(group_id)
        max_len = int(counts.max().item())
        for step in range(1, max_len):
            src_idx = torch.arange(step, m_tail, device=device)
            same = (group_id[src_idx] == group_id[src_idx - step]) & sorted_valid[
                src_idx
            ]
            if bool(same.any()):
                m2d[sorted_pos[src_idx[same]], sorted_pos[src_idx[same] - step]] = True
    m2d[m:, m:].fill_diagonal_(True)


def create_peagle_mask(
    anchor_pos: torch.Tensor,  # shape: [total_sampled]
    depth: torch.Tensor,  # shape: [total_sampled]
    document_ids: torch.Tensor,  # shape: [total_seq_len]
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Build a dense ``[1, 1, N, N]`` boolean mask for P-EAGLE COD groups.

    For canonical COD layouts (depth 0 occupying ``0..seq_len-1`` in order),
    exploits the four-quadrant block structure to eliminate 2D indirect gathers
    and avoid materializing multiple ``[seq_len, seq_len]`` intermediates:
    - ``[0:m, 0:m]``: causal same-document depth-0 attention (row-chunked).
    - ``[0:m, m:N]``: identically ``False`` (distinct anchors, non-zero KV depth).
    - ``[m:N, 0:m]``: depth>=1 queries attending to depth-0 anchors (row-chunked).
    - ``[m:N, m:N]``: rollout chains only (``<= num_depths`` entries per row).

    Falls back to vectorized ``create_mask(create_peagle_mask_mod(...))`` for
    non-canonical synthetic inputs.
    """
    n = anchor_pos.shape[0]
    seq_len = document_ids.shape[0]
    device = anchor_pos.device

    if torch.compiler.is_compiling() or not _has_canonical_depth0_prefix(
        anchor_pos, depth, seq_len
    ):
        mask_mod = create_peagle_mask_mod(
            anchor_pos=anchor_pos,
            depth=depth,
            document_ids=document_ids,
            sliding_window=sliding_window,
        )
        return create_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, device=device)

    mask = torch.zeros((1, 1, n, n), dtype=torch.bool, device=device)
    if n == 0:
        return mask

    q_doc = document_ids[anchor_pos]
    q_valid = q_doc != -1
    _fill_dense_depth0_quadrant(mask[0, 0], q_doc, q_valid, seq_len, sliding_window)
    if seq_len < n:
        _fill_dense_tail_quadrants(
            mask[0, 0], anchor_pos, depth, q_doc, q_valid, seq_len, sliding_window
        )
    return mask


def _classify_depth0_blocks(
    ap_1d: torch.Tensor,
    dp_1d: torch.Tensor,
    valid_1d: torch.Tensor,
    doc_inv: torch.Tensor,
    num_docs: int,
    num_blocks: int,
    seq_len: int,
    block_size: int,
    sliding_window: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = ap_1d.device
    full_mask = torch.zeros((num_blocks, num_blocks), dtype=torch.bool, device=device)
    d0_possible = torch.zeros((num_blocks, num_blocks), dtype=torch.bool, device=device)
    if sliding_window is not None and sliding_window <= 0:
        return full_mask, d0_possible
    if num_docs == 0:
        return full_mask, d0_possible

    pos_blk = torch.arange(num_blocks * block_size, device=device) // block_size
    d0_1d = (dp_1d == 0) & valid_1d
    end_1d = ap_1d + dp_1d

    # Only queries with q_depth < sliding_window have a non-empty depth-0
    # interval (q_end - sliding_window, q_anchor]; queries outside the window
    # attend to their depth-0 anchor exclusively via the rollout branch.
    q_mask = (
        valid_1d & (dp_1d < sliding_window) if sliding_window is not None else valid_1d
    )

    q_blk_idx = pos_blk[q_mask]
    kv_blk_idx = pos_blk[d0_1d]
    kv_doc_inv = doc_inv[d0_1d[valid_1d]]

    q_flat_idx = doc_inv[q_mask[valid_1d]] * num_blocks + q_blk_idx
    kv_flat_idx = kv_doc_inv * num_blocks + kv_blk_idx

    q_cnt = torch.zeros(num_docs * num_blocks, dtype=torch.long, device=device)
    q_cnt.index_put_((q_flat_idx,), torch.ones_like(q_flat_idx), accumulate=True)
    kv_cnt = torch.zeros(num_docs * num_blocks, dtype=torch.long, device=device)
    kv_cnt.index_put_((kv_flat_idx,), torch.ones_like(kv_flat_idx), accumulate=True)

    q_has = (q_cnt > 0).view(num_docs, num_blocks)
    kv_has = (kv_cnt > 0).view(num_docs, num_blocks)
    q_all_doc = (q_cnt == block_size).view(num_docs, num_blocks)
    kv_all_d0_doc = (kv_cnt == block_size).view(num_docs, num_blocks)

    inf = seq_len + 10
    q_min_a, q_max_a = _scatter_bounds(
        q_flat_idx, ap_1d[q_mask], num_docs * num_blocks, inf
    )
    kv_min_p, kv_max_p = _scatter_bounds(
        kv_flat_idx, ap_1d[d0_1d], num_docs * num_blocks, inf
    )

    q_min_a_2d = q_min_a.view(num_docs, num_blocks)
    q_max_a_2d = q_max_a.view(num_docs, num_blocks)
    kv_min_p_2d = kv_min_p.view(num_docs, num_blocks)
    kv_max_p_2d = kv_max_p.view(num_docs, num_blocks)

    both = q_has[:, :, None] & kv_has[:, None, :]
    d0_p = both & (kv_min_p_2d[:, None, :] <= q_max_a_2d[:, :, None])
    f_d0 = (
        kv_all_d0_doc[:, None, :]
        & q_all_doc[:, :, None]
        & (kv_max_p_2d[:, None, :] <= q_min_a_2d[:, :, None])
    )
    if sliding_window is not None:
        q_min_e, q_max_e = _scatter_bounds(
            q_flat_idx, end_1d[q_mask], num_docs * num_blocks, inf
        )
        q_min_e_2d = q_min_e.view(num_docs, num_blocks)
        q_max_e_2d = q_max_e.view(num_docs, num_blocks)
        d0_p = d0_p & (
            kv_max_p_2d[:, None, :] > q_min_e_2d[:, :, None] - sliding_window
        )
        f_d0 = f_d0 & (
            kv_min_p_2d[:, None, :] > q_max_e_2d[:, :, None] - sliding_window
        )

    return f_d0.any(dim=0), d0_p.any(dim=0)


def _mark_rollout_blocks(
    anchor_pos: torch.Tensor,
    depth: torch.Tensor,
    valid_1d: torch.Tensor,
    num_blocks: int,
    block_size: int,
) -> torch.Tensor | None:
    """Return ``[num_blocks, num_blocks]`` rollout activity, or None on fallback."""
    device = anchor_pos.device
    rollout_qb_kv = torch.zeros(
        (num_blocks, num_blocks), dtype=torch.bool, device=device
    )
    valid_q_pos = torch.nonzero(
        valid_1d[: anchor_pos.shape[0]], as_tuple=False
    ).squeeze(-1)
    if valid_q_pos.numel() == 0:
        return rollout_qb_kv

    # Mark all rollout block pairs across valid elements sharing an anchor_pos
    # (covers depth>0 -> depth>0 and depth>0 -> depth==0 when depth >= window).
    v_anchor = anchor_pos[valid_q_pos].to(torch.long)
    v_depth = depth[valid_q_pos].to(torch.long)
    min_anchor = int(v_anchor.min().item())
    shifted_anchor = v_anchor - min_anchor
    stride = int(v_depth.max().item()) + 1
    order = torch.argsort(shifted_anchor * stride + v_depth)
    sorted_anchor = v_anchor[order]
    sorted_pos = valid_q_pos[order]
    m_valid = sorted_anchor.shape[0]
    is_new = torch.ones(m_valid, dtype=torch.bool, device=device)
    is_new[1:] = sorted_anchor[1:] != sorted_anchor[:-1]
    group_id = torch.cumsum(is_new, dim=0) - 1
    counts = torch.bincount(group_id)
    max_len = int(counts.max().item())
    if max_len > _MAX_ROLLOUT_CHAIN_LEN:
        return None
    for step in range(1, max_len):
        src_idx = torch.arange(step, m_valid, device=device)
        same = group_id[src_idx] == group_id[src_idx - step]
        if bool(same.any()):
            qb = sorted_pos[src_idx[same]] // block_size
            kvb = sorted_pos[src_idx[same] - step] // block_size
            rollout_qb_kv[qb, kvb] = True
    return rollout_qb_kv


def create_peagle_block_mask(
    anchor_pos: torch.Tensor,
    depth: torch.Tensor,
    document_ids: torch.Tensor,
    sliding_window: int | None = None,
    block_size: int = 128,
) -> BlockMask:
    """Analytically construct a FlexAttention ``BlockMask`` for P-EAGLE COD groups.

    Classifies full, partial, and empty ``(q_block, kv_block)`` tiles from 1D
    per-document min/max coordinate summaries and rollout chain links instead of
    evaluating ``mask_mod`` densely across all ``Q_BLOCKS * KV_BLOCKS * B^2``
    entries.
    """
    n = anchor_pos.shape[0]
    device = anchor_pos.device
    q_blocks = (n + block_size - 1) // block_size
    kv_blocks = q_blocks

    def _fallback() -> BlockMask:
        mm = create_peagle_mask_mod(
            anchor_pos=anchor_pos,
            depth=depth,
            document_ids=document_ids,
            sliding_window=sliding_window,
        )
        return create_block_mask(
            mm, B=None, H=None, Q_LEN=n, KV_LEN=n, device=device, BLOCK_SIZE=block_size
        )

    if torch.compiler.is_compiling() or n == 0:
        return _fallback()

    seq_len = document_ids.shape[0]
    pad = q_blocks * block_size - n
    doc_raw = document_ids[anchor_pos]
    if pad > 0:
        ap_1d = torch.cat([anchor_pos, anchor_pos.new_full((pad,), -1)])
        dp_1d = torch.cat([depth, depth.new_zeros((pad,))])
        doc_1d = torch.cat([doc_raw, doc_raw.new_full((pad,), -1)])
    else:
        ap_1d = anchor_pos
        dp_1d = depth
        doc_1d = doc_raw

    valid_1d = doc_1d != -1
    valid_docs, doc_inv = torch.unique(doc_1d[valid_1d], return_inverse=True)
    num_docs = valid_docs.shape[0]
    if (
        num_docs > _MAX_ANALYTICAL_DOCS
        or num_docs * q_blocks > _MAX_ANALYTICAL_DOC_BLOCKS
    ):
        return _fallback()

    full_mask, d0_possible = _classify_depth0_blocks(
        ap_1d,
        dp_1d,
        valid_1d,
        doc_inv,
        num_docs,
        q_blocks,
        seq_len,
        block_size,
        sliding_window,
    )
    rollout_qb_kv = _mark_rollout_blocks(
        anchor_pos, depth, valid_1d, q_blocks, block_size
    )
    if rollout_qb_kv is None:
        return _fallback()

    partial_mask = (d0_possible | rollout_qb_kv) & (~full_mask)
    diag_idx = torch.arange(q_blocks, device=device)
    partial_mask[diag_idx, diag_idx] = partial_mask[diag_idx, diag_idx] | (
        ~full_mask[diag_idx, diag_idx]
    )

    full_kv_num_blocks = full_mask.sum(dim=1).unsqueeze(0).unsqueeze(0)
    partial_kv_num_blocks = partial_mask.sum(dim=1).unsqueeze(0).unsqueeze(0)
    col_idx = torch.arange(kv_blocks, device=device).unsqueeze(0).expand(q_blocks, -1)
    full_kv_indices = (
        torch.where(full_mask, col_idx, kv_blocks)
        .sort(dim=1)[0]
        .clamp_max(kv_blocks - 1)
        .unsqueeze(0)
        .unsqueeze(0)
    )
    partial_kv_indices = (
        torch.where(partial_mask, col_idx, kv_blocks)
        .sort(dim=1)[0]
        .clamp_max(kv_blocks - 1)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    mask_mod = create_peagle_mask_mod(
        anchor_pos=anchor_pos,
        depth=depth,
        document_ids=document_ids,
        sliding_window=sliding_window,
    )
    return BlockMask.from_kv_blocks(
        kv_num_blocks=partial_kv_num_blocks,
        kv_indices=partial_kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=block_size,
        mask_mod=mask_mod,
        seq_lengths=(n, n),
    )


def create_peagle_float_mask(
    anchor_pos: torch.Tensor,
    depth: torch.Tensor,
    document_ids: torch.Tensor,
    sliding_window: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Build a dense ``[1, 1, N, N]`` additive float mask for eager attention."""
    bool_mask = create_peagle_mask(
        anchor_pos=anchor_pos,
        depth=depth,
        document_ids=document_ids,
        sliding_window=sliding_window,
    )
    float_mask = torch.zeros(bool_mask.shape, dtype=dtype, device=bool_mask.device)
    float_mask.masked_fill_(~bool_mask, float("-inf"))
    return float_mask
