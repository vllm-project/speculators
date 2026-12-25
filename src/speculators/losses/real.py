"""REAL (Real Expected Acceptance Length) block-structured training loss.

Implements the unbiased branch estimator (with Rao-Blackwellization,
``use_rb=True``) and path estimator (without Rao-Blackwellization,
``use_rb=False``) for stochastic rejection sampling over a fixed draft window:

    b_i = min(1, q(y_i | h_i) / p(y_i | h_i))       # path weight on y_i ~ p
    W_0 = 1,  W_k = prod_{i=1}^k b_i                # prefix survival weight
    alpha_k = sum_v min(p(v | h_k), q(v | h_k))     # per-slot overlap (1 - TV)

    J_branch = sum_{k=1}^gamma W_{k-1} * alpha_k    # REAL (use_rb=True)
    J_path   = sum_{k=1}^gamma W_k                  # REAL w/o RB (use_rb=False)

With ``use_rb=False`` and the fused kernel, ``alpha_k = 1 - tv_k`` is not
differentiated, so target logits are released right after forward to save
memory (at higher gradient variance).

The per-block loss is returned as a token-scale sum ``sum_b (m_b - J_b)`` over
valid blocks (where ``m_b`` is the number of valid prediction slots in block
``b``), matching Speculators' token-sum loss reduction so ``{"ce": 0.1,
"real": 0.9}`` combines cleanly across batches and ranks while keeping exact
fixed-gamma gradient weighting ``-grad(J_b)`` per block.
"""

from dataclasses import dataclass, field

import torch

from speculators.losses import eager

__all__ = [
    "RealLossFn",
    "RealLossOutput",
    "align_block_targets_for_real",
    "compute_real_loss",
    "real_loss",
]


@dataclass(frozen=True)
class RealLossOutput:
    """Outputs of ``compute_real_loss``."""

    loss: torch.Tensor
    """Differentiable scalar sum ``sum_b (valid_len_b - J_b)`` over valid blocks."""
    accept_len_sum: torch.Tensor
    """Detached sum of ``J_b + 1`` (including verifier bonus) across valid blocks."""
    valid_blocks: torch.Tensor
    """Detached count of blocks with at least one valid prediction slot."""
    valid_mask: torch.Tensor
    """Boolean prefix-contiguous trajectory mask ``[B, T]``."""


@dataclass(frozen=True)
class RealLossFn:
    """LossConfig entry for REAL carrying estimator flags and bound block context.

    Unbound instances are produced by ``resolve_loss_config``; DFlash-family
    models bind per-step ``token_ids`` and block geometry inside
    ``DFlashDraftModel.forward`` via :meth:`bind` before ``compound_loss``.
    """

    use_rb: bool = True
    implementation: str = "fused"
    token_ids: torch.Tensor | None = field(default=None, compare=False, hash=False)
    block_size: int | None = None
    sample_from_anchor: bool = False
    metrics_out: dict[str, torch.Tensor] | None = field(
        default=None, compare=False, hash=False
    )

    @property
    def needs_log_ratio(self) -> bool:
        """Whether this REAL configuration needs per-slot ``log q(y) - log p(y)``."""
        if not self.use_rb:
            return True
        if self.block_size is None:
            return False
        return self.block_size - int(not self.sample_from_anchor) > 1

    def bind(
        self,
        token_ids: torch.Tensor,
        *,
        block_size: int,
        sample_from_anchor: bool,
        metrics_out: dict[str, torch.Tensor] | None = None,
    ) -> "RealLossFn":
        """Attach per-step block trajectory inputs for ``compound_loss``."""
        return RealLossFn(
            use_rb=self.use_rb,
            implementation=self.implementation,
            token_ids=token_ids,
            block_size=block_size,
            sample_from_anchor=sample_from_anchor,
            metrics_out=metrics_out,
        )

    def compute(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        tv: torch.Tensor | None = None,
        log_ratio: torch.Tensor | None = None,
    ) -> RealLossOutput:
        """Evaluate REAL using the bound trajectory context."""
        if self.token_ids is None or self.block_size is None:
            raise ValueError(
                "Loss 'real' is block-structured and only supported by DFlash-family "
                "models (dflash, dspark, dflash2, xpress, lilicorr)."
            )
        out = compute_real_loss(
            logits,
            targets,
            self.token_ids,
            loss_mask,
            self.block_size,
            sample_from_anchor=self.sample_from_anchor,
            use_rb=self.use_rb,
            tv=tv,
            log_ratio=log_ratio,
            implementation=self.implementation,
        )
        if self.metrics_out is not None:
            self.metrics_out.setdefault("real_accept_len_sum", out.accept_len_sum)
            self.metrics_out.setdefault("real_accept_len_total", out.valid_blocks)
        return out

    def __call__(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "Loss 'real' is block-structured and only supported by DFlash-family "
            "models (dflash, dspark, dflash2, xpress, lilicorr)."
        )


real_loss = RealLossFn(use_rb=True, implementation="fused")


def _eager_log_ratio(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Reference per-position ``log q(y) - log p(y)`` in fp32 (or fp64)."""
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    draft_logits = logits.to(compute_dtype)
    idx = token_ids.to(torch.long).unsqueeze(-1)
    draft_logp = draft_logits.gather(-1, idx).squeeze(-1) - draft_logits.logsumexp(
        dim=-1
    )
    with torch.no_grad():
        target_logits = targets.to(compute_dtype)
        target_logp = target_logits.gather(-1, idx).squeeze(
            -1
        ) - target_logits.logsumexp(dim=-1)
    return draft_logp - target_logp


def _compute_primitives(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    need_tv: bool,
    need_log_ratio: bool,
    implementation: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if implementation == "eager":
        tv = eager.tv_loss(logits, targets) if need_tv else None
        log_ratio = (
            _eager_log_ratio(logits, targets, token_ids) if need_log_ratio else None
        )
        return tv, log_ratio
    if implementation == "fused":
        from speculators.losses.utils import _fused_kernel  # noqa: PLC0415

        terms = [
            *(("tv",) if need_tv else ()),
            *(("log_ratio",) if need_log_ratio else ()),
        ]
        out = _fused_kernel("fused_terms")(
            logits,
            targets,
            terms,
            token_ids=token_ids if need_log_ratio else None,
        )
        return out.get("tv"), out.get("log_ratio")
    raise ValueError(
        f"Unknown loss implementation '{implementation}'; expected 'fused' or 'eager'."
    )


def _validate_real_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    start_pos: int,
    sample_from_anchor: bool,
    tv: torch.Tensor | None,
    log_ratio: torch.Tensor | None,
) -> None:
    if block_size <= 0 or not 0 <= start_pos < block_size:
        raise ValueError(
            f"block_size ({block_size}) must leave at least one prediction slot "
            f"(sample_from_anchor={sample_from_anchor})."
        )
    if logits.shape != targets.shape:
        raise ValueError(
            "REAL loss requires equal target and draft vocabularies and shapes; "
            f"got logits {tuple(logits.shape)} and targets {tuple(targets.shape)}."
        )
    if logits.shape[-2] % block_size != 0:
        raise ValueError(
            f"Sequence length ({logits.shape[-2]}) must be divisible by "
            f"block_size ({block_size})."
        )
    if token_ids.shape != loss_mask.shape or token_ids.shape != logits.shape[:-1]:
        raise ValueError(
            "token_ids and loss_mask must match logits.shape[:-1]; got "
            f"token_ids={tuple(token_ids.shape)}, loss_mask={tuple(loss_mask.shape)}, "
            f"logits={tuple(logits.shape)}."
        )
    if tv is not None and tv.shape != logits.shape[:-1]:
        raise ValueError(
            f"tv must match logits.shape[:-1] {tuple(logits.shape[:-1])}, "
            f"got {tuple(tv.shape)}."
        )
    if log_ratio is not None and log_ratio.shape != logits.shape[:-1]:
        raise ValueError(
            f"log_ratio must match logits.shape[:-1] {tuple(logits.shape[:-1])}, "
            f"got {tuple(log_ratio.shape)}."
        )
    if (
        not torch.compiler.is_compiling()
        and token_ids.device.type == "cpu"
        and token_ids.numel() > 0
    ):
        vocab_size = logits.shape[-1]
        if int(token_ids.min()) < 0 or int(token_ids.max()) >= vocab_size:
            raise ValueError(
                f"token_ids must index the shared vocabulary [0, {vocab_size})."
            )


def _block_eal_from_primitives(
    valid: torch.Tensor,
    *,
    block_size: int,
    start_pos: int,
    use_rb: bool,
    tv: torch.Tensor | None,
    log_ratio: torch.Tensor | None,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    prediction_length = block_size - start_pos
    if not use_rb:
        if log_ratio is None:
            raise RuntimeError("Missing log_ratio tensor for REAL loss.")
        ratio_slots = log_ratio.reshape(-1, block_size)[:, start_pos:].to(compute_dtype)
        log_b = torch.where(valid, ratio_slots, torch.zeros_like(ratio_slots)).clamp(
            max=0.0
        )
        log_prefix = torch.where(valid, log_b.cumsum(dim=-1), torch.zeros_like(log_b))
        return (log_prefix.exp() * valid.to(log_prefix.dtype)).sum(dim=-1)

    if tv is None:
        raise RuntimeError("Missing tv tensor for Rao-Blackwellized REAL loss.")
    tv_slots = tv.reshape(-1, block_size)[:, start_pos:].to(compute_dtype)
    overlap = torch.where(valid, 1.0 - tv_slots, torch.zeros_like(tv_slots))
    if prediction_length == 1:
        return overlap.sum(dim=-1)
    if log_ratio is None:
        raise RuntimeError("Missing log_ratio tensor for REAL loss.")
    # Rao-Blackwellization marginalizes the final step of each prefix term, so
    # path weights b_i are only needed on the first gamma - 1 prediction slots.
    ratio_slots = log_ratio.reshape(-1, block_size)[:, start_pos : block_size - 1].to(
        compute_dtype
    )
    log_b = torch.where(
        valid[:, :-1], ratio_slots, torch.zeros_like(ratio_slots)
    ).clamp(max=0.0)
    log_prefix_prev = torch.cat(
        [torch.zeros_like(log_b[:, :1]), log_b.cumsum(dim=-1)], dim=-1
    )
    log_prefix_prev = torch.where(
        valid, log_prefix_prev, torch.zeros_like(log_prefix_prev)
    )
    return (log_prefix_prev.exp() * overlap).sum(dim=-1)


def _prefix_valid_mask(
    slot_mask: torch.Tensor, block_size: int, start_pos: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return prefix-contiguous ``[N, gamma]`` slot mask and ``[B, T]`` full mask."""
    slot_valid = slot_mask.reshape(-1, block_size)[:, start_pos:].bool()
    # Cast to float32 before cumprod for accelerator compatibility (e.g. NPU).
    valid = slot_valid.to(torch.float32).cumprod(dim=-1).bool()
    full_valid = (
        torch.cat([torch.zeros_like(valid[:, :start_pos]), valid], dim=-1)
        if start_pos > 0
        else valid
    ).reshape_as(slot_mask)
    return valid, full_valid


def align_block_targets_for_real(
    anchor_positions: torch.Tensor,
    block_positions: torch.Tensor,
    block_loss_mask: torch.Tensor,
    input_ids: torch.Tensor,
    seq_loss_mask: torch.Tensor,
    document_ids: torch.Tensor,
    *,
    block_size: int,
    sample_from_anchor: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return document-safe, prefix-truncated ``(loss_mask, token_ids)`` for blocks."""
    shift = int(sample_from_anchor)
    total_seq_len = input_ids.shape[1]
    raw_target_idx = block_positions + shift
    in_bounds = raw_target_idx < total_seq_len
    target_idx = raw_target_idx.clamp(max=total_seq_len - 1)
    token_ids = input_ids[:, target_idx]

    block_active = (
        block_loss_mask.view(-1, block_size)
        .any(dim=-1)
        .repeat_interleave(block_size)
        .unsqueeze(0)
    )
    anchor_doc = document_ids[:, anchor_positions].repeat_interleave(block_size, dim=1)
    slot_mask = (
        seq_loss_mask[:, target_idx].bool()
        & in_bounds.unsqueeze(0)
        & (document_ids[:, target_idx] == anchor_doc)
        & block_active
    )
    _, full_valid = _prefix_valid_mask(
        slot_mask, block_size, 0 if sample_from_anchor else 1
    )
    return full_valid.to(block_loss_mask.dtype), token_ids


def compute_real_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    *,
    sample_from_anchor: bool = False,
    use_rb: bool = True,
    tv: torch.Tensor | None = None,
    log_ratio: torch.Tensor | None = None,
    implementation: str = "fused",
) -> RealLossOutput:
    """Compute the REAL (or REAL w/o RB) loss on block-aligned draft logits.

    Callers should incorporate any document-boundary masking into ``loss_mask``
    (e.g. via ``align_block_targets_for_real``); this function enforces prefix
    contiguity within each block.
    """
    start_pos = 0 if sample_from_anchor else 1
    _validate_real_inputs(
        logits,
        targets,
        token_ids,
        loss_mask,
        block_size,
        start_pos,
        sample_from_anchor,
        tv,
        log_ratio,
    )

    prediction_length = block_size - start_pos
    valid, full_valid = _prefix_valid_mask(loss_mask, block_size, start_pos)

    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32

    if logits.shape[-2] == 0:
        zero_scalar = logits.sum().to(compute_dtype) * 0.0
        return RealLossOutput(
            loss=zero_scalar,
            accept_len_sum=torch.zeros((), device=logits.device, dtype=compute_dtype),
            valid_blocks=torch.zeros((), device=logits.device, dtype=torch.int64),
            valid_mask=full_valid,
        )

    need_tv = use_rb and tv is None
    need_log_ratio = (not use_rb or prediction_length > 1) and log_ratio is None
    if need_tv or need_log_ratio:
        comp_tv, comp_log_ratio = _compute_primitives(
            logits,
            targets,
            token_ids,
            need_tv=need_tv,
            need_log_ratio=need_log_ratio,
            implementation=implementation,
        )
        tv = comp_tv if need_tv else tv
        log_ratio = comp_log_ratio if need_log_ratio else log_ratio

    block_eal = _block_eal_from_primitives(
        valid,
        block_size=block_size,
        start_pos=start_pos,
        use_rb=use_rb,
        tv=tv,
        log_ratio=log_ratio,
        compute_dtype=compute_dtype,
    )

    valid_len = valid.to(block_eal.dtype).sum(dim=-1)
    block_valid = valid.any(dim=-1)
    block_valid_mask = block_valid.to(block_eal.dtype)
    loss = ((valid_len - block_eal) * block_valid_mask).sum()
    accept_len_sum = ((block_eal.detach() + 1.0) * block_valid_mask).sum()
    valid_blocks = block_valid.sum()

    return RealLossOutput(
        loss=loss,
        accept_len_sum=accept_len_sum,
        valid_blocks=valid_blocks,
        valid_mask=full_valid,
    )
