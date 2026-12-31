"""Spancast native non-Transformer draft model (arXiv:2612.05048).

Implements the three paper components in pure PyTorch:

* Grouped State Channel (GSC): unit-RMS grouped recurrent state carry with
  unconstrained gated read-out and cross-group mixing.
* Null-Key Attention: softmax attention augmented with a zero-value null key
  and continuous-phase rotary positions.
* Masked Parallel Tree Decoding: a shared prefix memory bank plus a
  parameter-shared constant-depth draft decoder used by the span, path and
  branch training stages, supervised by the composite masked objective.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch
from torch import nn
from transformers import PretrainedConfig

from speculators import SpeculatorModel
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.spancast.config import SpancastSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

__all__ = ["SpancastDraftModel"]

_PREFIX_CHUNK_QUERIES = 256


def _rms_norm0(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Parameter-free RMS normalization over the last dimension."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def _rms_norm_heads(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _rms_norm0(x, eps) * weight.unsqueeze(-2)


class _ScaledRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm0(x, self.eps) * self.weight


class GroupedStateChannel(nn.Module):
    """Grouped State Channel: grouped unit-RMS recurrence + gated read-out.

    The per-token recurrence is inherently sequential; prefix sequences are
    processed as overlapping windows (as in the reference implementation) so
    the Python-level loop length is the window length, not the sequence length.
    """

    def __init__(
        self,
        width: int,
        groups: int,
        group_width: int,
        eps: float,
        kappa: float,
        has_obs_in: bool = False,
    ) -> None:
        super().__init__()
        self.width = width
        self.groups = groups
        self.group_width = group_width
        self.state_width = groups * group_width
        self.eps = eps
        self.kappa = kappa
        self.has_obs_in = has_obs_in

        self.w_n = nn.Parameter(torch.ones(width))
        self.w_eb = nn.Linear(width, self.state_width + groups, bias=False)
        self.w_obs_in = (
            nn.Linear(width, self.state_width, bias=False) if has_obs_in else None
        )

        inv = 1.0 / math.sqrt(group_width)
        self.m1 = nn.Parameter(torch.randn(groups, group_width, group_width) * inv)
        self.m2 = nn.Parameter(torch.randn(groups, group_width, group_width) * inv)
        self.ms = nn.Parameter(torch.randn(groups, group_width, group_width) * inv)
        self.wa = nn.Parameter(torch.randn(groups, group_width, group_width) * inv)
        self.ba = nn.Parameter(torch.zeros(groups, group_width))
        self.beta = nn.Parameter(
            torch.linspace(-2.0, 2.0, group_width).unsqueeze(0).repeat(groups, 1)
        )
        self.c_mix = nn.Parameter(
            torch.eye(groups) + 0.02 * torch.randn(groups, groups)
        )
        self.alpha_mix = nn.Parameter(torch.zeros(groups, group_width))
        self.w_out = nn.Linear(self.state_width, width, bias=False)

    def _token_evidence(
        self, x: torch.Tensor, e_obs: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proj = self.w_eb(_rms_norm0(x, self.eps) * self.w_n)
        e_s, rho = proj[..., : self.state_width], proj[..., self.state_width :]
        if e_obs is not None and self.w_obs_in is not None:
            e_s = e_s + self.w_obs_in(e_obs)
        shape = (*x.shape[:-1], self.groups, self.group_width)
        return e_s.reshape(shape), rho.unsqueeze(-1) + self.beta

    def _recurrence(
        self, e: torch.Tensor, rho: torch.Tensor, s0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the recurrence over the time axis of ``e``.

        ``e``/``rho``: [N, L, G, dg] / [N, L, G]; ``s0``: [N, G, dg].
        Returns per-step gated outputs [N, L, G, dg] and states [N, L, G, dg].
        """
        zs: list[torch.Tensor] = []
        ss: list[torch.Tensor] = []
        state = s0
        for t in range(e.shape[1]):
            e_t = e[:, t]
            alpha = torch.sigmoid(
                torch.einsum("ngd,ged->nge", state, self.wa) + rho[:, t] + self.ba
            )
            v = _rms_norm0(alpha * state + (1.0 - alpha) * e_t, self.eps)
            u1 = torch.einsum("ngd,gde->nge", v, self.m1)
            u2 = torch.einsum("ngd,gde->nge", v, self.m2)
            v_rot = torch.einsum("ngd,gde->nge", v, self.ms)
            z = torch.nn.functional.silu(u1) * u2
            state = _rms_norm0(v_rot + self.kappa * torch.tanh(u1) * u2, self.eps)
            zs.append(z)
            ss.append(state)
        return torch.stack(zs, dim=1), torch.stack(ss, dim=1)

    def _readout(self, z: torch.Tensor) -> torch.Tensor:
        z_mixed = torch.einsum("...gd,hg->...hd", z, self.c_mix)
        out = z + _rms_norm0(z * z_mixed, self.eps) * self.alpha_mix
        return self.w_out(out.flatten(-2))

    def forward_sequence(
        self,
        x: torch.Tensor,
        s0: torch.Tensor | None = None,
        e_obs: torch.Tensor | None = None,
        chunk_size: int = 64,
        overlap: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefix pass: returns (delta, per-position state)."""
        batch, seq_len = x.shape[0], x.shape[1]
        e, rho = self._token_evidence(x, e_obs)
        if s0 is None:
            s0 = x.new_zeros(batch, self.groups, self.group_width)

        ch, ov = max(1, chunk_size), max(0, overlap)
        if seq_len <= ov + ch:
            z, s = self._recurrence(e, rho, s0)
            return self._readout(z), s

        # Build overlapping windows so the recurrence state is reset per window
        # (matching the reference chunked GSC), and batch all windows together.
        front = e[:, :1].expand(-1, ov, -1, -1)
        e_pad = torch.cat([front, e], dim=1)
        rho_pad = torch.cat([rho[:, :1].expand(-1, ov, -1), rho], dim=1)
        n_win = (seq_len + ch - 1) // ch
        pad_r = n_win * ch + ov - e_pad.shape[1]
        if pad_r > 0:
            e_pad = torch.cat([e_pad, e_pad[:, -1:].expand(-1, pad_r, -1, -1)], dim=1)
            rho_pad = torch.cat([rho_pad, rho_pad[:, -1:].expand(-1, pad_r, -1)], dim=1)

        win_e = e_pad.unfold(1, ov + ch, ch).permute(0, 1, 4, 2, 3)
        win_rho = rho_pad.unfold(1, ov + ch, ch).permute(0, 1, 3, 2)
        n_win = win_e.shape[1]
        win_e = win_e.reshape(batch * n_win, ov + ch, self.groups, self.group_width)
        win_rho = win_rho.reshape(batch * n_win, ov + ch, self.groups)
        s_win = s0.new_zeros(batch * n_win, self.groups, self.group_width)
        z, s = self._recurrence(win_e, win_rho, s_win)
        z = z[:, ov:].reshape(batch, n_win * ch, self.groups, self.group_width)
        s = s[:, ov:].reshape(batch, n_win * ch, self.groups, self.group_width)
        return self._readout(z[:, :seq_len]), s[:, :seq_len]

    def forward_draft(
        self, x: torch.Tensor, s0: torch.Tensor, e_obs: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft pass: x/s0 are [P, K, D] / [P, G, dg]."""
        e, rho = self._token_evidence(x, e_obs)
        z, s = self._recurrence(e, rho, s0)
        return self._readout(z), s


class NullKeyAttention(nn.Module):
    """Softmax attention with a zero-value null key and continuous-phase RoPE."""

    def __init__(
        self,
        width: int,
        heads: int,
        eps: float,
        rope_base: float,
        phase_scale: float,
        null_bias_init: float,
        gamma_init: float,
    ) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width {width} not divisible by heads {heads}")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.eps = eps
        self.phase_scale = phase_scale

        self.qkv = nn.Linear(width, 3 * width + 2 * heads, bias=False)
        self.q_norm = nn.Parameter(torch.ones(heads, self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(heads, self.head_dim))
        self.log_gamma = nn.Parameter(torch.full((heads,), math.log(gamma_init)))
        self.tau_bias = nn.Parameter(torch.full((heads,), null_bias_init))
        inv_freq = 1.0 / (
            rope_base
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                / self.head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.log_freq = nn.Parameter(inv_freq.log().unsqueeze(0).repeat(heads, 1))
        self.out_proj = nn.Linear(width, width, bias=False)

    def _rope(
        self, x: torch.Tensor, pos: torch.Tensor, phi: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, H, L, dk], pos: [B, L], phi: [B, H, L]
        eff = pos.to(x.dtype).unsqueeze(1) + self.phase_scale * torch.tanh(phi)
        freq = self.log_freq.clamp(-12.0, 2.0).exp().to(x.dtype)
        ang = eff.unsqueeze(-1) * freq[None, :, None, :]
        cos, sin = ang.cos(), ang.sin()
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack(
            [x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1
        ).flatten(-2)

    def project(
        self, x: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (q, k, v, psi) with q/k normalized and RoPE applied."""
        batch, seq_len, _ = x.shape
        proj = self.qkv(x)
        qkv, extra = proj[..., : 3 * self.width], proj[..., 3 * self.width :]
        q, k, v = qkv.view(batch, seq_len, 3, self.heads, self.head_dim).unbind(dim=2)
        q = _rms_norm_heads(q.transpose(1, 2), self.q_norm, self.eps)
        k = _rms_norm_heads(k.transpose(1, 2), self.k_norm, self.eps)
        v = v.transpose(1, 2)
        phi = extra[..., : self.heads].transpose(1, 2)
        psi = extra[..., self.heads :].transpose(1, 2) + self.tau_bias[None, :, None]
        q = self._rope(q, pos, phi)
        k = self._rope(k, pos, phi)
        return q, k, v, psi

    def gamma(self) -> torch.Tensor:
        return self.log_gamma.clamp(-8.0, 8.0).exp()

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        psi: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Manual null-key attention; ``valid`` is [B, Lq, Lk] (or broadcastable)."""
        scale = self.gamma()[None, :, None, None] / math.sqrt(self.head_dim)
        logits = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
        logits = logits.masked_fill(~valid[:, None], float("-inf"))
        logits = torch.cat([logits, psi.unsqueeze(-1)], dim=-1)
        probs = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        return torch.einsum("bhqk,bhkd->bhqd", probs[..., :-1], v)

    def forward_prefix(
        self, x: torch.Tensor, pos: torch.Tensor, doc_ids: torch.Tensor
    ) -> torch.Tensor:
        q, k, v, psi = self.project(x, pos)
        seq_len = x.shape[1]
        outputs = []
        for start in range(0, seq_len, _PREFIX_CHUNK_QUERIES):
            end = min(start + _PREFIX_CHUNK_QUERIES, seq_len)
            q_c = q[:, :, start:end]
            same_doc = doc_ids[:, start:end, None] == doc_ids[:, None, :]
            causal = pos[:, start:end, None] >= pos[:, None, :]
            valid = same_doc & causal
            out = self.attend(q_c, k, v, psi[:, :, start:end], valid)
            outputs.append(out)
        return self.out_proj(torch.cat(outputs, dim=2).transpose(1, 2).reshape(x.shape))


class SpancastBlock(nn.Module):
    def __init__(self, config: SpancastSpeculatorConfig) -> None:
        super().__init__()
        width = config.hidden_size
        self.norm = _ScaledRMSNorm(width, config.transformer_layer_config.rms_norm_eps)
        self.gsc = GroupedStateChannel(
            width,
            config.gsc_groups,
            config.gsc_group_width,
            config.transformer_layer_config.rms_norm_eps,
            config.gsc_kappa_state,
        )
        self.attn = NullKeyAttention(
            width,
            config.num_attention_heads,
            config.transformer_layer_config.rms_norm_eps,
            config.rope_base,
            config.phase_scale,
            config.null_bias_init,
            config.gamma_init,
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        doc_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta, state = self.gsc.forward_sequence(x)
        u = x + delta
        attn_out = self.attn.forward_prefix(self.norm(u), pos, doc_ids)
        return u + attn_out, state


class SharedPrefixMemory(nn.Module):
    """Compile multi-layer prefix states into one shared KV bank."""

    def __init__(self, config: SpancastSpeculatorConfig) -> None:
        super().__init__()
        width = config.hidden_size
        eps = config.transformer_layer_config.rms_norm_eps
        self.width = width
        self.heads = config.num_decoder_heads
        self.head_dim = width // self.heads
        self.eps = eps
        self.num_layers = config.prefix_layers
        self.mix_lex = nn.Parameter(torch.zeros(config.prefix_layers))
        self.mix_ctx = nn.Parameter(torch.zeros(config.prefix_layers))
        self.w_nlex = nn.Parameter(torch.ones(width))
        self.w_nctx = nn.Parameter(torch.ones(width))
        self.lex_to_kvp = nn.Linear(
            width, self.heads * self.head_dim + self.heads, bias=False
        )
        self.ctx_to_v = nn.Linear(width, self.heads * self.head_dim, bias=False)
        self.k_norm = nn.Parameter(torch.ones(self.heads, self.head_dim))
        inv_freq = 1.0 / (
            config.rope_base
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.log_freq = nn.Parameter(inv_freq.log().unsqueeze(0).repeat(self.heads, 1))
        self.phase_scale = config.phase_scale
        state_width = config.gsc_groups * config.gsc_group_width
        # State bridge from the last prefix-layer state at the anchor position.
        self.w_nbnd = _ScaledRMSNorm(state_width, eps)
        self.bnd_to_solv = nn.Linear(state_width, state_width, bias=False)

    def compile(
        self,
        layer_hidden: list[torch.Tensor],
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_lex = torch.softmax(self.mix_lex.float(), dim=0).to(layer_hidden[0].dtype)
        w_ctx = torch.softmax(self.mix_ctx.float(), dim=0).to(layer_hidden[0].dtype)
        h_lex = sum(w * h for w, h in zip(w_lex, layer_hidden, strict=True))
        h_ctx = sum(w * h for w, h in zip(w_ctx, layer_hidden, strict=True))
        batch, seq_len, _ = h_lex.shape
        kvp = self.lex_to_kvp(_rms_norm0(h_lex, self.eps) * self.w_nlex)
        k = kvp[..., : self.heads * self.head_dim]
        phi = kvp[..., self.heads * self.head_dim :]
        v = self.ctx_to_v(_rms_norm0(h_ctx, self.eps) * self.w_nctx)
        k = _rms_norm_heads(
            k.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2),
            self.k_norm,
            self.eps,
        )
        phi = phi.transpose(1, 2)
        freq = self.log_freq.clamp(-12.0, 2.0).exp().to(k.dtype)
        eff = pos.to(k.dtype).unsqueeze(1) + self.phase_scale * torch.tanh(phi)
        ang = eff.unsqueeze(-1) * freq[None, :, None, :]
        cos, sin = ang.cos(), ang.sin()
        k0, k1 = k[..., 0::2], k[..., 1::2]
        k = torch.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1).flatten(-2)
        v = v.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        return k, v, h_ctx

    def bridge(self, state_at_anchor: torch.Tensor) -> torch.Tensor:
        # state_at_anchor: [P, G*dg]
        bridged = self.bnd_to_solv(self.w_nbnd(state_at_anchor))
        return _rms_norm0(bridged, self.eps)


class DraftDecoderCell(nn.Module):
    """One parameter-shared GSC + Null-Key Attention draft decoder cell."""

    def __init__(self, config: SpancastSpeculatorConfig) -> None:
        super().__init__()
        width = config.hidden_size
        eps = config.transformer_layer_config.rms_norm_eps
        self.width = width
        self.heads = config.num_decoder_heads
        self.head_dim = width // self.heads
        self.eps = eps
        self.gsc = GroupedStateChannel(
            width,
            config.gsc_groups,
            config.gsc_group_width,
            eps,
            config.gsc_kappa_state,
            has_obs_in=True,
        )
        self.norm_gsc = _ScaledRMSNorm(width, eps)
        self.norm_attn = _ScaledRMSNorm(width, eps)
        self.norm_obs = _ScaledRMSNorm(width, eps)
        self.q_proj = nn.Linear(
            width, self.heads * self.head_dim + self.heads, bias=False
        )
        self.obs_kv = nn.Linear(width, 2 * self.heads * self.head_dim, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.heads, self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.heads, self.head_dim))
        self.log_gamma = nn.Parameter(torch.tensor(math.log(config.gamma_init)))
        self.tau_bias = nn.Parameter(torch.full((self.heads,), config.null_bias_init))
        self.out_proj = nn.Linear(width, width, bias=False)
        inv_freq = 1.0 / (
            config.rope_base
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.log_freq = nn.Parameter(inv_freq.log().unsqueeze(0).repeat(self.heads, 1))
        self.phase_scale = config.phase_scale

    def _rope(
        self, x: torch.Tensor, pos: torch.Tensor, phi: torch.Tensor
    ) -> torch.Tensor:
        eff = pos.to(x.dtype).unsqueeze(1) + self.phase_scale * torch.tanh(phi)
        freq = self.log_freq.clamp(-12.0, 2.0).exp().to(x.dtype)
        ang = eff.unsqueeze(-1) * freq[None, :, None, :]
        cos, sin = ang.cos(), ang.sin()
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack(
            [x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1
        ).flatten(-2)

    def forward(
        self,
        hidden: torch.Tensor,
        e_obs: torch.Tensor | None,
        obs_mask: torch.Tensor | None,
        s0: torch.Tensor,
        mem: tuple[torch.Tensor, torch.Tensor],
        mem_valid: torch.Tensor,
        obs_positions: torch.Tensor,
        depth_embed: torch.Tensor,
        eta_ch: torch.Tensor,
        eta_att: torch.Tensor,
    ) -> torch.Tensor:
        k_mem, v_mem = mem
        delta, _ = self.gsc.forward_draft(
            self.norm_gsc(hidden) + depth_embed, s0, e_obs
        )
        u = hidden + delta * eta_ch
        batch, span, width = u.shape
        qpsi = self.q_proj(self.norm_attn(u))
        q = qpsi[..., : self.heads * self.head_dim]
        psi = qpsi[..., self.heads * self.head_dim :]
        q = _rms_norm_heads(
            q.view(batch, span, self.heads, self.head_dim).transpose(1, 2),
            self.q_norm,
            self.eps,
        )
        phi = psi.transpose(1, 2)
        q = self._rope(q, obs_positions, phi)
        psi = psi.transpose(1, 2) + self.tau_bias[None, :, None]

        gamma = self.log_gamma.clamp(-8.0, 8.0).exp()
        scale = gamma / math.sqrt(self.head_dim)
        logits_mem = torch.einsum("bhqd,htd->bhqt", q, k_mem) * scale
        logits_mem = logits_mem.masked_fill(~mem_valid[:, None], float("-inf"))
        parts = [logits_mem]
        values = [v_mem.unsqueeze(0).expand(batch, -1, -1, -1)]
        if e_obs is not None and obs_mask is not None:
            obs = self.obs_kv(self.norm_obs(e_obs))
            k_obs = obs[..., : self.heads * self.head_dim]
            v_obs = obs[..., self.heads * self.head_dim :]
            k_obs = k_obs.view(batch, span, self.heads, self.head_dim).transpose(1, 2)
            v_obs = v_obs.view(batch, span, self.heads, self.head_dim).transpose(1, 2)
            k_obs = _rms_norm_heads(k_obs, self.k_norm, self.eps)
            k_obs = self._rope(k_obs, obs_positions, phi)
            logits_obs = torch.einsum("bhqd,bhkd->bhqk", q, k_obs) * scale
            allowed = torch.arange(span, device=u.device).unsqueeze(0) >= torch.arange(
                span, device=u.device
            ).unsqueeze(1)
            observed = obs_mask.bool().unsqueeze(1) & allowed.unsqueeze(0)
            logits_obs = logits_obs.masked_fill(~observed[:, None], float("-inf"))
            parts.append(logits_obs)
            values.append(v_obs)
        logits = torch.cat([*parts, psi.unsqueeze(-1)], dim=-1)
        probs = torch.softmax(logits.float(), dim=-1).to(u.dtype)
        out = torch.zeros_like(q)
        offset = 0
        mem_len = k_mem.shape[-2]
        out = out + torch.einsum("bhqt,htd->bhqd", probs[..., :mem_len], v_mem)
        offset = mem_len
        if len(parts) > 1:
            out = out + torch.einsum(
                "bhqk,bhkd->bhqd", probs[..., offset : offset + span], values[1]
            )
        out = out.transpose(1, 2).reshape(batch, span, width)
        return u + self.out_proj(out) * eta_att


@SpeculatorModel.register("spancast")
class SpancastDraftModel(SpeculatorModel):
    """Spancast: native non-Transformer target-agnostic drafter."""

    config_class: ClassVar[type[SpancastSpeculatorConfig]] = (  # type: ignore[misc]
        SpancastSpeculatorConfig
    )
    _keys_to_ignore_on_load_missing: ClassVar[list[str]] = []  # type: ignore[misc]

    def __init__(self, config: SpancastSpeculatorConfig) -> None:
        super().__init__(config=config)
        width = config.hidden_size
        eps = config.transformer_layer_config.rms_norm_eps
        self.hidden_size = width
        self.vocab = config.vocab_size
        self.draft_vocab = config.draft_vocab_size
        self.span_horizon = config.span_horizon
        self.eps = eps

        self.embed_tokens = nn.Embedding(self.vocab, width)
        self.lm_head = nn.Linear(width, self.draft_vocab, bias=False)
        nn.init.normal_(self.embed_tokens.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)

        self.prefix_blocks = nn.ModuleList(
            [SpancastBlock(config) for _ in range(config.prefix_layers)]
        )
        self.prefix_norm = _ScaledRMSNorm(width, eps)
        self.memory = SharedPrefixMemory(config)

        self.cells = nn.ModuleList(
            [DraftDecoderCell(config) for _ in range(config.num_decoder_cells)]
        )
        max_depth = (
            config.depth_stage0 + config.depth_path + 2 * config.depth_branch + 1
        )
        self.depth_embedding = nn.Parameter(torch.randn(max_depth, width) * 0.02)
        self.eta_ch = nn.Parameter(torch.ones(max_depth))
        self.eta_att = nn.Parameter(torch.ones(max_depth))
        self.mask_embedding = nn.Parameter(torch.randn(width) * 0.02)
        self.pos_embedding = nn.Parameter(
            torch.randn(config.span_horizon, width) * 0.02
        )
        self.span_in = nn.Linear(width, width, bias=False)

        self.phi_w1 = nn.Linear(width, width, bias=False)
        self.phi_w2 = nn.Linear(width, width, bias=False)
        self.phi_w3 = nn.Linear(width, width, bias=False)
        self.phi_b = nn.Parameter(torch.zeros(width))

        self.gen_head = nn.Linear(width, 1, bias=True)
        self.copy_head = nn.Linear(width, width, bias=False)

        self.post_init()

    @property
    def layers(self) -> nn.ModuleList:
        # FSDP wraps the tensor-owning blocks; prefix encoder + decoder cells.
        modules = nn.ModuleList()
        modules.extend(self.prefix_blocks)
        modules.extend(self.cells)
        return modules

    @property
    def target_layer_ids(self) -> list[int]:
        # Spancast is target-agnostic; it ignores verifier hidden states but the
        # data pipeline still materializes the verifier's last-layer states.
        return [self.config.transformer_layer_config.num_hidden_layers]

    def _in(self, x: torch.Tensor) -> torch.Tensor:
        return self.span_in(_rms_norm0(x, self.eps))

    def _phi(self, e_in: torch.Tensor, h_blk: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(
            self.phi_w1(_rms_norm0(e_in, self.eps))
            + self.phi_w2(_rms_norm0(h_blk, self.eps))
            + self.phi_b
        )
        return e_in + gate * self.phi_w3(h_blk)

    def _run_stage(
        self,
        hidden: torch.Tensor,
        e_obs: torch.Tensor | None,
        obs_mask: torch.Tensor | None,
        s0: torch.Tensor,
        mem: tuple[torch.Tensor, torch.Tensor],
        mem_valid: torch.Tensor,
        obs_positions: torch.Tensor,
        depths: int,
        depth_offset: int,
        start_cell: int,
    ) -> torch.Tensor:
        for r in range(depths):
            cell = self.cells[(start_cell + r) % len(self.cells)]
            depth = depth_offset + r
            hidden = cell(
                hidden,
                e_obs,
                obs_mask,
                s0,
                mem,
                mem_valid,
                obs_positions,
                self.depth_embedding[depth],
                self.eta_ch[depth],
                self.eta_att[depth],
            )
        return _rms_norm0(hidden, self.eps) * self.prefix_norm.weight

    def _mix_log_probs(
        self,
        hidden: torch.Tensor,
        copy_key: torch.Tensor,
        copy_valid: torch.Tensor,
        copy_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Pointer-generator log-probabilities over the draft vocabulary.

        ``hidden``: [N, D]; ``copy_key``: [T, D]; ``copy_valid``/``copy_ids``:
        [N, T]. Returns [N, V] log-probabilities.
        """
        logits = self.lm_head(hidden).float()
        gen_logp = torch.log_softmax(logits, dim=-1) + torch.nn.functional.logsigmoid(
            self.gen_head(hidden)
        )
        copy_scores = torch.einsum(
            "nd,td->nt", self.copy_head(hidden), copy_key
        ) / math.sqrt(self.hidden_size)
        copy_scores = copy_scores.masked_fill(~copy_valid, float("-inf"))
        copy_logp = torch.log_softmax(
            copy_scores.float(), dim=-1
        ) - torch.nn.functional.softplus(self.gen_head(hidden))
        copy_vocab = torch.zeros_like(gen_logp)
        safe_ids = copy_ids.clamp(max=self.draft_vocab - 1)
        copy_vocab.scatter_add_(1, safe_ids, copy_logp.exp())
        return torch.logaddexp(gen_logp, copy_vocab.clamp_min(1e-30).log())

    def _nll(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        valid: torch.Tensor,
        copy_key: torch.Tensor,
        copy_valid: torch.Tensor,
        copy_ids: torch.Tensor,
        position_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden.numel() == 0 or not bool(valid.any()):
            return hidden.new_zeros(()), hidden.new_zeros(())
        hidden = hidden[valid]
        targets = targets[valid]
        logp = self._mix_log_probs(hidden, copy_key, copy_valid[valid], copy_ids[valid])
        safe_targets = targets.clamp(max=self.draft_vocab - 1).unsqueeze(1)
        nll = -logp.gather(1, safe_targets).squeeze(1)
        if position_weights is not None:
            nll = nll * position_weights[valid]
        return nll.sum(), valid.sum().to(nll.dtype)

    def _select_anchors(
        self,
        doc_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        span = self.span_horizon
        limit = seq_len - span - 1
        candidates: list[int] = []
        if limit > 0:
            doc = doc_ids[0].tolist()
            mask = loss_mask[0].tolist()
            for c in range(limit):
                if mask[c + 1] and all(doc[c + j] == doc[c] for j in range(span + 1)):
                    candidates.append(c)
        if not candidates:
            return torch.zeros(0, dtype=torch.long, device=doc_ids.device)
        max_positions = self.config.num_prefix_positions
        if len(candidates) > max_positions:
            stride = len(candidates) / max_positions
            candidates = [candidates[int(i * stride)] for i in range(max_positions)]
        return torch.tensor(candidates, dtype=torch.long, device=doc_ids.device)

    def forward(  # noqa: C901
        self,
        input_ids: torch.Tensor,
        document_ids: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,  # noqa: ARG002
        position_ids: torch.Tensor | None = None,
        anchor_positions: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple:
        input_ids = input_ids.long()
        device = input_ids.device
        if input_ids.shape[0] != 1:
            raise ValueError("Spancast forward expects packed batches of size 1")
        batch, seq_len = input_ids.shape
        doc_ids = document_ids.reshape(batch, seq_len).long()
        if position_ids is None:
            pos = torch.arange(seq_len, device=device).unsqueeze(0)
        else:
            pos = position_ids.reshape(batch, seq_len).long()
        if loss_mask is None:
            loss_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            loss_mask = loss_mask.reshape(batch, seq_len).bool()

        config = self.config
        span = min(self.span_horizon, max(1, seq_len - 2))
        x = self.embed_tokens(input_ids)
        layer_hidden: list[torch.Tensor] = []
        state_seq: torch.Tensor | None = None
        for block in self.prefix_blocks:
            x, state_seq = block(x, pos, doc_ids)
            layer_hidden.append(x)
        h_bar = self.prefix_norm(x)

        anchors = self._select_anchors(doc_ids, loss_mask, seq_len)
        metrics: dict[str, torch.Tensor] = {}
        if anchors.numel() == 0:
            zero = h_bar.sum() * 0.0
            metrics["loss_sum"] = zero.detach()
            metrics["loss_total"] = torch.ones((), device=device)
            metrics["loss"] = zero.detach()
            return ([], zero, metrics)

        k_mem, v_mem, h_ctx = self.memory.compile(layer_hidden, pos)
        copy_key = h_ctx[0]
        anchor_doc = doc_ids[0, anchors]
        mem_valid = (doc_ids[0].unsqueeze(0) == anchor_doc.unsqueeze(1)) & (
            torch.arange(seq_len, device=device).unsqueeze(0) <= anchors.unsqueeze(1)
        )
        take = torch.arange(span, device=device)
        span_pos = anchors.unsqueeze(1) + 1 + take.unsqueeze(0)
        in_range = span_pos < seq_len
        same_doc = (
            doc_ids[0, span_pos.clamp(max=seq_len - 1)]
            == anchor_doc.unsqueeze(1)
        )
        span_valid = in_range & same_doc & loss_mask[0, span_pos.clamp(max=seq_len - 1)]
        targets = input_ids[0, span_pos.clamp(max=seq_len - 1)]
        copy_valid = mem_valid
        copy_ids = input_ids[0].unsqueeze(0).expand(anchors.numel(), seq_len)
        mem_valid_attn = mem_valid.unsqueeze(1).expand(-1, span, -1)
        obs_positions = span_pos

        if state_seq is None:
            state_seq = x.new_zeros(seq_len, config.gsc_groups, config.gsc_group_width)
        s0 = self.memory.bridge(state_seq[0, anchors].reshape(anchors.numel(), -1))
        s0 = s0.reshape(anchors.numel(), config.gsc_groups, config.gsc_group_width)
        mem = (k_mem[0], v_mem[0])

        # Stage 0: masked parallel span.
        init = self.mask_embedding.unsqueeze(0) + self.pos_embedding[:span]
        hidden = self._in(init).unsqueeze(0).expand(anchors.numel(), -1, -1)
        h_blk = self._run_stage(
            hidden, None, None, s0, mem, mem_valid_attn, obs_positions,
            config.depth_stage0, 0, 0,
        )
        logits0 = self._mix_log_probs(
            h_blk.reshape(-1, self.hidden_size),
            copy_key,
            copy_valid.unsqueeze(1).expand(-1, span, -1).reshape(-1, seq_len),
            copy_ids.unsqueeze(1).expand(-1, span, -1).reshape(-1, seq_len),
        )
        primary = logits0.argmax(dim=-1).view(anchors.numel(), span)
        mu = torch.exp(
            -torch.arange(span, device=device, dtype=torch.float32)
            / config.horizon_decay
        )
        mu = (mu / mu.sum()).to(h_blk.dtype)

        # Stage 1: causal path scoring.
        e_primary = self.embed_tokens(primary)
        h_path_in = self._phi(self._in(e_primary), h_blk)
        obs_mask = torch.ones(anchors.numel(), span, dtype=torch.bool, device=device)
        h_path = self._run_stage(
            h_path_in, e_primary, obs_mask, s0, mem, mem_valid_attn, obs_positions,
            config.depth_path, config.depth_stage0, config.num_decoder_cells // 2,
        )
        path_targets = targets[:, 1:]
        path_valid = span_valid[:, 1:] & span_valid[:, :-1]
        path_loss_sum, path_total = self._nll(
            h_path[:, :-1].reshape(-1, self.hidden_size),
            path_targets.reshape(-1),
            path_valid.reshape(-1),
            copy_key,
            copy_valid.unsqueeze(1).expand(-1, span - 1, -1).reshape(-1, seq_len),
            copy_ids.unsqueeze(1).expand(-1, span - 1, -1).reshape(-1, seq_len),
            position_weights=mu[:-1].repeat(anchors.numel()).to(h_path.dtype),
        )

        # Stage 2: masked branch completion. A random branch point a per anchor
        # masks the suffix positions k > a; observed draft states are the
        # unmasked prefix of the primary path.
        branch_a = torch.randint(
            1, max(2, span), (anchors.numel(),), device=device
        ).clamp(max=span - 1)
        branch_mask = take.unsqueeze(0) > branch_a.unsqueeze(1)
        masked_primary = primary.masked_fill(branch_mask, 0)
        e_masked = self.embed_tokens(masked_primary)
        h_branch_in = self._phi(self._in(e_masked), h_blk)
        obs_branch = (~branch_mask).to(h_branch_in.dtype).unsqueeze(-1) * e_primary
        h_branch = self._run_stage(
            h_branch_in,
            obs_branch,
            ~branch_mask,
            s0,
            mem,
            mem_valid_attn,
            obs_positions,
            config.depth_branch, config.depth_stage0 + config.depth_path, 0,
        )
        branch_valid = branch_mask & span_valid
        branch_mu = mu.repeat(anchors.numel()).to(h_branch.dtype)
        branch_loss_sum, branch_total = self._nll(
            h_branch.reshape(-1, self.hidden_size),
            targets.reshape(-1),
            branch_valid.reshape(-1),
            copy_key,
            copy_valid.unsqueeze(1).expand(-1, span, -1).reshape(-1, seq_len),
            copy_ids.unsqueeze(1).expand(-1, span, -1).reshape(-1, seq_len),
            position_weights=branch_mu,
        )

        # Prefix LM NLL at the anchor positions.
        pref_targets = input_ids[0, anchors + 1]
        pref_valid = loss_mask[0, anchors + 1]
        pref_copy_valid = mem_valid
        pref_copy_ids = input_ids[0].unsqueeze(0).expand(anchors.numel(), seq_len)
        pref_loss_sum, pref_total = self._nll(
            h_bar[0, anchors],
            pref_targets,
            pref_valid,
            copy_key,
            pref_copy_valid,
            pref_copy_ids,
        )

        # Block span NLL (all k).
        blk_weights = mu.repeat(anchors.numel()).to(h_blk.dtype)
        blk_loss_sum, blk_total = self._nll(
            h_blk.reshape(-1, self.hidden_size),
            targets.reshape(-1),
            span_valid.reshape(-1),
            copy_key,
            copy_valid.unsqueeze(1).expand(-1, span, -1).reshape(-1, seq_len),
            copy_ids.unsqueeze(1).expand(-1, span, -1).reshape(-1, seq_len),
            position_weights=blk_weights,
        )

        def _mean(total_sum: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
            if not bool(count > 0):
                return total_sum * 0.0
            return total_sum / count

        loss_pref = _mean(pref_loss_sum, pref_total)
        loss_blk = _mean(blk_loss_sum, blk_total)
        loss_path = _mean(path_loss_sum, path_total)
        loss_branch = _mean(branch_loss_sum, branch_total)
        loss = (
            config.loss_pref_weight * loss_pref
            + config.loss_blk_weight * loss_blk
            + config.loss_path_weight * loss_path
            + config.loss_branch_weight * loss_branch
        )

        metrics["loss_pref"] = loss_pref.detach()
        metrics["loss_blk"] = loss_blk.detach()
        metrics["loss_path"] = loss_path.detach()
        metrics["loss_branch"] = loss_branch.detach()
        metrics["loss_sum"] = loss.detach()
        metrics["loss_total"] = torch.ones((), device=device)
        metrics["loss"] = loss.detach()
        with torch.no_grad():
            correct = primary == targets
            metrics["span_acc_sum"] = (correct & span_valid).sum().float()
            metrics["span_acc_total"] = span_valid.sum().float()
        return ([primary], loss, metrics)

    @classmethod
    def from_training_args(
        cls,
        verifier_config: PretrainedConfig,
        *,
        verifier_name_or_path: str | None = None,
        span_horizon: int | None = None,
        prefix_layers: int | None = None,
        num_decoder_cells: int | None = None,
        depth_stage0: int | None = None,
        depth_path: int | None = None,
        depth_branch: int | None = None,
        branch_width: int | None = None,
        num_prefix_positions: int | None = None,
        gsc_groups: int | None = None,
        gsc_group_width: int | None = None,
        num_attention_heads: int | None = None,
        num_decoder_heads: int | None = None,
        draft_vocab_size: int | None = None,
        **kwargs: Any,
    ) -> "SpancastDraftModel":
        draft_vocab = draft_vocab_size or verifier_config.vocab_size
        config = SpancastSpeculatorConfig(
            transformer_layer_config=verifier_config,
            draft_vocab_size=draft_vocab,
            **{
                key: value
                for key, value in {
                    "span_horizon": span_horizon,
                    "prefix_layers": prefix_layers,
                    "num_decoder_cells": num_decoder_cells,
                    "depth_stage0": depth_stage0,
                    "depth_path": depth_path,
                    "depth_branch": depth_branch,
                    "branch_width": branch_width,
                    "num_prefix_positions": num_prefix_positions,
                    "gsc_groups": gsc_groups,
                    "gsc_group_width": gsc_group_width,
                    "num_attention_heads": num_attention_heads
                    or getattr(verifier_config, "num_attention_heads", None),
                    "num_decoder_heads": num_decoder_heads
                    or getattr(verifier_config, "num_attention_heads", None),
                }.items()
                if value is not None
            },
            speculators_config=SpeculatorsConfig(
                algorithm="spancast",
                proposal_methods=[
                    GreedyTokenProposalConfig(
                        speculative_tokens=(span_horizon or 8),
                    )
                ],
                default_proposal_method="greedy",
                verifier=VerifierConfig.from_pretrained(verifier_name_or_path)
                if verifier_name_or_path
                else VerifierConfig(name_or_path=None, architectures=[]),
            ),
        )
        return cls(config=config)

    @staticmethod
    def get_trainer_kwargs(**kwargs: Any) -> tuple[dict, dict]:  # noqa: ARG004
        return {}, {}
