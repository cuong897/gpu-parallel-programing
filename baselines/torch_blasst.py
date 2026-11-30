"""PyTorch baseline: every speedup in the grade is measured against it. DO NOT MODIFY.

Same BLASST semantics as blasst_ref.py, written as plain torch ops: it computes every
tile and then masks the skipped ones, so sparsity gives it no speedup. Matmuls run
in bf16 (fp32 accumulate), softmax in fp32. The C++ starter csrc/blasst.cpp is the
libtorch twin of this file.

Precision: S = Q.K^T is computed from fp32 copies of Q and K (bf16 x bf16 products
are exact in fp32, like an MFMA with fp32 accumulation); a bf16 S would be too
coarse for logits around 15. P is rounded to bf16 for P.V, as kernels do.
"""
from __future__ import annotations

import math

import torch


def config(B: int, Hq: int, Hkv: int, L: int) -> dict:
    return {
        "decode": {"Bc": 64, "group_heads": True, "num_splits": 1, "seed_first_tile": False},
        "prefill": {"Br": 128, "Bc": 64, "vote_rows": 128},
    }


def _ln_lambda(a: float, L: torch.Tensor) -> torch.Tensor:
    """ln(a / L) per sequence; -inf (dense) when a == 0 or a / L >= 1."""
    if a == 0:
        return torch.full_like(L, -math.inf, dtype=torch.float32)
    lnl = torch.log(a / L.float())
    return lnl.masked_fill(lnl >= 0, -math.inf)


def _segmented_running_max(m_tile, split_id, num_splits, seed_first_tile):
    """m_tile [B, H, R, T], split_id [B, T] -> running max restarted at each split."""
    if num_splits == 1:
        return torch.cummax(m_tile, dim=-1).values
    m_run = torch.full_like(m_tile, -math.inf)
    for k in range(num_splits):
        sel = (split_id == k)[:, None, None, :]
        cm = torch.cummax(m_tile.masked_fill(~sel, -math.inf), dim=-1).values
        m_run = torch.where(sel, cm, m_run)
    if seed_first_tile:
        later = (split_id > 0)[:, None, None, :]
        m_run = torch.where(later, torch.maximum(m_run, m_tile[..., :1]), m_run)
    return m_run


@torch.no_grad()
def decode(q, k_cache, v_cache, block_tables, seq_lens, scale, threshold_scale_factor,
           stats=None, cfg=None):
    B, Hq, D = q.shape
    _, P, Hkv, _ = k_cache.shape
    G = Hq // Hkv
    cfg = cfg or config(B, Hq, Hkv, block_tables.shape[1] * P)["decode"]
    Bc, ns = cfg["Bc"], cfg["num_splits"]
    unit = G if cfg["group_heads"] else 1

    # Gather pages -> contiguous [B, Lmax, Hkv, D]
    Lmax = block_tables.shape[1] * P
    idx = block_tables.reshape(-1).long()
    k = k_cache.index_select(0, idx).view(B, Lmax, Hkv, D)
    v = v_cache.index_select(0, idx).view(B, Lmax, Hkv, D)
    pos = torch.arange(Lmax, device=q.device)
    valid = pos[None] < seq_lens[:, None]                       # [B, Lmax]
    v = v.masked_fill(~valid[:, :, None, None], 0)              # unused pages hold NaN

    # Scores [B, Hkv, G, Lmax]
    S = torch.einsum("bhgd,blhd->bhgl", q.view(B, Hkv, G, D).float(), k.float()) * scale
    S = S.masked_fill(~valid[:, None, None, :], -math.inf)

    # Tile max, running max, skip vote
    T = math.ceil(Lmax / Bc)
    Sp = torch.nn.functional.pad(S, (0, T * Bc - Lmax), value=-math.inf)
    m_tile = Sp.view(B, Hkv, G, T, Bc).amax(-1)                 # [B, Hkv, G, T]
    T_b = (seq_lens + Bc - 1) // Bc                             # [B]
    tps = (T_b + ns - 1) // ns
    tile = torch.arange(T, device=q.device)
    split_id = tile[None] // tps[:, None]                       # [B, T]
    tile_valid = tile[None] < T_b[:, None]                      # [B, T]
    m_run = _segmented_running_max(m_tile, split_id, ns, cfg.get("seed_first_tile", False))
    lnl = _ln_lambda(threshold_scale_factor, seq_lens)[:, None, None, None]
    row_skip = (m_tile - m_run) < lnl
    row_skip = row_skip.view(B, Hq // unit, unit, T).all(dim=2)  # [B, units, T]
    row_skip = row_skip & tile_valid[:, None]
    if stats is not None:
        stats += torch.stack([row_skip.sum() * unit, T_b.sum() * Hq]).to(stats.dtype)

    drop = row_skip.repeat_interleave(unit, dim=1).repeat_interleave(Bc, dim=-1)[..., :Lmax]
    S = S.masked_fill(drop.view(B, Hkv, G, Lmax), -math.inf)
    Pm = torch.softmax(S, dim=-1).to(q.dtype)
    out = torch.einsum("bhgl,blhd->bhgd", Pm, v)
    return out.reshape(B, Hq, D)


@torch.no_grad()
def prefill(q, k, v, scale, threshold_scale_factor, stats=None, cfg=None, row_chunk=1024):
    B, L, Hq, D = q.shape
    Hkv = k.shape[2]
    G = Hq // Hkv
    cfg = cfg or config(B, Hq, Hkv, L)["prefill"]
    Bc, vr = cfg["Bc"], cfg["vote_rows"]
    lnl = math.log(threshold_scale_factor / L) if 0 < threshold_scale_factor < L else -math.inf
    row_chunk = max(vr, row_chunk // vr * vr)
    out = torch.empty_like(q)
    skipped = torch.zeros((), dtype=torch.int64, device=q.device)
    total = torch.zeros((), dtype=torch.int64, device=q.device)
    for b in range(B):
        for r0 in range(0, L, row_chunk):
            r1 = min(L, r0 + row_chunk)
            R, N = r1 - r0, r1
            Rp = math.ceil(R / vr) * vr
            T = math.ceil(N / Bc)
            qc = q[b, r0:r1].view(R, Hkv, G, D)
            S = torch.einsum("rhgd,nhd->hgrn", qc.float(), k[b, :N].float()) * scale  # [Hkv, G, R, N]
            causal = torch.arange(N, device=q.device)[None] > torch.arange(r0, r1, device=q.device)[:, None]
            S = S.masked_fill(causal, -math.inf)
            Sp = torch.nn.functional.pad(S, (0, T * Bc - N, 0, Rp - R), value=-math.inf)
            m_tile = Sp.view(Hkv, G, Rp, T, Bc).amax(-1)              # [Hkv, G, Rp, T]
            m_run = torch.cummax(m_tile, dim=-1).values
            row_valid = m_tile > -math.inf
            row_skip = ((m_tile - m_run) < lnl) | ~row_valid
            unit_skip = row_skip.view(Hkv, G, Rp // vr, vr, T).all(dim=3)
            if stats is not None:
                total += row_valid.sum()
                skipped += (row_valid & unit_skip.repeat_interleave(vr, dim=2)).sum()
            drop = unit_skip.repeat_interleave(vr, dim=2)[:, :, :R].repeat_interleave(Bc, dim=-1)[..., :N]
            S = S.masked_fill(drop, -math.inf)
            Pm = torch.softmax(S, dim=-1).to(q.dtype)
            out[b, r0:r1] = torch.einsum("hgrn,nhd->rhgd", Pm, v[b, :N]).reshape(R, Hq, D)
    if stats is not None:
        stats += torch.stack([skipped, total]).to(stats.dtype)
    return out
