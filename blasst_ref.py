"""BLASST reference code: synthetic data generator, dense reference, exact BLASST emulator.

DO NOT MODIFY. The grader uses its own copy of this file.

Semantics (shared by the emulator, both baselines and your kernels)
-------------------------------------------------------------------
* Threshold: lambda = a / L, where a = threshold_scale_factor (the paper's a; TRT-LLM /
  FlashInfer: skip_softmax_threshold_scale_factor) and L = the KV length of that sequence
  (decode: seq_lens[b]; prefill: the full sequence length).
  a == 0 means dense: nothing is ever skipped. A sequence with lambda >= 1 (a >= L)
  is also dense: ln(lambda) >= 0 would skip even the tile that sets the running max,
  leaving nothing to normalize. Each decode sequence decides this on its own seq_lens[b].
* KV is cut into tiles of Bc keys, starting at key 0. Tiles are processed in
  ascending order. In decode a split restarts the running max at -inf.
* For every query row r and tile j:
      m_tile = max over valid keys of S[r, tile j]       (S = q.k * scale, fp32)
      m_run  = max(m_run, m_tile)                        (includes tile j)
      row_skip = (m_tile - m_run) < ln(lambda)
  A rows-group (the "decision unit") skips tile j only if ALL its rows vote skip.
  Rows with no valid key in the tile vote skip.
    - decode, group_heads=True : unit = the G = Hq/Hkv query heads sharing a KV head
    - decode, group_heads=False: unit = one query head
    - prefill                  : unit = `vote_rows` consecutive query rows of one head
* A skipped tile contributes nothing (no exp, no rowsum, no P.V). The output is the
  softmax over the kept keys, which is what an online-softmax kernel computes.
* Stats count row-tiles: total = number of (query row, tile) pairs where the row has
  at least one valid key; skipped = those whose unit skipped. Sparsity = skipped/total.
* Decode split-KV: item b has T_b = ceil(seq_lens[b] / Bc) tiles and
  tps_b = ceil(T_b / num_splits) tiles per split; split k owns tiles
  [k * tps_b, (k + 1) * tps_b).
  With cfg["seed_first_tile"] = True, every split k > 0 starts its running max at
  the tile max of tile 0 (where the attention sinks live) instead of -inf. This is
  still safe (the seed is <= the true global max) and recovers most of the
  sparsity that split-KV loses. Tile 0 is then never counted again in split k.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

PAGE_SIZE = 64
ALLOWED_BC = (16, 32, 64, 128)


# ----------------------------------------------------------------------------
# Threshold helpers
# ----------------------------------------------------------------------------
def ln_lambda(a: float, L: int) -> float:
    """ln(a / L), or -inf (dense) when a == 0 or a / L >= 1."""
    if a < 0:
        raise ValueError(f"threshold_scale_factor must be >= 0, got {a}")
    if a == 0 or a >= L:
        return -math.inf
    return math.log(a / L)


def accuracy_ref_cfg(phase: str, B: int, Hq: int, Hkv: int, L: int) -> dict:
    """The accuracy yardstick of the correctness gate 4: a fixed reference config (Bc 64 decode, 128 x 64 prefill).

    At the same a, a finer skip unit skips more and loses more accuracy. Gate 4 bounds the
    emulator's error under your config by a multiple of the error under this one.
    """
    if phase == "decode":
        T = max(1, math.ceil(L / 64))
        ns = max(1, min(math.ceil(16 * 104 / (B * Hkv)), T // 16))
        return {"Bc": 64, "group_heads": True, "num_splits": ns, "seed_first_tile": True}
    return {"Br": 128, "Bc": 64, "vote_rows": 128}


def check_cfg(cfg: dict, phase: str) -> None:
    if cfg["Bc"] not in ALLOWED_BC:
        raise ValueError(f"{phase}: Bc must be one of {ALLOWED_BC}, got {cfg['Bc']}")
    if phase == "decode":
        if cfg["num_splits"] < 1:
            raise ValueError("decode: num_splits must be >= 1")
    else:
        vr = cfg["vote_rows"]
        if vr < 1 or (vr & (vr - 1)) or vr > 256:
            raise ValueError("prefill: vote_rows must be a power of two <= 256")


# ----------------------------------------------------------------------------
# Synthetic generator
# ----------------------------------------------------------------------------
@dataclass
class GenParams:
    """Knobs of the synthetic attention pattern. Logit = q.k * scale."""
    sink_tokens: int = 4
    sink_logit: tuple = (14.0, 15.5)    # per KV head, range of the sink logit
    sink_jitter: float = 0.4            # per query head, +- around its KV head's value
    loc_logit: tuple = (3.0, 6.0)       # local-window logit at distance 0
    loc_window: tuple = (128, 512)      # locality scale (tokens)
    loc_freqs: int = 8
    clusters: tuple = (8, 16)           # topic clusters per KV head
    cluster_pages: tuple = (1, 3)       # cluster span in pages
    cluster_prob: float = 0.15          # chance a query head attends a cluster
    cluster_logit: tuple = (3.0, 8.0)
    needles: tuple = (1, 2)             # isolated hot tokens per KV head
    needle_logit: tuple = (9.0, 12.0)
    needle_v_scale: float = 4.0         # makes a missed needle visible in the output
    q_noise: float = 0.5


def _u(gen, shape, lo, hi, device):
    return lo + (hi - lo) * torch.rand(shape, generator=gen, device=device)


def gen_sequence(L: int, Hkv: int, G: int, D: int, q_pos: torch.Tensor, gen: torch.Generator,
                 p: GenParams = GenParams(), device="cuda"):
    """One sequence of length L.

    Returns k, v: [L, Hkv, D] fp32 and q: [len(q_pos), Hkv, G, D] fp32, where query n
    sits at position q_pos[n] (it should only see keys <= q_pos[n]).
    """
    dev = device
    F = p.loc_freqs
    n_cl = int(torch.randint(p.clusters[0], p.clusters[1] + 1, (1,), generator=gen, device=dev))
    n_nd = int(torch.randint(p.needles[0], p.needles[1] + 1, (1,), generator=gen, device=dev))
    n_dir = 1 + 2 * F + n_cl + n_nd
    assert n_dir <= D
    # Orthonormal directions per KV head: [Hkv, n_dir, D]
    dirs = torch.linalg.qr(torch.randn(Hkv, D, n_dir, generator=gen, device=dev))[0].transpose(1, 2)
    d_sink = dirs[:, 0]                         # [Hkv, D]
    d_loc = dirs[:, 1:1 + 2 * F].view(Hkv, F, 2, D)
    d_cl = dirs[:, 1 + 2 * F:1 + 2 * F + n_cl]  # [Hkv, n_cl, D]
    d_nd = dirs[:, 1 + 2 * F + n_cl:]           # [Hkv, n_nd, D]
    sD = math.sqrt(D)

    # ---- keys / values -----------------------------------------------------
    k = torch.randn(L, Hkv, D, generator=gen, device=dev)
    v = torch.randn(L, Hkv, D, generator=gen, device=dev)
    ns = min(p.sink_tokens, L)
    k[:ns] += sD * d_sink

    # locality: rotating directions, logit ~ t_loc * mean_f cos(w_f * (p - t))
    W = float(_u(gen, (1,), *p.loc_window, dev))
    periods = W * torch.logspace(0, math.log10(64), F, device=dev)  # [F]
    omega = 2 * math.pi / periods
    t = torch.arange(L, device=dev, dtype=torch.float32)
    ang = t[:, None] * omega[None]                               # [L, F]
    cs = torch.stack([ang.cos(), ang.sin()], -1)                 # [L, F, 2]
    k += math.sqrt(D / F) * torch.einsum("lfc,hfcd->lhd", cs, d_loc)

    # clusters: a few pages whose keys share a direction
    for h in range(Hkv):
        for c in range(n_cl):
            span = PAGE_SIZE * int(torch.randint(p.cluster_pages[0], p.cluster_pages[1] + 1, (1,),
                                                 generator=gen, device=dev))
            span = min(span, L)
            st = int(torch.randint(0, max(1, L - span), (1,), generator=gen, device=dev))
            rho = _u(gen, (span, 1), 0.7, 1.0, dev)
            k[st:st + span, h] += sD * rho * d_cl[h, c]
        # needles: isolated tokens in the middle half of the sequence
        for n in range(n_nd):
            pos = int(torch.randint(L // 4, max(L // 4 + 1, 3 * L // 4), (1,), generator=gen, device=dev))
            k[pos, h] += sD * d_nd[h, n]
            v[pos, h] *= p.needle_v_scale

    # ---- queries -------------------------------------------------------------
    Nq = q_pos.numel()
    shape = (Nq, Hkv, G)
    sink_kv = _u(gen, (1, Hkv, 1), *p.sink_logit, dev)
    t_sink = sink_kv + _u(gen, shape, -p.sink_jitter, p.sink_jitter, dev)
    t_loc = _u(gen, shape, *p.loc_logit, dev)
    t_cl = _u(gen, shape + (n_cl,), *p.cluster_logit, dev)
    t_cl = t_cl * (torch.rand(shape + (n_cl,), generator=gen, device=dev) < p.cluster_prob)
    t_nd = _u(gen, shape + (n_nd,), *p.needle_logit, dev)

    qa = q_pos.to(dev, torch.float32)[:, None] * omega[None]    # [Nq, F]
    qcs = torch.stack([qa.cos(), qa.sin()], -1) / math.sqrt(F)  # [Nq, F, 2]
    # q.k*scale = coefficient along a unit direction, because keys carry sD * dir
    q = t_sink[..., None] * d_sink[None, :, None]
    q = q + t_loc[..., None] * torch.einsum("nfc,hfcd->nhd", qcs, d_loc)[:, :, None]
    q = q + torch.einsum("nhgc,hcd->nhgd", t_cl, d_cl)
    q = q + torch.einsum("nhgc,hcd->nhgd", t_nd, d_nd)
    q = q + p.q_noise * torch.randn(Nq, Hkv, G, D, generator=gen, device=dev)
    return k, v, q


def make_decode_case(B: int, Hq: int, Hkv: int, D: int, L: int, seed: int = 0,
                     page_size: int = PAGE_SIZE, len_jitter: int = 63,
                     params: GenParams = GenParams(), device="cuda"):
    """Paged decode inputs. seq_lens[b] is in [L - len_jitter, L].

    Page 0 is filled with NaN and unused block_tables entries point to it, so a
    kernel that reads past seq_len produces NaN.
    """
    G = Hq // Hkv
    gen = torch.Generator(device=device).manual_seed(seed)
    seq_lens = L - torch.randint(0, len_jitter + 1, (B,), generator=gen, device=device)
    max_pages = math.ceil(L / page_size)
    num_pages = 1 + B * max_pages
    k_cache = torch.empty(num_pages, page_size, Hkv, D, dtype=torch.bfloat16, device=device)
    v_cache = torch.empty_like(k_cache)
    k_cache[0] = float("nan")
    v_cache[0] = float("nan")
    perm = torch.randperm(num_pages - 1, generator=gen, device=device) + 1
    block_tables = torch.zeros(B, max_pages, dtype=torch.int32, device=device)
    q = torch.empty(B, Hq, D, dtype=torch.bfloat16, device=device)
    for b in range(B):
        Lb = int(seq_lens[b])
        npg = math.ceil(Lb / page_size)
        pages = perm[b * max_pages: b * max_pages + npg]
        block_tables[b, :npg] = pages.int()
        k, v, qb = gen_sequence(Lb, Hkv, G, D, torch.tensor([Lb - 1], device=device), gen, params, device)
        pad = npg * page_size - Lb
        if pad:  # tail of the last page: garbage that must be masked out
            junk = 100 * torch.randn(pad, Hkv, D, generator=gen, device=device)
            k = torch.cat([k, junk])
            v = torch.cat([v, junk])
        k_cache[pages] = k.view(npg, page_size, Hkv, D).bfloat16()
        v_cache[pages] = v.view(npg, page_size, Hkv, D).bfloat16()
        q[b] = qb.view(Hq, D).bfloat16()
    scale = D ** -0.5
    return dict(q=q, k_cache=k_cache, v_cache=v_cache, block_tables=block_tables,
                seq_lens=seq_lens.int(), scale=scale)


def make_prefill_case(B: int, Hq: int, Hkv: int, D: int, L: int, seed: int = 0,
                      params: GenParams = GenParams(), device="cuda"):
    """Contiguous causal prefill inputs: q [B, L, Hq, D], k/v [B, L, Hkv, D] bf16."""
    G = Hq // Hkv
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.empty(B, L, Hq, D, dtype=torch.bfloat16, device=device)
    k = torch.empty(B, L, Hkv, D, dtype=torch.bfloat16, device=device)
    v = torch.empty_like(k)
    pos = torch.arange(L, device=device)
    for b in range(B):
        kb, vb, qb = gen_sequence(L, Hkv, G, D, pos, gen, params, device)
        k[b], v[b] = kb.bfloat16(), vb.bfloat16()
        q[b] = qb.reshape(L, Hq, D).bfloat16()
    return dict(q=q, k=k, v=v, scale=D ** -0.5)


# ----------------------------------------------------------------------------
# Skip decision (shared by both phases)
# ----------------------------------------------------------------------------
def _skip_units(m_tile: torch.Tensor, split_id: torch.Tensor | None, lnl: float, unit_rows: int,
                seed_first_tile: bool = False):
    """m_tile: [..., R, T] tile max per row (-inf = no valid key).

    Returns unit_skip [..., R // unit_rows, T] (bool).
    """
    if split_id is None:
        m_run = torch.cummax(m_tile, dim=-1).values
    else:
        m_run = torch.full_like(m_tile, -math.inf)
        for sp in torch.unique(split_id).tolist():
            sel = (split_id == sp).nonzero().flatten()
            m_run[..., sel] = torch.cummax(m_tile[..., sel], dim=-1).values
            if seed_first_tile and sp > 0:
                m_run[..., sel] = torch.maximum(m_run[..., sel], m_tile[..., :1])
    if lnl == -math.inf:
        row_skip = torch.zeros_like(m_tile, dtype=torch.bool)
    else:
        diff = m_tile - m_run
        diff = torch.where(torch.isinf(m_tile), torch.full_like(diff, -math.inf), diff)
        row_skip = diff < lnl
    shp = m_tile.shape
    unit_skip = row_skip.view(*shp[:-2], shp[-2] // unit_rows, unit_rows, shp[-1]).all(dim=-2)
    return unit_skip


def _tile_max(S: torch.Tensor, Bc: int):
    """S: [..., N] (masked = -inf) -> [..., ceil(N/Bc)] tile max."""
    N = S.shape[-1]
    T = math.ceil(N / Bc)
    if T * Bc != N:
        S = torch.nn.functional.pad(S, (0, T * Bc - N), value=-math.inf)
    return S.view(*S.shape[:-1], T, Bc).amax(-1), T


def _expand(unit_skip: torch.Tensor, unit_rows: int, Bc: int, N: int):
    """[..., U, T] -> [..., U*unit_rows, N] bool key mask."""
    x = unit_skip.repeat_interleave(unit_rows, dim=-2).repeat_interleave(Bc, dim=-1)
    return x[..., :N]


def _softmax_out(S, drop, v):
    """S [..., R, N] fp32 (masked = -inf), drop [..., R, N] bool, v [..., N, D] -> [..., R, D]."""
    S = S.masked_fill(drop, -math.inf)
    P = torch.softmax(S, dim=-1)
    return P @ v


# ----------------------------------------------------------------------------
# Decode references
# ----------------------------------------------------------------------------
def _gather(cache, block_tables, b, L):
    P = cache.shape[1]
    npg = math.ceil(L / P)
    pages = block_tables[b, :npg].long()
    return cache[pages].reshape(npg * P, *cache.shape[2:])[:L]


@torch.no_grad()
def ref_blasst_decode(q, k_cache, v_cache, block_tables, seq_lens, scale, a, cfg):
    """Exact (fp32) BLASST decode. cfg = {"Bc", "group_heads", "num_splits", "seed_first_tile"}.

    Returns (out fp32 [B, Hq, D], skipped, total).
    """
    check_cfg(cfg, "decode")
    Bc, ns = cfg["Bc"], cfg["num_splits"]
    B, Hq, D = q.shape
    Hkv = k_cache.shape[2]
    G = Hq // Hkv
    unit_rows = G if cfg["group_heads"] else 1
    out = torch.empty(B, Hq, D, dtype=torch.float32, device=q.device)
    skipped = total = 0
    lens = seq_lens.tolist()
    for b in range(B):
        L = lens[b]
        k = _gather(k_cache, block_tables, b, L).float().transpose(0, 1)  # [Hkv, L, D]
        v = _gather(v_cache, block_tables, b, L).float().transpose(0, 1)
        qb = q[b].float().view(Hkv, G, D)
        S = (qb @ k.transpose(1, 2)) * scale                                # [Hkv, G, L]
        m_tile, T = _tile_max(S, Bc)
        tps = math.ceil(T / ns)
        split_id = torch.arange(T, device=q.device) // tps
        unit_skip = _skip_units(m_tile, split_id if ns > 1 else None, ln_lambda(a, L), unit_rows,
                                cfg.get("seed_first_tile", False))
        skipped += int(unit_skip.sum()) * unit_rows
        total += Hq * T
        drop = _expand(unit_skip, unit_rows, Bc, L)
        out[b] = _softmax_out(S, drop, v).view(Hq, D)
    return out, skipped, total


@torch.no_grad()
def ref_dense_decode(q, k_cache, v_cache, block_tables, seq_lens, scale):
    cfg = {"Bc": 64, "group_heads": True, "num_splits": 1, "seed_first_tile": False}
    return ref_blasst_decode(q, k_cache, v_cache, block_tables, seq_lens, scale, 0.0, cfg)[0]


# ----------------------------------------------------------------------------
# Prefill references
# ----------------------------------------------------------------------------
@torch.no_grad()
def ref_blasst_prefill(q, k, v, scale, a, cfg, row_chunk=1024, head_chunk=8):
    """Exact (fp32) causal BLASST prefill. cfg = {"Bc", "vote_rows", ...}.

    Returns (out fp32 [B, L, Hq, D], skipped, total).
    """
    check_cfg(cfg, "prefill")
    Bc, vr = cfg["Bc"], cfg["vote_rows"]
    B, L, Hq, D = q.shape
    Hkv = k.shape[2]
    G = Hq // Hkv
    lnl = ln_lambda(a, L)
    row_chunk = max(vr, row_chunk // vr * vr)
    out = torch.empty(B, L, Hq, D, dtype=torch.float32, device=q.device)
    skipped = total = 0
    for b in range(B):
        for h0 in range(0, Hq, head_chunk):
            hs = list(range(h0, min(Hq, h0 + head_chunk)))
            kv_idx = torch.tensor([h // G for h in hs], device=q.device)
            kh = k[b][:, kv_idx].float().transpose(0, 1)      # [h, L, D]
            vh = v[b][:, kv_idx].float().transpose(0, 1)
            for r0 in range(0, L, row_chunk):
                r1 = min(L, r0 + row_chunk)
                rows = r1 - r0
                pad_rows = math.ceil(rows / vr) * vr - rows
                N = r1  # causal: keys [0, r1)
                qh = q[b, r0:r1, h0:hs[-1] + 1].float().transpose(0, 1)  # [h, rows, D]
                S = (qh @ kh[:, :N].transpose(1, 2)) * scale             # [h, rows, N]
                causal = torch.arange(N, device=q.device)[None] > torch.arange(r0, r1, device=q.device)[:, None]
                S.masked_fill_(causal, -math.inf)
                Sp = torch.nn.functional.pad(S, (0, 0, 0, pad_rows), value=-math.inf) if pad_rows else S
                m_tile, T = _tile_max(Sp, Bc)                              # [h, rows+pad, T]
                unit_skip = _skip_units(m_tile, None, lnl, vr)
                valid = ~torch.isinf(m_tile)
                total += int(valid.sum())
                skipped += int((valid & _expand(unit_skip, vr, 1, T)).sum())
                drop = _expand(unit_skip, vr, Bc, N)[:, :rows]
                out[b, r0:r1, h0:hs[-1] + 1] = _softmax_out(S, drop, vh[:, :N]).transpose(0, 1)
    return out, skipped, total


@torch.no_grad()
def ref_dense_prefill(q, k, v, scale):
    cfg = {"Bc": 64, "vote_rows": 32}
    return ref_blasst_prefill(q, k, v, scale, 0.0, cfg)[0]
