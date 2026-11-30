// Final Project: Sparse Attention with BLASST -- STARTER CODE
//
// This file is the libtorch twin of baselines/torch_blasst.py. It is correct and
// exactly as fast as the official PyTorch baseline: it computes every tile and
// then masks the skipped ones.
//
// YOUR JOB: replace the bodies of blasst_decode() and blasst_prefill() with HIP
// kernels that really skip work. Rules:
//   * Only edit files in csrc/. setup.py compiles every csrc/*.cpp, so you may add
//     more .cpp files and headers (#include them). Keep exactly one PYBIND11_MODULE.
//   * No 3rd-party kernels or libraries (AITER, CK, rocBLAS, torch ops ...).
//     torch::empty / torch::empty_like / torch::zeros are the only torch calls allowed.
//   * blasst_config() must describe what your kernels actually do. The grader
//     emulates exactly that configuration (see blasst_ref.py for the semantics).
//   * If `stats` is given, add (#skipped row-tiles, #total row-tiles) into it.
//     It is None in timed runs: keep the counting off the hot path.

#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <limits>

using torch::Tensor;
namespace F = torch::nn::functional;
using torch::indexing::Slice;
using torch::indexing::None;

static constexpr double kNegInf = -std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------------
// Configuration: what granularity your kernels skip at. Keep it in sync!
// ---------------------------------------------------------------------------
static constexpr int64_t kDecodeBc = 64;
static constexpr bool kDecodeGroupHeads = true;
static constexpr bool kDecodeSeedFirstTile = false;
static constexpr int64_t kPrefillBr = 128;
static constexpr int64_t kPrefillBc = 64;
static constexpr int64_t kPrefillVoteRows = 128;

static int64_t decode_num_splits(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    return 1;
}

py::dict blasst_config(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    py::dict dec, pre, cfg;
    dec["Bc"] = kDecodeBc;
    dec["group_heads"] = kDecodeGroupHeads;
    dec["num_splits"] = decode_num_splits(B, Hq, Hkv, L);
    dec["seed_first_tile"] = kDecodeSeedFirstTile;
    pre["Br"] = kPrefillBr;
    pre["Bc"] = kPrefillBc;
    pre["vote_rows"] = kPrefillVoteRows;
    cfg["decode"] = dec;
    cfg["prefill"] = pre;
    return cfg;
}

// ---------------------------------------------------------------------------
// Decode: q [B, Hq, D], k/v_cache [num_pages, page, Hkv, D], block_tables [B, max_pages]
// ---------------------------------------------------------------------------
Tensor blasst_decode(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                     const Tensor& block_tables, const Tensor& seq_lens, double scale,
                     double threshold_scale_factor, c10::optional<Tensor> stats) {
    const int64_t B = q.size(0), Hq = q.size(1), D = q.size(2);
    const int64_t P = k_cache.size(1), Hkv = k_cache.size(2), G = Hq / Hkv;
    const int64_t Lmax = block_tables.size(1) * P;
    const int64_t Bc = kDecodeBc;
    const int64_t ns = decode_num_splits(B, Hq, Hkv, Lmax);
    const int64_t unit = kDecodeGroupHeads ? G : 1;

    // Gather pages -> [B, Lmax, Hkv, D]
    Tensor idx = block_tables.reshape({-1}).to(torch::kLong);
    Tensor k = k_cache.index_select(0, idx).view({B, Lmax, Hkv, D});
    Tensor v = v_cache.index_select(0, idx).view({B, Lmax, Hkv, D});
    Tensor pos = torch::arange(Lmax, q.options().dtype(torch::kLong));
    Tensor valid = pos.unsqueeze(0) < seq_lens.unsqueeze(1);           // [B, Lmax]
    v = v.masked_fill(valid.logical_not().view({B, Lmax, 1, 1}), 0);   // unused pages hold NaN

    // Scores [B, Hkv, G, Lmax] in fp32
    Tensor S = torch::einsum("bhgd,blhd->bhgl", {q.view({B, Hkv, G, D}).to(torch::kFloat),
                                                 k.to(torch::kFloat)}) * scale;
    S = S.masked_fill(valid.logical_not().view({B, 1, 1, Lmax}), kNegInf);

    // Tile max and running max
    const int64_t T = (Lmax + Bc - 1) / Bc;
    Tensor Sp = F::pad(S, F::PadFuncOptions({0, T * Bc - Lmax}).value(kNegInf));
    Tensor m_tile = std::get<0>(Sp.view({B, Hkv, G, T, Bc}).max(-1));  // [B, Hkv, G, T]
    Tensor T_b = (seq_lens.to(torch::kLong) + Bc - 1).div(Bc, "floor"); // [B]
    Tensor tps = (T_b + ns - 1).div(ns, "floor");
    Tensor tile = torch::arange(T, T_b.options());
    Tensor split_id = tile.unsqueeze(0).div(tps.unsqueeze(1), "floor"); // [B, T]
    Tensor tile_valid = tile.unsqueeze(0) < T_b.unsqueeze(1);           // [B, T]

    Tensor m_run;
    if (ns == 1) {
        m_run = std::get<0>(torch::cummax(m_tile, -1));
    } else {
        m_run = torch::full_like(m_tile, kNegInf);
        for (int64_t s = 0; s < ns; ++s) {
            Tensor sel = (split_id == s).view({B, 1, 1, T});
            Tensor cm = std::get<0>(torch::cummax(m_tile.masked_fill(sel.logical_not(), kNegInf), -1));
            m_run = torch::where(sel, cm, m_run);
        }
        if (kDecodeSeedFirstTile) {
            Tensor later = (split_id > 0).view({B, 1, 1, T});
            m_run = torch::where(later, torch::maximum(m_run, m_tile.narrow(-1, 0, 1)), m_run);
        }
    }

    // Skip vote: lambda = a / seq_len (a = threshold_scale_factor). A sequence with lambda >= 1 (ln >= 0) is dense.
    Tensor row_skip;
    if (threshold_scale_factor == 0.0) {
        row_skip = torch::zeros({B, Hq / unit, T}, q.options().dtype(torch::kBool));
    } else {
        Tensor lnl = torch::log(threshold_scale_factor / seq_lens.to(torch::kFloat)).view({B, 1, 1, 1});
        lnl = lnl.masked_fill(lnl >= 0, kNegInf);
        row_skip = (m_tile - m_run) < lnl;
        row_skip = row_skip.view({B, Hq / unit, unit, T}).all(2);
    }
    row_skip = row_skip.logical_and(tile_valid.unsqueeze(1));            // [B, units, T]
    if (stats.has_value()) {
        Tensor add = torch::stack({row_skip.sum() * unit, T_b.sum() * Hq});
        stats->add_(add.to(stats->dtype()));
    }

    Tensor drop = row_skip.repeat_interleave(unit, 1).repeat_interleave(Bc, -1)
                      .index({Slice(), Slice(), Slice(None, Lmax)});
    S = S.masked_fill(drop.view({B, Hkv, G, Lmax}), kNegInf);
    Tensor Pm = torch::softmax(S, -1).to(q.scalar_type());
    Tensor out = torch::einsum("bhgl,blhd->bhgd", {Pm, v});
    return out.reshape({B, Hq, D});
}

// ---------------------------------------------------------------------------
// Prefill (causal, contiguous): q [B, L, Hq, D], k/v [B, L, Hkv, D]
// ---------------------------------------------------------------------------
Tensor blasst_prefill(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      double threshold_scale_factor, c10::optional<Tensor> stats) {
    const int64_t B = q.size(0), L = q.size(1), Hq = q.size(2), D = q.size(3);
    const int64_t Hkv = k.size(2), G = Hq / Hkv;
    const int64_t Bc = kPrefillBc, vr = kPrefillVoteRows;
    // lambda = a / L; a == 0 or lambda >= 1 means dense
    const double lnl = (threshold_scale_factor > 0.0 && threshold_scale_factor < double(L))
                           ? std::log(threshold_scale_factor / double(L)) : kNegInf;
    const int64_t row_chunk = std::max<int64_t>(vr, 1024 / vr * vr);
    Tensor out = torch::empty_like(q);
    Tensor skipped = torch::zeros({}, q.options().dtype(torch::kLong));
    Tensor total = torch::zeros({}, q.options().dtype(torch::kLong));
    auto lopts = q.options().dtype(torch::kLong);

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t r0 = 0; r0 < L; r0 += row_chunk) {
            const int64_t r1 = std::min(L, r0 + row_chunk);
            const int64_t R = r1 - r0, N = r1;
            const int64_t Rp = (R + vr - 1) / vr * vr;
            const int64_t T = (N + Bc - 1) / Bc;
            Tensor qc = q[b].narrow(0, r0, R).view({R, Hkv, G, D}).to(torch::kFloat);
            Tensor kc = k[b].narrow(0, 0, N).to(torch::kFloat);
            Tensor S = torch::einsum("rhgd,nhd->hgrn", {qc, kc}) * scale;   // [Hkv, G, R, N]
            Tensor causal = torch::arange(N, lopts).unsqueeze(0) > torch::arange(r0, r1, lopts).unsqueeze(1);
            S = S.masked_fill(causal, kNegInf);
            Tensor Sp = F::pad(S, F::PadFuncOptions({0, T * Bc - N, 0, Rp - R}).value(kNegInf));
            Tensor m_tile = std::get<0>(Sp.view({Hkv, G, Rp, T, Bc}).max(-1)); // [Hkv, G, Rp, T]
            Tensor m_run = std::get<0>(torch::cummax(m_tile, -1));
            Tensor row_valid = m_tile > kNegInf;
            Tensor row_skip = ((m_tile - m_run) < lnl).logical_or(row_valid.logical_not());
            Tensor unit_skip = row_skip.view({Hkv, G, Rp / vr, vr, T}).all(3);
            Tensor unit_rows = unit_skip.repeat_interleave(vr, 2);           // [Hkv, G, Rp, T]
            if (stats.has_value()) {
                total += row_valid.sum();
                skipped += row_valid.logical_and(unit_rows).sum();
            }
            Tensor drop = unit_rows.narrow(2, 0, R).repeat_interleave(Bc, -1).narrow(-1, 0, N);
            S = S.masked_fill(drop, kNegInf);
            Tensor Pm = torch::softmax(S, -1).to(q.scalar_type());
            out[b].narrow(0, r0, R).copy_(
                torch::einsum("hgrn,nhd->rhgd", {Pm, v[b].narrow(0, 0, N)}).reshape({R, Hq, D}));
        }
    }
    if (stats.has_value()) stats->add_(torch::stack({skipped, total}).to(stats->dtype()));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &blasst_decode, "BLASST decode over paged KV",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("scale"), py::arg("threshold_scale_factor"),
          py::arg("stats") = py::none());
    m.def("prefill", &blasst_prefill, "BLASST causal prefill",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale"),
          py::arg("threshold_scale_factor"), py::arg("stats") = py::none());
    m.def("config", &blasst_config, "Skip granularity of this implementation",
          py::arg("B"), py::arg("Hq"), py::arg("Hkv"), py::arg("L"));
}
