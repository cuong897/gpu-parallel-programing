# Final Project: GPU Programming – Sparse Attention with BLASST

You will write HIP kernels for **BLASST** (skip-softmax attention, MLSys'26,
arXiv 2512.12087) on one MI250 GCD (gfx90a, BF16):

- **Part A (decode):** one query token per sequence, paged KV cache.
- **Part B (prefill):** causal attention over a contiguous sequence.

BLASST is FlashAttention plus one check per KV tile. If a tile's max score is
far below the running max, `m_tile − m_run < ln(λ)`, its softmax weights are
below λ, and the kernel can skip the exp, the rowsum, the P·V and (in decode)
the V load. `λ = a / L`, where `a` is `threshold_scale_factor` and `L` is the
sequence's KV length. `a = 0` means dense, and so does `λ ≥ 1` (`a ≥ L`): with
`ln λ ≥ 0` even the tile that sets the running max would be skipped. In decode,
each sequence decides this on its own `seq_lens[b]`.

Notation: `a` is the paper's a and TRT-LLM / FlashInfer's
`skip_softmax_threshold_scale_factor`. Careful with the authors' benchmark tables
(blasst-ae-mlsys26): their "threshold" column is λ itself; the scripts pass
`a = λ·L` to the kernel. Their random inputs need λ ≈ 0.5–5, while our model-like
data needs λ ≈ 1e-5–1e-2, so their sparsity numbers do not carry over.

## Files

| File | You may edit? | What it is |
|---|---|---|
| `csrc/blasst.cpp` | **yes** (all of `csrc/`) | Starter: a correct libtorch version, as slow as the PyTorch baseline. Replace it with kernels. Every `csrc/*.cpp` is compiled; add headers or more `.cpp` files as you like. |
| `setup.py` | no | Builds the `blasst` extension with `hipcc` for gfx90a |
| `blasst_ref.py` | no | Synthetic data generator, dense reference, **exact BLASST emulator** (read its docstring: it *is* the spec) |
| `baselines/torch_blasst.py` | no | The baseline every speedup is measured against |
| `test_blasst.py` | no | Correctness gates, sparsity check, timing, AE-style tables, your score before class ranking |
| `grade_class.py` | no | What the grader runs on everyone's results: adds the class-ranking part of the score |
| `calibrate.py` | no | Optional: sweep `a`, fit `a = λ·L = α·exp(β·sparsity)` |
| `sweep.py` | no | Optional: your time-vs-accuracy curve over `a`; λ ≥ 1 edge checks |

## Build and run

```bash
source /opt/class/etc/env.sh            # class venv: torch 2.9.1+rocm6.4
python setup.py build_ext --inplace      # ~1 min; rebuild after every change
python test_blasst.py --small            # quick check, shrunken shapes
python test_blasst.py --cases A1,A2      # selected full-size cases
python test_blasst.py                    # all 16 cases (what the grader runs)
python test_blasst.py --impl torch       # the PyTorch baseline through the same tests
python calibrate.py --plot calib.png     # optional: sweep a, fit the curve, a for 50% / 70%
python calibrate.py --small --impl emulator   # same fit, sparsity from blasst_ref.py with your config()
python sweep.py --small                  # quick: your a-sweep + edge checks
python sweep.py                          # full sweep
```

`calibrate.py` reads sparsity from your kernel's `stats`, so it reflects your `config()`.
Use `--group A9-10` (or `B5-6`) for the other GQA ratio and `--json-out` to save the points.

## API you implement (`csrc/`)

```python
out = blasst.decode(q, k_cache, v_cache, block_tables, seq_lens, scale,
                    threshold_scale_factor, stats=None)
#   q [B, Hq, D] bf16, k/v_cache [num_pages, 64, Hkv, D] bf16,
#   block_tables [B, max_pages] int32, seq_lens [B] int32 (on GPU)  ->  [B, Hq, D] bf16
out = blasst.prefill(q, k, v, scale, threshold_scale_factor, stats=None)
#   q [B, L, Hq, D], k/v [B, L, Hkv, D] bf16, causal  ->  [B, L, Hq, D] bf16
cfg = blasst.config(B, Hq, Hkv, L)
#   {"decode":  {"Bc", "group_heads", "num_splits", "seed_first_tile"},
#    "prefill": {"Br", "Bc", "vote_rows"}}
```

- `config()` declares your skip granularity. The grader runs the emulator with
  exactly that configuration, so any legal choice is graded fairly. Legal values:
  `Bc ∈ {16, 32, 64, 128}`, `vote_rows` a power of two ≤ 256, `num_splits ≥ 1`.
- `stats` (int64[2] on the GPU, or None): add `(#skipped, #total)` row-tiles.
  It is None in timed runs, so template your kernel on `bool STATS`.
- Rules: no 3rd-party kernels or libraries (AITER, CK, rocBLAS, torch ops).
  `torch::empty`, `torch::empty_like` and `torch::zeros` are allowed.
- Page 0 of the cache holds NaN and unused `block_tables` entries point to it.
  The tail of a sequence's last page is garbage. Mask by `seq_lens`, and use a
  select (not a multiply by 0) to drop masked values.

## Grading

A case is **correct** when:
1. at most 1% of output elements are outside `atol = rtol = 1e-2` of the emulator
2. your `stats` sparsity is within ±2 points of the emulator's
3. your error vs *dense* attention is no worse than the emulator's (plus a small
   margin). This catches skipping without the criterion.
4. **accuracy floor of your `config()`:** at the case's `a`, the emulator's error vs
   dense under your config is at most `2.5 ×` its error under a fixed reference config
   (decode `Bc = 64` with head grouping, prefill 128 × 64 with `vote_rows = 128`), `+ 5e-4`.
   A finer skip unit skips more at the same `a`, so it is faster but less accurate;
   this bounds how far you can push that trade. The `err/E_ref` column shows your
   ratio. (The TA's config, decode `Bc = 16` and prefill `vote_rows = 32`, passes on
   every case; per-head or per-row voting does not.)

**Performance (10 pts)** is the mean of a 0–10 score per case. The only baseline is
the PyTorch one: `speedup = T_PyTorch / T_you`, with the TA's cached PyTorch times
from the grading machine.

| Cases | Anchor (speedup) |
|---|---|
| A1, A5–A10 | 25× |
| A2–A4 | 30× |
| B1–B6 | 20× |

- incorrect → 0
- below the anchor → `5 × speedup / anchor`
- at or above the anchor → `5 + 5 × (n − rank + 1) / n`, where `n` is the number of
  students who reach the anchor on that case and `rank` is your place among them by
  time (1 = fastest). The fastest gets 10.

`test_blasst.py` prints the first part and marks anchored cases with `+`; the ranking
part needs everyone's results (`grade_class.py`).

The anchors are below the TA solution's speedups on every case: the tightest margins
are about 1.25× (A1, A7, B1, B5), the widest 2.8× (A10).

There is no report: the performance score is the whole grade.

## Test cases (BF16, D = 128)

| # | Phase | Hq/Hkv | B | L | a |
|---|---|---|---|---|---|
| A1–A4 | decode | 64/4 | 64 | 16k | 0, 1, 2, 5 |
| A5–A6 | decode | 64/4 | 16 | 64k | 0, 2 |
| A7–A8 | decode | 64/4 | 4 | 64k | 0, 2 |
| A9–A10 | decode | 32/8 | 32 | 32k | 0, 2 |
| B1–B4 | prefill | 64/4 | 1 | 16k | 0, 1, 10, 100 |
| B5–B6 | prefill | 32/8 | 1 | 8k | 0, 10 |

`sweep.py` runs:

| Group / check | Phase | Shape | a |
|---|---|---|---|
| A1-4 sweep | decode | 64/4, B = 64, 16k | 0, 0.25, 0.5, 1, 2, 5, 10 |
| A9-10 sweep | decode | 32/8, B = 32, 32k | same |
| B1-4 sweep | prefill | 64/4, B = 1, 16k | 0, 1, 3, 10, 30, 100, 300 |
| E1 | decode | 64/4, B = 8, `seq_lens` ~400–16k | 4096: short sequences are dense |
| E2, E3 | prefill | 32/8, L = 2048 | 4096 and 2048 (λ = 2 and 1): dense |

## Hints

- **Decode is memory-bound.** The saving is the V bytes of skipped tiles. Group
  the G = Hq/Hkv query heads of one KV head into one workgroup: GQA becomes a
  small GEMM and one vote covers the whole group. Then compute scores for
  several K tiles first and issue V loads only for the tiles that survive
  (paper Fig. 4b).
- **Small batch needs split-KV**, but each split restarts the running max, and
  the attention sinks live in tile 0. Look at `seed_first_tile`.
- **Prefill is compute-bound.** Start from FlashAttention-2 on MFMA. A per-wave
  vote (`vote_rows = 32`) skips more than a per-workgroup vote and needs no barrier.
- Use `exp2`, with `log2(e)` folded into the scale and into `ln(λ)`.
