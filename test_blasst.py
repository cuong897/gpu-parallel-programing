"""Final Project test + benchmark harness: correctness gates, sparsity check, timing.

    python test_blasst.py                     # all 16 cases, your `blasst` module
    python test_blasst.py --cases A1,A2,B1    # a subset
    python test_blasst.py --small             # shrunken shapes, quick local check
    python test_blasst.py --impl torch        # run the PyTorch baseline as "student"
    python test_blasst.py --impl torch --save-baseline times.json   # TA: cache PyTorch times

Per case, your implementation is CORRECT when all of these hold:
  1. out vs ref_blasst(cfg): <= 1% of elements outside atol = rtol = 1e-2
  2. stats sparsity within +-2 percentage points of the emulator's
  3. out vs ref_dense: mean abs error <= 1.5 * (emulator's mean abs error) + 2e-3
     (catches skipping without the criterion)
  4. accuracy floor of your config(): the emulator's mean abs error vs dense under your
     config is <= 2.5 * (the same error under the reference config:
     decode Bc = 64 with head grouping, prefill 128 x 64 with vote_rows = 128) + 5e-4.
     At a fixed a, a finer skip unit skips more and loses more accuracy; this bounds how
     much accuracy a config may trade for speed (blasst_ref.accuracy_ref_cfg).

Timing: every time is the mean of --repeats (default 3) independent median-of-iterations runs.

Performance score (10 pts = mean over the 16 cases of a 0-10 case score). Only the PyTorch
baseline is used; speedup = T_PyTorch / T_you. A case scores 0 unless it is CORRECT.
  speedup <  ANCHOR[case]:  case score = 5 * speedup / ANCHOR[case]           (this script)
  speedup >= ANCHOR[case]:  case score = 5 + 5 * (n - rank + 1) / n           (grade_class.py)
      n    = students who reach the anchor on this case,
      rank = your rank among them by time (1 = fastest; ties share the better rank).
This script prints the first part and marks anchored cases with "+"; the ranking
half needs every student's --json-out and is computed by grade_class.py.

The lambda >= 1 edge checks and your own a-sweep are in sweep.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blasst_ref as ref  # noqa: E402
from baselines import torch_blasst  # noqa: E402

D = 128
# id: (phase, Hq, Hkv, B, L, a = threshold_scale_factor, group)
CASES = {
    "A1": ("decode", 64, 4, 64, 16384, 0.0, "A1-4"),
    "A2": ("decode", 64, 4, 64, 16384, 1.0, "A1-4"),
    "A3": ("decode", 64, 4, 64, 16384, 2.0, "A1-4"),
    "A4": ("decode", 64, 4, 64, 16384, 5.0, "A1-4"),
    "A5": ("decode", 64, 4, 16, 65536, 0.0, "A5-6"),
    "A6": ("decode", 64, 4, 16, 65536, 2.0, "A5-6"),
    "A7": ("decode", 64, 4, 4, 65536, 0.0, "A7-8"),
    "A8": ("decode", 64, 4, 4, 65536, 2.0, "A7-8"),
    "A9": ("decode", 32, 8, 32, 32768, 0.0, "A9-10"),
    "A10": ("decode", 32, 8, 32, 32768, 2.0, "A9-10"),
    "B1": ("prefill", 64, 4, 1, 16384, 0.0, "B1-4"),
    "B2": ("prefill", 64, 4, 1, 16384, 1.0, "B1-4"),
    "B3": ("prefill", 64, 4, 1, 16384, 10.0, "B1-4"),
    "B4": ("prefill", 64, 4, 1, 16384, 100.0, "B1-4"),
    "B5": ("prefill", 32, 8, 1, 8192, 0.0, "B5-6"),
    "B6": ("prefill", 32, 8, 1, 8192, 10.0, "B5-6"),
}
GROUP_SEED = {"A1-4": 101, "A5-6": 102, "A7-8": 103, "A9-10": 104, "B1-4": 201, "B5-6": 202}
ACC_FLOOR_K, ACC_FLOOR_ADD = 2.5, 5e-4   # gate 4


# ----------------------------------------------------------------------------
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench(fn, min_iters=3, max_iters=20, budget_s=3.0, warmup=2):
    """Median time in ms. Uses CUDA events on GPU, perf_counter on CPU."""
    for _ in range(warmup):
        fn()
    sync()
    times = []
    t_start = time.perf_counter()
    while len(times) < max_iters and (len(times) < min_iters or time.perf_counter() - t_start < budget_s):
        if torch.cuda.is_available():
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            times.append(e0.elapsed_time(e1))
        else:
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


REPEATS = 3

# Full-score anchors: speedup over the PyTorch baseline (see the module docstring).
ANCHOR = {"A1": 25.0, "A2": 30.0, "A3": 30.0, "A4": 30.0, "A5": 25.0, "A6": 25.0, "A7": 25.0,
          "A8": 25.0, "A9": 25.0, "A10": 25.0,
          "B1": 20.0, "B2": 20.0, "B3": 20.0, "B4": 20.0, "B5": 20.0, "B6": 20.0}


def bench_avg(fn, **kw):
    """Mean of REPEATS independent bench() runs (each a median over iterations)."""
    return statistics.mean(bench(fn, **kw) for _ in range(REPEATS))


def case_score(cid, correct, speedup):
    """(score from this run, reached_anchor). Anchored cases get 5 here plus the rank part
    (0, 5] from grade_class.py."""
    if not correct or speedup is None:
        return 0.0, False
    if speedup >= ANCHOR[cid]:
        return 5.0, True
    return 5.0 * speedup / ANCHOR[cid], False


def mismatch(out, refo, atol=1e-2, rtol=1e-2):
    out = out.float()
    bad = (out - refo).abs() > atol + rtol * refo.abs()
    bad |= ~torch.isfinite(out)
    return float(bad.float().mean())


def case_shape(cid, small):
    phase, Hq, Hkv, B, L, s, group = CASES[cid]
    if small:  # 1/8 of the context, at most 4 sequences; a scaled so lambda = a/L stays the same
        L, B, s = L // 8, min(B, 4), s / 8
    return phase, Hq, Hkv, B, L, s, group


_data_cache = {}


def get_data(cid, small, device):
    phase, Hq, Hkv, B, L, s, group = case_shape(cid, small)
    key = (group, small)
    if key not in _data_cache:
        _data_cache.clear()  # keep only one group in memory
        seed = GROUP_SEED[group]
        if phase == "decode":
            _data_cache[key] = ref.make_decode_case(B, Hq, Hkv, D, L, seed=seed, device=device)
        else:
            _data_cache[key] = ref.make_prefill_case(B, Hq, Hkv, D, L, seed=seed, device=device)
    return _data_cache[key]


_ref_mem = {}     # (group, small, cfg, s) -> (out, skipped, total); a few entries
_dense_mem = {}   # (group, small) -> dense out; one entry


def run_ref(tag, group, phase, data, s, cfg, small, ref_dir):
    """(ref_blasst out, skipped, total, ref_dense out).

    Cached on disk if ref_dir is set, and in memory for the last few calls, so the
    student check and the gate-4 yardstick at the same a share one
    emulator run. tag names the (case, a) pair on disk, e.g. "A2" or "sweep_A1-4_s0.5".
    """
    key = json.dumps([cfg, s], sort_keys=True)
    mkey = (group, small, key)
    if (group, small) in _dense_mem and mkey in _ref_mem:
        return (*_ref_mem[mkey], _dense_mem[(group, small)])
    out, sk, tot, dense = _run_ref(tag, group, phase, data, s, cfg, small, ref_dir, key)
    if (group, small) not in _dense_mem:
        _dense_mem.clear()
        _dense_mem[(group, small)] = dense
    if len(_ref_mem) >= 3:
        _ref_mem.pop(next(iter(_ref_mem)))
    _ref_mem[mkey] = (out, sk, tot)
    return out, sk, tot, dense


def _run_ref(tag, group, phase, data, s, cfg, small, ref_dir, key):
    Hq = data["q"].shape[-2]
    hsh = hashlib.sha1(key.encode()).hexdigest()[:10]
    sfx = "_small" if small else ""
    f_ref = f_dense = None
    if ref_dir:
        os.makedirs(ref_dir, exist_ok=True)
        f_ref = os.path.join(ref_dir, f"{tag}{sfx}_{hsh}.pt")
        f_dense = os.path.join(ref_dir, f"{group}{sfx}_dense.pt")
    dev = data["q"].device

    if (group, small) in _dense_mem:
        dense = _dense_mem[(group, small)]
    elif f_dense and os.path.exists(f_dense):
        dense = torch.load(f_dense, map_location=dev)
    else:
        if phase == "decode":
            dense = ref.ref_dense_decode(data["q"], data["k_cache"], data["v_cache"],
                                         data["block_tables"], data["seq_lens"], data["scale"])
        else:
            dense = ref.ref_dense_prefill(data["q"], data["k"], data["v"], data["scale"])
        if f_dense and not os.path.exists(f_dense):
            torch.save(dense, f_dense)

    if f_ref and os.path.exists(f_ref):
        d = torch.load(f_ref, map_location=dev)
        return d["out"], d["skipped"], d["total"], dense
    if s == 0:
        out, sk, tot = dense, 0, None
    if phase == "decode":
        if s != 0:
            out, sk, tot = ref.ref_blasst_decode(data["q"], data["k_cache"], data["v_cache"],
                                                 data["block_tables"], data["seq_lens"], data["scale"], s, cfg)
        else:
            T_b = (data["seq_lens"].long() + cfg["Bc"] - 1) // cfg["Bc"]
            tot = int(T_b.sum()) * Hq
    else:
        if s != 0:
            out, sk, tot = ref.ref_blasst_prefill(data["q"], data["k"], data["v"], data["scale"], s, cfg)
        else:
            tot = None  # filled from the student's stats; sparsity is 0 either way
    if f_ref:
        torch.save({"out": out, "skipped": sk, "total": tot}, f_ref)
    return out, sk, tot, dense


def check(mod, tag, group, phase, data, s, shape, small, ref_dir):
    """Run `mod` once with stats and apply the four correctness gates.

    shape = (B, Hq, Hkv, L). Returns a dict with ok (per gate), correct, sparsity,
    ref_sparsity, mismatch, err_dense, ref_err_dense, yard_err_dense and cfg.
    """
    B, Hq, Hkv, L = shape
    cfg = mod.config(B, Hq, Hkv, L)[phase]
    ref.check_cfg(cfg, phase)
    refo, rsk, rtot, dense = run_ref(tag, group, phase, data, s, cfg, small, ref_dir)
    yard_cfg = ref.accuracy_ref_cfg(phase, B, Hq, Hkv, L)
    if yard_cfg == cfg:
        yardo = refo
    else:
        yardo = run_ref(tag, group, phase, data, s, yard_cfg, small, ref_dir)[0]

    stats = torch.zeros(2, dtype=torch.int64, device=data["q"].device)
    out = call(mod, phase, data, s, stats)
    sync()
    sk, tot = (int(x) for x in stats.tolist())
    if rtot is None:
        rtot = tot
    sp = 100 * sk / max(tot, 1)
    rsp = 100 * rsk / max(rtot, 1)
    mm = mismatch(out, refo)
    err_d = float((out.float() - dense).abs().mean())
    ref_err_d = float((refo - dense).abs().mean())
    yard_err_d = float((yardo - dense).abs().mean())
    ok = {
        "allclose": mm <= 0.01,
        "sparsity": abs(sp - rsp) <= 2.0 and tot == rtot,
        "dense": err_d <= 1.5 * ref_err_d + 2e-3,
        "acc_floor": ref_err_d <= ACC_FLOOR_K * yard_err_d + ACC_FLOOR_ADD,
    }
    return dict(cfg=cfg, ok=ok, correct=all(ok.values()), sparsity=sp, ref_sparsity=rsp,
                mismatch=mm, err_dense=err_d, ref_err_dense=ref_err_d, yard_err_dense=yard_err_d)


def call(mod, phase, data, s, stats=None):
    if phase == "decode":
        return mod.decode(data["q"], data["k_cache"], data["v_cache"], data["block_tables"],
                          data["seq_lens"], data["scale"], s, stats)
    return mod.prefill(data["q"], data["k"], data["v"], data["scale"], s, stats)


def work(phase, data, Hq, Hkv, L):
    """Dense bytes (decode) or dense causal FLOPs (prefill)."""
    if phase == "decode":
        kv = int(data["seq_lens"].long().sum()) * Hkv * D * 2 * 2
        return kv + 2 * data["q"].numel() * 2
    B = data["q"].shape[0]
    return 4 * B * Hq * D * L * (L + 1) / 2


def load_baseline_times(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--impl", default="blasst", choices=["blasst", "torch"])
    ap.add_argument("--small", action="store_true", help="1/8 context, B<=4: quick local check")
    ap.add_argument("--ref-dir", default=None, help="cache references here (grader: shared disk)")
    ap.add_argument("--baseline-times", default=None, help="json of cached PyTorch times (ms)")
    ap.add_argument("--save-baseline", default=None,
                    help="TA: write the PyTorch times measured in this run here (merged)")
    ap.add_argument("--no-torch-baseline", action="store_true", help="skip timing the PyTorch baseline")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--repeats", type=int, default=REPEATS, help="timing = mean of this many runs")
    args = ap.parse_args()
    globals()["REPEATS"] = max(1, args.repeats)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU visible, running on CPU (use --small).", flush=True)
    if args.impl == "blasst":
        import blasst as mod
    else:
        mod = torch_blasst

    base_times = load_baseline_times(args.baseline_times)
    results = {}
    for cid in args.cases.split(","):
        phase, Hq, Hkv, B, L, s, group = case_shape(cid, args.small)
        data = get_data(cid, args.small, device)
        res = check(mod, cid, group, phase, data, s, (B, Hq, Hkv, L), args.small, args.ref_dir)
        t = bench_avg(lambda: call(mod, phase, data, s))

        bkey = f"{cid}{'_small' if args.small else ''}"
        t_torch = base_times.get(bkey, {}).get("torch")
        if t_torch is None and not args.no_torch_baseline and args.impl != "torch":
            t_torch = bench_avg(lambda: call(torch_blasst, phase, data, s), max_iters=5)
        elif args.impl == "torch":
            t_torch = t
        speedup = t_torch / t if t_torch else None
        score, anchored = case_score(cid, res["correct"], speedup)

        results[cid] = dict(phase=phase, Hq=Hq, Hkv=Hkv, B=B, L=L, s=s, group=group, **res,
                            time_ms=t, torch_ms=t_torch, speedup=speedup, anchor=ANCHOR[cid],
                            score=score, anchored=anchored, work=work(phase, data, Hq, Hkv, L))
        print(f"[{cid}] {'PASS' if res['correct'] else 'FAIL'} {res['ok']}  "
              f"sparsity {res['sparsity']:.2f}% (ref {res['ref_sparsity']:.2f}%)  {t:.3f} ms", flush=True)

    print_tables(results)
    if args.save_baseline:
        old = load_baseline_times(args.save_baseline)
        for cid, r in results.items():
            if r["torch_ms"] is not None:
                old.setdefault(f"{cid}{'_small' if args.small else ''}", {})["torch"] = r["torch_ms"]
        with open(args.save_baseline, "w") as f:
            json.dump(old, f, indent=1)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=1)


def acc_ratio(r):
    """Gate 4 as a number: emulator error under your config / under the reference config."""
    if r["s"] == 0 or r["yard_err_dense"] == 0:
        return "-"
    return f"{r['ref_err_dense'] / r['yard_err_dense']:.2f}x"


def print_tables(results):
    groups = {}
    for cid, r in results.items():
        groups.setdefault(r["group"], []).append((cid, r))
    for g, rows in groups.items():
        r0 = rows[0][1]
        name = "Gen phase" if r0["phase"] == "decode" else "Prefill phase"
        unit = "BW(TB/s)" if r0["phase"] == "decode" else "TFLOP/s"
        print("=" * 128)
        print(f"{name}  BS={r0['B']}  dH={D}  q_heads={r0['Hq']}  kv_heads={r0['Hkv']}  seqlen={r0['L']}"
              f"   cfg={r0['cfg']}")
        print("-" * 128)
        print(f"{'case':>5} {'a':>7} {'sparsity%':>10} {'ref_sp%':>8} {'time/ms':>9} {unit:>9} "
              f"{'vs_PyTorch':>10} {'anchor':>7} {'score':>9} {'vs_own_a0':>10} {'mismatch':>9} "
              f"{'err/E_ref':>9} {'result':>7}")
        dense_t = next((r["time_ms"] for _, r in rows if r["s"] == 0), None)
        for cid, r in rows:
            thr = r["work"] / (r["time_ms"] * 1e-3) / 1e12
            f = lambda x: f"{x / r['time_ms']:10.3f}" if x else f"{'-':>10}"  # noqa: E731
            sc = f"{r['score']:.2f}" + ("+" if r["anchored"] else " ")
            print(f"{cid:>5} {r['s']:>7g} {r['sparsity']:>9.2f}% {r['ref_sparsity']:>7.2f}% "
                  f"{r['time_ms']:>9.3f} {thr:>9.3f} {f(r['torch_ms'])} {r['anchor']:>6g}x "
                  f"{sc:>9} {f(dense_t)} "
                  f"{100 * r['mismatch']:>8.3f}% {acc_ratio(r):>9} {'PASS' if r['correct'] else 'FAIL':>7}")
    n = len(results)
    print(f"\nCorrect: {sum(r['correct'] for r in results.values())}/{n}")
    total = sum(r["score"] for r in results.values()) / n
    n_anch = sum(r["anchored"] for r in results.values())
    print(f"Performance score (before class ranking): {total:.3f} / 10")
    print(f"  {n_anch}/{n} cases reach their anchor ('+'): each adds 5 * (n - rank + 1) / n / {n} "
          f"more after ranking (grade_class.py), up to {total + 5 * n_anch / n:.3f}")


if __name__ == "__main__":
    main()
