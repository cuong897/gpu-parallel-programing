"""Threshold sweep (optional self-check), plus the lambda >= 1 edge checks. DO NOT MODIFY.

At a fixed a (= threshold_scale_factor, lambda = a / L), a finer skip unit (smaller Bc /
vote_rows, no head grouping, ...) skips more tiles: faster, and less accurate. This script
sweeps a and prints your time-vs-accuracy curve:
  * the four correctness gates of test_blasst.py at every point
  * E = mean |emulator(your config, a) - dense|  (accuracy, deterministic, no bf16 noise;
        gate 1 ties your output to the emulator)
  * sparsity and time (median)
It also reports where time goes *up* as sparsity rises (skipping that costs more than it saves).

Edge checks (correctness): lambda = a / L >= 1 means that sequence is dense.
  E1  decode, seq_lens spread over [~400, 16k], a = 4096: the shorter sequences are dense, the rest skip
  E2  prefill L = 2048, a = 4096 (lambda = 2): fully dense
  E3  prefill L = 2048, a = 2048 (lambda = 1): fully dense

    python sweep.py                         # all groups + edge checks
    python sweep.py --groups A1-4 --small   # quick local check
    python sweep.py --edges-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blasst_ref as ref  # noqa: E402
from test_blasst import CASES, D, bench, call, case_shape, check, get_data  # noqa: E402

# group: a grid (a = 0 is always included)
SWEEP = {
    "A1-4": [0.25, 0.5, 1, 2, 5, 10],
    "A9-10": [0.25, 0.5, 1, 2, 5, 10],
    "B1-4": [1, 3, 10, 30, 100, 300],
}
# id: (phase, Hq, Hkv, B, L, len_jitter, a, seed)
EDGES = {
    "E1": ("decode", 64, 4, 8, 16384, 16000, 4096.0, 301),
    "E2": ("prefill", 32, 8, 1, 2048, 0, 4096.0, 302),
    "E3": ("prefill", 32, 8, 1, 2048, 0, 2048.0, 303),
}
MONO_TOL = 1.05


def group_shape(group, small):
    cid = next(c for c in CASES if CASES[c][6] == group)
    phase, Hq, Hkv, B, L, _, _ = case_shape(cid, small)
    return cid, phase, Hq, Hkv, B, L


def edge_data(eid, small, device):
    phase, Hq, Hkv, B, L, jit, s, seed = EDGES[eid]
    if small and phase == "decode":  # same lambda range at 1/8 of the context
        L, jit, s, B = L // 8, jit // 8, s / 8, min(B, 4)
    if phase == "decode":
        data = ref.make_decode_case(B, Hq, Hkv, D, L, seed=seed, len_jitter=jit, device=device)
    else:
        data = ref.make_prefill_case(B, Hq, Hkv, D, L, seed=seed, device=device)
    return phase, (B, Hq, Hkv, L), s, data


def run_edges(mod, small, ref_dir, device):
    ok_all = True
    for eid in EDGES:
        phase, shape, s, data = edge_data(eid, small, device)
        r = check(mod, eid, eid, phase, data, s, shape, small, ref_dir)
        ok_all &= r["correct"]
        print(f"[{eid}] {phase:7s} a={s:g}  {'PASS' if r['correct'] else 'FAIL'} {r['ok']}  "
              f"sparsity {r['sparsity']:.2f}% (ref {r['ref_sparsity']:.2f}%)", flush=True)
    return ok_all


def sweep_impl(mod, group, s_grid, small, ref_dir, timed=True):
    cid, phase, Hq, Hkv, B, L = group_shape(group, small)
    data = get_data(cid, small, "cuda" if torch.cuda.is_available() else "cpu")
    pts = []
    for s in [0.0] + s_grid:
        s_run = s / 8 if small else s
        r = check(mod, f"sweep_{group}_s{s:g}", group, phase, data, s_run, (B, Hq, Hkv, L), small, ref_dir)
        t = bench(lambda: call(mod, phase, data, s_run)) if timed else None
        pts.append(dict(s=s, E=r["ref_err_dense"], sparsity=r["sparsity"], time_ms=t,
                        correct=r["correct"], ok=r["ok"], cfg=r["cfg"]))
    return pts


def monotonic_issues(pts):
    """Points that are > 5% slower than a point with lower sparsity."""
    out, best = [], None
    for p in sorted(pts, key=lambda p: p["sparsity"]):
        if best is not None and p["time_ms"] > MONO_TOL * best["time_ms"]:
            out.append((p["s"], best["s"]))
        if best is None or p["time_ms"] < best["time_ms"]:
            best = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default=",".join(SWEEP))
    ap.add_argument("--impl", default="blasst", choices=["blasst", "torch"])
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--ref-dir", default=None)
    ap.add_argument("--edges-only", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.impl == "blasst":
        import blasst as mod
    else:
        from baselines import torch_blasst as mod

    print("== lambda >= 1 edge checks", flush=True)
    edges_ok = run_edges(mod, args.small, args.ref_dir, device)
    results = {"edges_ok": edges_ok, "groups": {}}
    if not args.edges_only:
        for group in args.groups.split(","):
            cid, phase, Hq, Hkv, B, L = group_shape(group, args.small)
            print(f"\n== sweep {group}: {phase} B={B} Hq={Hq} Hkv={Hkv} L={L}", flush=True)
            you = sweep_impl(mod, group, SWEEP[group], args.small, args.ref_dir)
            print(f"{'a':>7} | {'sparsity%':>9} {'E':>9} {'time/ms':>9} {'gates':>5}")
            for p in you:
                print(f"{p['s']:>7g} | {p['sparsity']:>8.2f}% {p['E']:>9.2e} {p['time_ms']:>9.3f} "
                      f"{'ok' if p['correct'] else 'FAIL':>5}")
            mono = monotonic_issues(you)
            for s_hi, s_lo in mono:
                print(f"  note: a={s_hi:g} is slower than a={s_lo:g} although it skips more")
            if not all(p["correct"] for p in you):
                print("  some sweep points FAIL the gates")
            results["groups"][group] = dict(points=you, monotonic_issues=mono)
    print(f"\nEdge checks: {'PASS' if edges_ok else 'FAIL'}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
