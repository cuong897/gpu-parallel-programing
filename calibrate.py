"""Optional analysis tool: calibrate the BLASST threshold against sparsity. DO NOT MODIFY.

BLASST uses lambda = a / L (a = threshold_scale_factor). The paper (Alg. 2) calibrates a so a target sparsity is hit
for any context length. This script sweeps a on one test shape, measures the sparsity
your kernel reports in `stats`, and fits

    a = lambda * L = alpha * exp(beta * sparsity)          (sparsity as a fraction in [0, 1])

i.e. a straight line ln(a) = ln(alpha) + beta * sparsity. It then prints the a that gives
50% and 70% sparsity. Sparsity depends on your config() (Bc, vote_rows, num_splits, ...),
so every student gets their own curve.

    python calibrate.py                          # decode (A1-4 shape) and prefill (B1-4 shape)
    python calibrate.py --phase prefill --small  # 1/8 of the context, quick
    python calibrate.py --impl emulator          # sparsity from blasst_ref.py with your config (slow, no kernel)
    python calibrate.py --group A9-10 --json-out calib.json --plot calib.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blasst_ref as ref  # noqa: E402
from test_blasst import CASES, D, case_shape, call, get_data  # noqa: E402

DEFAULT_GROUP = {"decode": "A1-4", "prefill": "B1-4"}


def s_grid(phase, L, n):
    """Log-spaced a values. lambda = a / L must stay < 1."""
    lo, hi = (0.05, 50.0) if phase == "decode" else (0.1, 1000.0)
    hi = min(hi, 0.5 * L)
    return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]


def sparsity(impl, mod, phase, data, s, cfg):
    if impl == "emulator":
        if phase == "decode":
            _, sk, tot = ref.ref_blasst_decode(data["q"], data["k_cache"], data["v_cache"],
                                               data["block_tables"], data["seq_lens"], data["scale"], s, cfg)
        else:
            _, sk, tot = ref.ref_blasst_prefill(data["q"], data["k"], data["v"], data["scale"], s, cfg)
        return sk / max(tot, 1)
    stats = torch.zeros(2, dtype=torch.int64, device=data["q"].device)
    call(mod, phase, data, s, stats)
    sk, tot = stats.tolist()
    return sk / max(tot, 1)


def fit(points, lo=0.05, hi=0.95):
    """Least squares ln(a) = ln(alpha) + beta * sp over points with lo < sp < hi."""
    pts = [(sp, math.log(s)) for s, sp in points if lo < sp < hi]
    if len(pts) < 2:
        raise RuntimeError("fewer than 2 points with 5% < sparsity < 95%: widen the a grid")
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    beta = sum((x - mx) * (y - my) for x, y in pts) / sxx
    ln_alpha = my - beta * mx
    ss_res = sum((y - ln_alpha - beta * x) ** 2 for x, y in pts)
    ss_tot = sum((y - my) ** 2 for _, y in pts)
    return math.exp(ln_alpha), beta, 1 - ss_res / ss_tot if ss_tot > 0 else 1.0, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["decode", "prefill", "both"], default="both")
    ap.add_argument("--group", default=None, help="test-case group whose shape and data to use, e.g. A9-10")
    ap.add_argument("--impl", default="blasst", choices=["blasst", "torch", "emulator"],
                    help="where the sparsity comes from (emulator = blasst_ref.py with your config)")
    ap.add_argument("--small", action="store_true", help="1/8 of the context, B <= 4")
    ap.add_argument("--points", type=int, default=16)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--plot", default=None, help="save a PNG (needs matplotlib)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.impl in ("blasst", "emulator"):
        import blasst as mod
    else:
        from baselines import torch_blasst as mod

    phases = ["decode", "prefill"] if args.phase == "both" else [args.phase]
    if args.group and args.phase == "both":
        phases = [CASES[next(c for c in CASES if CASES[c][6] == args.group)][0]]
    results = {}
    for phase in phases:
        group = args.group or DEFAULT_GROUP[phase]
        cid = next(c for c in CASES if CASES[c][6] == group)
        if CASES[cid][0] != phase:
            raise SystemExit(f"group {group} is not a {phase} group")
        _, Hq, Hkv, B, L, _, _ = case_shape(cid, args.small)
        data = get_data(cid, args.small, device)
        cfg = mod.config(B, Hq, Hkv, L)[phase]
        print(f"== {phase}  group={group}  B={B} Hq={Hq} Hkv={Hkv} L={L} D={D}  cfg={cfg}  "
              f"(sparsity from {args.impl})", flush=True)
        print(f"{'a':>10} {'lambda':>11} {'sparsity%':>10}")
        points = []
        for s in s_grid(phase, L, args.points):
            sp = sparsity(args.impl, mod, phase, data, s, cfg)
            points.append((s, sp))
            print(f"{s:>10.4g} {s / L:>11.3e} {100 * sp:>9.2f}%", flush=True)
        alpha, beta, r2, n = fit(points)
        s50, s70 = alpha * math.exp(beta * 0.5), alpha * math.exp(beta * 0.7)
        print(f"fit over {n} points: a = lambda*L = {alpha:.4g} * exp({beta:.4g} * sparsity)   R^2 = {r2:.4f}")
        print(f"  50% sparsity: a = {s50:.4g}  (lambda = {s50 / L:.3e} at L = {L})")
        print(f"  70% sparsity: a = {s70:.4g}  (lambda = {s70 / L:.3e} at L = {L})\n")
        results[phase] = dict(group=group, B=B, Hq=Hq, Hkv=Hkv, L=L, cfg=cfg, impl=args.impl,
                              points=points, alpha=alpha, beta=beta, r2=r2, s50=s50, s70=s70)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=1)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4), squeeze=False)
        for ax, (phase, r) in zip(axes[0], results.items()):
            sp = [100 * p for _, p in r["points"]]
            ax.semilogy(sp, [s for s, _ in r["points"]], "o", label="measured")
            xs = [i / 100 for i in range(0, 101)]
            ax.semilogy([100 * x for x in xs], [r["alpha"] * math.exp(r["beta"] * x) for x in xs], "-",
                        label=f"{r['alpha']:.3g}·exp({r['beta']:.3g}·sp)")
            ax.set_xlabel("sparsity (%)")
            ax.set_ylabel("a = λ·L")
            ax.set_title(f"{phase} ({r['group']}, L={r['L']})")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
