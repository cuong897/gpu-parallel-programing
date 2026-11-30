"""Class ranking: the final performance score (10 pts) from every student's test_blasst.py run.

    python grade_class.py results/*.json            # one --json-out file per student
    python grade_class.py results/*.json --csv scores.csv

The student id is the file name without .json. Grade every student with the same cached
PyTorch times (test_blasst.py --baseline-times), so speedups are comparable.

Per case (0-10), with speedup = T_PyTorch / T_student:
  not CORRECT                              -> 0
  speedup <  ANCHOR[case]                  -> 5 * speedup / ANCHOR[case]
  speedup >= ANCHOR[case]                  -> 5 + 5 * (n - rank + 1) / n
      n    = number of students who reach the anchor on this case
      rank = rank among them by time, 1 = fastest; equal times share the better rank
Performance score = mean over the 16 cases (max 10: fastest on every case).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_blasst import ANCHOR, CASES, case_score  # noqa: E402


def load(paths):
    runs = {}
    for p in paths:
        sid = os.path.splitext(os.path.basename(p))[0]
        if sid in runs:
            raise SystemExit(f"duplicate student id {sid!r} ({p})")
        with open(p) as f:
            runs[sid] = json.load(f)
    return runs


def grade(runs):
    """{sid: {cid: dict(speedup, base, rank, n, score)}}"""
    out = {sid: {} for sid in runs}
    for cid in CASES:
        anchored = []
        for sid, res in runs.items():
            r = res.get(cid)
            if r is None:  # case missing from the run -> 0
                out[sid][cid] = dict(speedup=None, base=0.0, rank=None, n=None, score=0.0)
                continue
            sp = r["torch_ms"] / r["time_ms"] if r.get("torch_ms") else None
            base, hit = case_score(cid, r["correct"], sp)
            out[sid][cid] = dict(speedup=sp, base=base, rank=None, n=None, score=base)
            if hit:
                anchored.append((r["time_ms"], sid))
        anchored.sort()
        n = len(anchored)
        rank = 0
        for i, (t, sid) in enumerate(anchored):
            if i == 0 or t > anchored[i - 1][0]:
                rank = i + 1  # competition ranking: ties share the better rank
            c = out[sid][cid]
            c.update(rank=rank, n=n, score=5.0 + 5.0 * (n - rank + 1) / n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+", help="test_blasst.py --json-out files, one per student")
    ap.add_argument("--csv", default=None, help="write per-case and total scores here")
    args = ap.parse_args()

    runs = load(args.json)
    g = grade(runs)
    cids = list(CASES)
    totals = {sid: sum(g[sid][c]["score"] for c in cids) / len(cids) for sid in g}

    print(f"{'student':>14} " + " ".join(f"{c:>5}" for c in cids) + f" {'total':>6}")
    print(f"{'anchor':>14} " + " ".join(f"{ANCHOR[c]:>4g}x" for c in cids))
    for sid in sorted(g, key=lambda s: -totals[s]):
        print(f"{sid:>14} " + " ".join(f"{g[sid][c]['score']:>5.2f}" for c in cids)
              + f" {totals[sid]:>6.3f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["student"] + [f"{c}_{k}" for c in cids for k in ("speedup", "rank", "score")]
                       + ["total"])
            for sid in g:
                row = [sid]
                for c in cids:
                    e = g[sid][c]
                    row += [f"{e['speedup']:.3f}" if e["speedup"] else "",
                            f"{e['rank']}/{e['n']}" if e["rank"] else "", f"{e['score']:.4f}"]
                w.writerow(row + [f"{totals[sid]:.4f}"])


if __name__ == "__main__":
    main()
