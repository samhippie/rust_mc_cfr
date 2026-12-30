"""Follow-up F1 of T52, read by its lines (topics/theory/side-1/F1.md). Written and committed before the first test game.

    python th52_f1_read.py FOLDER           with count-6, count-13, half-6, half-13, uc-6 (.jsonl or parts such as half-13-0.jsonl)
"""
import glob
import json
import sys
from math import comb

import numpy as np

MARKS, MOST = ("1e-3", "1e-4", "1e-5"), 10_000


def band(v):
    """(median, lower, upper), exact from order statistics, at least 95%"""
    v, n, k = np.sort(np.asarray(v, float)), len(v), 0
    while 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n <= 0.05:
        k += 1
    return (float(np.median(v)), float(v[k - 1]), float(v[n - k])) if k else (float(np.median(v)), -np.inf, np.inf)


def show(v, d=2):
    return "{:.{d}f} [{:.{d}f}, {:.{d}f}]".format(*band(v), d=d)


def load(what, ranks):
    rows = {}
    for p in glob.glob(f"{sys.argv[1]}/{what}-{ranks}*.jsonl"):
        for r in map(json.loads, open(p, encoding="utf-8")):
            assert r["k"] not in rows and r["rule"] == what and r["ranks"] == ranks
            rows[r["k"]] = r
    return [rows[k] for k in sorted(rows)]


print("COUNT. Yes: far above its twin (1.5 times and 3 more) in 15 or more of 20. No: in 2 or fewer")
for ranks in (6, 13):
    rows = load("count", ranks)
    good = [r for r in rows if r["real"]["ok"] and r["independent"]["ok"]]
    a, b = (np.array([r[arm]["rotations"] for r in good]) for arm in ("real", "independent"))
    far = int(((a >= 1.5 * b) & (a >= b + 3)).sum())
    verdict = "no verdict, too many left out" if len(good) < 0.85 * len(rows) else "YES" if far >= 15 else "NO" if far <= 2 else "UNDECIDED"
    print(f"  {4 * ranks} cards, {len(rows)} trees, {len(rows) - len(good)} left out: real {show(a, 1)} from {a.min()} to {a.max()}, independent {show(b, 1)} from {b.min()} to {b.max()}, far above {far}: {verdict}")

print("PASSES until the last strategy's error stays at most ... Ratio real over independent by tree. At 1e-5: band above 2 YES, below 1.5 NO")
for what, ranks in (("half", 6), ("half", 13), ("uc", 6)):
    rows = load(what, ranks)
    print(f" {what}, {4 * ranks} cards, {len(rows)} trees")
    for kind in ("stays", "reached"):
        for m, mark in enumerate(MARKS):
            a, b = (np.array([r[arm][kind][m] for r in rows]) for arm in ("real", "independent"))
            q, open_a, open_b = a / b, a > MOST, b > MOST
            low, high = np.where(open_b, 0.0, q), np.where(open_a, np.inf, q)                                   # what the ratio could be if unfinished runs took for ever
            m0, lo, hi = band(q)
            verdict = "" if kind == "reached" or m < 2 else "   YES" if lo > 2 else "   NO" if hi < 1.5 else "   UNDECIDED"
            print(f"   {kind:8}{mark}: real {show(a, 0)}, independent {show(b, 0)}, ratio {show(q)}, single trees {q.min():.2f} to {q.max():.2f}, unfinished {open_a.sum()} and {open_b.sum()} (both {(open_a & open_b).sum()})"
                  + (f", band if they took for ever [{band(low)[1]:.2f}, {band(high)[2]:.2f}]" if (open_a | open_b).any() else "") + verdict)
