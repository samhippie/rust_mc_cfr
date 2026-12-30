"""T50: reads the test once by the lines of topics/theory/side-1/T50.md.    th50_read.py [test|trial]     Prints everything the result page needs.

power   log10(passes at M = 100 / passes at M = 10), one number a draw. A run that isn't done within its cap: the power is known to be at least
        log10(cap / passes at M = 10). It then counts with the value that is worst for the forecast: this least value where a high power is foretold,
        infinity where a low one is
band    of a median, from order statistics, at least 95%, whatever the distribution
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom, spearmanr

HOME = "F:/claude-hdd-scratch/theory/T50"
KIND = sys.argv[1] if len(sys.argv) > 1 else "test"
CAP = {"HALF": 2e6, "FULL": 1e6, "UC": 1e5}


def band(v):
    v = np.sort(np.asarray(v, float))
    n = len(v)
    k = int(binom.ppf(0.025, n, 0.5))                                          # the largest k with P(fewer than k below the median) <= 2.5%
    while k > 0 and binom.cdf(k - 1, n, 0.5) > 0.025:
        k -= 1
    return float(np.median(v)), float(v[k - 1]) if k else -np.inf, float(v[n - k]) if k else np.inf


def show(v, f="{:.2f}"):
    return "{} [{}, {}]".format(*(f.format(x) for x in band(v))) + f" n = {len(v)}"


def load(step):
    out = []
    for b in ("stash", "free", "corner"):
        for part in range(4):
            try:
                out.append(pd.read_csv(f"{HOME}/{KIND}-{b}-{part}-{step}.csv").assign(builder=b))
            except FileNotFoundError:
                pass
    if not out:
        return pd.DataFrame(columns=["cell", "seed", "M", "how", "rule", "passes"])
    d = pd.concat(out)
    d["cell"] = np.where(d["builder"] == "stash", "stash " + d["m"].astype(str), d["builder"])
    return d


runs = pd.concat([x for x in map(load, ("run", "long", "full")) if len(x)])
cast = load("forecast")
KEY = ["cell", "seed", "M", "how"]


def powers(rule, cell, how, high):
    d = runs[(runs["rule"] == rule) & (runs["cell"] == cell) & (runs["how"] == how)].pivot_table(index="seed", columns="M", values="passes", aggfunc="first")
    a, b = d[10], d[100]
    lost = np.isinf(b)
    v = np.log10(np.where(lost, CAP[rule] if high else np.inf, b) / np.where(np.isinf(a), CAP[rule], a))
    return v, int(lost.sum())


print("COUNTS as planted:", (cast[cast["builder"] == "stash"].eval("pinned == m and chosen == 4 and dealt == 4 - m and others == (m - 1) * (m > 1)")).all(),
      "| corner 3 pinned, 2 among the others:", (cast[cast["builder"] == "corner"].eval("pinned == 3 and others == 2")).all(), "| free none:", (cast[cast["builder"] == "free"].eval("pinned == 0 and others == 0")).all())
print(cast[cast["M"] == 1].drop_duplicates(["cell", "seed"]).groupby("cell")[["dealt", "chosen"]].agg(["min", "median", "max"]).to_string())

print("\nMAIN LINE: half prediction, chosen, the power of the passes between M = 10 and 100. Border 1.5")
for cell, high in (("stash 1", False), ("free", False), ("stash 2", True), ("corner", True)):
    v, lost = powers("HALF", cell, "chosen", high)
    m, lo, hi = band(v)
    right, wrong = (lo > 1.5, hi < 1.5) if high else (hi < 1.5, lo > 1.5)
    print(f"  {cell:8s} foretold {'2' if high else '1'}: {show(v)}  not done {lost}   {'on its side' if right else 'WRONG SIDE' if wrong else 'undecided'}   middle half {np.quantile(v, .25):.2f} to {np.quantile(v, .75):.2f}")

print("\nSIDE LINE 1: UC has half the power of half prediction. By draw: UC's power less half of the other's, foretold 0, inside +-0.3")
for cell, high in (("stash 1", False), ("free", False), ("stash 2", True), ("corner", True)):
    u, lost = powers("UC", cell, "chosen", high)
    v = u - powers("HALF", cell, "chosen", True)[0] / 2
    m, lo, hi = band(v)
    print(f"  {cell:8s}: {show(v)}   {'inside' if lo > -0.3 and hi < 0.3 else 'outside' if lo > 0.3 or hi < -0.3 else 'undecided'}   UC's own power {show(u)}, not done {lost}")
print("  other cells, no line: " + ", ".join(f"{r} {c} {h}: {show(powers(r, c, h, False)[0])}" for r, c, h in
      (("HALF", "stash 0", "chosen"), ("UC", "stash 0", "chosen"), ("UC", "stash 3", "chosen"), ("UC", "stash 2", "split"), ("UC", "corner", "split"))))
if (runs["rule"] == "FULL").any():
    print("  full prediction, no line: " + ", ".join(f"{c}: {show(powers('FULL', c, 'chosen', c == 'stash 2')[0])}" for c in ("stash 1", "stash 2")))

print("\nSIDE LINE 2: the pick written as two decisions, without and with the eased start")
for cell in ("stash 2", "corner"):
    v, lost = powers("HALF", cell, "split", False)
    print(f"  {cell:8s} (a) split, power {show(v)}, not done {lost}: {'yes' if band(v)[2] < 1.5 else 'no'}")
    e = load("ease")
    if not len(e):
        continue
    e = e[e["cell"] == cell].pivot_table(index="seed", columns="M", values="passes", aggfunc="first")
    lost = np.isinf(e[100])
    v = np.log10(np.where(lost, np.inf, e[100]) / np.where(np.isinf(e[10]), 1e4, e[10]))
    c = runs[(runs["rule"] == "HALF") & (runs["cell"] == cell) & (runs["how"] == "chosen") & (runs["M"] == 100)].set_index("seed")["passes"].reindex(e.index)
    gain = np.minimum(c, CAP["HALF"]) / e[100]
    print(f"           (b) split and eased, power {show(v)}, not done {int(lost.sum())}. Passes at M = 100: {show(e[100], '{:.0f}')}, chosen over eased {show(gain, '{:.0f}')}: "
          f"{'yes' if band(v)[2] < 0.5 and band(gain)[1] > 10 else 'no'}")
    w = runs[(runs["cell"] == cell) & (runs["M"] == 100)].pivot_table(index="seed", columns=["rule", "how"], values="passes", aggfunc="first").reindex(e.index)
    print("           medians at M = 100, same draws: " + ", ".join(f"{a} {b} {np.median(w[a][b]):.0f}" for a in ("HALF", "UC") for b in ("chosen", "split")))

print("\nSIDE LINE 3: is it only the spread? half prediction, passes x (weakest strength with the run's own sums)^2")
o = load("own").merge(runs.loc[runs["rule"] == "HALF", KEY + ["passes"]], on=KEY).merge(cast[KEY + ["top1", "low1"]], on=KEY)
o = o[np.isfinite(o["low"]) & np.isfinite(o["passes"])]
o["r"] = np.log10(o["passes"] * o["low"]**2)
for cells, base in ((("stash 1", "stash 2"), "stash"), (("free",), "free")):
    w = o[o["cell"].isin(cells)].pivot_table(index=["cell", "seed"], columns=["how", "M"], values="r", aggfunc="first")
    for M in (1, 10, 100):
        v = (w["chosen"][M] - w["dealt"][1]).dropna()
        v = 10**v
        m, lo, hi = band(v)
        print(f"  {base:6s} chosen at M = {M:3d} over dealt, at equal strength: {show(v)}  {'inside' if lo > 1 / 2 and hi < 2 else 'outside' if lo > 2 or hi < 1 / 2 else 'undecided'}")
print("  same without allowing for the strength: " + ", ".join(
    f"{b} M = {M}: {show((w['chosen'][M] / w['dealt'][1]).dropna(), '{:.1f}')}" for b in ("stash", "free") for M in (1, 10, 100)
    for w in [o[o["builder"] == b].pivot_table(index=["cell", "seed"], columns=["how", "M"], values="passes", aggfunc="first")]))
print("  passes x strength^2, median by arm:", o.groupby(["cell", "how", "M"])["r"].median().pipe(lambda x: 10**x).round(1).to_dict())
o = o[o["top"] / o["low"] > 1.0001].assign(f=o["top1"] / o["low1"].clip(1e-300))
print(f"  rank correlation of passes over {len(o)} finished runs with: spread, own sums {spearmanr(o['passes'], o['top'] / o['low'])[0]:.2f} | 1 / strength^2, own sums {spearmanr(o['passes'], 1 / o['low'])[0]:.2f}"
      f" | spread, sums of one pass (foretold) {spearmanr(*o.loc[o['low1'] > 1e-9 * o['top1'], ['passes', 'f']].to_numpy().T)[0]:.2f} on the {int((o['low1'] > 1e-9 * o['top1']).sum())} runs that have one")

print("\nMEDIAN PASSES to 1e-6 (inf: over half not done)")
print(runs.pivot_table(index=["rule", "cell", "how"], columns="M", values="passes", aggfunc="median").to_string())
print("\nMEDIAN PASSES to 1%")
print(runs.pivot_table(index=["rule", "cell", "how"], columns="M", values="rough", aggfunc="median").to_string())
print("not done:", runs[np.isinf(runs["passes"])].groupby(["rule", "cell", "how", "M"]).size().to_dict())
