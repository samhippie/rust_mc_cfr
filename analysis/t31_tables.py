"""Topic 31's tables for P1, from the committed .csv.gz files alone -> results/t31-tables.md

    python analysis/t31_tables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
CEILING = 0.2784645427610738 / np.log(2)          # max of g / (1 + e^g), over ln 2: the most two actions can use
OUT = []


def say(s=""):
    OUT.append(s)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


def boot(S, f, n=10_000, seed=31):
    """95% interval of f over resampled games (rows of S)"""
    rng = np.random.default_rng(seed)
    v = np.array([f(S[rng.integers(len(S), size=len(S))]) for _ in range(n)])
    return np.percentile(v, [2.5, 97.5])


def between(x):
    return f"{x[0]:.2f} to {x[1]:.2f}"


ratio = lambda S: np.median(S[:, 3]) / np.median(S[:, 0])
own = lambda S: np.median(S[:, 3] / S[:, 0])
total = lambda S: 4 * ratio(S)
own_total = lambda S: 4 * own(S)

d = pd.read_csv(RESULTS / "t31-p1.csv.gz", dtype={"alpha": str})
c = pd.read_csv(RESULTS / "t31-p1-copy.csv.gz", dtype={"alpha": str})
e = pd.read_csv(RESULTS / "t31-p1-settled.csv.gz", dtype={"alpha": str})
sad = pd.read_csv(RESULTS / "t31-saddle.csv.gz").set_index("seed").saddle
for x in (d, e):
    x["share"] = x.nash_conv_last / (2 * x.stages * x.alpha.astype(float) * np.log(2))


def last_shares(a, settled):
    """Seeds by stages at the longest reading; with `settled`, the seeds that circle at step 0.5 from their runs at step 0.1"""
    S = [x[(x.alpha == a) & (x.iterations == x[x.alpha == a].iterations.max())].pivot(index="seed", columns="stages", values="share") for x in (d, e)]
    if settled:
        S[0].loc[S[1].index] = S[1]
    return S[0]


say("# Topic 31, P1: how much of the bound a fixed temperature uses, by length")
say()
say(f"`duel` seeds 9101 to 9150 at one to four stages, win, loss or tie, `mmd-fixed:0.5:α`, last iterate. Share = NashConv / (2Nα ln 2). With two actions it is at most {CEILING:.3f} at the fixed point.")
say()
say("## Verdict")
say()
rows, shares = [], {}
for a, settled in (("0.05", True), ("0.05", False), ("0.0125", True), ("0.0125", False)):
    S = last_shares(a, settled)
    if settled:
        shares[a] = S
    v = S.to_numpy()
    rows.append([a, "at the fixed point" if settled else "as fixed beforehand", int((v > 1.01 * CEILING).any(axis=1).sum()), len(S), *(f"{np.median(v[:, k]):.3f}" for k in range(4)), f"**{ratio(v):.2f}**", between(boot(v, ratio)), f"{own(v):.2f}", between(boot(v, own)), f"{total(v):.2f}", f"{own_total(v):.2f}"])
table(["α", "Reading", "Games over the ceiling", "Games", "Median share, 1 stage", "2", "3", "4", "4 over 1 (P1: 0.7, against 0.4)", "95% interval", "Median of each game's own ratio", "95% interval", "Total cost, 4 stages over 1 (medians)", "Each game's own, median"], rows)
say("\"At the fixed point\": the seeds that circle at step 0.5 (" + "; ".join(f"α {a}: " + ", ".join(str(s) for s in sorted(x.seed.unique())) for a, x in e.groupby("alpha", sort=False)) + ") are read from runs with step 0.1. The tables below use that reading, except the one on settling.")
say()
say("## Spread")
say()
table(["α", "Stages", "Least", "Quarter", "Median", "Three quarters", "Most", "Median NashConv"],
      [[a, n, *(f"{x:.3f}" for x in np.percentile(S[n], [0, 25, 50, 75, 100])), f"{np.median(S[n]) * 2 * n * float(a) * np.log(2):.4f}"] for a, S in shares.items() for n in S])
say("## Games with a pure equilibrium at every length (a saddle point in the table), and the others")
say()
rows = []
for a, S in shares.items():
    for label, k in (("pure", sad[S.index].to_numpy()), ("mixed", ~sad[S.index].to_numpy())):
        v = S.to_numpy()[k]
        rows.append([a, label, len(v), *(f"{np.median(v[:, j]):.3f}" for j in range(4)), f"{v[:, 0].min():.3f} to {v[:, 0].max():.3f}", f"{v[:, 3].min():.3f} to {v[:, 3].max():.3f}", f"{ratio(v):.2f}", between(boot(v, ratio)), f"{own(v):.2f}", int((v[:, 3] < 0.4 * v[:, 0]).sum())])
table(["α", "Equilibrium", "Games", "Median share, 1 stage", "2", "3", "4", "Range, 1 stage", "Range, 4 stages", "4 over 1", "95% interval", "Own ratio, median", "Own ratio under 0.4"], rows)
say("Share of the one-stage variance (of the logs) that the split explains: " + ", ".join(
    f"{1 - sum(np.var(np.log(S[1][k])) * k.sum() for k in (sad[S.index].to_numpy(), ~sad[S.index].to_numpy())) / (np.var(np.log(S[1])) * len(S)):.2f} at α {a}" for a, S in shares.items()) + ".")
say()
say("## Whether the runs had settled (step 0.5)")
say()
rows = []
for a, q in d.groupby("alpha", sort=False):
    P = q.pivot(index=["seed", "stages"], columns="iterations", values="nash_conv_last")
    last = P.columns[-1]
    for k in P.columns[:-1]:
        off = (P[k] / P[last] - 1).abs()
        rows.append([a, f"{k:,}", f"{last:,}", f"{off.max():.1e}", int((off > 0.01).sum()), int((off > 0.05).sum()), len(off)])
table(["α", "Reading", "Against", "Largest difference", "Over 1%", "Over 5%", "Runs"], rows)
for a, q in e.groupby("alpha", sort=False):
    P = q.pivot(index=["seed", "stages"], columns="iterations", values="nash_conv_last")
    say(f"Step 0.1, α {a}: largest change from {P.columns[0]:,} to {P.columns[1]:,} iterations " + ", ".join(f"{s} {(P.loc[s].iloc[:, 0] / P.loc[s].iloc[:, 1] - 1).abs().max():.1e}" for s in P.index.unique("seed")) + ".")
say()
m = d.merge(c, on=["seed", "stages", "alpha", "iterations"], suffixes=("", "_copy"))
m = m[m.iterations == m.groupby("alpha").iterations.transform("max")]
say(f"Second copy, {m.seed.nunique()} games, {len(m)} runs: largest relative difference at the last reading {(m.nash_conv_last_copy / m.nash_conv_last - 1).abs().max():.1e}.")
say()
say("## Every game, α 0.05 (α 0.0125 in brackets)")
say()
A, B = shares["0.05"], shares["0.0125"]
table(["Seed", "Pure", "1 stage", "2", "3", "4", "4 over 1"], [[s, "yes" if sad[s] else "", *(f"{A[n][s]:.3f} ({B[n][s]:.3f})" for n in A), f"{A[4][s] / A[1][s]:.2f} ({B[4][s] / B[1][s]:.2f})"] for s in A.index])
(RESULTS / "t31-tables.md").write_text("\n".join(OUT).rstrip() + "\n", encoding="utf-8", newline="\n")
print("\n".join(OUT[:60]))
