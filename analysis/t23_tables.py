"""Topic 23's tables: results/t23-*.csv.gz -> results/t23-tables.md

    python analysis/t23_tables.py

Score: the better of the answer and the last iterate, over the range. Pruning: five copies, the best by a score at T kept until all five
have cost 150,000 iterations together; computed exactly from every copy's rank (drawn without replacement). Bands: 5 to 95% over
resampled copies. p: the score shuffled among the copies, one-sided.
"""
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import t23_runs as T  # noqa: E402

R, out, DRAWS = ROOT / "results", [], 4000
CUTS = (1e-12, 1e-11)
rng = np.random.default_rng(23)


def say(*lines):
    out.extend(lines)


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *["| " + " | ".join(str(x) for x in r) + " |" for r in rows], "")


def weights(n):
    """The chance that the copy of rank i (0 best) is the best of five of n"""
    return np.array([comb(n - 1 - i, 4) / comb(n, 5) for i in range(n)])


def pruned(score, good):
    """Share solved by the best of five; ties in the score share their chances (rows: draws)"""
    if np.ndim(score) == 1:                                                           # one sample: the mean over ways to break ties
        return pruned(np.tile(score, (500, 1)), np.tile(good, (500, 1))).mean(keepdims=True)
    score, good = np.asarray(score), np.asarray(good).astype(float)
    order = np.argsort(score + 1e-9 * rng.random(score.shape) * np.abs(score), axis=1)
    return (np.take_along_axis(good, order, 1) * weights(score.shape[1])).sum(1)


def auc(score, good):
    """The chance that a solved copy has a lower score than an unsolved one"""
    a, b = score[good], score[~good]
    if not len(a) or not len(b):
        return np.nan
    return ((a[:, None] < b).mean() + 0.5 * (a[:, None] == b).mean())


def band(f, n, draws=DRAWS):
    return np.nanquantile([f(rng.integers(0, n, n)) for _ in range(draws)], [.05, .95])


d = pd.read_csv(R / "t23-copies.csv.gz")
d["score"] = np.log10(np.maximum(np.minimum(d.answer, d["last"]), 1e-17))
names = [g for g in ("duel24", "signal280", "signal554", "duel27") if (d.game == g).sum() >= 20 * len(T.BUDGETS)]
P = {g: d[d.game == g].pivot(index="copy", columns="budget") for g in names}


def solved(g, budget, cut):
    return (P[g].score[budget] <= np.log10(cut)).to_numpy()


say("# Topic 23: branch a run instead of restarting it", "")
say("## Share of UCF's copies solved", "")
for cut in CUTS:
    say(f"At {cut:.0e} of the range:", "")
    table(["Game", "Copies", *[f"{b:,}" for b in T.BUDGETS]], [[f"`{T.GAMES[g]}`", len(P[g]), *[f"{solved(g, b, cut).mean():.0%}" for b in T.BUDGETS]] for g in names])
say("Median level (log10):", "")
table(["Game", *[f"{b:,}" for b in T.BUDGETS]], [[f"`{T.GAMES[g]}`", *[f"{P[g].score[b].median():.1f}" for b in T.BUDGETS]] for g in names])

say("## P2: does an early score tell who will have solved it at 150,000? (AUC, 5 to 95%)", "")
for cut in CUTS:
    rows = []
    for g in names:
        y = solved(g, 150000, cut)
        for what, sign in (("score", 1), ("pace_mean", -1), *([("pace_2", -1)] if g == "duel24" else [])):
            row = [f"`{T.GAMES[g]}` ({y.mean():.0%} solved)", {"score": "NashConv", "pace_mean": "mean log pace", "pace_2": "pace, infoset 2"}[what]]
            vals = {}
            for b in (1000, 2500, 5000, 10000, 20000, 50000):
                x = sign * P[g][what][b].to_numpy()
                vals[b] = x
                lo, hi = band(lambda i, x=x: auc(x[i], y[i]), len(y), 1000)
                row.append(f"{auc(x, y):.2f} ({lo:.2f} to {hi:.2f})")
            row.append(f"**{(auc(vals[5000], y) + auc(vals[10000], y)) / 2:.2f}**")
            rows.append(row)
    say(f"Solved at {cut:.0e}:", "")
    table(["Game", "By", "1,000", "2,500", "5,000", "10,000", "20,000", "50,000", "mean of 5,000 and 10,000"], rows)

say("## P3b and P4: the best of five, kept at 5,000, against one run with the same total work", "")
for cut in CUTS:
    rows = []
    for g in names:
        end, one = solved(g, 130000, cut), solved(g, 150000, cut)
        for what, sign in (("score", 1), ("pace_mean", -1), *([("pace_2", -1)] if g == "duel24" else [])):
            x, n = sign * P[g][what][5000].to_numpy(), len(end)
            share = pruned(x, end)[0]
            i = rng.integers(0, n, (DRAWS, n))
            lo, hi = np.quantile(pruned(x[i], end[i]) - one[i].mean(1), [.05, .95])
            null = pruned(rng.permuted(np.tile(x, (20000, 1)), axis=1), np.tile(end, (20000, 1)))
            rows.append([f"`{T.GAMES[g]}`", {"score": "NashConv", "pace_mean": "mean log pace", "pace_2": "pace, infoset 2"}[what], n, f"{one.mean():.0%}", f"{end.mean():.0%}", f"{share:.0%}", f"**{100 * (share - one.mean()):+.0f}** ({100 * lo:+.0f} to {100 * hi:+.0f})",
                         f"{(null >= share - 1e-12).mean():.4f}", f"{1 - (1 - end.mean()) ** 5:.0%}"])
        if g == "duel24":
            x, z = -P[g]["pace_2"][5000].to_numpy(), P[g].score[5000].to_numpy()
            i = rng.integers(0, len(x), (DRAWS, len(x)))
            lo, hi = np.quantile(pruned(x[i], end[i]) - pruned(z[i], end[i]), [.05, .95])
            four = f"P4 at {cut:.0e}: the pace product at infoset 2 leads NashConv by {100 * (pruned(x, end)[0] - pruned(z, end)[0]):+.0f} points ({100 * lo:+.0f} to {100 * hi:+.0f}), {len(x)} copies."
    say(f"Solved at {cut:.0e}:", "")
    table(["Game", "Kept by", "Copies", "One run at 150,000", "at 130,000 (= kept at random)", "Best of five", "Lead, points", "p", "if the best were known"], rows)
    say(four, "")
say("Kept at another time, by NashConv, lead in points at 1e-12 (the kept run is read at the last stored budget before its work runs out, so these are lower bounds):", "")
READ = {1000: 130000, 2500: 130000, 5000: 130000, 10000: 100000, 20000: 50000}
table(["Game", *[f"{t:,} (read at {r:,})" for t, r in READ.items()]], [[f"`{T.GAMES[g]}`", *[f"{100 * (pruned(P[g].score[t].to_numpy(), solved(g, r, 1e-12))[0] - solved(g, 150000, 1e-12).mean()):+.0f}" for t, r in READ.items()]] for g in names])

say("After the fact: share solved at 150,000 (1e-12) by quarter of the level at T, best quarter first; and the median number of restarts by T of the copies that end solved, unsolved:", "")
rows = []
for g in names:
    y = solved(g, 150000, 1e-12)
    if .1 < y.mean() < .9:
        for t in (5000, 10000, 20000):
            q = np.minimum(P[g].score[t].rank(method="first").to_numpy() - 1, len(y) - 1) * 4 // len(y)
            z = P[g].restarts[t].to_numpy()
            rows.append([f"`{T.GAMES[g]}`", f"{t:,}", *[f"{y[q == i].mean():.0%}" for i in range(4)], f"{np.median(z[y]):.0f}, {np.median(z[~y]):.0f}"])
table(["Game", "T", "best quarter", "second", "third", "worst quarter", "restarts: solved, unsolved"], rows)
say("Five copies all run to 150,000 (five times the work, the same time on five cores): solved by at least one, at 1e-12: " + ", ".join(
    f"`{T.GAMES[g]}` {1 - comb(int((~solved(g, 150000, 1e-12)).sum()), 5) / comb(len(P[g]), 5):.0%}" for g in names) + ".", "")

f = R / "t23-branch.csv.gz"
if f.exists():
    b = pd.read_csv(f)
    b["score"] = np.log10(np.maximum(np.minimum(b.answer, b["last"]), 1e-17))
    say("## P1: duel:seed=24, 65 prefixes branched into 10 each", "", "Share of the variance of solved-or-not at 150,000 that lies between prefixes (variance component; in brackets 5 to 95% over prefixes).", "")

    def between(y):
        """One-way analysis of variance; rows: prefixes, columns: branches"""
        k, n = y.shape
        msb, msw = n * y.mean(1).var(ddof=1), y.var(1, ddof=1).mean()
        return (msb - msw) / (msb + (n - 1) * msw) if msb + msw > 0 else np.nan

    rows = []
    for at in sorted(b["at"].unique()):
        row = [f"{at:,}"]
        for cut in CUTS:
            y = (b[b["at"] == at].pivot(index="copy", columns="branch", values="score") <= np.log10(cut)).to_numpy().astype(float)
            lo, hi = band(lambda i, y=y: between(y[i]), len(y), 2000)
            row += [f"**{between(y):.2f}** ({lo:.2f} to {hi:.2f})", f"{y.mean():.0%}", f"{(y.mean(1) == 0).sum()}, {((y.mean(1) > 0) & (y.mean(1) < 1)).sum()}, {(y.mean(1) == 1).sum()}"]
        rows.append(row)
    table(["Branched after", "Share at 1e-12", "solved", "prefixes with none, some, all solved", "Share at 1e-11", "solved", "none, some, all"], rows)

say("## What pruning would cost on ordinary games (topic 33's stored UCF runs, 194 games, four copies)", "")
u = pd.read_csv(R / "t33-ucf.csv.gz")
u = u[u.set == "main"]
rows = []
for budget in (1000, 5000, 20000, 31623, 50000):
    x = u[(u.budget >= budget) & (u.budget < budget + 6)].drop_duplicates(["game", "seed"])
    s = np.minimum(x.nash_conv, x.nash_conv_last) / x.range
    rows.append([f"{budget:,}", len(x), *[f"{(s <= c).mean():.1%}" for c in CUTS]])
table(["Iterations", "Runs", *[f"solved at {c:.0e}" for c in CUTS]], rows)
(R / "t23-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
