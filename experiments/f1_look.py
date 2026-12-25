"""Follow-up F1, looked at after the verdicts were known: no lines, nothing here was planned. f1_tables.py puts `section()` at the end of its page

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f1_look.py        prints the section

Scorer and visits: the second count's (f1_recount.py).
  HOLES BY VISITS   error over that with exact play at all places whose median visits (as for the rare places) are under a mark, here not only 1 a pass but 10, 100 and 1,000 as well
  RISES             the last stage over the run's own best, the lowest mean of three neighbouring readings (as `ends high` in topic 55)
  ONE PLACE         the single place where exact play would gain most after pass 1,000
"""
import csv
import math

import numpy as np
import pandas as pd

import f1_recount as R

MARKS = (1, 10, 100, 1000)
KINDS = [(k, a) for k in ("table", "network") for a in "abc"]


def geo(x):
    return math.exp(np.mean(np.log(x)))


def section():
    seeds = [int(r["seed"]) for r in csv.DictReader(open(R.RESULTS / "t55-games.csv")) if r["dropped"] == ""]
    folder = dict(table="f1/parts", network="t55/parts")
    rows, places, course, put = [], [], [], []
    for s in seeds:
        g = R.Ends(s)
        right = np.fromfile(R.DATA / f"t55/exact/{s}.f64").reshape(g.n, R.A)
        put.append(g.error(right))
        for k, a in KINDS:
            q = R.kept(R.DATA / folder[k] / f"{s}-{a}", g.n)
            often = np.median([g.visits(q["net", r, t]) for r in (1, 2) for t in (800, 900, 1000)], 0)
            c = pd.read_csv(R.DATA / folder[k] / f"{s}-{a}.csv")
            for r in (1, 2):
                for t in range(100, 1001, 100):
                    x = q["net", r, t]
                    e = g.error(x)
                    rows.append(dict(kind=k, arm=a, game=s, seed=r, t=t, error=e, **{f"under_{m}": g.error(np.where((often < m)[:, None], right, x)) for m in MARKS}))
                y = c[c.seed == r].sort_values("t").level.to_numpy()
                last = np.mean([g.error(q["net", r, t]) for t in (960, 980, 1000)])
                course.append(dict(kind=k, arm=a, game=s, seed=r, over=last / min((y[i] + y[i + 1] + y[i + 2]) / 3 for i in range(len(y) - 2))))
                if k == "table":
                    x, gain = q["net", r, 1000], []
                    e = g.error(x)
                    for i in range(g.n):
                        z = x.copy()
                        z[i] = right[i]
                        gain.append(e - g.error(z))
                    i = int(np.argmax(gain))
                    places.append(dict(arm=a, game=s, seed=r, error=e, part=gain[i] / e, place=i, visits=g.visits(x)[i], own=x[i], exact=right[i], fold=[q["net", r, t][i, 0] for t in range(100, 1001, 100)], seen=[g.visits(q["net", r, t])[i] for t in range(100, 1001, 100)]))
    d, c = pd.DataFrame(rows), pd.DataFrame(course)
    d.to_csv(R.RESULTS / "f1-look.csv", index=False, float_format="%.10g")
    out = ["## Looked at afterwards (no lines, not planned)", "", "Written by `f1_look.py`, with the second count's scorer.", "", "### Error of b over a by pass", "", "*Exact:* with exact play at each arm's own rare places (under 1 visit a pass).", ""]
    r = {(k, col, t): geo(d[(d.kind == k) & (d.arm == "b") & (d.t == t)][col].to_numpy() / d[(d.kind == k) & (d.arm == "a") & (d.t == t)][col].to_numpy()) for k in ("table", "network") for col in ("error", "under_1") for t in range(100, 1001, 100)}
    line = lambda cells: "| " + " | ".join(map(str, cells)) + " |"          # noqa: E731
    out += [line(["Pass", *(f"{t:,}" for t in range(100, 1001, 100))]), "|" + "---|" * 11]
    out += [line([say, *(f"{r[k, col, t]:.2f}" for t in range(100, 1001, 100))]) for say, k, col in (("tables", "table", "error"), ("networks", "network", "error"), ("tables, exact", "table", "under_1"), ("networks, exact", "network", "under_1"))]
    out += ["", "### Holes at places that aren't so rare", "", "Error over that with exact play at all places under a mark of visits a pass, after pass 500 and after pass 1,000; and the runs of 20 whose last stage is over 1.5 times their own best. "
            f"*Exact play* is the exact update's (pull 0.1, no share). Its own error is {geo(put):.4f} ({min(put):.4f} to {max(put):.4f} by game), so put in at many places it makes the better tables worse, and factors under 1 say nothing about holes.", ""]
    out += [line(["Arm", *(f"under {m:,}: {t:,}" for m in MARKS for t in (500, 1000)), "Runs that end high", "Last stage over own best, mean and largest"]), "|" + "---|" * 11]
    for k, a in KINDS:
        x, y = d[(d.kind == k) & (d.arm == a)], c[(c.kind == k) & (c.arm == a)].over
        out.append(line([f"{k} {a}", *(f"{geo(x[x.t == t].error / x[x.t == t][f'under_{m}']):.2f}" for m in MARKS for t in (500, 1000)), int((y > 1.5).sum()), f"{geo(y):.2f}, {y.max():.2f}"]))
    high = c[(c.kind == "table") & (c.over > 1.5)]
    out += ["", "Table runs that end high: " + "; ".join(f"{a}: " + ", ".join(f"{x.game} seed {x.seed} ({x.over:.1f} times)" for x in y.itertuples()) for a, y in high.groupby("arm")) + ".", ""]
    p = pd.DataFrame(places)
    out += ["### The one place that costs a table most, after pass 1,000", "", line(["Arm", "Share of the error that exact play at this one place takes away: median and largest", "Runs with over a third", "Visits a pass there, in these runs"]), "|" + "---|" * 4]
    for a, x in p.groupby("arm"):
        z = x[x.part > 1 / 3]
        out.append(line([a, f"{100 * x.part.median():.0f}%, {100 * x.part.max():.0f}%", f"{len(z)} of {len(x)}", ", ".join(f"{v:.3g}" for v in sorted(z.visits))]))
    show = lambda v: " / ".join(f"{100 * u:.0f}%" for u in v)               # noqa: E731
    out += ["", "These runs one by one. Policies are fold / call / raise.", "", line(["Arm", "Game", "Seed", "Error", "Part", "Place", "The table there", "Exact play", "Its fold after passes 100, 200 ... 1,000", "Its visits then"]), "|" + "---|" * 10]
    for x in p[p.part > 1 / 3].itertuples():
        out.append(line([x.arm, x.game, x.seed, f"{x.error:.4f}", f"{100 * x.part:.0f}%", x.place, show(x.own), show(x.exact), ", ".join(f"{100 * v:.0f}" for v in x.fold) + " %", ", ".join(f"{v:.3g}" for v in x.seen)]))
    return out + [""]


if __name__ == "__main__":
    print("\n".join(section()))
