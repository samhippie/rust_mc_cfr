"""Topic 24's tables from results/t24-*.csv.gz -> results/t24-tables.md"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
OUT = []
EPS = [10.0**-k for k in range(1, 9)]


def say(*lines):
    OUT.extend(lines)


def read(name):
    f = R / f"t24-{name}.csv.gz"
    return pd.read_csv(f) if f.exists() else None


def near(d, e):
    return d[np.isclose(d.eps, e, rtol=1e-6)]


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), "")


def mid(v):
    """median of the logs, and the spread over copies when it is above 0.1"""
    v = np.log10(np.maximum(np.abs(np.asarray(v, float)), 1e-30))
    s = f"{np.median(v):.1f}"
    return s + (f" ({v.min():.1f}…{v.max():.1f})" if v.max() - v.min() > 0.1 else "")


def dial():
    d = read("dial")
    d = d[d.steps == 5000]
    for col, what in (("nash_conv", "average"), ("nash_conv_last", "last iterate")):
        say(f"## The dial: log10 NashConv of the {what} at 5,000, median of five copies (spread if over 0.1)", "")
        table(["dial", "rule", *(f"{e:g}" for e in EPS)],
              [[b, r, *(mid(near(d[(d.base == b) & (d.rule == r)], e)[col]) for e in EPS)] for b in d.base.unique() for r in ("full", "UCF")])
    say("## U1: UCF's median over PDCFR+'s", "")
    med = d.assign(eps=d.eps.map("{:g}".format)).groupby(["base", "rule", "eps"]).nash_conv.median()
    table(["dial", *(f"{e:g}" for e in EPS)], [[b, *(f"{med[b, 'UCF', f'{e:g}'] / med[b, 'full', f'{e:g}']:.2g}" for e in EPS)] for b in d.base.unique()])


def exact():
    d = read("exact")
    if d is None:
        return
    lab = read("dial")
    lab = lab[(lab.steps == 5000) & (lab.rule == "full")]
    d["key"] = d.eps.map("{:g}".format)
    say("## P1: the run's NashConv over that of the exact-hint run's strategy in the same game (median, spread)", "")
    rows, share = [], []
    for (b, e), g in d.groupby(["base", "eps"], sort=False):
        out = [b, f"{e:g}"]
        run = {w: g[(g.what == "run") & (g.which == w)].set_index("seed").nash for w in ("avg", "last")}
        l = near(lab[lab.base == b], e).set_index("seed").nash_conv
        out.append(f"{np.median(run['avg'] / l):.3f}")
        out.append(f"{run['avg'].median() / e:.3g}")
        for fill in ("uniform", "own"):
            for w in ("avg", "last"):
                x = g[(g.what == f"exact strategy, {fill}") & (g.which == w)].set_index("seed").nash
                q = run[w] / x
                out.append(f"{q.median():.3g} ({q.min():.2g}…{q.max():.2g})")
        rows.append(out)
        s = g[(g.what == "run") & (g.which == "avg")]
        wrong, right = s.gain1_wrong + s.gain2_wrong, s.gain1_right + s.gain2_right
        parts = s[["gain1_right", "gain1_wrong", "gain2_right", "gain2_wrong", "nash"]].abs().sum(axis=1)
        assert ((wrong + right - s.nash).abs() <= 1e-6 * parts).all()  # the solver prints 7 digits
        x = g[(g.what == "exact strategy, uniform") & (g.which == "avg")]
        cells = lambda v: f"{v.median() / e:.3g} ({v.min() / e:.3g}…{v.max() / e:.3g})"  # noqa: E731
        w = wrong / s.nash
        share.append([b, f"{e:g}", cells(s.nash), cells(wrong), cells(right), f"{w.median():.0%} ({w.min():.0%}…{w.max():.0%})",
                      *(f"{v.median() / e:.3g}" for v in (s.gain1_wrong, s.gain1_right, s.gain2_wrong, s.gain2_right)),
                      f"{((x.gain1_wrong + x.gain2_wrong) / x.nash).median():.0%}"])
    table(["dial", "ε", "my solver over the lab", "NashConv/ε", "average, uniform fill (judged)", "last, uniform fill", "average, own fill", "last, own fill"], rows)
    say("## P2: NashConv of the average split by history, everything divided by ε (median and range over five copies)", "")
    table(["dial", "ε", "NashConv/ε", "from wrong hints", "from right hints", "wrong-hint share", "P1 wrong", "P1 right", "P2 wrong", "P2 right",
           "wrong-hint share of the exact run's strategy"], share)


def bases():
    d = read("bases")
    if d is None:
        return
    d = d[d.steps == 5000]
    say("## P4: where NashConv starts to fall", "")
    rows = []

    def crossing(m, level):
        """The last eps, coming down the grid, at which the curve falls through LEVEL (log-log interpolation)"""
        x, y = np.log10(EPS), np.log10(m / level)
        k = max(i for i in range(7) if y[i] > 0 >= y[i + 1])
        return 10 ** (x[k] + (x[k + 1] - x[k]) * y[k] / (y[k] - y[k + 1]))

    for b, g in d.groupby("base", sort=False):
        m = np.array([near(g, e).nash_conv.median() for e in EPS])
        stall, c = m[1], m[6] / EPS[6]
        at, top = crossing(m, stall / 2), crossing(m, m[1:].max() / 2)
        rows.append([b, *(mid(near(g, e).nash_conv) for e in EPS), f"{c:.3g}", f"{stall / c:.2g}", f"{at:.2g}", f"{at / (stall / c):.2g}", f"{top:.2g}", f"{top / (stall / c):.2g}"])
    table(["base", *(f"{e:g}" for e in EPS), "c = NashConv/ε at 1e-7", "predicted ε", "measured ε (half the level at 1e-2)", "ratio (judged)",
           "post hoc: half the highest level from 1e-2 down", "ratio"], rows)


def ladders():
    d = read("ladders")
    if d is None:
        return
    say("## P5: the first level where one player's largest local value of information is zero, against where the difficulty ends", "")
    rows = []
    for name, g in d.groupby("instance", sort=False):
        g = g.sort_values("level")
        first = lambda ok: int(g.level[ok].min()) if ok.any() else None  # noqa: E731
        ends, zero = first(g.degenerate), first(g[["p1_last", "p2_last"]].min(axis=1) < 1e-6)
        solved = first(g.pdcfr_best < 1e-12)
        rows.append([name, ends, zero, "yes" if ends == zero else f"no ({zero - ends:+d})", solved, f"{(g.evpi_rw - g.evpi_rw_last).abs().max():.2g}",
                     *(f"{a:.2g} / {b:.2g}" for a, b in zip(g.p1_last.clip(lower=0), g.p2_last.clip(lower=0)))])
    table(["ladder", "difficulty ends (plain CFR at 1e-12)", "value of information zero for one player", "same", "PDCFR+ at 1e-12 by 5,000 from level", "largest gap to the stored mean",
           *(f"level {k}: P1 / P2" for k in range(5))], rows)


def long():
    d = read("long")
    if d is None:
        return
    say("## P3: iterations until the average is a tenth of its value at 5,000", "")
    rows = []
    for (b, e), g in d.groupby(["base", "eps"], sort=False):
        t = []
        for _, r in g.groupby("seed"):
            ok = r[(r.steps > 5000) & (r.nash_conv <= 0.1 * r.level)]
            t.append(ok.steps.min() if len(ok) else np.inf)
        last = [r.sort_values("steps").nash_conv.iloc[-1] / r.level.iloc[0] for _, r in g.groupby("seed")]
        rows.append([b, f"{e:g}", *(f"{x:,.0f}" if np.isfinite(x) else ">500,000" for x in [np.median(t), min(t), max(t)]), f"{np.median(last):.2g}"])
    table(["dial", "ε", "median", "fastest", "slowest", "last reading over the value at 5,000"], rows)


for f in (dial, exact, long, bases, ladders):
    f()
text = "\n".join(OUT)
(R / "t24-tables.md").write_text("# Topic 24: tables (analysis/t24_tables.py)\n\n" + text, encoding="utf-8", newline="\n")
print(text)
