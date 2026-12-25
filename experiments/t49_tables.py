"""Topic 49: the tables of the real run, by groups, from t49_easing.py's parts

    python experiments/t49_tables.py used       the same analysis on the used draws 1 to 12 (six stages: 1 to 6), printed only
    python experiments/t49_tables.py fresh      draws 231 to 310 -> results/t49-easing.csv.gz, t49-tables.md (needs results/t49-traits.csv for the last section)

Lines: research_topics_5/49-easing-off-noise-and-length.md in claude-scratch, with amendments 1 to 22; the readings below are the coordinator's, fixed before the runs.

THE WORDS. A CELL is a length, a noise level and a base. A RUN is one draw and seed in a cell. SCORE: the median of the averaged policy's NashConv after 20, 40, 60, 80
and 100 passes of the second part. EFFECT: the score of a branch over that of `keep` in the same run; everything is averaged as logarithms, so means are geometric.
GAUGE of a run: NashConv of the last policy over that of the averaged one in `keep`, geometric mean of the five readings. A run's GROUP comes from the gauge of the draw's
other seed in the same cell: at most 1.5 pull-bound, at least 2 luck-bound, else neither. (Used draws at six stages have one seed: there it comes from the other
noise level, as in the calibration.) A draw's value in a group is the mean over its runs in that group. BAND: 5% to 95% of 10,000 redrawings of the draws, fixed seed.
"""
import math
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t49_easing as T

RESULTS = T.Path(__file__).resolve().parent.parent / "results"
OTHERS = list(T.BRANCHES[1:])
K = 100
GROUPS = ("pull-bound", "luck-bound", "neither")


def load(fresh):
    if fresh:
        return T.read(T.real_jobs())
    d = pd.concat([T.read(T.explore_jobs()), T.read(T.six_jobs(range(1, 7)))])
    return d.drop_duplicates(["base", "stages", "batch", "draw", "seed", "what", "branch", "pass", "policy"])


def runs(d):
    """A row a run: the gauge, ln(effect) of each branch by the averaged policy and by the last (`last pull`, ...), `keep`'s score, the group"""
    key = ["base", "stages", "batch", "draw", "seed"]
    x = d[d.what == "second"].set_index([*key, "branch", "policy", "pass"]).value.unstack("pass")
    assert x.xs("avg", level="policy").min().min() > 1e-12                  # the averaged policies are far from rounding
    x = x.clip(lower=1e-17)                                                 # some last policies are exact: t29_rungs' floor for logarithms
    assert x.shape[1] == 5 and x.notna().all().all()
    score = np.log(x.median(axis=1)).unstack(["policy", "branch"])
    out = pd.DataFrame({b: score["avg", b] - score["avg", "keep"] for b in OTHERS} | {f"last {b}": score["last", b] - score["last", "keep"] for b in OTHERS})
    out["score"] = score["avg", "keep"]
    k = np.log(x).mean(axis=1).unstack("policy").xs("keep", level="branch")
    out["gauge"] = k["last"] - k["avg"]
    out = out.reset_index()
    at = {tuple(r[:5]): r[5] for r in out[[*key, "gauge"]].itertuples(index=False)}

    def other(r):
        g = at.get((r.base, r.stages, r.batch, r.draw, 3 - r.seed))
        if g is None and r.stages == 6 and r.draw in T.USED and r.batch:
            g = at.get((r.base, 6, {K: 16 * K, 16 * K: K}[r.batch], r.draw, r.seed))
        return np.nan if g is None else math.exp(g)
    out["other"] = [other(r) for r in out.itertuples()]
    out["group"] = np.select([out.batch == 0, out.other <= 1.5, out.other >= 2, out.other.notna()], ["exact", *GROUPS], "?")
    assert (out.group != "?").all()
    return out


def cell(r, base, stages, batch, group=None):
    """A row a draw: the mean over its runs in the cell (and group)"""
    x = r[(r.base == base) & (r.stages == stages) & (r.batch == batch)]
    if group:
        x = x[x.group == group]
    return x.groupby("draw")[[*OTHERS, *(f"last {b}" for b in OTHERS), "gauge", "score"]].mean()


def band(x):
    m, low, high, sd = T.by_draw(x)
    return dict(value=math.exp(m), low=math.exp(low), high=math.exp(high), sd=sd, n=len(x), ln=m)


def text(b, bold=False):
    if b is None:
        return "–"
    v = f"{b['value']:.2f}"
    return f"{f'**{v}**' if bold else v} ({b['low']:.2f} to {b['high']:.2f})"


def judge(b, holds, against, up, no=1.0):
    """(verdict by line and band, by the line alone). `up`: it holds from `holds` upward. NO: what the band must exclude for `against`"""
    line = "holds" if (b["value"] >= holds if up else b["value"] <= holds) else "against" if (b["value"] <= against if up else b["value"] >= against) else "between"
    out = lambda v: not b["low"] <= v <= b["high"]                              # noqa: E731
    return (line if line != "between" and out(1.0 if line == "holds" else no) else "undecided"), line


def pair(x, y):
    """The first effect over the second, paired by draw"""
    both = x.index.intersection(y.index)
    return band((x.loc[both] - y.loc[both]).values) if len(both) > 1 else None


def shares(x):
    """P4: the parts of ln(pull+share), and the band on ln(pull) - ln(share)"""
    m = x[["pull", "share", "pull+share"]].mean()
    return m["pull"] / m["pull+share"], m["share"] / m["pull+share"], band((x["pull"] - x["share"]).values)


def p4(x):
    a, b, diff = shares(x)
    line = "holds" if max(a, b) >= .75 and min(a, b) <= .25 else "against" if min(a, b) >= .4 else "between"
    return a, b, diff, (line if line != "between" and not diff["low"] <= 1 <= diff["high"] else "undecided"), line


def numbers(r):
    """Every number that has a line: {name: (band, verdict, line alone)}; P4 has its shares instead"""
    out, both = {}, lambda a, b: a if a == b and a in ("holds", "against") else "undecided"       # noqa: E731
    two, exact = cell(r, "B", 2, K), cell(r, "B", 2, 0)
    six = {k: cell(r, "B", 6, k) for k in (K, 16 * K)}
    b = band(two["pull+share"])
    out["old P1"] = b, *judge(b, 1.5, 1.1, True)
    b = pair(two["pull+share"], exact["pull+share"])
    out["old P2"] = b, *judge(b, 1.5, 1.1, True, 1.5)
    c = {k: pair(two["pull+share"], six[k]["pull+share"]) for k in six}
    v = {k: judge(c[k], 1.5, 1.1, True, 1.5) for k in six}
    out["old P3"] = c, both(v[K][0], v[16 * K][0]), both(v[K][1], v[16 * K][1])
    out["old P4"] = p4(two)
    luck, pull = cell(r, "B", 2, K, "luck-bound"), cell(r, "B", 2, K, "pull-bound")
    b = band(luck["pull+share"])
    out["P1a"] = b, *judge(b, 1.25, 1.1, True)
    b = band(pull["pull+share"])
    out["P1b"] = b, *judge(b, .67, .9, False)
    b = pair(luck["pull+share"], exact["pull+share"])
    out["P2"] = b, *judge(b, 1.5, 1.1, True, 1.5)
    c = {k: pair(luck["pull+share"], cell(r, "B", 6, k, "luck-bound")["pull+share"]) for k in six}
    v = {k: judge(c[k], 1.25, 1.1, True, 1.25) for k in six}
    out["P3"] = c, both(v[K][0], v[16 * K][0]), both(v[K][1], v[16 * K][1])
    out["P4"] = p4(luck)
    b = band(luck["pull+step"])
    out["P5"] = b, *judge(b, 1.05, 1.15, False)
    return out


LINES = {"old P1": ("Two stages, 100 traversals, `pull+share`", "at least 1.5", "at most 1.1"),
         "old P2": ("The same over the effect with exact values", "at least 1.5", "at most 1.1"),
         "old P3": ("The same over the effect at six stages, 100 and 1,600", "at least 1.5 in both", "at most 1.1 in both"),
         "old P4": ("`pull` alone and `share` alone, parts of ln(`pull+share`)", "one at least 0.75, the other at most 0.25", "both at least 0.4"),
         "P1a": ("Luck-bound, two stages, 100: `pull+share`", "at least 1.25", "at most 1.1"), "P1b": ("Pull-bound, the same", "at most 0.67", "at least 0.9"),
         "P2": ("Luck-bound: the effect at 100 over the one with exact values", "at least 1.5", "at most 1.1"),
         "P3": ("Luck-bound at both lengths: two stages over six, 100 and 1,600", "at least 1.25 in both", "at most 1.1 in both"),
         "P4": ("Luck-bound: `pull` and `share`, parts of ln(`pull+share`)", "one at least 0.75, the other at most 0.25", "both at least 0.4"),
         "P5": ("Luck-bound: `pull+step`", "at most 1.05", "at least 1.15")}


def value(name, x):
    if x is None:
        return "–"
    if name.endswith("P4"):
        return f"{x[0]:.2f} and {x[1]:.2f}; `pull` over `share` {text(x[2])}; {x[2]['n']} draws"
    if name.endswith("P3"):
        return "; ".join(f"{k:,}: {text(b)}, {b['n']} draws" if b else f"{k:,}: –" for k, b in x[0].items())
    return f"{text(x[0])}, {x[0]['n']} draws"


def lines(names, now, before):
    out = ["| | What | Holds | Against | Fresh draws | Verdict | By the line alone | Used draws |", "|" + "---|" * 8]
    for n in names:
        v = now[n][-2:]
        if n.startswith("old") and n != "old P1" and now["old P1"][1] != "holds":
            v = (f"none, as P1 doesn't hold (by line and band: {v[0]})", v[1])     # the plan's table "Then", and amendment 11
        out.append(f"| **{n[-3:].strip() if n.startswith('old') else n}** | {LINES[n][0]} | {LINES[n][1]} | {LINES[n][2]} | {value(n, now[n])} | **{v[0]}** | {v[1]} | {value(n, before.get(n))} |")
    return out


def counts(r, base, stages, batch):
    x = r[(r.base == base) & (r.stages == stages) & (r.batch == batch)]
    y = x.groupby("draw").group.agg(set)
    n = {g: ((x.group == g).sum(), sum(g in s for s in y)) for g in GROUPS}
    both = {g: sum(s == {g} for s in y) for g in GROUPS}
    return n, both, sum(len(s) > 1 for s in y), sum({"pull-bound", "luck-bound"} <= s for s in y)


def cells(r):
    return [c for c in [("B", 2, K), ("B", 2, 1000), ("B", 2, 10_000), ("B", 6, K), ("B", 6, 16 * K), ("A", 2, K), ("A", 2, 1000), ("A", 2, 10_000)]
            if ((r.base == c[0]) & (r.stages == c[1]) & (r.batch == c[2])).any()]


def tables(r, d):
    name = lambda c: f"{c[0]}, {'two' if c[1] == 2 else 'six'} stages, {f'{c[2]:,}' if c[2] else 'exact'}"      # noqa: E731
    out = ["## Which games are in which group", "", "A run is sorted by the draw's other seed. \"Both runs\": draws with both runs in the group.", "",
           "| Cell | Luck-bound: runs, draws, both runs | Pull-bound: runs, draws, both runs | Neither: runs, draws | Draws with runs in different groups | of these pull- and luck-bound | Gauge: quarter, median, three quarters of the runs |", "|" + "---|" * 7]
    for c in cells(r):
        n, both, apart, far = counts(r, *c)
        g = np.exp(r[(r.base == c[0]) & (r.stages == c[1]) & (r.batch == c[2])].gauge.quantile([.25, .5, .75]))
        out.append(f"| {name(c)} | {n['luck-bound'][0]}, {n['luck-bound'][1]}, {both['luck-bound']} | {n['pull-bound'][0]}, {n['pull-bound'][1]}, {both['pull-bound']} | {n['neither'][0]}, {n['neither'][1]} | {apart} | {far} | "
                   + ", ".join(f"{v:.2f}" for v in g) + " |")
    for which, title in (("", "Effects by group, averaged policy"), ("last ", "Effects by group, last policy")):
        out += ["", f"## {title}", "", "Branch over `keep`, geometric mean over the draws (90% band). Below 1 easing helps. Spread: standard deviation between draws of ln(effect of `pull+share`).", "",
                "| Cell | Group | Draws | `pull` | `share` | `pull+share` | `pull+step` | Spread |", "|" + "---|" * 8]
        for c in [*cells(r), ("B", 2, 0), ("B", 6, 0), ("A", 2, 0)]:
            for g in ("luck-bound", "pull-bound", None) if c[2] else (None,):
                x = cell(r, *c, g)
                if len(x) > 1:                                              # a group of one draw has no band
                    out.append(f"| {name(c)} | {g or 'all'} | {len(x)} | " + " | ".join(text(band(x[which + b]), b == "pull+share") for b in OTHERS) + f" | {x[which + 'pull+share'].std():.2f} |")
        if which:
            low = d[(d.what == "second") & (d.policy == "last") & (d.value < 1e-15)]
            out += ["", f"{len(low)} readings of last policies are below 1e-15 (draws {', '.join(map(str, sorted(low.draw.unique()))) or 'none'}), which is rounding; those below 1e-17 count as 1e-17. They only matter in this table."]
    luck = cell(r, "B", 2, K, "luck-bound").index
    out += ["", "Exact values for the draws that are luck-bound at 100 traversals, two stages, base B (P2's pairs): "
            + ", ".join(f"`{b}` {text(band(cell(r, 'B', 2, 0).loc[luck, b]))}" for b in OTHERS) + "."]
    out += ["", "## How large the errors are, and the gap between the two actions", "",
            "NashConv of `keep` over the payoff range (score, geometric mean). Gap: the difference between the two actions' values, payoffs times 2 / range, both playing the final average of `keep`, weighted by how often a place is reached; mean over the draws, all stages and stage by stage.", "",
            "| Cell | NashConv: all | Luck-bound | Pull-bound | Gap: all stages | Stage by stage |", "|" + "---|" * 6]
    for c in [*cells(r), ("B", 2, 0), ("B", 6, 0), ("A", 2, 0)]:
        g = d[(d.base == c[0]) & (d.stages == c[1]) & (d.batch == c[2]) & (d.what == "gap")].groupby("pass").value.mean()
        s = [cell(r, *c, k).score if k is None or c[2] else [] for k in (None, "luck-bound", "pull-bound")]
        out.append(f"| {name(c)} | " + " | ".join(f"{math.exp(np.mean(v)):.5f}" if len(v) else "–" for v in s) + f" | {g[0]:.3f} | " + ", ".join(f"{v:.3f}" for v in g[1:]) + " |")
    return out


def main():
    used = runs(load(False))
    before = numbers(used)
    if sys.argv[1:] == ["used"]:
        print("\n".join(lines(LINES, before, before) + [""] + tables(used, load(False))))
        x = used[(used.base == "B") & (used.stages == 6) & (used.batch > 0)].sort_values(["batch", "draw"])
        print(x.assign(gauge=np.exp(x.gauge), effect=np.exp(x["pull+share"]))[["batch", "draw", "gauge", "other", "group", "effect"]].round(2).to_string(index=False))
        return
    assert sys.argv[1:] == ["fresh"], __doc__
    d = load(True)
    assert d.draw.min() == 231 and d.draw.max() == 310
    r = runs(d)
    now = numbers(r)
    every = pd.concat([load(False), d])[["base", "stages", "batch", "draw", "seed", "what", "branch", "pass", "policy", "value"]]
    every = every.sort_values(["draw", "base", "stages", "batch", "seed"], kind="stable")
    every.to_csv(RESULTS / "t49-easing.csv.gz", index=False, float_format="%.9g", compression=dict(method="gzip", mtime=0))
    out = ["# Topic 49: easing off at the end of training, in tables", "",
           "Made by `python experiments/t49_tables.py fresh`; the words are explained at the top of that script, the plan is topic 49 in claude-scratch. Fresh games: draws 231 to 310 of topic 44's chain games. Used games: draws 1 to 12, at six stages 1 to 6.", "",
           "Each number is an effect: NashConv of an eased branch over that of `keep`. Above 1 easing hurts. In brackets the 90% band over the draws.", "",
           "## The old lines, over all 80 games", ""]
    out += lines([n for n in LINES if n.startswith("old")], now, before)
    out += ["", "By the plan P2 to P4 get no verdict unless P1 holds."]
    out += ["", "## The new lines, by group", "", "Luck-bound: averaging gains much (gauge at least 2). Pull-bound: averaging gains nothing (at most 1.5).", ""]
    out += lines([n for n in LINES if not n.startswith("old")], now, before)
    out += ["", "## Everything else: no verdicts", "", *tables(r, d)]
    if (RESULTS / "t49-traits.csv").exists():
        import t49_traits
        out += ["", *t49_traits.tables(r, used)]
    (RESULTS / "t49-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    T.idle()
    main()
