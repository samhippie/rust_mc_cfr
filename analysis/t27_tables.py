"""Topic 27's tables, from results/t27-*.csv(.gz) -> results/t27-tables.md

    python analysis/t27_tables.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
_spec = importlib.util.spec_from_file_location("t16_runs", ROOT / "experiments" / "t16_literature.py")
_t16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_t16)
A, B = _t16.halves()
MIXED = sorted(A + B)
FAMILY = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game").base_family
SHARES = pd.read_csv(RESULTS / "t27-shares.csv").set_index("game")
OUT = []
RNG = np.random.default_rng(27)


def say(*lines):
    OUT.extend(lines)


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), "")


def read(name):
    return pd.read_csv(RESULTS / f"t27-{name}")


def band(x, stat=np.mean, n=10000):
    """90% band over games"""
    x = np.asarray(x)
    q = np.quantile(stat(x[RNG.integers(len(x), size=(n, len(x)))], axis=1), [.05, .95])
    return tuple(q)


def factor(x):
    """The geometric mean of exp(-x), a gain, with its band"""
    lo, hi = band(-x)
    return f"{np.exp(-np.mean(x)):.2f} ({np.exp(lo):.2f} to {np.exp(hi):.2f})"


def geo(d, *keys):
    return np.log(d.nash_conv.clip(1e-15)).groupby([d[k] for k in keys]).mean()


# ---------------------------------------------------------------- P1

say("# Topic 27: sampling noise as a design tool", "", "## P1: the probe against the exact ratio at the strategy it holds", "")
h, long = read("hold.csv"), read("long.csv")
rows = []
for g, x in h.groupby("game", sort=False):
    c, x = x[x.seed == 0].iloc[0], x[x.seed > 0]
    r, late = x.probe_10000000 / x.exact, x.probe_late / x.exact
    rows.append([f"`{g}`", f"{c.exact / c.signal:,.0f}", f"{(x.exact / x.signal).median():,.0f}", f"{(x.probe_10000000 / x.signal).median():,.0f}",
                 f"**{r.median():.2f}** ({r.min():.2f} to {r.max():.2f})", f"{late.median():.2f}",
                 f"{(x.probe_10000000 / x.exact_none).median():.2f}", f"{x.rare_10.median():.0%}", f"{x.rare_1.median():.0%}"])
table(["Game", "Exact noise ratio at CFR-100's current strategy", "at the held strategy", "Probe, 10^7 samples", "Probe over exact (8 seeds)",
       "without the first 10^6", "Probe over exact without a baseline", "Exact variance in histories expected under 10 times", "under once"], rows)
say("Windows ten times longer, probe over exact (median of 8 seeds):", "")
table(["Game", "10^7", "3x10^7", "10^8", "only from 3x10^7 to 10^8"],
      [[f"`{g}`", *(f"{(x[c] / x.exact).median():.2f}" for c in ("probe_10000000", "probe_30000000", "probe_100000000", "probe_last"))]
       for g, x in long.groupby("game", sort=False)])

# ---------------------------------------------------------------- P2

say("## P2: the best exploration rates", "", "Gain: variance times nodes per traversal at 0.6 over the same at the best rates.", "")
r = read("rates.csv").set_index("game")
names = [("reach_perfect", "**own reach squared, perfect baseline**"), ("reach_none", "own reach squared, no baseline"),
         ("plain_perfect", "unweighted, perfect baseline"), ("plain_none", "unweighted, no baseline"),
         ("cur_perfect", "own reach squared, perfect baseline, at CFR's current strategy")]
for label, games in (("The 192 mixed games", MIXED), ("Half B", B), ("All 276", list(r.index))):
    x = r.loc[games]
    rows = []
    for k, name in names:
        g = x[f"{k}_gain"].dropna()
        ok = g[g >= 1.05].index
        share = np.log(x.loc[ok, f"{k}_single"]) / np.log(g[ok])
        rows.append([name, f"{g.median():.2f}", f"{g.quantile(.1):.2f} to {g.quantile(.9):.2f}", f"{(g >= 1.5).mean():.0%}", f"{x[f'{k}_floor10'].median():.2f}",
                     f"{x[f'{k}_single'].median():.2f} (rate {x[f'{k}_rate'].median():.2f})", f"{share.median():.0%} of {len(ok)}", f"{x[f'{k}_any'].median():.2f}"])
    say(f"{label}:", "")
    table(["Variance", "Median gain", "10 to 90%", "Games at 1.5 or more", "Rates of 0.1 or more", "Best single rate", "Its share of the gain (P2b), games", "Any distribution"], rows)
x = r.loc[MIXED]
m = x.moved_gain.dropna()
say(f"The average's best rates used at CFR's current strategy (192 games): median gain {m.median():.2f}, quarter of the games under {m.quantile(.25):.2f}, "
    f"worse than 0.6 on {(m < .999).mean():.0%}.", "",
    f"Largest difference between the three starts, in logs: {r[[c for c in r if c.endswith('spread')]].max().max():.0e}. "
    f"Largest relative gap to topic 08's totals at 0.6: {r.check.max():.0e}.", "")

# ---------------------------------------------------------------- P4

DRAWS = ["es+even", "es+even:each"]


def compare(d, floor, games):
    g = geo(d, "game", "estimator").unstack()
    x = SHARES.loc[games].join(np.exp(g)).assign(full=floor, family=FAMILY)
    x["d"] = (x.full / x.es).clip(upper=1)
    x["bare"] = np.sqrt(1 - x.reach_chance100)
    x["pred"] = np.sqrt(x.d ** 2 + (1 - x.reach_chance100) * (1 - x.d ** 2))
    return x


def p4(x, label):
    x = x[x.d <= .8]
    say(f"### {label}: {len(x)} games, `cfr`, 10^7 nodes", "")
    rows = []
    for e in DRAWS:
        y = np.log(x[e] / x.es)
        rows.append([f"`{e}`", factor(y), f"{np.exp(-y.median()):.2f}", f"{(y > 0).sum()}", f"{np.exp(y.max()):.2f}",
                     *(f"{spearmanr(-y, x[k]).statistic:+.2f}" for k in ("reach_chance", "plain_chance", "cur_chance", "reach_visits_median", "nodes"))])
    table(["Draws", "Gain over `es`, geometric mean (90%)", "Median", "Games worse than `es`", "Worst ratio", "Spearman of the gain with chance's share",
           "unweighted share", "share at the current strategy", "visits per chance node", "nodes"], rows)
    rows = []
    for e in DRAWS:
        y = np.log(x[e] / x.es)
        for k, name in (("pred", "with CFR's floor"), ("bare", "bare")):
            err = y - np.log(x[k])
            rows.append([f"`{e}`", name, f"{(err.abs() <= np.log(1.2)).mean():.0%}", f"{np.exp(err.median()):.2f}", f"{err.abs().mean():.2f}"])
        c = y - y.median()
        rows.append([f"`{e}`", f"one number for all ({np.exp(y.median()):.2f})", f"{(c.abs() <= np.log(1.2)).mean():.0%}", "1.00", f"{c.abs().mean():.2f}"])
    table(["Draws", "Prediction of the ratio", "Within 1.2x (P4b)", "Median measured over predicted", "Mean error, logs"], rows)
    rows = []
    for f, y in x.groupby("family"):
        rows.append([f, len(y), f"{y.reach_chance.median():.2f}", f"{y.reach_visits_median.median():,.0f}", f"{y.pred.median():.2f}", *(f"{(y[e] / y.es).median():.2f}" for e in DRAWS)])
    table(["Family", "Games", "Chance's share", "Visits per chance node", "Predicted ratio", *(f"`{e}`" for e in DRAWS)], rows)
    both = np.log(x["es+even:each"] / x["es+even"])
    say(f"`+even:each` over `+even`: gain {factor(both)}, ahead on {(both < 0).sum()} of {len(x)}. Full CFR's NashConv over `es`'s: "
        f"median {x.d.median():.3f}, largest {x.d.max():.2f}.", "")


say("## P4: evenly spread chance draws", "")
d = pd.concat([read("paper.csv.gz"), read("each-paper.csv.gz")])
rows = []
for g, x in d.groupby("game"):
    p = x.pivot(index="seed", columns="estimator", values="nash_conv")
    for e in DRAWS:
        q = p[["es", e]].to_numpy()
        i = RNG.integers(len(q), size=(4000, len(q)))
        lo, hi = np.quantile(1 - q[i, 1].mean(1) / q[i, 0].mean(1), [.05, .95])
        rows.append([f"`{g}`", f"`{e}`", f"{q[:, 0].mean() / 2:.5f}", f"{q[:, 1].mean() / 2:.5f}", f"**{1 - q[:, 1].mean() / q[:, 0].mean():.1%}** ({lo:.1%} to {hi:.1%})"])
say("The paper's games and budgets, 200 seeds (exploitability; the paper has 27.6% and 24.6%):", "")
table(["Game", "Draws", "Exploitability, `es`", "with even draws", "Lower by (90%)"], rows)
d = pd.concat([read("dice.csv.gz"), read("each-dice.csv.gz")])
g = np.exp(geo(d, "budget", "estimator").unstack())
say("The paper's liar's dice (1x6), 32 seeds, NashConv (geometric mean):", "")
table(["Nodes", "`es`", *(f"`{e}` over `es`" for e in DRAWS)], [[f"{b:,}", f"{y.es:.3f}", *(f"{y[e] / y.es:.2f}" for e in DRAWS)] for b, y in g.iterrows()])

games = SHARES.loc[B][lambda s: s.reach_chance > 1e-9].index
hb = pd.concat([read("halfb.csv.gz"), read("each-halfb.csv.gz")])
p4(compare(hb, read("full.csv.gz").set_index("game").nash_conv, games), "Half B")
ha = read("halfa.csv.gz")
gamesa = SHARES.loc[A][lambda s: s.reach_chance > 1e-9].index
p4(compare(ha[ha.estimator != "full"], ha[ha.estimator == "full"].set_index("game").nash_conv, gamesa), "Half A (T3b)")

say("### T1, T3a: the squared error of the mean regrets over 10^5 traversals with uniform play held, over its exact value", "")
f = read("fixed.csv")
rows = []
for e in DRAWS:
    off = f[e] / f.es / (1 - f.chance100)
    rows.append([f"`{e}`", f"{(f[e] / f.es).median():.3f}", f"{(1 - f.chance100).median():.3f}", f"**{off.median():.2f}**", *(f"{off.quantile(q):.2f}" for q in (.1, .9, 1))])
table(["Draws", "Error over `es`'s, median", "Exact 1 - c, median", "Measured over exact, median", "10%", "90%", "largest"], rows)
off = f.es / f.exact
say(f"`es` itself over the exact variance: median {off.median():.2f} ({off.min():.2f} to {off.max():.2f}, 16 seeds).", "")

say("### T4: the same at the strategy held after 10^5 traversals, with longer windows (median of 8 seeds)", "")
table(["Game", "Draws", "10^5", "10^6", "10^7"], [[f"`{g}`", f"`{e}`", *(f"{v:.1e}" for v in x.filter(like="error_").median())]
                                                 for (g, e), x in read("lasting.csv").groupby(["game", "estimator"])])

say("### T2: larger batches, half B, 16 seeds", "")
b = pd.concat([read("batch.csv.gz"), read("each-batch.csv.gz")])
b["batch"] = b.batch.astype(str)
rows = []
for size in ("1", "30", "300"):
    if size == "1":
        x = compare(hb, read("full.csv.gz").set_index("game").nash_conv, games)
    else:
        y = b[b.batch == size]
        x = compare(y[y.estimator != "full"], y[y.estimator == "full"].set_index("game").nash_conv, games)
    x = x[x.d <= .8]
    for e in DRAWS:
        y = np.log(x[e] / x.es)
        err = y - np.log(x.pred)
        rows.append([size, f"`{e}`", len(x), factor(y), f"{np.exp(y.max()):.2f}", f"{np.exp(err.median()):.2f}", f"{(err.abs() <= np.log(1.2)).mean():.0%}", f"{x.d.median():.2f}"])
table(["Batch", "Draws", "Games", "Gain (90%)", "Worst ratio", "Median measured over predicted", "Within 1.2x", "Full CFR over `es`, median"], rows)

say("### P4c: the lab's sampled rule, `dcfr:2:0.5:1` with `os:0.6/predict`, batches of 1,000, 16 seeds", "")
rows = []
for label, d in (("Half B", pd.concat([read("own.csv.gz"), read("each-own.csv.gz")])), ("Half A", read("owna.csv.gz"))):
    g = geo(d, "game", "estimator").unstack()
    for e in ("os:0.6+even/predict", "os:0.6+even:each/predict"):
        y = g[e] - g["os:0.6/predict"]
        by = y.groupby(FAMILY.reindex(y.index)).median()
        rows.append([label, f"`{e}`", len(y), factor(y), f"{np.exp(-y.median()):.2f}", (y > 0).sum(), f"{np.exp(y.max()):.2f}",
                     ", ".join(f"{k} {np.exp(-v):.2f}" for k, v in by.items())])
table(["Games", "Draws", "Number", "Gain (90%)", "Median", "Worse", "Worst ratio", "Median gain by family"], rows)

(RESULTS / "t27-tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8", newline="\n")
print("wrote results/t27-tables.md")
