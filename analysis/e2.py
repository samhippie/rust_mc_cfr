"""E2's tables and plots: python analysis/e2.py [results folder]

Writes results/e2-tables.md and results/plots/e2*.png from the e2*.csv files there.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from curves import at_budget, budget_label, fmt, load, markdown, summary  # noqa: E402

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "results")
PLOTS = RESULTS / "plots"
PLOTS.mkdir(exist_ok=True)
out = []

# preset name -> (alpha, beta, gamma), beta "floor" for floored regrets, "-" for none
PRESETS = {
    "cfr": ("-", "-", "0"),
    "linear": ("1", "1", "1"),
    "dcfr": ("1.5", "0", "2"),
    "plus": ("-", "floor", "1"),
    "pcfr+": ("-", "floor", "2", True),
    "dcfr+": ("1.5", "floor", "4"),
}


def exponents(label):
    """A rule's label as (alpha, beta, gamma, predict), or None if it isn't a DCFR rule"""
    base, _, modifier = label.partition("/")
    predict = modifier == "predict"
    if base in PRESETS:
        a, b, g, *p = PRESETS[base]
        return a, b, g, predict or bool(p)
    if not base.startswith("dcfr:"):
        return None
    floor = base.endswith("+")
    _, a, b, g = base.rstrip("+").split(":")
    return a, "floor" if floor else b, g, predict


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def with_exponents(frame):
    parts = frame["rule"].map(exponents)
    frame = frame[parts.notna()].copy()
    parts = parts[parts.notna()]
    frame["alpha"], frame["beta"], frame["gamma"], frame["predict"] = zip(*parts)
    return frame


def main_effects(values, factors):
    """For each factor value: the mean over everything else of log10 NashConv, less the
    overall mean (negative is better)"""
    rows = []
    overall = values["log"].mean()
    for f in factors:
        for level, group in values.groupby(f, sort=False):
            rows.append({"factor": f, "value": level, "effect": group["log"].mean() - overall, "best": group["log"].min()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E2c
path = source("e2c-full.csv")
if path.exists():
    frame = with_exponents(load(path))
    steps = 5000
    values = at_budget(frame, steps, "steps")
    values = with_exponents(values)
    values["log"] = np.log10(values["value"].clip(lower=1e-17))
    out.append(
        "## E2c: DCFR's exponents with full passes\n\n"
        f"NashConv after {steps} iterations for every (alpha, beta, gamma) in the grid, with and without "
        "prediction. beta `floor` floors regrets at 0 (as CFR+), `-` never discounts negative regrets. "
        "Values below 1e-17 count as 1e-17.\n"
    )
    games = list(dict.fromkeys(values["game"]))
    rows = []
    for game in games:
        g = values[values["game"] == game].sort_values("log")
        ref = {r: g[g["rule"] == r]["value"].iloc[0] for r in ["cfr", "linear", "dcfr", "dcfr+", "pcfr+"] if (g["rule"] == r).any()}
        best = g.iloc[0]
        rank = {r: int((g["log"] < np.log10(max(v, 1e-17))).sum()) + 1 for r, v in ref.items()}
        rows.append({"game": game, "best": best["rule"], "its NashConv": fmt(best["value"]),
                     **{f"{r} (rank)": f"{fmt(v)} ({rank[r]})" for r, v in ref.items()}})
    table = pd.DataFrame(rows)
    out.append(f"Best of {values['rule'].nunique()} rules per game, and the named rules' NashConv and rank:\n\n" + markdown(table, list(table.columns)) + "\n")
    # main effects per game
    effects = []
    for game in games:
        e = main_effects(values[values["game"] == game], ["alpha", "beta", "gamma", "predict"])
        e["game"] = game
        effects.append(e)
    effects = pd.concat(effects)
    pivot = effects.pivot_table(index=["factor", "value"], columns="game", values="effect", sort=False).reset_index()
    for g in games:
        pivot[g] = pivot[g].map(lambda x: f"{x:+.2f}")
    out.append("Main effects: the mean of log10 NashConv at each setting, over the rest of the grid, less the game's overall mean (negative is better):\n\n" + markdown(pivot, list(pivot.columns)) + "\n")
    # how well a configuration's rank carries from game to game
    ranks = values.pivot_table(index="rule", columns="game", values="log").rank()
    corr = ranks.corr(method="spearman")
    corr_table = corr.map(lambda x: f"{x:.2f}").reset_index().rename(columns={"game": ""})
    out.append("Spearman correlation between games of the rules' ranks (does a good setting on one game stay good on another):\n\n" + markdown(corr_table, list(corr_table.columns)) + "\n")
    # heatmaps alpha x gamma per beta, without prediction, per game
    betas = ["floor", "0", "0.5", "1", "-"]
    fig, axes = plt.subplots(len(games), len(betas), figsize=(15, 2.4 * len(games)), squeeze=False)
    alphas = ["-", "0.5", "1", "1.5", "2", "3"]
    gammas = ["0", "1", "2", "4"]
    for i, game in enumerate(games):
        g = values[(values["game"] == game) & (~values["predict"])]
        lo, hi = g["log"].min(), g["log"].max()
        for j, beta in enumerate(betas):
            ax = axes[i][j]
            m = np.full((len(alphas), len(gammas)), np.nan)
            for r in g[g["beta"] == beta].itertuples():
                if r.alpha in alphas and r.gamma in gammas:
                    m[alphas.index(r.alpha), gammas.index(r.gamma)] = r.log
            im = ax.imshow(m, vmin=lo, vmax=hi, cmap="viridis_r", aspect="auto")
            ax.set_xticks(range(len(gammas)), gammas, fontsize=7)
            ax.set_yticks(range(len(alphas)), alphas, fontsize=7)
            if i == 0:
                ax.set_title(f"beta {beta}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{game}\nalpha", fontsize=8)
            if i == len(games) - 1:
                ax.set_xlabel("gamma", fontsize=8)
        fig.colorbar(im, ax=axes[i].tolist(), shrink=0.8, label="log10 NashConv")
    fig.savefig(PLOTS / "e2c-grid.png", dpi=100)
    plt.close(fig)

# ---------------------------------------------------------------- E2a
rung_paths = [source(f"e2a-rung{k}.csv") for k in (1, 2, 3)]
if all(p.exists() for p in rung_paths):
    budgets = [3e6, 3e7, 3e8]
    rungs = []
    for k, (p, b) in enumerate(zip(rung_paths, budgets), 1):
        f = load(p).drop_duplicates(subset=["game", "rule", "estimator", "batch", "seed", "touches"])
        v = at_budget(f, b)
        v["rung"] = k
        rungs.append(v)
    final = rungs[2]
    out.append(
        "## E2a: DCFR's exponents and the discount clock under sampling\n\n"
        "Successive halving per game and estimator: all 120 exponent settings on 4 clocks with 4 seeds at "
        "3e6 nodes; the best quarter with 8 seeds at 3e7; the best fifth of those with 30 seeds at 3e8. The "
        "named rules run at every rung. The table is the last rung: median NashConv [95% interval] and the "
        "ratio to plain MCCFR with the same estimator on the same seed.\n"
    )
    s = summary(final, lambda c: ("cfr", c["estimator"], "1"))
    for (game, est), group in s.groupby(["game", "estimator"], sort=False):
        # cfr never discounts, so its clock changes nothing: show it once
        group = group[(group["rule"] != "cfr") | (group["batch"].astype(str) == "1")]
        group = group.sort_values("median").copy()
        group["NashConv"] = group.apply(lambda r: f"{fmt(r['median'])} [{fmt(r['lo'], 2)}, {fmt(r['hi'], 2)}]", axis=1)
        group["ratio"] = group.apply(lambda r: "" if np.isnan(r.get("ratio", np.nan)) else f"{r['ratio']:.2f} [{r['ratio_lo']:.2f}, {r['ratio_hi']:.2f}]", axis=1)
        top = pd.concat([group.head(8), group[group["rule"].isin(["cfr", "linear", "dcfr", "plus"]) & ~group.index.isin(group.head(8).index)]])
        out.append(f"### {game}, {est}\n\n" + markdown(top, ["rule", "batch", "NashConv", "ratio"]) + "\n")
    # what survived: the share of each setting among survivors at each rung
    rows = []
    for k, v in enumerate(rungs, 1):
        v = with_exponents(v)
        configs = v.drop_duplicates(["game", "rule", "estimator", "batch"])
        for f in ["alpha", "beta", "gamma", "batch"]:
            for level, n in configs[f].value_counts().items():
                rows.append({"rung": k, "factor": f, "value": level, "n": n})
    counts = pd.DataFrame(rows).pivot_table(index=["factor", "value"], columns="rung", values="n", aggfunc="sum", fill_value=0).astype(int).reset_index()
    counts.columns = [str(c) if not isinstance(c, int) else f"rung {c}" for c in counts.columns]
    out.append("How many configurations with each setting reached each rung (all games and estimators):\n\n" + markdown(counts, list(counts.columns)) + "\n")
    # does the short budget predict the long one?
    rows = []
    for (game, est), g3 in rungs[2].groupby(["game", "estimator"]):
        m3 = g3.groupby(["rule", "batch"])["value"].median()
        for k in (0, 1):
            gk = rungs[k][(rungs[k]["game"] == game) & (rungs[k]["estimator"] == est)]
            mk = gk.groupby(["rule", "batch"])["value"].median()
            both = pd.concat([mk, m3], axis=1, join="inner")
            rows.append({"game": game, "estimator": est, "rung": k + 1, "configs": len(both),
                         "spearman with rung 3": f"{both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank()):.2f}"})
    t = pd.DataFrame(rows)
    out.append("Rank correlation between a rung's medians and the last rung's, over the configurations that reached the last rung:\n\n" + markdown(t, list(t.columns)) + "\n")

# ---------------------------------------------------------------- E2b
path = source("e2b-estimators.csv")
if path.exists():
    frame = load(path)
    values = at_budget(frame, 1e8)
    out.append(
        "## E2b: outcome sampling's epsilon and the baselines' learning rates\n\n"
        "Median NashConv over 10 seeds at 1e8 nodes. Rows are baselines (`learned:A` is a decaying "
        "average with weight A on the newest sample); columns are external sampling and outcome sampling "
        "at each epsilon.\n"
    )
    values["baseline"] = values["estimator"].map(lambda e: e.split("/", 1)[1] if "/" in e else "none")
    values["scheme"] = values["estimator"].map(lambda e: e.split("/", 1)[0])
    for (game, rule, batch), g in values.groupby(["game", "rule", "batch"], sort=False):
        m = g.groupby(["baseline", "scheme"])["value"].median().unstack()
        order = ["none", "learned:0.1", "learned:0.3", "learned:0.5", "learned:0.9", "mean", "predict"]
        m = m.reindex([o for o in order if o in m.index])
        cols = ["es"] + sorted([c for c in m.columns if c.startswith("os")], key=lambda c: float(c.split(":")[1]))
        m = m[cols]
        best = m.stack().idxmin()
        t = m.map(fmt).reset_index()
        out.append(f"### {game}, {rule} @ {batch} (best: {best[0]} with {best[1]}, {fmt(m.stack().min())})\n\n" + markdown(t, list(t.columns)) + "\n")

(RESULTS / "e2-tables.md").write_text("# E2 tables\n\nWritten by analysis/e2.py. Values are NashConv.\n\n" + "\n".join(out), encoding="utf-8")
print(f"wrote {RESULTS / 'e2-tables.md'}")
