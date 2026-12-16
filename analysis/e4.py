"""E4's tables: the corpus, which configuration wins where, and the targets for Phase 6.

    python analysis/e4.py      (the analysis venv: pandas, matplotlib)

Reads results/e4-corpus.csv, e4-full.csv and e4-sampled.csv (or their .gz). Writes
results/e4-tables.md, results/e4-targets.csv (one row per game and configuration: the
median NashConv over seeds at 1e6, 1e7 and 1e8 nodes, relative to the game's payoff range,
and the median log-log slope) and results/plots/e4-*.png.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from curves import CONFIG, at_budget, load, markdown  # noqa: E402

RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
PLOTS.mkdir(exist_ok=True)
STEPS = 5000
BUDGETS = [1e6, 1e7, 1e8]
FLOOR = 1e-15  # relative NashConv below this counts as solved


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def config_label(rule, est, batch):
    return f"{rule} {est}" + ("" if str(batch) == "1" else f" @{batch}")


def ratio(x):
    return f"{x:.2f}" if x >= 0.1 else f"{x:.1g}"


def slopes(frame, start=1e6):
    rows = []
    for key, run in frame[frame["touches"] >= start].groupby(CONFIG + ["seed"], sort=False):
        if len(run) < 3:
            continue
        x = np.log(run["touches"].to_numpy(float))
        y = np.log(np.maximum(run["nc"].to_numpy(float), 1e-300))
        rows.append(dict(zip(CONFIG + ["seed"], key), slope=np.polyfit(x, y, 1)[0]))
    return pd.DataFrame(rows)


corpus = pd.read_csv(RESULTS / "e4-corpus.csv")
corpus["range"] = corpus["payoff_max"] - corpus["payoff_min"]
rng = corpus.set_index("game")["range"]
family = corpus.set_index("game")["family"]

out = ["# E4 tables\n", "Written by analysis/e4.py. NashConv is divided by the game's payoff range "
       f"(max less min payoff), so games compare; below {FLOOR:g} counts as solved.\n"]

sizes = corpus.groupby("family")["nodes"].describe()[["count", "min", "50%", "max"]].astype(int).reset_index()
out.append("## The corpus\n\n" + markdown(sizes, list(sizes.columns), ["family", "games", "min nodes", "median", "max"]) + "\n")

# ---------------------------------------------------------------- full passes
full_path = source("e4-full.csv")
if full_path.exists():
    full = load(full_path)
    v = at_budget(full, STEPS, axis="steps")
    last = at_budget(full, STEPS, axis="steps", column="nc_last")
    v["rel"] = (v["value"] / v["game"].map(rng)).clip(lower=FLOOR)
    last["rel"] = (last["value"] / last["game"].map(rng))
    # Plain regret matching's last iterate cycles in a game whose equilibria are all mixed; when it
    # settles to relative NashConv 1e-12 the game has a pure equilibrium the dynamics lock into. The
    # predictive rules' last iterates are no test: they converge in most games of any kind.
    lastp = last.pivot_table(index="game", columns="rule", values="rel")
    degenerate = lastp["cfr"] < 1e-12
    corpus["degenerate"] = corpus["game"].map(degenerate).fillna(False)
    out.append(
        f"## Full passes ({STEPS} iterations)\n\nA game counts as degenerate when plain CFR's last iterate "
        "reaches relative NashConv 1e-12 (a pure equilibrium, as E1c and E3 found). Degenerate games per family: "
        + ", ".join(f"{f} {int(n)} of {len(g)}" for f, g in corpus.groupby("family") for n in [g["degenerate"].sum()])
        + ".\n"
    )
    conv = pd.DataFrame({"last iterate": (lastp < 1e-12).sum(),
                         "last iterate, mixed games": (lastp[~degenerate] < 1e-12).sum()}).reset_index()
    out.append(f"Games (of {len(lastp)}, and of the {int((~degenerate).sum())} not degenerate) where a rule's "
               "last iterate reaches relative NashConv 1e-12:\n\n" + markdown(conv, list(conv.columns)) + "\n")
    v["family"] = v["game"].map(family)
    wins = v.loc[v.groupby("game")["rel"].idxmin()]
    rows = []
    for fam, g in v.groupby("family"):
        games = g["game"].nunique()
        row = {"family": fam, "games": games}
        for rule in dict.fromkeys(v["rule"]):
            r = g[g["rule"] == rule]
            row[rule] = f"{np.median(np.log10(r['rel'])):.1f}"
        rows.append(row)
    t = pd.DataFrame(rows)
    out.append("Median log10 relative NashConv per family (the average strategy; -15 is the floor):\n\n"
               + markdown(t, list(t.columns)) + "\n")
    w = wins.groupby(["family", "rule"]).size().unstack(fill_value=0).reset_index()
    out.append("Best rule per game (ties at the floor go to the first rule listed):\n\n" + markdown(w, list(w.columns)) + "\n")

# ---------------------------------------------------------------- sampling
sampled_path = source("e4-sampled.csv")
if sampled_path.exists():
    frame = load(sampled_path).drop_duplicates(subset=CONFIG + ["seed", "touches"])
    targets = None
    for b in BUDGETS:
        v = at_budget(frame, b)
        m = v.groupby(CONFIG)["value"].median().rename(f"nc_{b:.0e}").reset_index()
        targets = m if targets is None else targets.merge(m, on=CONFIG, how="outer")
    sl = slopes(frame).groupby(CONFIG)["slope"].median().reset_index()
    targets = targets.merge(sl, on=CONFIG, how="left")
    for b in BUDGETS:
        targets[f"nc_{b:.0e}"] = targets[f"nc_{b:.0e}"] / targets["game"].map(rng)
    targets["family"] = targets["game"].map(family)
    if "degenerate" in corpus:
        targets["degenerate"] = targets["game"].map(corpus.set_index("game")["degenerate"])
    targets["config"] = [config_label(r, e, b) for r, e, b in zip(targets["rule"], targets["estimator"], targets["batch"])]
    targets.to_csv(RESULTS / "e4-targets.csv", index=False)

    key = "nc_1e+08"
    t = targets.dropna(subset=[key]).copy()
    t[key] = t[key].clip(lower=FLOOR)
    ref = t[t["config"] == "cfr es/predict"].set_index("game")[key]
    t["ratio"] = t[key] / t["game"].map(ref)
    configs = list(dict.fromkeys(t.sort_values("config")["config"]))
    out.append(
        "## Sampling (5 seeds, 1e8 nodes)\n\nMedian over each family's games of a configuration's ratio to "
        "`cfr es/predict` on the same game (median NashConv over seeds), and how often it is the best of the twelve:\n"
    )
    rows = []
    best = t.loc[t.groupby("game")[key].idxmin()]
    for c in configs:
        row = {"config": c}
        for fam, g in t.groupby("family"):
            r = g[g["config"] == c]["ratio"]
            n = (best[best["family"] == fam]["config"] == c).sum()
            row[fam] = f"{ratio(np.median(r))} ({n})"
        r = t[t["config"] == c]["ratio"]
        row["all"] = f"{ratio(np.median(r))} ({(best['config'] == c).sum()})"
        rows.append(row)
    table = pd.DataFrame(rows)
    out.append(markdown(table, list(table.columns)) + "\n")
    # how much does picking one configuration for every game cost?
    def regret(sub, label):
        oracle = sub.groupby("game")[key].min()
        rows = []
        for c in configs:
            r = (sub[sub["config"] == c].set_index("game")[key] / oracle).dropna()
            rows.append({"config": c, "median regret": r.median(), "within 1.5x of best": f"{(r <= 1.5).mean():.0%}",
                         "worst": f"{r.max():.3g}"})
        r = pd.DataFrame(rows).sort_values("median regret")
        r["median regret"] = r["median regret"].map(lambda x: f"{x:.2f}")
        out.append(f"Picking one configuration for every game ({label}, {sub['game'].nunique()} games): its NashConv "
                   "over the best configuration's, per game:\n\n" + markdown(r, list(r.columns)) + "\n")

    regret(t, "all games")
    if "degenerate" in t:
        regret(t[~t["degenerate"].astype(bool)], "games not degenerate")
    # the spread: ratio distribution per config
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    mixed = t[~t["degenerate"].astype(bool)] if "degenerate" in t else t
    data = [np.log10(mixed[mixed["config"] == c]["ratio"].dropna()) for c in configs]
    ax.boxplot(data, orientation="horizontal", tick_labels=configs, showfliers=True, flierprops={"markersize": 2})
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("log10 NashConv ratio to cfr es/predict at 1e8 nodes, per game")
    ax.set_title(f"E4: the {mixed['game'].nunique()} games not degenerate")
    fig.savefig(PLOTS / "e4-ratios.png", dpi=100)
    plt.close(fig)

(RESULTS / "e4-tables.md").write_text("\n".join(out), encoding="utf-8")
print("wrote", RESULTS / "e4-tables.md")
