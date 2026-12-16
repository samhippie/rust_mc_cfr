"""E1's tables and plots: python analysis/e1.py [results folder]

Writes results/e1-tables.md and results/plots/e1*.png from the e1*.csv files there.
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


def source(name):
    """results/NAME, or its gzipped copy (the big sweeps are committed gzipped)"""
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def cell(row):
    text = f"{fmt(row['median'])}"
    if not np.isnan(row.get("lo", np.nan)):
        text += f" [{fmt(row['lo'], 2)}, {fmt(row['hi'], 2)}]"
    return text


def ratio(row):
    if "ratio" not in row or np.isnan(row["ratio"]):
        return ""
    return f"{row['ratio']:.2f} [{row['ratio_lo']:.2f}, {row['ratio_hi']:.2f}]"


def median_curves(frame, configs, axis, grid):
    """The median over seeds of each configuration's value at each budget in `grid`"""
    curves = {}
    for budget in grid:
        values = at_budget(frame, budget, axis)
        if values.empty:
            continue
        for key, group in values.groupby(["rule", "estimator", "batch"]):
            curves.setdefault(key, []).append((budget, group["value"].median()))
    return {k: v for k, v in curves.items() if configs is None or k in configs}


# ---------------------------------------------------------------- E1a
path = source("e1a-full.csv")
if path.exists():
    frame = load(path)
    out.append("## E1a: full traversal on Goofspiel\n\nNashConv after N iterations; one deterministic run each.\n")
    games = list(dict.fromkeys(frame["game"]))
    for game in games:
        g = frame[frame["game"] == game]
        rows = []
        for rule, run in g.groupby("rule", sort=False):
            row = {"rule": rule}
            for n in [100, 1000, 10000]:
                v = at_budget(run, n, "steps")
                row[str(n)] = fmt(v["value"].iloc[0]) if len(v) else ""
            v = at_budget(run, 10000, "steps", "nc_last")
            row["last iterate at 10000"] = fmt(v["value"].iloc[0]) if len(v) else ""
            row["seconds"] = fmt(run["seconds"].max(), 2)
            rows.append(row)
        table = pd.DataFrame(rows).sort_values("10000", key=lambda s: pd.to_numeric(s, errors="coerce"))
        out.append(f"### {game}\n\n" + markdown(table, list(table.columns)) + "\n")
    fig, axes = plt.subplots(1, len(games), figsize=(4.2 * len(games), 3.6), sharey=True)
    for ax, game in zip(np.atleast_1d(axes), games):
        for rule, run in frame[frame["game"] == game].groupby("rule", sort=False):
            run = run.sort_values("steps")
            ax.loglog(run["steps"], run["nc"].clip(lower=1e-13), label=rule, lw=1)
        ax.set_title(game, fontsize=9)
        ax.set_xlabel("iterations")
    np.atleast_1d(axes)[0].set_ylabel("NashConv")
    np.atleast_1d(axes)[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(PLOTS / "e1a-full.png", dpi=110)
    plt.close(fig)

# ---------------------------------------------------------------- E1b
path = source("e1b-li.csv")
if path.exists():
    frame = load(path)
    out.append(
        "## E1b: Li, Chen & Huang's protocol\n\n"
        "External sampling, 100 seeds. Median NashConv with a 95% bootstrap interval, and the "
        "geometric mean over seeds of the ratio to plain MCCFR on the same seed (below 1 is better).\n"
    )
    budgets = [1e4, 1e5, 3e5, 1.5e6]
    for game in dict.fromkeys(frame["game"]):
        g = frame[frame["game"] == game]
        rows = []
        for budget in budgets:
            s = summary(at_budget(g, budget), lambda c: ("cfr", "es", "1"))
            for _, r in s.iterrows():
                rows.append({"config": f"{r['rule']} @ {r['batch']}", "budget": budget, "cell": cell(r), "ratio": ratio(r)})
        rows = pd.DataFrame(rows)
        table = rows.pivot(index="config", columns="budget", values="cell")
        ratios = rows.pivot(index="config", columns="budget", values="ratio")
        merged = pd.DataFrame(index=table.index)
        for b in budgets:
            merged[f"{budget_label(b)} nodes"] = table[b]
            merged[f"ratio {budget_label(b)}"] = ratios[b]
        merged = merged.reset_index()
        out.append(f"### {game}\n\n" + markdown(merged, list(merged.columns)) + "\n")
    # the paired ratio to plain MCCFR along the run, for a few of the configurations
    chosen = ["linear @ 1", "linear @ nodes:10000/stop:40", "dcfr @ 1", "dcfr @ nodes:3000/stop:40",
              "cfr/initial:0.1 @ nodes:10000", "plus @ 1"]
    grid = np.logspace(4, np.log10(1.5e6), 24)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, game in zip(axes, dict.fromkeys(frame["game"])):
        g = frame[frame["game"] == game]
        lines = {}
        for budget in grid:
            s = summary(at_budget(g, budget), lambda c: ("cfr", "es", "1"))
            for _, r in s.iterrows():
                lines.setdefault(f"{r['rule']} @ {r['batch']}", []).append((budget, r["ratio"], r["ratio_lo"], r["ratio_hi"]))
        for name in chosen:
            if name in lines:
                x, y, lo, hi = map(np.array, zip(*lines[name]))
                line, = ax.semilogx(x, y, label=name, lw=1.2)
                ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.15, lw=0)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_title(f"{game}: external sampling, 100 seeds", fontsize=10)
        ax.set_xlabel("nodes touched")
    axes[0].set_ylabel("NashConv / plain MCCFR's (same seed, geometric mean)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "e1b-ratios.png", dpi=110)
    plt.close(fig)

# ---------------------------------------------------------------- E1c
path = source("e1c-baselines.csv")
if path.exists():
    frame = load(path)
    out.append(
        "## E1c: faster rules under sampling, with and without a baseline\n\n"
        "30 seeds. Median NashConv [95% interval] at the full budget and a tenth of it; the ratio "
        "is to plain MCCFR with the same estimator (and baseline) on the same seed.\n"
    )
    for game in dict.fromkeys(frame["game"]):
        g = frame[frame["game"] == game]
        full = g["touches"].max()
        budget = float(f"{full:.1g}")
        rows = []
        for b in [budget / 10, budget]:
            s = summary(at_budget(g, b), lambda c: ("cfr", c["estimator"], "1"))
            s["budget"] = b
            rows.append(s)
        s = pd.concat(rows)
        s["cell"] = s.apply(cell, axis=1)
        s["r"] = s.apply(ratio, axis=1)
        s["config"] = s["rule"] + " @ " + s["batch"]
        table = s.pivot_table(index=["estimator", "config"], columns="budget", values=["cell", "r"], aggfunc="first")
        table.columns = [f"{'median' if a == 'cell' else 'ratio'} {budget_label(b)}" for a, b in table.columns]
        table = table.reset_index()
        best = s[s["budget"] == budget].nsmallest(5, "median")
        out.append(f"### {game} ({budget_label(budget)} nodes)\n\n" + markdown(table, list(table.columns)) + "\n")
        out.append("Best five at the full budget: " + ", ".join(f"{r.rule} {r.estimator} @ {r.batch} ({fmt(r.median)})" for r in best.itertuples()) + "\n")
        grid = np.logspace(5, np.log10(budget), 16)
        estimators = list(dict.fromkeys(g["estimator"]))
        fig, axes = plt.subplots(1, len(estimators), figsize=(4.2 * len(estimators), 3.8), sharey=True)
        curves = median_curves(g, None, "touches", grid)
        for ax, est in zip(np.atleast_1d(axes), estimators):
            for (rule, e, batch), points in sorted(curves.items()):
                if e != est:
                    continue
                x, y = zip(*points)
                ax.loglog(x, y, "-" if batch == "1" else "--", label=f"{rule} @ {batch}", lw=1)
            ax.set_title(f"{game} {est}", fontsize=9)
            ax.set_xlabel("nodes touched")
        np.atleast_1d(axes)[0].set_ylabel("median NashConv (30 seeds)")
        np.atleast_1d(axes)[-1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(PLOTS / f"e1c-{game.replace(':', '-')}.png", dpi=110)
        plt.close(fig)

# ---------------------------------------------------------------- E1d
path = source("e1d-probe.csv")
if path.exists():
    probe = pd.read_csv(path)
    out.append(
        "## E1d: estimator variance\n\n"
        "Mean over 3 seeds of 10^6 traversals at a held strategy (uniform at warm 0). variance: of the "
        "sampled regrets around the exact ones, summed over infosets and actions; signal: the exact "
        "regrets' squares; root: the variance of one traversal's estimate of the game's value.\n"
    )
    table = probe.groupby(["game", "warm", "estimator"], sort=False)[["nodes", "variance", "signal", "root_variance", "max_z"]].mean().reset_index()
    for c in ["nodes", "variance", "signal", "root_variance", "max_z"]:
        table[c] = table[c].map(fmt)
    out.append(markdown(table, list(table.columns)) + "\n")

(RESULTS / "e1-tables.md").write_text("# E1 tables\n\nWritten by analysis/e1.py.\n\n" + "\n".join(out), encoding="utf-8")
print(f"wrote {RESULTS / 'e1-tables.md'}")
