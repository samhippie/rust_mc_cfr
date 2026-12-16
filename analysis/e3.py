"""E3's tables and plots: how each rule's convergence responds as one rule of the game changes.

    python analysis/e3.py      (the analysis venv: pandas, matplotlib)

Reads results/e3-full.csv and results/e3-sampled.csv (or their .gz) and writes
results/e3-tables.md and results/plots/e3-*.png.
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from curves import CONFIG, at_budget, fmt, load, markdown, summary  # noqa: E402

# the experiment's knobs (by path: this file is also called e3.py)
_spec = importlib.util.spec_from_file_location("e3_experiment", ROOT / "experiments" / "e3.py")
_experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_experiment)
KNOBS = _experiment.KNOBS

RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
PLOTS.mkdir(exist_ok=True)
BUDGET = 100_000_000
STEPS = 5000


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def knob_frame(values):
    """One row per (knob, value) and every row of `values` for that game: a game may sit
    under several knobs (Leduc is the base of most)."""
    rows = [{"knob": k, "level": v, "game": g, "order": i} for k, vs in KNOBS.items() for i, (v, g) in enumerate(vs)]
    return pd.DataFrame(rows).merge(values, on="game")


def slopes(frame, start=1e6):
    """Each run's log-log slope of NashConv against nodes from `start` on"""
    rows = []
    for key, run in frame[frame["touches"] >= start].groupby(CONFIG + ["seed"], sort=False):
        if len(run) < 3:
            continue
        x, y = np.log(run["touches"].to_numpy(float)), np.log(np.maximum(run["nc"].to_numpy(float), 1e-300))
        rows.append(dict(zip(CONFIG + ["seed"], key), slope=np.polyfit(x, y, 1)[0]))
    return pd.DataFrame(rows)


def label(rule, batch):
    return rule if batch == "1" else f"{rule} @{batch}"


out = ["# E3 tables\n", "Written by analysis/e3.py. Values are NashConv. One knob changes at a time; "
       "Leduc (knob value 0 or 3 ranks) is the base of most knobs.\n"]

# ---------------------------------------------------------------- full passes
full_path = source("e3-full.csv")
if full_path.exists():
    full = load(full_path)
    v = at_budget(full, STEPS, axis="steps")
    v["value"] = v["value"].clip(lower=1e-17)
    k = knob_frame(v)
    rules = list(dict.fromkeys(v["rule"]))
    out.append(f"## Full passes\n\nNashConv after {STEPS} iterations (values below 1e-17 count as 1e-17).\n")
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    for ax, (knob, g) in zip(axes.flat, k.groupby("knob", sort=False)):
        t = g.pivot_table(index=["order", "level"], columns="rule", values="value").reset_index()
        t = t.sort_values("order")
        for r in rules:
            t[r] = t[r].map(fmt)
        out.append(f"### {knob}\n\n" + markdown(t, ["level"] + rules, [knob] + rules) + "\n")
        for r in rules:
            s = g[g["rule"] == r].sort_values("order")
            ax.plot(range(len(s)), s["value"], marker="o", label=r)
        levels = g.drop_duplicates("order").sort_values("order")["level"]
        ax.set_xticks(range(len(levels)), levels)
        ax.set_yscale("log")
        ax.set_title(knob)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"E3, full passes: NashConv after {STEPS} iterations")
    fig.savefig(PLOTS / "e3-full.png", dpi=100)
    plt.close(fig)

# ---------------------------------------------------------------- sampling
sampled_path = source("e3-sampled.csv")
if sampled_path.exists():
    frame = load(sampled_path).drop_duplicates(subset=CONFIG + ["seed", "touches"])
    v = at_budget(frame, BUDGET)
    s = summary(v, lambda c: ("cfr", c["estimator"], "1"))
    s["config"] = [label(r, b) for r, b in zip(s["rule"], s["batch"])]
    sl = slopes(frame).groupby(CONFIG)["slope"].median().reset_index()
    s = s.merge(sl, on=CONFIG, how="left")
    k = knob_frame(s)
    configs = list(dict.fromkeys(s["config"]))
    others = [c for c in configs if c != "cfr"]
    out.append(
        "## Sampling\n\nAt 1e8 nodes, 20 seeds. The first table per knob and estimator is plain MCCFR's median "
        "NashConv and each other rule's ratio to it (geometric mean over seeds; below 1 is better); the second "
        "is the median log-log slope of NashConv against nodes from 1e6 on (-0.5 is the usual Monte Carlo rate).\n"
    )
    for est in sorted(s["estimator"].unique()):
        fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
        for ax, (knob, g) in zip(axes.flat, k[k["estimator"] == est].groupby("knob", sort=False)):
            ratio = g.pivot_table(index=["order", "level"], columns="config", values="ratio").reset_index()
            base = g[g["config"] == "cfr"].set_index("order")["median"]
            ratio["cfr"] = ratio["order"].map(base).map(fmt)
            for c in others:
                ratio[c] = ratio[c].map(lambda x: f"{x:.2f}" if x >= 0.1 else fmt(x, 2))
            slope = g.pivot_table(index=["order", "level"], columns="config", values="slope").reset_index()
            for c in configs:
                slope[c] = slope[c].map(lambda x: f"{x:.2f}")
            out.append(f"### {knob}, {est}\n\n" + markdown(ratio.sort_values("order"), ["level", "cfr"] + others,
                                                         [knob, "cfr NashConv"] + others) + "\n")
            out.append(markdown(slope.sort_values("order"), ["level"] + configs, [f"{knob}: slope"] + configs) + "\n")
            for c in others:
                t = g[g["config"] == c].sort_values("order")
                ax.plot(range(len(t)), t["ratio"], marker="o", label=c)
                ax.fill_between(range(len(t)), t["ratio_lo"], t["ratio_hi"], alpha=0.15)
            levels = g.drop_duplicates("order").sort_values("order")["level"]
            ax.set_xticks(range(len(levels)), levels)
            ax.axhline(1, color="grey", lw=0.8)
            ax.set_yscale("log")
            ax.set_title(knob)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"E3, {est} at 1e8 nodes: ratio to plain MCCFR")
        fig.savefig(PLOTS / f"e3-{est.replace(':', '-').replace('/', '-')}.png", dpi=100)
        plt.close(fig)

(RESULTS / "e3-tables.md").write_text("\n".join(out), encoding="utf-8")
print("wrote", RESULTS / "e3-tables.md")
