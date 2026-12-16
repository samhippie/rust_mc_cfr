"""Tables and a plot for E5 (experiments/e5.py): results/e5-tables.md, results/plots/e5-confirm.png

A candidate's ratio on a game is 10 to the difference between its median log10 score and the
default's, over the same seeds; a score is the lower NashConv of a run's average strategy and
last iterate. Summaries over games are geometric means, with 95% bootstrap intervals over
games where given.
"""

import gzip
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402

RESULTS = ROOT / "results"


def source(name):
    """A results file, or its gzipped copy"""
    path = RESULTS / name
    if path.exists():
        return path
    return gzip.open(str(path) + ".gz", "rt")


def ratio(x):
    return f"{10 ** x:.2f}"


def boot(deltas, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(deltas)
    means = rng.choice(d, size=(n, len(d))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def table(r, title):
    lines = [f"**{title}**", "", "| Candidate | Ratio to default (geo. mean) | Median | Ahead on | Worst |", "|---|---|---|---|---|"]
    for name, row in r.iterrows():
        lines.append(f"| {name} | {ratio(row['mean'])} | {ratio(row['median'])} | {row['wins']:.0%} | {ratio(row['worst'])} |")
    return "\n".join(lines) + "\n"


def main():
    panel, held = e5.panel_and_held_out()
    cands = e5.candidates()
    out = ["# E5: new sampled algorithms against the default", "",
           "The default is `dcfr:2:0.5:1`, outcome sampling (ε 0.6), the predictive baseline, batch 1,000. "
           "A ratio below 1 is better than the default. See experiments/e5.py for the candidates.", ""]
    out.append(f"Panel ({len(panel)} games): " + ", ".join(f"`{g}`" for g in panel) + "\n")
    out.append(f"Held out ({len(held)} games): " + ", ".join(f"`{g}`" for g in held) + "\n")

    r1 = e5.ranking(source("e5-rung1.csv"), cands, panel)
    out.append(table(r1, "Rung 1: 16 games, 3 seeds at 3×10^7 nodes"))

    survivors = e5.survivors(source("e5-rung1.csv"), panel, 15)
    r2 = e5.ranking(source("e5-rung2.csv"), survivors, panel)
    out.append(table(r2, "Rung 2: the best 15 and the references, 5 seeds at 10^8 nodes"))
    common = r1.index.intersection(r2.index)
    rho = pd.Series(r1.loc[common, "mean"]).rank().corr(pd.Series(r2.loc[common, "mean"]).rank())
    out.append(f"Rank correlation of rung 1's means with rung 2's, over the {len(common)} in both: {rho:.2f}\n")

    finalists = e5.finalists() + [c for c in cands if c[0] in e5.EXTRA]
    s = e5.scores(source("e5-confirm.csv"), finalists, held)
    base = s[s.name == "default"].set_index("game").score
    s["delta"] = s.score - s.game.map(base)
    plain = s[s.name == e5.EXTRA[0]].set_index("game").score
    s["vs_plain"] = s.score - s.game.map(plain)
    t = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    s["family"] = s.game.map(t)
    lines = ["**Confirmation: 39 held-out games, seeds 11-15 at 10^8 nodes**", "",
             f"`{e5.EXTRA[0]}` (marked *) was added after the planned stages had run: it was a reference, so the plan "
             "kept it out of confirmation, though it led rung 2. The last two columns compare each finalist with it.", "",
             "| Candidate | Ratio to default | 95% interval | Ahead on | Worst | Best "
             f"| Ratio to `{e5.EXTRA[0]}` | 95% interval |", "|---|---|---|---|---|---|---|---|"]
    rows = s[s.name != "default"].groupby("name")
    for name in rows.delta.mean().sort_values().index:
        g = rows.get_group(name)
        lo, hi = boot(g.delta)
        mark = "*" if name in e5.EXTRA else ""
        if name in e5.EXTRA:
            vs = "| – | – |"
        else:
            plo, phi = boot(g.vs_plain)
            vs = f"| {ratio(g.vs_plain.mean())} | {ratio(plo)}–{ratio(phi)} |"
        lines.append(f"| {name}{mark} | {ratio(g.delta.mean())} | {ratio(lo)}–{ratio(hi)} | {(g.delta < 0).mean():.0%} | "
                     f"{ratio(g.delta.max())} | {ratio(g.delta.min())} {vs}")
    out.append("\n".join(lines) + "\n")
    fam = s[s.name != "default"].pivot_table(index="name", columns="family", values="delta", aggfunc="mean")
    lines = ["**Confirmation by family** (geometric-mean ratio to the default)", "",
             "| Candidate | " + " | ".join(fam.columns) + " |", "|---|" + "---|" * len(fam.columns)]
    for name, row in fam.iterrows():
        lines.append(f"| {name} | " + " | ".join(ratio(v) for v in row) + " |")
    out.append("\n".join(lines) + "\n")

    # which output scored: the average or the last iterate
    df = pd.read_csv(source("e5-confirm.csv"))
    df = df.loc[df.groupby(["game", "rule", "estimator", "batch", "seed"]).touches.idxmax()]
    df["last_wins"] = df.nash_conv_last < df.nash_conv
    lines = ["**Which output scored, in confirmation** (share of runs where the last iterate beat the average)", ""]
    for (rule, est, batch), g in df.groupby(["rule", "estimator", "batch"]):
        lines.append(f"- `{rule}` `{est}` batch {batch}: {g.last_wins.mean():.0%} of {len(g)} runs")
    out.append("\n".join(lines) + "\n")

    (RESULTS / "e5-tables.md").write_text("\n".join(out), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.5 * s.name.nunique()))
    names = [n for n in s.name.unique() if n != "default"]
    ax.boxplot([10 ** s[s.name == n].delta for n in names], tick_labels=names, orientation="horizontal")
    ax.axvline(1, color="grey", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("NashConv over the default's, per held-out game (lower is better)")
    fig.tight_layout()
    (RESULTS / "plots").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "plots" / "e5-confirm.png", dpi=150)

    # keep compressed copies of the raw results
    for name in ["e5-rung1.csv", "e5-rung2.csv", "e5-confirm.csv"]:
        path = RESULTS / name
        if path.exists():
            with open(path, "rb") as f, gzip.open(str(path) + ".gz", "wb") as g:
                shutil.copyfileobj(f, g)
    print("wrote results/e5-tables.md and results/plots/e5-confirm.png")


if __name__ == "__main__":
    main()
