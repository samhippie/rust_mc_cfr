"""Tables and a plot for E6 (experiments/e6.py): results/e6-tables.md, results/plots/e6-ladder.png"""

import gzip
import io
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import e6  # noqa: E402

RESULTS = ROOT / "results"


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def sizes(games):
    out = subprocess.run([e5.LAB, "info", *games], check=True, capture_output=True, text=True, cwd=ROOT).stdout
    info = pd.read_csv(io.StringIO(out), skipinitialspace=True).set_index("game")
    return info.infosets_p1 + info.infosets_p2


def ratio(delta):
    return f"{10 ** delta:.2f}"


def main():
    games = e6.games()
    s = e5.scores(source("e6-ladder.csv"), e6.CANDIDATES, games)
    p = s.pivot_table(index="game", columns="name", values="score")
    d = p.sub(p["default"], axis=0).drop(columns="default")
    names = [c[0] for c in e6.CANDIDATES if c[0] != "default"]
    d = d[names]
    infosets = sizes(games)
    # every configuration reaches the floor on these: a pure equilibrium
    degenerate = p["default"] < -12
    d = d[~degenerate]

    out = ["# E6: sampled prediction across game sizes", "",
           "Each entry is NashConv at 10^8 nodes (the median over 5 seeds of the lower of the average's and the "
           "last iterate's) over the default's, `dcfr:2:0.5:1 os/predict` batched 1,000. Below 1 is better.", ""]
    out.append("| Game | Infosets | " + " | ".join(names) + " | Default's NashConv |")
    out.append("|---|---|" + "---|" * len(names) + "---|")
    for g in games:
        if degenerate[g]:
            out.append(f"| `{g}` | {infosets[g]} |" + " – |" * len(names) + " pure equilibrium: every one reaches 1e-15 |")
            continue
        row = " | ".join(ratio(d.loc[g, n]) for n in names)
        out.append(f"| `{g}` | {infosets[g]} | {row} | {10 ** p.loc[g, 'default']:.2e} |")
    out.append("")
    lines = ["**Rank correlation with the number of infosets**, over the 12 games with mixed equilibria "
             "(positive: worse in bigger games)", ""]
    for n in names:
        lines.append(f"- {n}: {d[n].rank().corr(infosets[d.index].rank()):+.2f}")
    out.append("\n".join(lines) + "\n")
    small = infosets[d.index] < 500
    lines = ["**Geometric means over the mixed games**, under 500 infosets and the rest", "",
             "| Candidate | Under 500 | 500 or more | All | Worst |", "|---|---|---|---|---|"]
    for n in names:
        lines.append(f"| {n} | {ratio(d.loc[small, n].mean())} | {ratio(d.loc[~small, n].mean())} | {ratio(d[n].mean())} "
                     f"| {ratio(d[n].max())} |")
    out.append("\n".join(lines) + "\n")
    (RESULTS / "e6-tables.md").write_text("\n".join(out), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"kuhn": "o", "dice": "s", "leduc": "^", "goofspiel": "D"}
    colours = dict(zip(names, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for n in names:
        for f, gs in e6.LADDER.items():
            gs = [g for g in gs if g in d.index]
            if not gs:
                continue
            ax.plot(infosets[gs], 10 ** d.loc[gs, n], marker=markers[f], color=colours[n],
                    label=n if f == "kuhn" else None, lw=0.8)
    ax.axhline(1, color="grey", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Infosets (both players)")
    ax.set_ylabel("NashConv over the default's")
    ax.set_title("Markers: o Kuhn, s liar's dice, ^ Leduc, D Goofspiel")
    ax.legend(fontsize=8)
    fig.tight_layout()
    (RESULTS / "plots").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "plots" / "e6-ladder.png", dpi=150)

    path = RESULTS / "e6-ladder.csv"
    if path.exists():
        with open(path, "rb") as f, gzip.open(str(path) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
    print("wrote results/e6-tables.md and results/plots/e6-ladder.png")


if __name__ == "__main__":
    main()
