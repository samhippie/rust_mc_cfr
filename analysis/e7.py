"""Tables for E7 (experiments/e7.py): results/e7-tables.md"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import e7  # noqa: E402

RESULTS = ROOT / "results"


def ratio(delta):
    return f"{10 ** delta:.2f}"


def boot(x, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    out = ["# E7: shrinking the guess by its noise", ""]

    s = e7.selection_scores()
    p = s.pivot_table(index="game", columns="name", values="score")
    p = p[p["default"] > -12]
    d = p.sub(p["default"], axis=0).drop(columns="default")
    names = [n for n in ["predict", "guess:base:0.3"] + [f"shrink:{k}" for k in e7.KS] if n in d.columns]
    noisy = [g for g in d.index if g.startswith("liars-dice:sides=5") or g.startswith("liars-dice:sides=6")]
    out += [f"**Selection: {len(d)} games with mixed equilibria (E6's ladder and E5's panel), seeds 1-5 at 10^8 nodes**",
            "", "Ratio of NashConv to the default's, `dcfr:2:0.5:1 os/predict` batched 1,000 (below 1 is better).", "",
            "| Candidate | Geo. mean | Median | Ahead on | Worst | 5-sided dice | 6-sided dice |",
            "|---|---|---|---|---|---|---|"]
    for n in names:
        x = d[n].dropna()
        dice = [ratio(d.loc[g, n]) for g in noisy]
        out.append(f"| {n} | {ratio(x.mean())} | {ratio(x.median())} | {(x < 0).mean():.0%} | {ratio(x.max())} | "
                   + " | ".join(dice) + " |")
    out.append("")
    k = e7.chosen_k()
    out.append(f"Chosen by the rule set in advance: `shrink:{k}` (the lowest geometric mean).\n")

    _, held = e5.panel_and_held_out()
    seeds = range(11, 16)
    refs = e5.scores(e7.source("e5-confirm.csv"), e7.REFERENCES, held, seeds=seeds)
    mine = e5.scores(e7.source("e7.csv"), [e7.shrink(k)], held, seeds=seeds)
    c = pd.concat([refs, mine]).pivot_table(index="game", columns="name", values="score")
    # held-out games that are also on E6's ladder
    seen = [g for g in c.index if g in e7.selection_games()]
    lines = [f"**Confirmation: {len(c)} held-out games, seeds 11-15 at 10^8 nodes**", "",
             f"{' and '.join(f'`{g}`' for g in seen)} are also on E6's ladder, which E7 selected on (and E5's "
             "result on the dice prompted E6), so the last column leaves them out.", "",
             "| Candidate | Ratio to default | 95% interval | Ahead on | Worst | Without the overlap |",
             "|---|---|---|---|---|---|"]
    for n in ["predict", "guess:base:0.3", f"shrink:{k}"]:
        x = c[n] - c["default"]
        lo, hi = boot(x)
        lines.append(f"| {n} | {ratio(x.mean())} | {ratio(lo)}–{ratio(hi)} | {(x < 0).mean():.0%} | {ratio(x.max())} "
                     f"| {ratio(x.drop(seen).mean())} |")
    lines.append("")
    for other in ["predict", "guess:base:0.3"]:
        x = c[f"shrink:{k}"] - c[other]
        lo, hi = boot(x)
        lines.append(f"- `shrink:{k}` over `{other}`: {ratio(x.mean())} (95% interval {ratio(lo)}–{ratio(hi)}), "
                     f"ahead on {(x < 0).mean():.0%}, behind on {(x > 0).mean():.0%}")
    out.append("\n".join(lines) + "\n")
    t = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    fam = (c.drop(columns="default").sub(c["default"], axis=0)).groupby(c.index.map(t)).mean()
    lines = ["**Confirmation by family** (geometric-mean ratio to the default)", "",
             "| Candidate | " + " | ".join(fam.index) + " |", "|---|" + "---|" * len(fam.index)]
    for n in ["predict", "guess:base:0.3", f"shrink:{k}"]:
        lines.append(f"| {n} | " + " | ".join(ratio(v) for v in fam[n]) + " |")
    out.append("\n".join(lines) + "\n")
    (RESULTS / "e7-tables.md").write_text("\n".join(out), encoding="utf-8")

    path = RESULTS / "e7.csv"
    if path.exists():
        with open(path, "rb") as f, gzip.open(str(path) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
    print("wrote results/e7-tables.md")


if __name__ == "__main__":
    main()
