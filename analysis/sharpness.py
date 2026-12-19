"""How sharp each small game's equilibrium is, against how fast PDCFR+ converges on it

    python analysis/sharpness.py [MAX_SEQUENCES]     (default 200)

For each of E4's games with mixed equilibria that has at most MAX_SEQUENCES sequences per
player, solves the sequence-form LP (analysis/equilibria.py) and measures, per player and
sequence, the range its probability spans over the strategies that guarantee within delta
of the game's value, at delta = 1e-6 and 1e-5 times the payoff range. An LP's optimum is
sharp: beyond the equilibrium set itself, those ranges grow in proportion to delta, so
sharpness = 0.9e-5 / (the largest growth from the first delta to the second) is the slope at
which a strategy's guarantee (over the payoff range) falls as it leaves the equilibrium set.
Taking the growth, not the width, leaves out how big the equilibrium set is (Kuhn's P1 has a
whole family of equilibria). The first-order theory of linear rates in saddle-point problems puts
such a constant in the rate; here it is measured and set against E9's results. Writes
results/sharpness.csv (cached: games already in it are skipped) and results/sharpness.md.
"""

import ctypes
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import equilibria  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "sharpness.csv"
DELTAS = (1e-6, 1e-5)


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def measure(game):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        subprocess.run([equilibria.LAB, "export", game, str(path)], check=True, capture_output=True)
        tree = equilibria.load(path)
    sf = equilibria.SequenceForm(*tree)
    values = [n[4] for n in tree[0] if n[0] == 0]
    span = max(values) - min(values)
    row = {"game": game, "range": span}
    for p in [0, 1]:
        value, _ = sf.solve(p)
        widths = []
        for delta in DELTAS:
            equilibria.TOL = delta * span
            r = sf.ranges(p, value)
            widths.append(r[:, 1] - r[:, 0])
        row[f"sequences_p{p + 1}"] = len(widths[0])
        row[f"width_p{p + 1}"] = float(widths[0].max())
        row[f"growth_p{p + 1}"] = float((widths[1] - widths[0]).max())
    growth = max(row["growth_p1"], row["growth_p2"])
    row["sharpness"] = (DELTAS[1] - DELTAS[0]) / max(growth, 1e-12)
    return row


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    mixed = f.loc[e5.mixed_games().index]
    games = sorted(mixed.index[(mixed.sequences_p1 <= limit) & (mixed.sequences_p2 <= limit)])
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["game"])
    todo = [g for g in games if g not in set(done.game)]
    print(f"{len(games)} games, {len(todo)} to measure", flush=True)
    if todo:
        with Pool(4, initializer=lower_priority) as pool:
            rows = pool.map(measure, todo, chunksize=1)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(OUT, index=False)
    report(done[done.game.isin(games)].set_index("game"))


def report(s):
    import e9  # noqa: F401  (for the results file's layout)
    d = pd.read_csv(RESULTS / "e9-full.csv.gz")
    d = d[d.rule == "pdcfr+"]
    last = d.loc[d.groupby("game").steps.idxmax()].set_index("game")
    s = s.join(np.log10(np.maximum(last.nash_conv / s.range, 1e-16)).rename("avg"))
    s = s.join(np.log10(np.maximum(last.nash_conv_last / s.range, 1e-16)).rename("last"))
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    s = s.join(f[["infosets", "entropy", "gap_median", "reach_min"]])
    s["log_sharpness"] = np.log10(s.sharpness)
    t = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    s["family"] = s.index.map(t)
    out = ["# Sharpness of the equilibrium against PDCFR+'s progress", "",
           f"{len(s)} games with mixed equilibria and at most {int(s[['sequences_p1', 'sequences_p2']].max().max())} "
           "sequences a player. Sharpness: how fast a strategy's guarantee falls (over the payoff range) as it "
           "leaves the equilibrium set, from how the ranges of near-optimal strategies grow between 1e-6 and 1e-5 "
           "below the value. PDCFR+'s NashConv after 5,000 "
           "iterations (E9), over the payoff range, log10 (-16 is the floor).", ""]
    corr = lambda a, b: s[a].rank().corr(s[b].rank())  # noqa: E731
    out.append("**Rank correlations with PDCFR+'s log NashConv** (average; last iterate)\n")
    for col in ["log_sharpness", "infosets", "entropy", "gap_median", "reach_min"]:
        out.append(f"- {col}: {corr(col, 'avg'):+.2f}; {corr(col, 'last'):+.2f}")
    out.append("")
    s["bin"] = pd.qcut(s.log_sharpness, 4, labels=["sharpest quarter", "second", "third", "flattest quarter"][::-1])
    g = s.groupby("bin", observed=True).agg(games=("avg", "size"), sharpness=("log_sharpness", "median"),
                                           avg=("avg", "median"), last=("last", "median"),
                                           floor=("last", lambda x: (x <= -15).mean()))
    out += ["**By quarter of sharpness** (medians, log10)", "",
            "| Quarter | Games | Sharpness | Average's NashConv | Last iterate's | Last iterate at the floor |",
            "|---|---|---|---|---|---|"]
    for name, r in g.iterrows():
        out.append(f"| {name} | {r.games} | {r.sharpness:.1f} | {r.avg:.1f} | {r['last']:.1f} | {r.floor:.0%} |")
    out.append("")
    (RESULTS / "sharpness.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
