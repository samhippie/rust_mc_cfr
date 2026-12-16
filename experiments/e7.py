"""E7: shrinking sampled prediction's guess by its measured noise (`/shrink:K`)

E6 found that `/predict` fails where outcome sampling is noisiest. `/shrink:K` scales each
infoset's guess by signal^2 / (signal^2 + K noise^2), from the running mean and variance of
its actions' regrets per iteration visited. All runs are `dcfr:2:0.5:1 os/predict` batched
1,000, at 10^8 nodes. Set in advance:
- select: K in 0.3, 1 and 3 on E6's ladder and E5's 16-game panel, seeds 1-5. The K with the
  lowest geometric-mean ratio to the default over the games with mixed equilibria goes on;
- confirm: that K on E5's 39 held-out games, seeds 11-15, against the default, `/predict`
  and `/guess:base:0.3` from E5's confirmation.
The default and the other references on these games and seeds come from E5's and E6's results
(runs are deterministic given the seed). Appends to results/e7.csv and skips runs it holds.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e6  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "e7.csv"
R = "dcfr:2:0.5:1"
KS = ["0.3", "1", "3"]

REFERENCES = [
    ("default", R, "os/predict", 1000),
    ("predict", f"{R}/predict", "os/predict", 1000),
    ("guess:base:0.3", f"{R}/predict/guess:base:0.3", "os/predict", 1000),
]


def shrink(k):
    rule = f"{R}/predict/shrink" if k == "1" else f"{R}/predict/shrink:{k}"
    return (f"shrink:{k}", rule, "os/predict", 1000)


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def selection_games():
    panel, _ = e5.panel_and_held_out()
    return e6.games() + [g for g in panel if g not in e6.games()]


def selection_scores():
    """Scores of the references and every K on the selection games, seeds 1-5"""
    frames = [pd.read_csv(source(f)) for f in ["e6-ladder.csv", "e5-rung2.csv", "e7.csv"]]
    both = RESULTS / "e7-selection-merged.csv"
    pd.concat(frames).drop_duplicates(["game", "rule", "estimator", "batch", "seed", "touches"]).to_csv(both, index=False)
    try:
        s = e5.scores(both, REFERENCES + [shrink(k) for k in KS], selection_games(), seeds=range(1, 6))
    finally:
        both.unlink()
    return s[s.seeds == 5]


def chosen_k():
    s = selection_scores()
    p = s.pivot_table(index="game", columns="name", values="score")
    p = p[p["default"] > -12]  # leave out the pure equilibria
    d = p.sub(p["default"], axis=0)
    return min(KS, key=lambda k: d[f"shrink:{k}"].mean())


def select():
    games = selection_games()
    cands = [shrink(k) for k in KS]
    print(f"E7 select: {len(cands)} candidates x {len(games)} games, seeds 1-5, 1e8 nodes", flush=True)
    e5.run_all(cands, games, "1-5", 100_000_000, OUT)


def confirm():
    _, held = e5.panel_and_held_out()
    k = chosen_k()
    print(f"E7 confirm: shrink:{k} x {len(held)} held-out games, seeds 11-15, 1e8 nodes", flush=True)
    e5.run_all([shrink(k)], held, "11-15", 100_000_000, OUT)


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    parts = sys.argv[1:] or ["select", "confirm"]
    for part in parts:
        {"select": select, "confirm": confirm}[part]()
    print("done", flush=True)
