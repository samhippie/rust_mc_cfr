"""Phase 7, E5: screening new sampled algorithms against the default from E4. Run with the
analysis venv's Python:

    python experiments/e5.py [rung1] [rung2] [confirm]     (all three if none are named)

The default to beat is dcfr:2:0.5:1 with outcome sampling, the predictive baseline and a
batch of 1,000 (E4's best single configuration on mixed games). The candidates are new
entries from solver.rs (the guess for sampled prediction, local discount clocks, a floor set
by the noise, sampled MMD) and a batch tied to the estimator's variance, set per game from
Phase 6's probe (results/probe-variance.csv).

rung1    Every candidate on a panel of 16 mixed games from E4's corpus, 3 seeds at 3e7 nodes
rung2    The best 15 of rung 1 and the references, 5 seeds at 1e8 nodes
confirm  The best 5 of rung 2 that beat the default, with the default, on 39 mixed games
         held out from the panel, 5 fresh seeds at 1e8 nodes

A run's score is the lower NashConv of its average strategy and its last iterate. Each
candidate is compared to the default game by game, on the same seeds; see analysis/e5.py.
Appends to results/e5-*.csv and skips runs they already hold, so it can be stopped and rerun.
"""

import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAB = str(ROOT / "target" / "release" / "lab")
RESULTS = ROOT / "results"
JOBS = os.environ.get("JOBS", "4")

DEFAULT = ("dcfr:2:0.5:1", "os/predict", 1000)
R = "dcfr:2:0.5:1"
GRID = [1, 3, 10, 30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000]


def candidates():
    """(name, rule, estimator, batch); a batch of "auto:C" is C times the game's probed
    variance-to-signal ratio, on GRID"""
    out = [("default", *DEFAULT)]
    os_, es = "os/predict", "es/predict"
    # the guess for sampled prediction
    for batch in [1000, 100]:
        for guess in ["", "/guess:prev", "/guess:prev:0.3", "/guess:prev:0.1", "/guess:base",
                      "/guess:base:0.3", "/guess:cur:1:0.3", "/guess:prev:0.3:0.5"]:
            out.append((f"predict{guess} @{batch}", f"{R}/predict{guess}", os_, batch))
    for guess in ["", "/guess:prev:0.3", "/guess:base", "/guess:base:0.3"]:
        out.append((f"pcfr+{guess}", f"pcfr+{guess}", os_, 1000))
    for guess in ["/guess:prev:0.3", "/guess:base:0.3"]:
        out.append((f"pdcfr+{guess}", f"pdcfr+{guess}", os_, 1000))
    for guess in ["", "/guess:prev:0.3", "/guess:base"]:
        out.append((f"es predict{guess}", f"{R}/predict{guess}", es, 1000))
    out.append(("es default", R, es, 1000))
    # local discount clocks
    for batch in [1, 100, 1000]:
        out.append((f"local @{batch}", f"{R}/local", os_, batch))
    out.append(("es local @1", f"{R}/local", es, 1))
    out += [("linear", "linear", os_, 1), ("linear/local", "linear/local", os_, 1), ("dcfr/local", "dcfr/local", os_, 1)]
    # a floor set by the noise
    for k in ["0.3", "1", "3", "10"]:
        out.append((f"floor:{k}", f"{R}/floor:{k}", os_, 1000))
    out += [("plus", "plus", os_, 1), ("plus/floor:1", "plus/floor:1", os_, 1), ("plus/floor:3", "plus/floor:3", os_, 1)]
    # sampled MMD
    for batch in [1, 100, 1000]:
        out.append((f"mmd @{batch}", "mmd:1:1", os_, batch))
    out += [("es mmd @100", "mmd:1:1", es, 100), ("mmd:0.3:0.3 @100", "mmd:0.3:0.3", os_, 100),
            ("mmd:3:1 @100", "mmd:3:1", os_, 100), ("mmd-moving @100", "mmd-moving:0.1:1:0.05", os_, 100)]
    # the batch, fixed and tied to the variance
    out += [("default @100", R, os_, 100), ("default @10000", R, os_, 10_000)]
    for c in ["1", "10", "100"]:
        out.append((f"auto:{c}", R, os_, f"auto:{c}"))
    out.append(("cfr", "cfr", os_, 1))
    return out


def mixed_games():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    d = t.groupby("game").agg(family=("family", "first"), degenerate=("degenerate", "first"))
    return d[~d.degenerate.astype(bool)]


def panel_and_held_out():
    """16 mixed games to screen on, and 39 others held out, drawn per family (seeded)"""
    games = mixed_games()
    sizes = {"classic": (3, 6), "dice": (2, 3), "goofspiel": (2, 6), "signal": (3, 6), "duel": (2, 6),
             "matrix": (2, 6), "transformed": (2, 6)}
    rng = random.Random(7)
    panel, held = [], []
    for family, (p, h) in sizes.items():
        names = sorted(games[games.family == family].index)
        forced = [g for g in ["leduc", "kuhn"] if family == "classic"]
        rest = [g for g in names if g not in forced]
        rng.shuffle(rest)
        chosen = forced + rest
        panel += chosen[:p]
        held += chosen[p:p + h]
    return panel, held


def auto_batches():
    """Per game and C: C times outcome sampling's variance-to-signal ratio after 10,000
    traversals of plain CFR (Phase 6's probe), on GRID"""
    p = pd.read_csv(RESULTS / "probe-variance.csv")
    p = p[(p.estimator == "os:0.6/predict") & (p.warm == 10_000)]
    ratio = (p.variance / p.signal).groupby(p.game).median()
    out = {}
    for game, r in ratio.items():
        for c in ["1", "10", "100"]:
            want = float(c) * r if r > 0 and math.isfinite(r) else GRID[-1]
            out[(game, f"auto:{c}")] = min(GRID, key=lambda b: abs(math.log(max(want, 1)) - math.log(b)))
    return out


def lab(games, rule, estimator, batch, seeds, touches, out):
    command = [LAB, "run", "--jobs", JOBS, "--games", ",".join(games), "--algos", rule, "--est", estimator,
               "--batch", str(batch), "--seeds", seeds, "--touches", str(touches), "--points", "2", "--out", str(out)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)


def run_all(cands, games, seeds, touches, out):
    batches = auto_batches()
    for i, (name, rule, estimator, batch) in enumerate(cands):
        if str(batch).startswith("auto:"):
            by_batch = {}
            for g in games:
                by_batch.setdefault(batches[(g, batch)], []).append(g)
            for b, gs in by_batch.items():
                lab(gs, rule, estimator, b, seeds, touches, out)
        else:
            lab(games, rule, estimator, batch, seeds, touches, out)
        print(f"  {i + 1}/{len(cands)} {name}", flush=True)


def scores(path, cands, games, seeds=None):
    """Per candidate and game: the median over seeds of log10 of the final score (over the
    seeds given, if any)"""
    df = pd.read_csv(path)
    if seeds is not None:
        df = df[df.seed.isin(seeds)]
    df = df.loc[df.groupby(["game", "rule", "estimator", "batch", "seed"]).touches.idxmax()]
    df["score"] = np.log10(np.maximum(np.minimum(df.nash_conv, df.nash_conv_last), 1e-15))
    estimator = {"os/predict": "os:0.6/predict", "es/predict": "es/predict"}
    batches = auto_batches()
    rows = []
    for name, rule, est, batch in cands:
        for g in games:
            b = batches[(g, batch)] if str(batch).startswith("auto:") else batch
            sel = df[(df.game == g) & (df.rule == rule) & (df.estimator == estimator[est]) & (df.batch == b)]
            if len(sel):
                rows.append({"name": name, "game": g, "score": sel.score.median(), "seeds": len(sel)})
    return pd.DataFrame(rows)


def ranking(path, cands, games):
    s = scores(path, cands, games)
    base = s[s.name == "default"].set_index("game").score
    s["delta"] = s.score - s.game.map(base)
    r = s.groupby("name").delta.agg(mean="mean", median="median", wins=lambda d: (d < 0).mean(), worst="max")
    return r.sort_values("mean")


def rung1():
    panel, _ = panel_and_held_out()
    cands = candidates()
    print(f"E5 rung 1: {len(cands)} candidates x {len(panel)} games, 3 seeds, 3e7 nodes", flush=True)
    run_all(cands, panel, "1-3", 30_000_000, RESULTS / "e5-rung1.csv")


REFERENCES = ["default", "cfr", "es default", "predict @1000", "pcfr+"]


def survivors(path, games, keep):
    cands = candidates()
    r = ranking(path, cands, games)
    best = [n for n in r.index if n not in REFERENCES][:keep]
    return [c for c in cands if c[0] in best or c[0] in REFERENCES]


def rung2():
    panel, _ = panel_and_held_out()
    cands = survivors(RESULTS / "e5-rung1.csv", panel, 15)
    print(f"E5 rung 2: {len(cands)} candidates x {len(panel)} games, 5 seeds, 1e8 nodes", flush=True)
    run_all(cands, panel, "1-5", 100_000_000, RESULTS / "e5-rung2.csv")


def finalists():
    panel, _ = panel_and_held_out()
    cands = survivors(RESULTS / "e5-rung1.csv", panel, 15)
    r = ranking(RESULTS / "e5-rung2.csv", cands, panel)
    best = [n for n in r.index if n not in REFERENCES and r.loc[n, "mean"] < 0][:5]
    return [c for c in candidates() if c[0] in best or c[0] == "default"]


def confirm():
    _, held = panel_and_held_out()
    cands = finalists()
    print(f"E5 confirm: {len(cands)} candidates x {len(held)} held-out games, seeds 11-15, 1e8 nodes", flush=True)
    run_all(cands, held, "11-15", 100_000_000, RESULTS / "e5-confirm.csv")


# Added after the three planned stages had run: `predict @1000` was a reference, so the plan kept
# it out of confirmation, yet it led rung 2. The finalists are new only if they beat it too.
EXTRA = ["predict @1000"]


def extra():
    _, held = panel_and_held_out()
    cands = [c for c in candidates() if c[0] in EXTRA]
    print(f"E5 extra: {len(cands)} candidates x {len(held)} held-out games, seeds 11-15, 1e8 nodes", flush=True)
    run_all(cands, held, "11-15", 100_000_000, RESULTS / "e5-confirm.csv")


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    parts = sys.argv[1:] or ["rung1", "rung2", "confirm", "extra"]
    for part in parts:
        {"rung1": rung1, "rung2": rung2, "confirm": confirm, "extra": extra}[part]()
    print("done", flush=True)
