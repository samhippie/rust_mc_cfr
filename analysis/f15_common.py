"""Topic 15 follow-ups: shared helpers for analysis/f15_*.py

Scores: log10 min(average, last iterate) NashConv, floored at 2e-15 x the payoff range (rel2, the
decision floor) and at 1e-15 (abs, reported alongside). Payoff ranges come from results/f15-ranges.csv
(written once from `lab info` with the pinned binary, so the analyses read only CSV files after that).
AUC: P(a positive scores above a negative), ties counted half; its 5-95% band from 20,000 bootstrap
resamples of the positives and of the negatives separately.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f15/bin/lab-e680980.exe"
RANGES = RESULTS / "f15-ranges.csv"
SPREADING = ["leduc:bets=2-2", "duel:seed=27", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "signal:seed=9"]


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def read(name, **kw):
    return pd.read_csv(source(name), **kw)


def ranges(games=()):
    """game -> payoff max - min; games missing from results/f15-ranges.csv(.gz) are added from `lab info`"""
    have = read("f15-ranges.csv") if source("f15-ranges.csv").exists() else pd.DataFrame(columns=["game", "range"])
    known = dict(zip(have.game, have.range))
    missing = [g for g in dict.fromkeys(games) if g not in known]
    if missing:
        for g in missing:
            text = subprocess.run([LAB, "info", g], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
            cells = [c.strip() for c in text[1].split(",")]
            known[g] = float(cells[-2]) - float(cells[-3])
        pd.DataFrame({"game": list(known), "range": list(known.values())}).sort_values("game").to_csv(RANGES, index=False)
        gzip_copy(RANGES)
        print(f"added {len(missing)} ranges to {RANGES.name}", file=sys.stderr)
    return pd.Series(known)


def score(nc, ncl, rng, floor):
    lo = {"abs": 1e-15, "rel2": 2e-15 * np.asarray(rng, float)}[floor]
    return np.log10(np.maximum(np.minimum(nc, ncl), lo))


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def auc_band(pos, neg, draws=20_000, seed=15):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        p = pos[rng.integers(0, len(pos), len(pos))]
        n = neg[rng.integers(0, len(neg), len(neg))]
        out[i] = auc(p, n)
    lo, hi = np.percentile(out, [5, 95])
    return float(lo), float(hi)


def gzip_copy(path):
    """results/X.csv -> results/X.csv.gz (rewritten only when the contents changed)"""
    import gzip
    import shutil
    path = Path(path)
    packed = Path(str(path) + ".gz")
    if packed.exists():
        with gzip.open(packed, "rb") as old:
            if old.read() == path.read_bytes():
                return
    with open(path, "rb") as src, gzip.open(packed, "wb") as dst:
        shutil.copyfileobj(src, dst)


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{d}f}"
