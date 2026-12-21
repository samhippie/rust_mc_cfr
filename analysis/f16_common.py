"""Topic 16 follow-ups: shared helpers for analysis/f16_*.py

Scores: log10 min(answer, last iterate) NashConv at the budget, floored at 2e-15 x the payoff range
(rel2, the decision floor) and at 1e-15 (abs, reported alongside). Payoff ranges: results/e4-corpus.csv
for the corpus's 276 games, results/f16-ranges.csv for the held-out games (written once from `lab info`
with the pinned binary, so the analyses read only CSV files after that); a scaled copy `G+scale:K` has
K times G's range.

Copies: a rule's runs on rounding copies of a game (the game scaled by K = 1 + k 1e-10, or the
re-check's shifted copies) are compared with experiments/../analysis/rep2_tables.py's `compare`:
geometric-mean ratio over games, 5-95% band over 20,000 draws of one copy per game and rule, wins and
losses in every copy (by more than 0.01 in log10).
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
FLOORS = ("rel2", "abs")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# topic 16's driver and the re-check's table code, loaded by path (analysis/ and experiments/ share names)
t16 = _load("t16_driver", ROOT / "experiments" / "t16_literature.py")
rep2 = _load("rep2_tables_mod", ROOT / "analysis" / "rep2_tables.py")


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def read(name, **kw):
    return pd.read_csv(source(name), **kw)


def gzip_copy(path):
    """results/X.csv -> results/X.csv.gz (rewritten only when the contents changed)"""
    path = Path(path)
    packed = Path(str(path) + ".gz")
    if packed.exists():
        with gzip.open(packed, "rb") as old:
            if old.read() == path.read_bytes():
                return
    with open(path, "rb") as src, gzip.open(packed, "wb") as dst:
        shutil.copyfileobj(src, dst)


def base_and_scale(game):
    base, _, k = str(game).partition("+scale:")
    return base, (k or "1")


def ranges():
    """game (unscaled) -> payoff max - min"""
    c = read("e4-corpus.csv")
    out = dict(zip(c.game, c.payoff_max - c.payoff_min))
    if source("f16-ranges.csv").exists():
        h = read("f16-ranges.csv")
        out.update(zip(h.game, h.range))
    return out


def score(nc, ncl, rng, floor):
    lo = {"abs": 1e-15, "rel2": 2e-15 * np.asarray(rng, float), "rel": 5e-16 * np.asarray(rng, float)}[floor]
    return np.log10(np.maximum(np.minimum(nc, ncl), lo))


def halves():
    return t16.halves()


def stalled():
    import e11
    return list(e11.stuck_games())


def heavy8():
    import rep_shift
    return rep_shift.stalled_split()[1]


def last_rows(d, budget):
    """each run's last checkpoint within the budget (run = game string, rule)"""
    d = d[d.steps <= budget + 5]
    return d.loc[d.groupby(["game", "rule"]).steps.idxmax()]


def finals(d, budget, rename=None, copy_of=None):
    """lab-run curves -> one row per (base game, rule, copy) with both floors; `copy` is the scale"""
    last = last_rows(d, budget).copy()
    rng = ranges()
    bs = last.game.map(base_and_scale)
    last["base"] = [b for b, _ in bs]
    last["copy"] = [k for _, k in bs] if copy_of is None else copy_of
    last["range"] = [rng[b] * float(k) if b in rng else np.nan for b, k in bs]
    if rename:
        last["rule"] = last.rule.map(lambda r: rename.get(r, r))
    for f in FLOORS:
        last[f] = score(last.nash_conv, last.nash_conv_last, last["range"], f)
    return last.rename(columns={"game": "game_string"}).rename(columns={"base": "game"})


def rep_finals(d, rule_names):
    """the re-check's rep-*.csv rows (audit_shift or lab run copies) -> the same layout; copy = scale/shift"""
    d = d.copy()
    d["scale"] = d["scale"].astype(str)
    d["copy"] = d["scale"] + "/" + d["shift"].astype(int).astype(str)
    rng = ranges()
    d["range"] = [rng[g] * float(k) for g, k in zip(d.game, d["scale"])]
    d["rule"] = d.rule.map(lambda r: rule_names.get(r, r))
    for f in FLOORS:
        d[f] = score(d.nash_conv, d.nash_conv_last, d["range"], f)
    return d


def compare(d, games, a, b, floor, seed=20261221):
    """rep2_tables.compare on a frame with game, rule, copy and floor columns (rule names as given);
    copy '1/0' or '1' first where present, so 'base' is the unscaled, unshifted copy"""
    d = d.assign(_o=(~d["copy"].astype(str).isin(["1", "1/0"])).astype(int)).sort_values(["game", "rule", "_o", "copy"])
    names = {a: "A", b: "B"}
    x = d[d.rule.isin([a, b])].assign(rule=lambda v: v.rule.map(names))
    return rep2.compare(x, list(games), "A", "B", floor, np.random.default_rng(seed))


def fmt_ratio(c):
    """'ratio (lo-hi)' from a compare() result (log10 means)"""
    if c is None:
        return "-"
    return f"{10 ** c['allmean']:.3g} ({10 ** c['lo']:.3g}-{10 ** c['hi']:.3g})"


def copies_per_game(d, rule, games):
    x = d[(d.rule == rule) & d.game.isin(games)].groupby("game")["copy"].nunique()
    return f"{x.min()}" if len(x) and x.min() == x.max() else (f"{x.min()}-{x.max()}" if len(x) else "0")
