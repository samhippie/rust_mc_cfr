"""Topic 14 follow-ups: shared loading and comparison helpers for analysis/f14_*.py

Scores: log10 min(average, last iterate) NashConv at the budget (the last checkpoint at most 5
past it), floored at 2e-15 x the payoff range (rel2, the decision floor) and at 1e-15 (abs,
reported alongside). Copies: a rule's rounding copies of a game (this round's `lab run` on
`GAME+scale:K`, precise scoring; the rounding re-check's audit_shift copies, shifted payoffs,
plain scoring; topic 09's scaled copies, precise). A ratio is the geometric mean over games of
the first rule's NashConv over the second's, with its 5-95% band over 20,000 draws of one copy
per game and rule (analysis/rep_tables.py's method); a game is won in every copy when the first
rule's worst copy beats the second's best by more than 0.01 (log10).
"""

import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/bin/lab-f14.exe"
TOL = 0.01
DRAWS = 20_000
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = {
    "UCF": rep_shift.RULES["ucf"],
    "UC": rep_shift.RULES["uc"],
    "UNDO": rep_shift.RULES["undo"],
    "GROW": rep_shift.RULES["grow"],
    "FLIP": f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/pacefreeflip:0.2:20{T}",
    "GROWOFF": f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5/pacegrowoff{T}",
    "APC5": f"pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001/apc:5{T}",
    "APC9": f"pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001/apc:9{T}",
    "MIREL": f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/mi:local:rel{T}",
    "NOGUESS": f"pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001{T}",
    "APC9-alone": f"pdcfr+/apc:9{T}",
}
KEY = {v: k for k, v in RULES.items()}
REP_KEY = {"ucf": "UCF", "uc": "UC", "undo": "UNDO", "grow": "GROW", "grow2": "GROW2"}


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


@lru_cache(maxsize=None)
def payoff_range(game):
    text = subprocess.run([LAB, "info", game], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
    cells = [c.strip() for c in text[1].split(",")]
    return float(cells[-2]) - float(cells[-3])


def split_scale(gs):
    base, _, k = gs.partition("+scale:")
    return base, (k or "1")


def lab_runs(names, budget=None, src="scale"):
    """this round's lab run files (results/f14-<name>.csv): one row per run at its budget, and
    the full trajectories"""
    frames = [pd.read_csv(source(f"f14-{n}.csv")) for n in names]
    d = pd.concat(frames, ignore_index=True)
    d["rule_key"] = d.rule.map(KEY).fillna(d.rule)
    parts = d.game.map(split_scale)
    d["base"] = [p[0] for p in parts]
    d["copy"] = [f"{src}:{p[1]}" for p in parts]
    return d


def finals(d, budget_of):
    """the last checkpoint within budget + 5 of each run"""
    b = d.base.map(budget_of) if callable(budget_of) else budget_of
    x = d[d.steps <= b + 5]
    last = x.loc[x.groupby("run_id").steps.idxmax()]
    return pd.DataFrame({"game": last.base, "rule": last.rule_key, "copy": last["copy"], "steps": last.steps,
                         "nash_conv": last.nash_conv, "nash_conv_last": last.nash_conv_last})


def rep_rows(file, rules=None, steps=None):
    """a rounding re-check file (audit_shift copies: shift 0..4, scale)"""
    d = pd.read_csv(source(file), dtype={"scale": str})
    if steps is not None and "steps" in d:
        d = d[d.steps == steps]
    d = d[d.rule.isin(REP_KEY if rules is None else rules)]
    return pd.DataFrame({"game": d.game, "rule": d.rule.map(REP_KEY), "copy": "rep:" + d["scale"].astype(str) + "/" + d["shift"].astype(str),
                         "nash_conv": d.nash_conv, "nash_conv_last": d.nash_conv_last})


def f09_sens(rule_keys=("UCF", "UC", "UNDO")):
    """topic 09's five scaled copies of E18's sensitive seven and duel:seed=53 at 50,000 (precise)"""
    rows = []
    for k in ("1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"):
        d = pd.read_csv(source(f"f09-sens-run-{k}.csv"))
        want = {RULES[r]: r for r in rule_keys}
        d = d[d.rule.isin(want) & (d.steps <= 50_005)]
        last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
        rows.append(pd.DataFrame({"game": last.game.map(lambda g: split_scale(g)[0]), "rule": last.rule.map(want),
                                  "copy": f"scale:{k}", "nash_conv": last.nash_conv, "nash_conv_last": last.nash_conv_last}))
    return pd.concat(rows, ignore_index=True)


def scored(d):
    d = d.copy()
    d["range"] = d.game.map(payoff_range)
    best = np.minimum(d.nash_conv, d.nash_conv_last)
    d["rel2"] = np.log10(np.maximum(best, 2e-15 * d["range"]))
    d["abs"] = np.log10(np.maximum(best, 1e-15))
    d["avg_rel2"] = np.log10(np.maximum(d.nash_conv, 2e-15 * d["range"]))
    return d


def arrays(d, rule, games, f):
    x = d[(d.rule == rule) & d.game.isin(games)]
    return {g: v[f].to_numpy() for g, v in x.groupby("game")}


def compare(d, a, b, games=None, f="rel2", seed=20261221):
    """ratio of a over b with its band, per-game outcomes and the 10x counts"""
    rng = np.random.default_rng(seed)
    games = sorted(set(d.game)) if games is None else games
    A, B = arrays(d, a, games, f), arrays(d, b, games, f)
    common = sorted(set(A) & set(B))
    n = len(common)
    gm = np.zeros(DRAWS)
    for g in common:
        gm += A[g][rng.integers(0, len(A[g]), DRAWS)] - B[g][rng.integers(0, len(B[g]), DRAWS)]
    gm /= max(n, 1)
    lo, hi = np.percentile(gm, [5, 95])
    mean = np.mean([A[g].mean() - B[g].mean() for g in common]) if n else np.nan
    out = dict(n=n, ratio=10 ** mean, lo=10 ** lo, hi=10 ** hi, p_ahead=float((gm < 0).mean()), win=[], lose=[], ten_every=[], ten_median=[],
               ten_some=[], ten_b_every=[], ten_b_median=[])
    for g in common:
        x, y = A[g], B[g]
        if x.max() < y.min() - TOL:
            out["win"].append(g)
        elif x.min() > y.max() + TOL:
            out["lose"].append(g)
        if x.min() > y.max() + 1:
            out["ten_every"].append(g)
        if np.median(x) > np.median(y) + 1:
            out["ten_median"].append(g)
        if x.max() > y.min() + 1:
            out["ten_some"].append(g)
        if y.min() > x.max() + 1:
            out["ten_b_every"].append(g)
        if np.median(y) > np.median(x) + 1:
            out["ten_b_median"].append(g)
    return out


def spread(d, rule, game, f="rel2"):
    x = d[(d.rule == rule) & (d.game == game)][f].to_numpy()
    if len(x) == 0:
        return "-"
    return f"{x.min():.2f} / {np.median(x):.2f} / {x.max():.2f} ({len(x)})"


def fmt(x):
    return f"{x:.3g}"


def ratio_row(label, c):
    return (f"| {label} | {c['n']} | {fmt(c['ratio'])} | {fmt(c['lo'])} to {fmt(c['hi'])} | {c['p_ahead']:.0%} | {len(c['win'])} / {len(c['lose'])} | "
            f"{len(c['ten_every'])} / {len(c['ten_median'])} | {len(c['ten_b_every'])} / {len(c['ten_b_median'])} |")


RATIO_HEAD = ["| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | "
              "First 10x behind: every copy / medians | Second 10x behind: every copy / medians |",
              "|---|---|---|---|---|---|---|---|"]
