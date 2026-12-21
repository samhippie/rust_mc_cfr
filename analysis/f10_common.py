"""Topic 10 follow-ups: shared helpers for analysis/f10_*.py

Reading a `lab cycle` window (the actions file: game, rule, step, infoset, action, sigma, instant,
regret; the infosets file: ..., k, scale, pace). Timing (topic 07's check, kept by topic 10's
p5lab): player 2's regrets recorded at pass t come from the profile recorded at t; player 1's
from its own strategy recorded at t - 1. So for player 1 the strategy series is shifted by one
pass against its regrets before pairing them.

Per infoset over a window (`per_infoset`):
  passes          passes whose strategy moved (|dx|^2 > 1e-18); infosets with fewer than 10 are left out
  g_run           median over the window of the record's k (the rule's running fit) over S (the
                  positive regret sum after the pass)
  pooled_over_S   the unclipped pooled projected fit: sum over moving passes of -(dx.dr - (m.dx)(1.dr))
                  over the sum of |dx|^2 S (S after the pass whose regrets are dr's later end)
  fit_median      median per-pass fit -cross/|dx|^2 over S
  share_negative  share of moving passes whose per-pass fit is below 0
  theta           median of the record's scale (the guess's scale the infoset played)
  white           (1+theta)/((1+theta)^2+theta^2): topic 10's floor for a white push
  c1, c2          lag-1 and lag-2 autocorrelations of the instant regret centred over actions, along
                  its first principal direction (topic 07's follow-up 2, f07_lift.reading)
  push            push_reading(c1, c2, theta): the floor for a push with those autocorrelations
  move            mean L1 change of the strategy a pass
  product_last    the pace's product of factors at the window's last pass (NaN without a pace)
"""

import gzip
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f10")


def white_floor(theta):
    return (1 + theta) / ((1 + theta) ** 2 + theta ** 2)


def push_reading(c1, c2, theta):
    return ((1 + theta) - (1 + 2 * theta) * c1 + theta * c2) / ((1 + theta) ** 2 + theta ** 2 - 2 * theta * (1 + theta) * c1)


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def gz(name):
    """results/NAME -> results/NAME.gz"""
    p = RESULTS / name
    with open(p, "rb") as f, gzip.open(str(p) + ".gz", "wb", compresslevel=9) as g:
        shutil.copyfileobj(f, g)


def load_window(stem, rule=None):
    a = pd.read_csv(SCRATCH / f"{stem}.csv")
    i = pd.read_csv(SCRATCH / f"{stem}.infosets.csv")
    if rule is not None:
        a = a[a.rule == rule]
        i = i[i.rule == rule]
    return a, i


def series(a, i, s, player):
    """for infoset s: sigma, instant, regret (passes x actions), aligned so row t of the strategy
    produced row t of the instant regrets; and the matching rows of k, scale, pace, S"""
    y = a[a.infoset == s]
    sg = y.pivot(index="step", columns="action", values="sigma").to_numpy()
    ins = y.pivot(index="step", columns="action", values="instant").to_numpy()
    reg = y.pivot(index="step", columns="action", values="regret").to_numpy()
    inf = i[i.infoset == s].sort_values("step")
    k, scale, pace = inf.k.to_numpy(), inf.scale.to_numpy(), inf.pace.to_numpy()
    if player == 0:
        sg, ins, reg = sg[:-1], ins[1:], reg[1:]
        k, scale, pace = k[1:], scale[:-1], pace[1:]
    return sg, ins, reg, k, scale, pace


def per_infoset(a, i, min_passes=10):
    rows = []
    for (game, rule), x in a.groupby(["game", "rule"], sort=False):
        info = i[(i.game == game) & (i.rule == rule)]
        player = info.groupby("infoset").player.first()
        for s, _ in x.groupby("infoset"):
            sg, ins, reg, k, scale, pace = series(x, info, s, int(player[s]))
            if sg.shape[1] < 2:
                continue
            dx, dr = np.diff(sg, axis=0), np.diff(ins, axis=0)
            mid = 0.5 * (sg[1:] + sg[:-1])
            sq = (dx * dx).sum(axis=1)
            cross = (dr * dx).sum(axis=1) - (mid * dx).sum(axis=1) * dr.sum(axis=1)
            S = np.maximum(reg, 0).sum(axis=1)
            ok = (sq > 1e-18) & (S[1:] > 0)
            if ok.sum() < min_passes:
                continue
            kt = -cross[ok] / sq[ok]
            Sp = S[1:][ok]
            g_run = np.median(k / np.where(S > 0, S, np.nan))
            th = float(np.median(scale))
            X = ins - ins.mean(axis=1, keepdims=True)
            X = X - X.mean(axis=0)
            c1 = c2 = np.nan
            if np.abs(X).max() > 0:
                _, _, vt = np.linalg.svd(X, full_matrices=False)
                z = X @ vt[0]
                z = z - z.mean()
                if z.std() > 0:
                    c1 = float(np.corrcoef(z[1:], z[:-1])[0, 1])
                    c2 = float(np.corrcoef(z[2:], z[:-2])[0, 1])
            rows.append(dict(game=game, rule=rule, infoset=int(s), player=int(player[s]) + 1, actions=sg.shape[1], passes=int(ok.sum()),
                             g_run=float(g_run), pooled_over_S=float(-cross[ok].sum() / (sq[ok] * Sp).sum()),
                             fit_median=float(np.median(kt / Sp)), share_negative=float((kt < 0).mean()), theta=th,
                             white=white_floor(th), c1=c1, c2=c2, push=push_reading(c1, c2, th) if np.isfinite(c1) else np.nan,
                             move=float(np.abs(dx).sum(axis=1).mean()), product_last=float(pace[-1]) if len(pace) else np.nan))
    return pd.DataFrame(rows)
