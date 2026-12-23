"""Topic 17: what can be known of a game before solving it -> results/t17-traits.csv

    python experiments/t17_traits.py [check]

The rules' numbers, the transforms, the tree's part of `lab features`, and topic 01's traits (t01_profiles.traits) at two cheap strategies:
plain CFR's average and PDCFR+'s last strategy after 100 iterations, computed here with whole-array passes. `check` compares those traits with
topic 01's own on some of its games.
"""

import io
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import t17_runs
import t27_noise
import t34_runs
from t27_noise import t08
from t34_runs import RESULTS, room

import t01_profiles as t01  # noqa: E402  (last: it puts analysis/, with modules of the same names, first on the path)

VIEWS = str(t34_runs.HOME.parent / "t29" / "bin" / "t29_views-d76e79e+t29b.exe")
TREE = ["nodes", "infosets", "mean_actions", "max_actions", "depth", "histories_per_infoset", "max_histories", "chance_share", "chance_branching", "uniform_mean", "uniform_std",
        "uniform_abs", "uniform_draw", "uniform_length", "uniform_nash_conv"]
KEEP = ["mix_share", "gap_near_0.01", "gap_near_0.001", "gap_median", "gap_mean", "belief_H", "belief_Hn", "evpi", "evpi_max", "support_played", "support_wouldbe"]


def regrets(t, sigma, p):
    """Player p's counterfactual regrets by slot"""
    pe = t.pe(sigma)
    v = t.up(pe, t.leaf) * (1 if p == 0 else -1)
    others = t.down(np.where(t.eplayer == p, 1.0, pe))
    own = np.nonzero(t.eplayer == p)[0]
    w = others[t.eparent[own]]
    return np.bincount(t.slot[own], w * (v[t.echild[own]] - v[t.eparent[own]]), minlength=t.NS)


def match(t, r):
    r = np.maximum(r, 0)
    total = np.bincount(t.slot_inf, r, minlength=t.NI)[t.slot_inf]
    return np.where(total > 0, r / np.where(total > 0, total, 1), 1 / t.nact[t.slot_inf])


def own_reach(t, sigma):
    """Each slot's infoset's own reach"""
    pe, out = t.pe(sigma), np.zeros(t.NI)
    for p in (0, 1):
        x = t.down(np.where(t.eplayer == p, pe, 1.0))
        mine = t.player == p
        out[mine] = x[t.rep[mine]]
    return out[t.slot_inf]


def cfr100(t, n=100):
    """Plain CFR's average: players in turn, equal weights"""
    R, sums = np.zeros(t.NS), np.zeros(t.NS)
    sigma = match(t, R)
    for _ in range(n):
        for p in (0, 1):
            r = regrets(t, sigma, p)
            mine = t.slot_player == p
            sums[mine] += (own_reach(t, sigma) * sigma)[mine]
            R += r
            sigma = np.where(mine, match(t, R), sigma)
    total = np.bincount(t.slot_inf, sums, minlength=t.NI)[t.slot_inf]
    return np.where(total > 0, sums / np.where(total > 0, total, 1), 1 / t.nact[t.slot_inf])


def pdcfr100(t, n=100, alpha=2.3):
    """PDCFR+'s last strategy: the one the next iteration would play (t01_profiles.pdcfr_last)"""
    d = lambda k: k ** alpha / (k ** alpha + 1)  # noqa: E731
    R, m = np.zeros(t.NS), np.zeros(t.NS)
    for k in range(1, n + 1):
        if k > 1:
            R *= d(k - 1)
        sigma = match(t, R + m)
        for p in (0, 1):
            mine = t.slot_player == p
            r = regrets(t, sigma, p)
            R, m = np.where(mine, np.maximum(R + r, 0), R), np.where(mine, r, m)
            sigma = np.where(mine, match(t, R + m), sigma)
    return match(t, R * d(n) + m)


def nash_conv(t, sigma):
    """Over the range"""
    total = 0.0
    for p in (0, 1):
        pe = t.pe(sigma)
        others = t.down(np.where(t.eplayer == p, 1.0, pe))
        v = t.leaf * (1 if p == 0 else -1)
        for level in reversed(t.levels):                                   # an infoset's histories are at one depth here
            par, ch, own = t.eparent[level], t.echild[level], t.eplayer[level] == p
            np.add.at(v, par[~own], pe[level][~own] * v[ch[~own]])
            e = level[own]
            q = np.bincount(t.slot[e], others[t.eparent[e]] * v[t.echild[e]], minlength=t.NS)
            order = np.lexsort((-q, t.slot_inf))
            best = np.zeros(t.NS, bool)
            best[order[np.r_[True, np.diff(t.slot_inf[order]) > 0]]] = True
            np.add.at(v, t.eparent[e], np.where(best[t.slot[e]], v[t.echild[e]], 0.0))
        total += v[0]
    return total / t.range


def rules(game):
    """The base's numbers, and each transform as present (with its first number)"""
    base, *transforms = game.split("+")
    row, name = {}, "leduc:ranks=3" if base == "leduc" else base
    text = subprocess.run([VIEWS, name], capture_output=True, text=True).stdout.split("\n")[0]
    for key, v in re.findall(r"(\w+): (Some\(\d+\)|None|true|false|\[[\d, ]+\]|-?[\d.]+)", text):
        if key == "table":
            row["rule_table"] = int(v != "None")
        elif key == "bets":
            bets = [int(b) for b in re.findall(r"\d+", v)]
            row["rule_first_bet"], row["rule_last_bet"] = bets[0], bets[-1]
        elif v in ("true", "false"):
            row[f"rule_{key}"] = int(v == "true")
        elif key != "seed" and re.fullmatch(r"-?[\d.]+", v):
            row[f"rule_{key}"] = float(v)
    for x in transforms:
        kind, *numbers = x.split(":")
        row[f"with_{kind}"], row[f"size_{kind}"] = 1, float(numbers[0])
    return row


def one(game):
    with tempfile.TemporaryDirectory() as tmp:
        raw = t08.export(game, tmp)
    slow, fast = t01.Tree(raw), t08.Tree(raw)
    row = dict(game=game, **rules(game))
    for name, sigma in (("cfr100", cfr100(fast)), ("pdcfr100", pdcfr100(fast))):
        x, _ = t01.traits(slow, {i: sigma[fast.off[i]:fast.off[i] + fast.nact[i]] for i in range(fast.NI)})
        row |= {f"{name}_{k}": x[k] for k in KEEP} | {f"{name}_nash_conv": np.log10(max(nash_conv(fast, sigma), 1e-17))}
    return row


def check():
    old = pd.read_csv(RESULTS / "t01-traits.csv.gz").set_index(["game", "profile"])
    for g in ("leduc", "duel:seed=11", "duel:seed=38", "signal:seed=10", "signal:seed=63", "signal:seed=45"):
        new = one(g)
        for p in ("cfr100", "pdcfr100"):
            if (g, p) in old.index:
                a = old.loc[(g, p)]
                gaps = {k: abs(new[f"{p}_{k}"] - a[k]) for k in KEEP}
                worst = max(gaps, key=gaps.get)
                span = t27_noise.tree_of(g).range
                print(f"{g:18} {p:9} largest gap {gaps[worst]:.1e} ({worst}); NashConv {10 ** new[f'{p}_nash_conv']:.8e}, topic 01's {a.nash_conv:.8e} (over the range: {a.nash_conv / span:.8e})")


if __name__ == "__main__":
    t27_noise.idle()
    if sys.argv[1:] == ["check"]:
        check()
        sys.exit()
    names = t17_runs.games().sort_values("nodes", ascending=False).game.tolist()
    with ProcessPoolExecutor(min(room(), 6), initializer=t27_noise.idle) as pool:
        d = pd.DataFrame(pool.map(one, names, chunksize=4))
    out = subprocess.run([t17_runs.LAB, "features", *names, "--solve", "1", "--probe", "1", "--jobs", "4"], check=True, capture_output=True, text=True, creationflags=0x40).stdout
    f = pd.read_csv(io.StringIO(out), comment="#")[["game", *TREE]].rename(columns={k: f"tree_{k}" for k in TREE})
    d = d.merge(f, on="game", validate="1:1")
    d.to_csv(RESULTS / "t17-traits.csv", index=False)
    print(d.shape, "missing by column:", d.isna().mean().round(2)[lambda x: (x > 0) & ~x.index.str.startswith(("rule_", "with_", "size_"))].to_dict())
