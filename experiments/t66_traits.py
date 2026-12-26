"""Topic 66: how widely play is spread and how much luck the payoffs hold, for each game, from its tree. No player runs

    python experiments/t66_traits.py old       topic 53's 60 games: with the exact policy (stored games) and with plain CFR's -> results/t66-old.csv
    python experiments/t66_traits.py new       the 223 unsettled games of topics 34 and 35 with plain CFR's -> results/t66-traits.csv

POLICY. The lab's plain CFR (topic 08's Tree.cfr: alternating, uniform weights), averaged policy after 100 full passes. `cfr` is its NashConv over the payoff range, G what both players gain by seeing everything
against it (topic 11's code).
TRAITS, summed over places with two moves or more that chance and the opponent let play reach:
  K (count)       root of r, with r the chance that chance and the opponent let play come there (the player's own moves not counted)
  S (noise sum)   root of r x spread. Spread: standard deviation of the final payoff over the range, given place and move, both players going on by the policy; the variances' mean over the legal moves, then the root
  Z = S / K       the spread alone, a mean weighted by the root of r
What is there isn't made again.
"""

import re
import sys
import tempfile
import time

import t65_core as C                                                        # sets one thread before numpy comes

import numpy as np
import pandas as pd

import dropped_moves
import t08_noise
import t11_traits

LAB, HOME = C.DATA / "t35/bin/lab-2982ba6+t35.exe", C.T66
OLD, NEW = C.RESULTS / "t66-old.csv", C.RESULTS / "t66-traits.csv"
STORED = C.DATA / "t53"


def tree_of(name):
    assert name not in C.HELD, name
    (HOME / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME / "tmp") as tmp:
        C.program(LAB, "export", name, f"{tmp}/tree.bin")
        return t08_noise.Tree(t08_noise.equilibria.load(f"{tmp}/tree.bin"))


def add_up(r, var, moves):
    """r: the others' reach of each place; var: the variances' sum over its legal moves; moves: how many"""
    use = (moves > 1) & (r > 1e-15)
    root = np.sqrt(r[use])
    S, K = float((root * np.sqrt(var[use] / moves[use])).sum()), float(root.sum())
    return dict(S=S, K=K, Z=S / K, choices=int(use.sum()))


def from_tree(t, sigma):
    pe, u = t.pe(sigma), t.leaf / t.range
    one, two = t.up(pe, u), t.up(pe, u * u)
    r, a, b = np.zeros(t.NI), np.zeros(t.NS), np.zeros(t.NS)
    for p in (0, 1):
        others = t.down(np.where(t.eplayer == p, 1.0, pe))
        e, h = np.flatnonzero(t.eplayer == p), np.flatnonzero(t.kind == 2 + p)
        w = others[t.eparent[e]]
        r += np.bincount(t.infoset[h], others[h], t.NI)
        a += np.bincount(t.slot[e], w * one[t.echild[e]], t.NS)
        b += np.bincount(t.slot[e], w * two[t.echild[e]], t.NS)
    q = np.maximum(r, 1e-300)[t.slot_inf]
    return add_up(r, np.bincount(t.slot_inf, np.maximum(b / q - (a / q) ** 2, 0), t.NI), t.nact)


def from_endings(g, q):
    """The same from a stored game (dropped_moves.Game) and a policy, ending by ending: a second way"""
    f, r = g.plans(q)
    w = np.zeros((3, g.none))
    for p in (0, 1):
        m, v = g.chance * r[1 - p], g.value / g.range
        for x in g.way[p].T[::-1]:
            ok = x < g.none
            for k in range(3):
                w[k] += np.bincount(x[ok], (m * v ** k)[ok], g.none)
            m = m * f[x]
    w = w.reshape(3, g.n, g.A)
    d = np.maximum(w[0], 1e-300)
    var = np.where(g.mask & (w[0] > 0), np.maximum(w[2] / d - (w[1] / d) ** 2, 0), 0).sum(1)
    return add_up(w[0].max(1), var, g.mask.sum(1))


def rest(t, avg):
    """The policy's own error, G, and sizes"""
    G = sum((t11_traits.clairvoyant(t, p, avg) - t.best_response(p, avg)) / t.range for p in (0, 1))
    return dict(nodes=t.n, infosets=t.NI, range=t.range, cfr=t.nash_conv(avg), G=float(G))


def in_slots(g, t, avg):
    """The tree's policy in the slots of the stored game"""
    q = np.zeros((g.n, g.A))
    for i, l in enumerate(g.legal):
        q[i, l] = avg[t.off[i]:t.off[i] + t.nact[i]]
    return q


def kept(path, names, make):
    """Makes the missing rows in turns of under a minute"""
    d = pd.read_csv(path) if path.exists() else pd.DataFrame()
    left = [n for n in names if d.empty or n not in set(d.game)]
    while left:
        with C.turn(HOME, 60):
            begun, rows = time.time(), []
            while left and time.time() - begun < 30:
                rows.append(make(left.pop(0)))
            d = pd.concat([d, pd.DataFrame(rows)], ignore_index=True)
            d.to_csv(path, index=False)
    print(f"{path.name}: {len(d)} games")
    return d


def one_old(name):
    stem = re.sub("[^a-z0-9.]+", "_", name)
    g = dropped_moves.Game(STORED / f"games/{stem}.json")
    exact = np.fromfile(STORED / f"exact/{stem}.f64").reshape(g.n, g.A)
    t = tree_of(name)
    avg, _ = t.cfr(100)
    a, b, c = from_endings(g, exact), from_tree(t, avg), from_endings(g, in_slots(g, t, avg))
    off = max(abs(b[k] / c[k] - 1) for k in ("S", "K", "Z", "choices"))
    return dict(game=name) | rest(t, avg) | {f"{k}_exact": v for k, v in a.items()} | {f"{k}_cfr": v for k, v in b.items()} | dict(two_ways=off)


def one_new(name):
    t = tree_of(name)
    avg, _ = t.cfr(100)
    return dict(game=name) | rest(t, avg) | from_tree(t, avg)


def unsettled():
    """The 103 of topic 34 and the 120 of topic 35, with family and origin"""
    a = pd.read_csv(C.RESULTS / "t34-kinds.csv")
    b = pd.read_csv(C.RESULTS / "t35-games.csv")
    a, b = a[~a.pure], b[(b.set == "new") & ~b.settled]
    d = pd.DataFrame(dict(game=[*a.game, *b.game], origin=["t34"] * len(a) + ["t35"] * len(b)))
    d["family"] = d.game.str.extract(r"^([a-z-]+)")[0]
    d["base"] = d.game.str.split("+").str[0]
    assert len(a) == 103 and len(b) == 120 and d.game.is_unique and not C.HELD & set(d.game)
    return d


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("old", "new"):
        sys.exit(__doc__)
    with C.job(HOME, f"traits {what}"):
        if what == "old":
            d = kept(OLD, pd.read_csv(C.RESULTS / "t60-numbers.csv").game.tolist(), one_old)
            print(f"tree and endings give the same traits up to {d.two_ways.max():.1e}")
        else:
            kept(NEW, unsettled().game.tolist(), one_new)
