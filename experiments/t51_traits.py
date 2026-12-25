"""Topic 51, exploring: how often exact play mixes in each game, and which games are the same but for the cards' names

    python experiments/t51_traits.py [v1]          -> results/t51b-traits.csv, one row a game

Mixing: the game is solved with the lab's recommended exact rule (UC, as in t49_traits.py) until NashConv is at most 1e-12 of the payoff range or 20,000 passes. An equilibrium need not
be the only one.
  nash_conv, passes   of that solution, over the payoff range
  mix_share           the share of play at places where no action has 98%: the chance of being reached in a game, summed over them, over the same sum over all places
  mix_places, places  how many such places are reached with a chance above 1e-6, and how many places are at all
Kind, from the learner's file alone: who wins the showdown for every pair of private cards and public card. `kind` is the smallest such list over all renamings of the cards, with the bets;
two games of one shape with the same kind are the same game with the cards' names exchanged. `ranking`: the showdowns follow one order of the cards, whatever the public card; `usual`: one
order, but a card that equals the public one beats all others, as without a table when cards are dealt with replacement.
"""

import itertools
import json
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import t51_games as S                                                       # first
import t27_noise

import numpy as np
import pandas as pd

RUN = S.FIRST_HOME.parent / "t49" / "bin" / "t30_run-20261222.exe"               # only run, never written
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"


def solve(game, d):
    subprocess.run([str(RUN), game, UC, "0", "20000", "1e-12", "-", "1", f"{d}/x"], check=True, capture_output=True, creationflags=S.IDLE)
    c, m = pd.read_csv(f"{d}/x.csv").iloc[-1], int(open(f"{d}/x.info").read().split()[1])
    x = np.fromfile(f"{d}/x.bin")
    return x[-2 * m:-m] if c.nash_conv <= c.nash_conv_last else x[-m:], int(c.iteration)


def mixing(game):
    with tempfile.TemporaryDirectory(dir=S.HOME) as d:
        x, passes = solve(game, d)
    t = t27_noise.tree_of(game)
    assert len(x) == t.NS
    pe = t.pe(x)
    reach, at = t.down(pe), np.nonzero(t.dec)[0]
    r = np.bincount(t.infoset[at], reach[at], minlength=t.NI)
    most = np.maximum.reduceat(x, t.off[:t.NI])
    return dict(nash_conv=nash_conv(t, x), passes=passes, mix_share=r[most < .98].sum() / r.sum(), mix_places=int(((most < .98) & (r > 1e-6)).sum()), places=t.NI)


def nash_conv(t, x):
    """Both players' best answers against X, summed, over the payoff range"""
    pe, total = t.pe(x), 0.0
    depth = np.zeros(t.NI, int)
    depth[t.infoset[t.dec]] = t.depth[t.dec]                               # the same for all nodes of an infoset in these games
    for p in (0, 1):
        reach = t.down(np.where(t.eplayer == p, 1.0, pe))                   # chance's and the other's
        value = np.where(t.kind == 0, reach * t.value * (1 - 2 * p), 0.0)
        for d in range(t.depth.max() - 1, -1, -1):
            e = np.nonzero(t.depth[t.eparent] == d)[0]
            mine = t.eplayer[e] == p
            np.add.at(value, t.eparent[e[~mine]], value[t.echild[e[~mine]]])
            q = np.bincount(t.slot[e[mine]], value[t.echild[e[mine]]], minlength=t.NS)
            for i in np.unique(t.infoset[t.eparent[e[mine]]]):
                q[t.off[i]:t.off[i] + t.nact[i]] = np.arange(t.nact[i]) == q[t.off[i]:t.off[i] + t.nact[i]].argmax()
            best = e[mine][q[t.slot[e[mine]]] == 1]
            value[t.eparent[best]] = value[t.echild[best]]
        total += value[0]
    return total / t.range


def kind(path, bets):
    g = json.loads(path.read_text())
    win, cards = {}, int(path.stem.split("_ranks_")[1].split("_")[0])
    for value, own in zip(g["value"], g["own"]):
        if any(s % 3 == 0 for o in own for s in o):                         # somebody folded
            continue
        a, b = (g["inputs"][o[-1] // 3] for o in own)
        one = [x[3:3 + cards].index(1) for x in (a, b)]                     # the player, two rounds, the own card, the public card
        public = [x[3 + cards:3 + 2 * cards].index(1) for x in (a, b)]
        assert public[0] == public[1] and a[0] == 0 and b[0] == 1 and a[2] == b[2] == 1
        key = *one, public[0]
        sign = (value > 0) - (value < 0)
        assert win.setdefault(key, sign) == sign and (sign != 0) == (one[0] != one[1])
    assert len(win) == (cards ** 3 if S.INDEPENDENT else cards * (cards - 1) * (cards - 2))
    keys = sorted(win)
    best = min(tuple(win[p[a], p[b], p[c]] for a, b, c in keys) for p in itertools.permutations(range(cards)))
    def follows(strength):
        return any(all(win[a, b, c] == (strength(p, a, c) > strength(p, b, c)) - (strength(p, a, c) < strength(p, b, c)) for a, b, c in keys) for p in itertools.permutations(range(cards)))
    order, usual = follows(lambda p, a, c: p[a]), follows(lambda p, a, c: p[a] + cards * (a == c))
    return f"{bets}|{int(''.join(str(x + 1) for x in best), 3):x}", order, usual


if __name__ == "__main__":
    S.G.idle()
    meter, rows, begun = S.Meter("traits"), [], time.time()
    d = pd.read_csv(S.DRAWS, keep_default_na=False).set_index("seed")
    for s in S.draws():
        for k in S.SHAPES:
            bets = d.bets[s] if "-" in str(d.bets[s]) else f"{d.bets[s]}-{d.bets[s]}"
            what, order, usual = kind(S.json_of(s, k), bets)
            rows.append(dict(draw=s, cards=k[0], raises=k[1], table=d.table[s], bets=bets, kind=what, ranking=order, usual=usual) | mixing(S.name_of(s, k)))
    t = pd.DataFrame(rows)
    t.to_csv(S.TRAITS, index=False)
    meter.write()
    print(t.groupby(["cards", "raises"]).agg(kinds=("kind", "nunique"), ranking=("ranking", "sum"), usual=("usual", "sum"), worst=("nash_conv", "max"), passes=("passes", "max"), mixing=("mix_places", lambda x: (x > 0).sum()), share=("mix_share", "median")).to_string())
    print(t[(t.cards == 3) & (t.raises == 1)].groupby(["kind", "usual"]).draw.apply(list).to_string())
    print(f"{meter.seconds():.0f} core-seconds, {time.time() - begun:.0f} s")
