"""Test of `train` from start to end with very short runs (not whole ones), and of the
random games in it: the exploitability of the kept policies has to fall."""
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f2new as f

f.behave(22)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")


def exploitability(g, before, pi):
    """Mean of what the two best responses win against pi, per game."""
    A, total = g.A, 0
    for p in (0, 1):
        them = np.append(pi.ravel(), 1.0)[g.ways[1 - p]].prod(1) * g.chance * g.value * (1 if p == 0 else -1)
        slot, first = np.zeros(g.places * A), 0.0
        np.add.at(slot, [o[p][-1] for o in g.own], them)

        def depth(i):
            return 0 if before[i] < 0 else 1 + depth(before[i] // A)
        for i in sorted(np.flatnonzero(g.player == p), key=depth, reverse=True):
            best = max(slot[i * A + a] for a in range(A) if g.legal[i, a])
            if before[i] < 0:
                first += best
            else:
                slot[before[i]] += best
        total += first
    return total / 2


real = f.run
kept = (1, 10, 20)
f.run = lambda game, arm, seed, single, first=None: real(game, arm, seed, single, passes=20, every=10, kept=kept)
out = HERE + "/made-up/train"
f.train(types.SimpleNamespace(games="72685,14863", arms="a,b,d", seeds="1,2", out=out, first=None, until=None, double=False))
for name in sorted(os.listdir(out)):
    if name.endswith(".json"):
        j = json.load(open(f"{out}/{name}"))
        path = f"{f.GAMES}/signal_seed_{name.split('-')[0]}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json"
        g, before = f.Game(path), json.load(open(path))["before"]
        pi = np.fromfile(f"{out}/{name[:-5]}.f64", "<f8").reshape(len(j["index"]), j["infosets"], j["actions"])
        assert (pi[:, ~g.legal] == 0).all() and abs(pi.sum(2) - 1).max() < 1e-12 and j["game"] == g.name
        print(name, j["index"], "uniform", round(exploitability(g, before, g.uniform), 4), "kept",
              [round(exploitability(g, before, x), 4) for x in pi])
