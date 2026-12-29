"""Topic T1, weak holds, part D: games to order. Wanted: a dice, Goofspiel or two-round signal game that half prediction solves to an
error of 1e-6 of the payoff range in N passes, for N = 1,000, 3,000, 10,000 and 30,000.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who T01 --most 200 -- $PY experiments/th01_orders.py look       # or test, after the opening

HOW. Take a tree of the pool whose solution leaves a player free where play gets to, and add normal noise to its payoffs. The weaker
the noise, the longer the slide to where it holds the player. How long, th_slow.Course says from the run's own state at an error of
1e-4. So the size of the noise is turned until the forecast is N, to 3%. If a rotation gets over the edge on the way, or N can't be had
in 6 turns, the next tree is taken. All of that before the rule goes past the state of the forecast. Then the lab's program runs it.
Out: a line an order in HOME/orders-HALF.jsonl: key "family N", what was built, told, came."""

import io
import math
import sys
import warnings

import numpy as np
import pandas as pd

import th_games as G
import th_pool as P
import th01_run as R

ORDERS, LINE = (1_000, 3_000, 10_000, 30_000), 1e-6
SEEDS = {"look": 921_700, "test": 925_600}                       # one for each try, and the last of them for the order of the trees


def rounds(game):
    """1, or 2 if luck has a turn after somebody's move"""
    moved = np.zeros(len(game.nodes), bool)
    for _, _, e in game.floors:
        moved[game.child[e]] = moved[game.source[e]] | (game.mover[e] >= 2)
    return 1 + bool(moved[game.nodes["kind"] == 1].any())


def order(tree, N, seed):
    """(name, share, forecast): the tree with so much noise, `share` of its range, that the forecast is N. None if that can't be had"""
    share = 1 / N
    for _ in range(6):
        name = P.noisy(tree, share, seed)
        r = R.tell(G.Game.lab(name))
        if "told" not in r or r["high"] > 1:
            return None
        told, wait = r["told"][R.LINES.index(LINE)], N - r["T0"]
        if abs(told / N - 1) <= 0.03:
            return name, share, told, r
        share *= min(max(min(told, 1e6) - r["T0"], 0.05 * wait) / wait, 20.0)                    # the wait goes with 1 / share
        if not 1e-7 < share < 0.1:
            return None
    return None


def main(half):
    t, out, seed = P.table(), P.Lines(R.HOME / f"orders-{half}.jsonl"), SEEDS[half]
    t = t[(t.half == half) & (t.nodes <= 3000) & (t.free_path0 + t.free_path1 > 0)]
    P.check_open(t.index)
    for f, family in enumerate(("liars-dice", "goofspiel", "signal")):
        trees = [x for x in np.random.default_rng(seed + 99).permutation(t.index[t.family == family]) if family != "signal" or rounds(P.load(x)[0]) == 2]
        for n, N in enumerate(ORDERS):
            key = f"{family} {N}"
            for i, tree in enumerate([] if key in out else trees[n::4] + trees[:n:4]):           # four orders, four parts of the list
                if got := order(tree, N, seed + 30 * f + (n + 4 * i) % 30):
                    name, share, told, r = got
                    text = G.lab("run", "--games", name, "--algos", P.RULES["half prediction"], "--est", "full", "--steps", 4 * N, "--points", 100,
                                 "--jobs", 1, "--stop", repr(1e-3 * LINE * G.Game.lab(name).range))
                    run = pd.read_csv(io.StringIO(text), comment="#")
                    at, e = run.steps.values, run.nash_conv_last.values / G.Game.lab(name).range
                    came = float(at[np.flatnonzero(e <= LINE)[0]]) if (e <= LINE).any() else math.inf
                    out.add(key, dict(tree=tree, tries=i + 1, name=name, share=share, T0=r["T0"], told=told, came=came, high=r["high"]))
                    break
            r = out.get(key)
            print(f"{key}: " + (f"{r['tree']} (try {r['tries']}), noise {r['share']:.1e} of the range; from pass {r['T0']} told {r['told']:.0f}, came {r['came']:.0f}: "
                                f"{r['came'] / r['told'] - 1:+.0%}" if r else f"not built, {len(trees)} trees"), flush=True)
    good = [abs(r["came"] / r["told"] - 1) <= 0.1 for r in out.values()]
    print(f"within 10%: {sum(good)} of {len(good)}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1:] not in (["look"], ["test"]):
        sys.exit(__doc__)
    main(sys.argv[1])
