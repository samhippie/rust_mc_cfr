"""T52, follow-up F1 (topics/theory/side-1/F1.md): does a real deal of two-card hands make the end longer, for half prediction and for UC?

    python th52_f1.py FIRST_SEED OUT RANKS RULE k,k ...         RANKS: 6 (24 cards) or 13 (52). RULE: count, half or uc. One line of JSON a game, lines that are there aren't made again

One round of betting, ante 1, up to two bets, each place in the tree with its own size: 0.25 to 1.5 of the pot, even in the logarithm, generator FIRST_SEED + k. Both arms and both decks share the sizes.
Hands: two cards. A pair beats high cards, then the higher card, then the lower one. Suits decide nothing, so hands that differ in suits alone are one class.
"""
import json
import os
import sys
import time
from dataclasses import replace
from math import comb

import numpy as np

import th52_games as P
from th52_games import G

HERE = "F:/claude-hdd-scratch/theory/T52/f1/"
HALF = replace(G.RULES["pdcfr+"], theta=0.5)
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"               # wiki/rules/ucf.md
MOST, EVERY, MARKS = 10_000, 10, (1e-3, 1e-4, 1e-5)
ARMS = ("real", "independent")


def classes(ranks):
    """pairs of ranks (higher, lower), from the weakest hand to the strongest"""
    return sorted(((a, b) for a in range(ranks) for b in range(a + 1)), key=lambda h: (h[0] == h[1], h))


def ways(h, left):
    """in how many ways hand h can be dealt if left[r] cards of rank r are there"""
    a, b = h
    return comb(left[a], 2) if a == b else left[a] * left[b]


def deals(ranks, suits=4):
    """D[i, j]: number of ways to deal class i to player 1 and then class j to player 2 from one deck. Whole numbers"""
    C, full = classes(ranks), [suits] * ranks
    D = np.zeros((len(C), len(C)), np.int64)
    for i, h in enumerate(C):
        left = full.copy()
        for r in h:
            left[r] -= 1
        D[i] = [ways(h, full) * ways(g, left) for g in C]
    return D


def sizes(seed):
    at = P.places(2)
    return dict(zip(at, np.exp(np.random.default_rng(seed).uniform(np.log(0.25), np.log(1.5), len(at))).tolist()))


def pair(ranks, size, suits=4):
    """{arm: game}. Independent: the same classes with the same chances for either player, but each pair of classes as if dealt from two decks"""
    D = deals(ranks, suits)
    own = D.sum(1)
    assert (own == D.sum(0)).all()
    u, tree = P.by_rank(range(len(D))), P.betting(2, size.__getitem__)
    return {arm: P.poker(tree, u, W, f"f1/{ranks}/{arm}") for arm, W in (("real", D / D.sum()), ("independent", np.outer(own, own) / float(D.sum()) ** 2))}


def errors(game, rule, most=MOST, every=EVERY):
    """(passes, error of the last strategies then, as a share of the payoff range), looked at every `every` passes.
    UC tries restarts, and each try counts as a pass, so the lab's program answers up to a few passes after the one asked for: that later pass is what counts here"""
    if rule == "half":
        e = []
        G.run(game, HALF, most, lambda t, r: e.append(game.nash_conv(game.plans(r.current())) / game.range) if t % every == 0 else None)
        return np.arange(every, most + 1, every), np.array(e)
    os.makedirs(HERE, exist_ok=True)
    path = game.save(f"{HERE}{os.getpid()}.tree")
    asked = np.arange(every, most + 1, every)
    try:
        out = G.lab("run", "--games", f"file:{path}", "--algos", rule, "--est", "full", "--steps", most, "--at", ",".join(map(str, asked)), "--jobs", 1).split()
    finally:
        os.remove(path)
    head, got = out[0].split(","), {}
    for x in out[1:]:
        r = dict(zip(head, x.split(",")))
        got[int(r["steps"])] = float(r["nash_conv_last"]) / game.range
    at = np.array(sorted(got))
    k = np.unique(np.minimum(np.searchsorted(at, asked), len(at) - 1))
    assert at[-1] >= most - every and np.diff(at[k]).max() <= 3 * every                                         # it ran to the end, without a gap
    return at[k], np.array([got[t] for t in at[k]])


def stays(at, e, mark, most=MOST):
    """first look from which on every look to the end is at most `mark`; most + 1 if there is none"""
    over = np.flatnonzero(~(e <= mark))
    k = 0 if len(over) == 0 else over[-1] + 1
    return int(at[k]) if k < len(e) else most + 1


def reached(at, e, mark, most=MOST):
    on = np.flatnonzero(e <= mark)
    return int(at[on[0]]) if len(on) else most + 1


if __name__ == "__main__":
    first, out, ranks, rule, ks = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], list(map(int, sys.argv[5].split(",")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    seen = {json.loads(x)["k"] for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    with open(out, "a", encoding="utf-8") as f:
        for k in ks:
            if k in seen:
                continue
            t, size = time.time(), sizes(first + k)
            row = dict(seed=first + k, k=k, ranks=ranks, rule=rule, size=size)
            for arm, g in pair(ranks, size).items():
                if rule == "count":
                    c = P.count(g)
                    s = c.pop("solution")
                    row[arm] = dict(value=s.value, **c)
                else:
                    at, e = errors(g, UC if rule == "uc" else rule)
                    row[arm] = dict(stays=[stays(at, e, m) for m in MARKS], reached=[reached(at, e, m) for m in MARKS], end=float(e[-1]), looks=len(at), at=at.tolist() if rule == "uc" else None,
                                    log10=[round(float(np.log10(max(v, 1e-99))), 3) for v in e])
            row["seconds"] = round(time.time() - t, 2)
            f.write(json.dumps(row) + "\n")
            f.flush()
    print("done", ranks, rule, ks, round(time.process_time(), 1), "s")
