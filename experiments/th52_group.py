"""T52, seen afterwards (no line): what does it cost, and what does it save, to take several hands as one? One deck, small first bet, two bets, 64 cards.

    python th52_group.py BASE OUT k,k

For the arms "one deck" and "small bet one deck": solve the game with grouped hands, play that in the full game, and see the error (what both players together could still
win) in shares of the ante pot of 2. Groups: none; the lowest 1/8 of the cards as one hand; all neighbours in twos, fours.
"""
import json
import sys

import numpy as np

import th52_games as P
import th52_run as T

if __name__ == "__main__":
    base, out, R = int(sys.argv[1]), sys.argv[2], 64
    with open(out, "a", encoding="utf-8") as f:
        for arm in ("one deck", "small bet one deck"):
            for k in map(int, sys.argv[3].split(",")):
                size = T.sizes(base, 2, k, arm.startswith("small"))
                tree = P.betting(2, size.__getitem__)
                u, W = T.table(base, arm, 2, R, k)
                full = P.poker(tree, u, W)
                for name, to in (("none", np.arange(R)), ("lowest eighth", np.maximum(np.arange(R) - 7, 0)), ("twos", np.arange(R) // 2), ("fours", np.arange(R) // 4)):
                    M = np.eye(to.max() + 1)[to]
                    w = M.T @ W @ M
                    v = np.divide(M.T @ (W * u) @ M, w, out=np.zeros_like(w), where=w > 0)
                    g = P.poker(tree, v, w)
                    c = P.count(g, sides=False)
                    sigma = []
                    for p in (0, 1):
                        sh = P.shares(g, c["solution"], p)
                        side, s, first = full.side[p], np.ones(full.side[p].n), 0 if p == 0 else full.places[0] * R
                        for q in range(side.m):
                            at, hand = divmod(int(side.number[q]) - first, R)
                            s[side.start[q]:side.start[q] + side.count[q]] = sh[at][int(to[hand])]
                        sigma.append(s)
                    n = c["rotations"]
                    f.write(json.dumps(dict(arm=arm, k=k, groups=name, hands=int(to.max() + 1), rotations=n, ok=c["ok"], spread=P.best_spread(g, c["solution"], n)[0] if n else 1.0,
                                            error=max(full.nash_conv(full.plans(sigma)), 0) / 2)) + "\n")
    print("done")
