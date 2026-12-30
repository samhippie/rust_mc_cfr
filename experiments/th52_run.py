"""T52: draws the games of the test, counts them, one line of JSON a game.

    python th52_run.py BASE PART PARTS OUT [arm,arm ...] [R,R ...] [k,k ...]      BASE: 1020000 for the test, 1029000 for trials

Game k of a cell (arm, bets, R) has the bet sizes of generator BASE + 100 x bets + k, the same for every arm of the same sizes and for every deck, and strengths
or orders of generator [BASE + 100 x bets + k, R, arm]. Lines that are there already are not made again.
"""
import json
import os
import sys
import time

import numpy as np

import th52_games as P

ORDINARY, SMALL = (0.25, 1.5), (0.05, 0.15)                       # shares of the pot, drawn evenly in the logarithm
ARMS = ["independent", "one deck", "small bet independent", "small bet one deck", "smooth 1", "smooth 0.3", "smooth 0.1", "cards 2", "cards 4", "cards 8", "cards 16"]
LUCK = 0.3                                                        # spread of a card's luck beside strengths that are even on 0 to 1


def sizes(base, bets, k, small):
    rng = np.random.default_rng(base + 100 * bets + k)
    at = P.places(bets)
    z = np.exp(rng.uniform(np.log(ORDINARY[0]), np.log(ORDINARY[1]), len(at)))
    if small:
        z[at.index("b")] = np.exp(rng.uniform(np.log(SMALL[0]), np.log(SMALL[1])))
    return dict(zip(at, z.tolist()))


def table(base, arm, bets, R, k):
    rng = np.random.default_rng([base + 100 * bets + k, R, ARMS.index(arm)])
    if arm.startswith("smooth"):
        s, t = np.sort(rng.random((2, R)), 1)
        return np.tanh((s[:, None] - t[None]) / float(arm.split()[1])), P.deck(R, 0.0)
    if arm.startswith("cards"):
        K = int(arm.split()[1])
        s = np.sort(rng.random((2, R)), 1)
        u = np.zeros((R, R))
        for _ in range(K):
            a, b = s + LUCK * rng.normal(size=(2, R))
            u += P.by_rank(a, b)
        return u / K, P.deck(R, 0.0)
    return P.by_rank(range(R)), P.deck(R, 1.0 if arm.endswith("one deck") else 0.0)


def make(base, arm, bets, R, k):
    size = sizes(base, bets, k, arm.startswith("small"))
    u, W = table(base, arm, bets, R, k)
    return P.poker(P.betting(bets, size.__getitem__), u, W, f"{arm}/{bets}/{R}/{k}"), size


def one(base, arm, bets, R, k):
    t = time.process_time()
    g, size = make(base, arm, bets, R, k)
    c = P.count(g, sides=R <= 64 or k < 4)
    s = c.pop("solution")
    n = c["rotations"]
    c["spread"], c["spread_even"] = P.best_spread(g, s, n) if n else (None, None)
    c["own"] = P.own_card(g, s, P.betting(bets, size.__getitem__)) if arm.endswith("one deck") else None
    return dict(arm=arm, bets=bets, R=R, k=k, size=size, value=s.value, **c, seconds=round(time.process_time() - t, 3))


if __name__ == "__main__":
    base, part, parts, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    more = sys.argv[5:]
    arms = more[0].split(",") if len(more) > 0 and more[0] != "-" else ARMS
    decks = [int(x) for x in more[1].split(",")] if len(more) > 1 and more[1] != "-" else [8, 16, 32, 64, 128]
    ks = [int(x) for x in more[2].split(",")] if len(more) > 2 else list(range(20))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    seen = {tuple(json.loads(x)[q] for q in ("arm", "bets", "R", "k")) for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    todo = [(a, b, R, k) for R in decks for a in arms for b in (2, 3) for k in ks if k % parts == part]
    with open(out, "a", encoding="utf-8") as f:
        for key in todo:
            if key not in seen:
                try:
                    row = one(base, *key)
                except (RuntimeError, np.linalg.LinAlgError) as e:
                    row = dict(zip(("arm", "bets", "R", "k"), key), ok=False, why=[f"failed: {e}"], rotations=None)
                f.write(json.dumps(row) + "\n")
                f.flush()
    print("done", len(todo), "games,", round(time.process_time(), 1), "s")
