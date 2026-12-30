"""Follow-up F5: the reckoning against runs on games that are one rotation. A card nobody sees picks one of `cards` 2 x 2 tables whose mean is [[2, -1], [-1, 1]] and whose payoffs are otherwise luck of size `luck`. Trial seeds.

    python experiments/th5f_rotation.py
"""
import numpy as np

import th5f_run as F
import th_games as G

A = np.array([[2.0, -1], [-1, 1]])
ARMS = ["none", "pull:23:run:0:1", "pull:5:run:0:1", "pull:2:run:0:1", "floor"]
HOLDS = (30, 300, 3_000)
D, E, C = G.Decision, G.End, G.Chance


def rotation(cards, luck, seed):
    z = np.random.default_rng(seed).normal(size=(cards, 2, 2)) * luck
    z -= z.mean(0)
    return G.Game.from_tree(C([(1 / cards, D(0, 0, {a: D(1, 0, {b: E(A[a, b] + z[c, a, b]) for b in (0, 1)}) for a in (0, 1)})) for c in range(cards)]), f"rotation-{luck}")


if __name__ == "__main__":
    for luck in (0, 3):                                                          # 10, too, at first: ended by the runner at 30 core-seconds
        path = F.HOME / f"rotation-{luck}.tree"
        rotation(64, luck, [1_055_590, luck]).save(path)
        for call, hold in (("today", 10), ("plain", 1)):
            looks = [round(2 * hold * h * 5.5) for h in HOLDS]                  # a traversal has 6 nodes for player 1 and 5 or 6 for player 2, about
            rows = F.sample(path, call, ARMS, looks, 1_055_600, 300)
            e = {a: np.array([r[3] + r[4] for r in rows if r[0] == a]).reshape(-1, 3) for a in ARMS}
            print(f"luck {luck}, {call}, about {HOLDS} holds a player: error of the call itself", " ".join(f"{x:.4f}" for x in e["none"].mean(0)), "; over it:",
                  "; ".join(f"{a[5:-6] if a != 'floor' else 'cut alone'} " + " ".join(f"{x:.2f}" for x in e[a].mean(0) / e["none"].mean(0)) for a in ARMS[1:]), flush=True)
