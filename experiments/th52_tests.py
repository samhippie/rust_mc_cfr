"""T52: tests of th52_games on games whose answer is known by hand. No seed of the test range is used (made games, and generator seeds 1,029,000 to 1,029,099).

    python th52_tests.py
"""
import time

import numpy as np

import th52_games as P
from th52_games import G

t0, bad = time.time(), 0


def check(what, got, want):
    global bad
    ok = got == want if not isinstance(want, float) else abs(got - want) < 1e-3 * max(1, abs(want))
    bad += not ok
    print("ok " if ok else "BAD", what, "| got", got, "| by hand", want, f"| {time.time() - t0:.1f} s", flush=True)


def told(c):
    return (c["rotations"], *c["sides"], c["ok"])


# Kuhn's poker: player 0 has one free parameter, player 1 a single best plan with two mixes. So 2 rotations... from either side
g = P.poker(P.betting(1, lambda path: 0.5), P.by_rank(range(3)), P.deck(3))
c = P.count(g)
check("Kuhn's poker, value -1/18", round(c["solution"].value * 18, 9), -1.0)
check("Kuhn's poker, loose directions (Kuhn 1950: one parameter for player 0, none for player 1)", [m - c["rotations"] for m in c["mixes"]], [1, 0])
check("Kuhn's poker, both sides agree", (c["sides"][0] == c["sides"][1] == c["rotations"], c["ok"]), (True, True))
g2 = G.Game.lab("kuhn")
s2 = G.solve(g2, inner=True)
check("the lab's own Kuhn has the same count", P.coupling_rank(g2, s2.used)[0], c["rotations"])

# Critique 2, Theorem 5: n rotations for n + 2 hands
for n in (2, 5, 16):
    e, i = 0.05, np.arange(1, n + 1)
    u = np.zeros((n + 2, n + 2))
    u[:n, :n] = e * (i[:, None] >= i[None])
    u[:n, n], u[:n, n + 1] = -1 + e * i / n, -1
    u[n, :n], u[n, n], u[n, n + 1] = 1 + e * (n - i + 1) / n, 0.1, -1
    u[n + 1, :n], u[n + 1, n] = 1.2, 1
    p = np.r_[np.full(n, 4 / 9 / n), 3 / 9, 2 / 9]
    check(f"critique 2's Theorem 5, n = {n}", told(P.count(P.poker(P.betting(1, lambda path: 0.5), u, np.outer(p, p)))), (n, n, n, True))

# One deck, all cards different, fold first: n low and m high cards, n rotations, best spread n - 1 (T52-proofs, 1)
for n, m in ((4, 4), (6, 7), (8, 9), (12, 14), (31, 38)):
    g = P.poker(P.fold_first(), P.by_rank(range(n + m)), P.deck(n + m))
    c = P.count(g)
    check(f"fold first, {n} low and {m} high cards", told(c), (n, n, n, True))
    check("   its best spread", P.best_spread(g, c["solution"], n)[0], float(n - 1))

# Two orders after the bet (T52-proofs, 4): n rotations, best spread 1 + n / (1 + bet)
for n in (2, 5, 20):
    a, b = np.r_[np.arange(n) * 2.0, 2 * n + 5], np.arange(n) * 2.0 + 1
    down, up = np.r_[-np.arange(n) * 2.0, 5], -np.arange(n) * 2.0 + 1
    u = (P.by_rank(a, b) + P.by_rank(down, up)) / 2
    p = np.r_[np.full(n, 0.5 / n), 0.5] if n > 0 else None
    top = 0.6                                                     # weight of the best hand against all bluffs together
    p = np.r_[np.full(n, 1 / n), top] / (1 + top)
    g = P.poker(P.small_tree(1.0), u, np.outer(p, np.full(n, 1 / n)))
    c = P.count(g)
    check(f"two orders after the bet, {n} hands", told(c), (n, n, n, True))
    check("   its best spread", P.best_spread(g, c["solution"], n)[0], 1 + n / 2)

# Best spread: an invertible coupling whose smallest spread is known. Matching pennies of n types: a diagonal coupling can be scaled to spread 1
D = G.Decision
root = G.Chance([(1 / 4, D(0, i, {a: D(1, i, {b: G.End((1.0 + 3 * i) * (1 if a == b else -1)) for b in (0, 1)}) for a in (0, 1)})) for i in range(4)])
g = G.Game.from_tree(root)
c = P.count(g)
check("four pennies side by side, rotations", told(c), (4, 4, 4, True))
check("four pennies side by side, best spread", round(P.best_spread(g, c["solution"], 4)[0], 4), 1.0)

# The control must stay under Theorem 4's 3 for one bet each way, and one deck under the 3 of T52-proofs, 2
rng, most = np.random.default_rng(1_029_050), [0, 0]
for _ in range(60):
    R, sizes = int(rng.integers(5, 40)), rng.uniform(0.05, 4, 2)
    p, r = rng.dirichlet(np.ones(R), 2)
    for k, removal in enumerate((0.0, rng.choice([0.25, 0.5, 1.0]))):
        W = np.outer(p, r)
        W[np.diag_indices(R)] *= 1 - removal
        c = P.count(P.poker(P.betting(1, lambda path: sizes[len(path) - 1]), P.by_rank(range(R)), W))
        most[k] = max(most[k], c["rotations"]) if c["ok"] else most[k]
check("one bet each way, 60 random decks: at most 3 rotations, independent and one deck", max(most) <= 3, True)
print("   largest seen", most)
print("ALL RIGHT" if not bad else f"{bad} WRONG", f"{time.time() - t0:.1f} s")
