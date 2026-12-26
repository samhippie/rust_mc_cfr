"""F3, seen afterwards, no line: how much a perfect answer to the target wins if it may only make moves that a player still plays with a chance of at least 0.1% (or 1e-5): the target itself, that is every copy at
its start, the weights of pass 100, new weights, and each attacker after pass 200. -> results/f3-reach.csv (C:/Users/Sam/.venvs/cfr-lab)

At a place where a player keeps fewer moves than there are, the answer has only those; each place keeps at least its likeliest one. A share of 1 is the target's NashConv.
"""

import csv
import sys

sys.dont_write_bytecode = True
import f3_core as F
import f3_score as S
import numpy as np

C = F.C


def within(g, q, p, least):
    """What the best answer to q wins that only makes the moves p plays with at least `least`"""
    legal = g.legal
    g.legal = [[a for a in m if p[i, a] >= least] or [int(p[i].argmax())] for i, m in enumerate(legal)]
    try:
        return S.wins(g, S.answer(g, q), q)
    finally:
        g.legal = legal


if __name__ == "__main__":
    C.settle()
    meter, rows = C.Meter("reach"), []

    def one(seed):
        g = S.Game(str(C.json_of(seed, home=F.T61)))
        targets = S.policies(F.TARGETS / f"{seed}", g)
        foes = {a: S.policies(F.PARTS / f"{seed}-{a}", g) for a in F.ARMS}
        for s in F.SEEDS:
            q = targets["net", s, 1000]
            best = g.error(q)
            assert abs(within(g, q, q, 0) - best) < 1e-12
            who = {"target": q, "target at pass 100": targets["net", s, 100]} | {f"{a} at pass 200": foes[a]["foe", s, 200] for a in F.ARMS}
            for name, p in who.items():
                rows.append([seed, s, name, S.wins(g, p, q) / best, within(g, q, p, 1e-3) / best, within(g, q, p, 1e-5) / best])

    C.in_turns(C.draws(), one, 5)
    with open(C.RESULTS / "f3-reach.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "target", "moves of", "wins", "within_0.001", "within_0.00001"])
        w.writerows([*r[:3], *(f"{v:.10g}" for v in r[3:])] for r in rows)
    print("| Moves of | wins itself | best answer with its moves of 0.1% or more | of 1e-5 or more |\n|---|---|---|---|")
    for name in dict.fromkeys(r[2] for r in rows):
        m = np.mean([r[3:] for r in rows if r[2] == name], 0)
        print(f"| {name} | " + " | ".join(f"{100 * v:.0f}%" for v in m) + " |")
    print("fresh, target by target (wins, best with its moves of 0.1%):", " ".join(f"{100 * r[3]:.0f}/{100 * r[4]:.0f}" for r in sorted(rows, key=lambda r: r[3]) if r[2] == "fresh at pass 200"))
