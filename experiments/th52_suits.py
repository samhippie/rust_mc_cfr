"""T52, seen afterwards: one deck with c cards a rank (equal ranks taken as one hand), small first bet, two bets, the first ten test trees. A pair of equal ranks then comes
with 1 - 1/c of its independent chance"""
import numpy as np
import th52_games as P, th52_run as T
for R in (13, 48, 96):
    for c in (1, 4, 20, None):
        got, spread = [], []
        for k in range(10):
            size = T.sizes(1020000, 2, k, True)
            g = P.poker(P.betting(2, size.__getitem__), P.by_rank(range(R)), P.deck(R, 1 / c if c else 0.0))
            q = P.count(g, sides=False)
            got.append(q["rotations"] if q["ok"] else None)
            if R < 96 and q["rotations"]:
                spread.append(P.best_spread(g, q["solution"], q["rotations"])[0])
        print(f"{R} ranks, {c or 'infinitely many'} cards each: rotations {got}, median smallest spread {np.median(spread) if spread else float('nan'):.1f}", flush=True)
