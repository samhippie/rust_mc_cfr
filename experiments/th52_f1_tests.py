"""Tests of th52_f1.py on things with a known answer. No test seed is used: trial seeds 1,029,500 to 1,029,599 and the review's trees (1,098,200 on)"""
import os
import sys
from itertools import combinations
from math import comb

import numpy as np

import th52_f1 as F
from th52_f1 import G, P

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../topics/theory/side-1/review-scripts"))
import two_cards as R                                                                                            # the review's own builder, by brute force

# 1. number of deals, and every single pair of classes against a deal by deal count
for ranks, suits in ((6, 4), (13, 4), (4, 3)):
    D, n = F.deals(ranks, suits), ranks * suits
    u, W, I = R.cards(ranks, suits, True)
    own = D.sum(1) / D.sum()
    print(f"{n} cards: {len(D)} classes, deals {D.sum()}, right {comb(n, 2) * comb(n - 2, 2)}; same chances as the review's: real {abs(D / D.sum() - W).max():.1e}, independent {abs(np.outer(own, own) - I).max():.1e}, "
          f"same order of strength {bool((P.by_rank(range(len(D))) == u).all())}, least number of deals of a pair {D.min()}")
    assert D.sum() == comb(n, 2) * comb(n - 2, 2) and abs(D / D.sum() - W).max() < 1e-15 and (P.by_rank(range(len(D))) == u).all()

# 2. taking hands that differ in suits as one doesn't change what the game is worth (12 cards, 66 hands one by one)
size = F.sizes(1_029_500)
apart = R.cards(4, 3, False)
a, b = G.solve(P.poker(P.betting(2, size.__getitem__), apart[0], apart[1])).value, G.solve(F.pair(4, size, 3)["real"]).value
print(f"worth of the game with 66 hands {a:.12f}, with their 10 classes {b:.12f}")
assert abs(a - b) < 1e-10

# 3. the review's trees: its counts (two_cards-0.txt, more-grow.txt) and its passes (more-runs-0.txt, first reached, looked at every 20)
known = {6: ([11, 10, 14, 20, 18, 16, 15, 15], [4, 5, 6, 5, 6, 5, 6, 6]), 13: ([11, 32, 28, 28, 36, 29, 29, 40], [3, 3, 6, 5, 6, 6, 6, 6])}
for ranks, ks in ((6, range(8)), (13, (0, 1))):
    for k in ks:
        c = {arm: P.count(g) for arm, g in F.pair(ranks, F.sizes(1_098_200 + k)).items()}
        got = [c[arm]["rotations"] for arm in F.ARMS]
        print(f"review's tree {k}, {ranks} ranks: rotations {got}, review {[known[ranks][0][k], known[ranks][1][k]]}, from either side {[c[arm]['sides'] for arm in F.ARMS]}, ok {[c[arm]['ok'] for arm in F.ARMS]}")
        assert got == [known[ranks][0][k], known[ranks][1][k]]
g = F.pair(13, F.sizes(1_098_200))
got = [[F.reached(*e, m) for m in F.MARKS] for e in (F.errors(g[arm], "half", every=20) for arm in F.ARMS)]
print("review's tree 0, 13 ranks, passes", got, "review [[40, 340, 1640], [220, 240, 260]]")
assert got == [[40, 340, 1640], [220, 240, 260]]

# 4. the lab's program and the toolkit agree on a game from a file, rule and unit alike, as long as rounding doesn't show
g = F.pair(6, F.sizes(1_029_501))["real"]
(s, a), (t, b) = F.errors(g, "half", 100), F.errors(g, "pdcfr+/guess:cur:1:0.5", 100)
print("half prediction, error after 10 to 100 passes, toolkit against the lab's program: largest difference by share", f"{abs(a / b - 1).max():.1e}")
assert (s == t).all() and abs(a / b - 1).max() < 1e-6

# 5. "stays" and "reached" on a made-up curve
at, e = np.arange(10, 71, 10), np.array([1, 1e-4, 1e-2, 1e-4, 1e-6, 1e-4, 1e-6])
assert [F.stays(at, e, m) for m in (1e-3, 1e-5)] == [40, 70] and [F.reached(at, e, m) for m in (1e-3, 1e-5)] == [20, 50] and F.stays(at, e, 1e-7) == 10_001 and F.stays(at, e * 0, 1e-7) == 10

# 6. UC: the looks run to the end, at most a few passes late, and its answer is the game's (error at the end near rounding on a trial tree)
at, e = F.errors(g, F.UC)
print(f"UC on a trial tree: {len(at)} looks, at most {max(t - 10 * round(t / 10 - .499) if t % 10 else 0 for t in at)} passes past a multiple of ten, last at {at[-1]}, error there {e[-1]:.0e}")
assert at[-1] >= 9_990
print("all right")
