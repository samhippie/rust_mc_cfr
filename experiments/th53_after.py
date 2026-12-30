"""Topic T53, seen afterwards: written after the test was read by its lines. Nothing here decides a line.

    python experiments/th53_after.py HALF
"""
import subprocess
import sys

import numpy as np
import pandas as pd

import th53_games as D
import th53_read as E
import th53_run as R
import th_games as G

half = sys.argv[1]
d = pd.read_csv(R.OUT / f"th53-found-{half}.csv.gz")
d = d[~d.id.isin(D.OWN)]
games = pd.read_csv(R.OUT / f"th53-games-{half}.csv").set_index("id")

for call in ("today", "plain"):
    q, dials = E.ratio(d, call)
    print(f"{call}: lean over always apart, mean over the dial, by look: " + ", ".join(E.show(E.band(E.ratio(d, call, rivals=("apart",))[0].mean(1)[:, l])) for l in range(3))
          + "; over always joined: " + ", ".join(E.show(E.band(E.ratio(d, call, rivals=("joined",))[0].mean(1)[:, l])) for l in range(3)))
    a, j = (E.ratio(d, call, arm=x)[0] for x in ("apart", "joined"))
    for l in (1, 2):                                             # apart or joined, picked by the error a tenth of the run before. The other arm's run isn't counted
        picked = np.where(a[:, :, l - 1] <= j[:, :, l - 1], a[:, :, l], j[:, :, l])
        print(f"  at {R.LOOKS[l]}: the arm that was better at {R.LOOKS[l - 1]}, over the better one: {E.show(E.band(picked.mean(1)))}, worst cell {np.exp(picked.max()):.1f}; lean {E.show(E.band(q.mean(1)[:, l]))}, worst cell {np.exp(q[:, :, l].max()):.1f}")
    far = [(np.exp(q[g, t, l]), f"g{g:02}", games.name.iloc[g], dials[t], R.LOOKS[l]) for g, t, l in zip(*np.where(q > np.log(1.8)))]
    print(f"  cells above 1.8: {len(far)} of {q.size}: " + "; ".join(f"{v:.1f} {i} {n} dial {t:g} at {T}" for v, i, n, t, T in sorted(far, reverse=True)[:10]))
    print(f"  lean better than both by over 1.2 times in {(q < -np.log(1.2)).mean():.0%} of the cells, worse than the better one by over 1.2 times in {(q > np.log(1.2)).mean():.0%}")

s = E.sizes(half, d)
s["mix"] = s.id.map(games.mixes) > 0
s["rot"] = s.id.map(games.rotations) > 0
for (k, rot), r in s.groupby(["signals", "rot"]):
    print(f"useless, {k} signals, {'with' if rot else 'no'} rotation ({len(r)} games): own error grew {np.exp(np.log(r.own_found / r.own_base).mean()):.1f} times, the other's {np.exp(np.log(r.other_found / r.other_base).mean()):.1f}; told over found own {np.exp(np.log(r.own_told / r.own_found).mean()):.2f}, "
          f"other's {np.exp(np.log(r.other_told / r.other_found).mean()):.2f}; the other's grew more in {((r.other_found / r.other_base) > (r.own_found / r.own_base)).sum()}")
for w in ("own", "other"):
    print(f"{w} error, correlation of the logarithms told and found: {np.corrcoef(np.log(s[f'{w}_told']), np.log(s[f'{w}_found']))[0, 1]:.2f}; of the growth {np.corrcoef(np.log(s[f'{w}_told'] / s[f'{w}_base']), np.log(s[f'{w}_found'] / s[f'{w}_base']))[0, 1]:.2f}")

print("seconds: one arm at a time, 4 runs of 60,000 traversals, 16 signals, dial 0.1")
import time
for i in ("g05", "g16", "g21"):
    t = games.loc[i]
    g = D.base(int(i[1:]), int(t.seed))
    game, twins = D.signal_game(g, G.solve(g, inner=True), int(i[1:]), int(t.seed), 16, 0.1)
    path = D.save(game, twins, D.HOME / "trees/after.tree")
    for call in ("plain", "today"):
        spent = {}
        for arm in ("apart", R.LEAN) * 2:
            begun = time.perf_counter()
            R.sample(path, call, (arm,), 1_036_200, 4)
            spent.setdefault(arm.split(":")[0], []).append(time.perf_counter() - begun)
        print(f"  {t['name']} {call}: lean takes {min(spent['lean']) / min(spent['apart']):.2f} times apart's time")
