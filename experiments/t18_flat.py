"""Topic 18: is the map's slow mode topic 02's flattest direction?

    python experiments/t18_flat.py      -> results/t18-flat.csv (.csv.gz); needs t18_runs.py p1 (its saved states)

For six of the seven duels (SKIP) and each player: topic 02's flattest direction (experiments/f02_sharpness.py
flat_direction, unchanged, about the run's equilibrium at its end: the sequence whose range grows most between
NashConv 1e-6 and 1e-5 of the payoff range, and the shortest move that attains it), and each mode's move of that player's
plan (a mode turns, but within one player it moves along one line). Both as realisation plans:
  cos_slow      |cosine| of the slowest mode's plan move with the flattest direction
  cos_best      the largest over the modes, `best_from_slowest` its place counted from the slowest (0 = slowest)
  cos_others    the median over all the other modes: what a mode reads that has nothing to do with it
  flat_slow     NashConv (over the range) per unit of the plan's largest change along the slowest mode, both signs' larger
  flat_flat     the same along the flattest direction
  flat_others   the median of the other modes
"""

import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402

# 943 sequences a player: its LPs had not finished after 10 minutes, and were stopped
SKIP = ["duel:seed=68"]

F2 = M.load_module("f02_sharpness_t18", HERE / "f02_sharpness.py")


def cos(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return abs(float(a @ b)) / n if n > 0 else 0.0


def one(game):
    t02 = F2.t02_experiment()
    t02.LAB = t02.equilibria.LAB = M.LAB
    eng = M.engine(game)
    p1 = pickle.load(open(Q.part("p1", game, "1"), "rb"))
    R, m = p1["stateT"][-2:]
    F = M.fixed_point(eng, R, m)
    n = len(F.svd())
    x = [eng.px[p].plan(np.where(F.on[p], F.s[p], 0.0)) for p in (0, 1)]
    sf, span = eng.game.sf, eng.game.range
    tight = [t02.solve(t02.lp_parts(sf, p, eng.game.A), t02.HIGHS)[0] for p in (0, 1)]
    modes = [Q.mode_strategy(F, i) for i in range(n)]
    rows = []
    for p in (0, 1):
        px = eng.px[p]
        f = F2.flat_direction(eng.game, p, tight[p], eng.to_original(p, x[p]))
        d = eng.to_internal(p, f["d"])
        moves = []
        for i in range(n):
            ds = np.zeros(px.n)
            ds[F.idx[p]] = modes[i][p][2]
            s = np.where(F.on[p], F.s[p], 0.0)
            dx = np.zeros(px.n)
            for k0, k1, s0, s1, off, par in px.levels:
                q = px.seq_parent[s0:s1]
                dx[s0:s1] = dx[q] * s[s0:s1] + x[p][q] * ds[s0:s1]
            moves.append(dx)

        def steep(v):
            big = np.abs(v).max()
            if big == 0:
                return np.nan
            # the largest step to 1e-6 that keeps the plan nonnegative
            out = []
            for sign in (1, -1):
                y = [x[0], x[1]]
                y[p] = np.maximum(x[p] + sign * 1e-6 * v / big, 0.0)
                out.append(eng.nash_conv(y) / eng.range / 1e-6)
            return max(out)
        c = np.array([cos(v, d) for v in moves])
        st = np.array([steep(v) for v in moves])
        best = int(np.argmax(c))
        rows.append({"game": game, "player": p + 1, "modes": n, "cos_slow": c[-1], "cos_best": c[best], "best_from_slowest": n - 1 - best,
                     "cos_others": float(np.median(c[:-1])), "flat_slow": st[-1], "flat_flat": steep(d), "flat_others": float(np.nanmedian(st[:-1])),
                     "flat_least_mode": float(np.nanmin(st)), "least_from_slowest": n - 1 - int(np.nanargmin(st)), "growth": f["growth"], "off_support": float(np.abs(d[~(F.on[p] | (np.arange(px.n) == 0))]).max(initial=0) / np.abs(d).max())})
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    M.t03.lower_priority()
    Q.write("t18-flat", [r for g in M.SEVEN if g not in SKIP for r in one(g)])
