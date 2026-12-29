"""Topic 6: the steps of topics/theory/batch-01/T6-proofs.md checked by numbers, and attempts to break them.

    python experiments/th06_theory.py steps      every step of the proofs, pass by pass, on random matrix games (generator seeds 936100 to 936199)
    python experiments/th06_theory.py ends       where runs end: games without a rotation (exact, and when?) and with some (never?)
    python experiments/th06_theory.py trees      Lemma 0 on all 480 trees of the pool, the reach condition on the look trees without a rotation

All through th_slot.py. Matrix games in batches: A[game, row, column] is what player 1 (rows) gets, rows 0..i-1 and columns 0..j-1 are the used ones, the value is 0.
"""
import sys
sys.dont_write_bytecode = True
import numpy as np
import th_games as G
import th_pool as P

RULES = {"CFR": (False, None, None, 0), "CFR+": (True, None, None, 0), "DCFR": (False, 1.5, 0.0, 0), "half": (True, None, None, 0.5), "PCFR+": (True, None, None, 1)}
times = lambda A, y: np.einsum("nij,nj->ni", A, y)
back = lambda A, x: np.einsum("nij,ni->nj", A, x)
dot = lambda a, b: (a * b).sum(1)
plus = lambda R: np.maximum(R, 0.0)


def games(rng, N, i, j, a, b, rotations=False):
    """N games with i and j used moves and a and b unused ones that lose 0.02 to 1 against the solutions x0, y0. On used x used all payoffs are 0, or, with
    rotations, normal ones for which x0 and y0 solve the game. -> A, x0, y0"""
    x0, y0 = rng.dirichlet(np.ones(i), N), rng.dirichlet(np.ones(j), N)
    A = np.zeros((N, i + a, j + b))
    if rotations:
        K = rng.normal(size=(N, i, j))
        K = K - times(K, y0)[:, :, None]
        A[:, :i, :j] = K - back(K, x0)[:, None, :]
    B, D = rng.normal(size=(N, a, j)), rng.normal(size=(N, i, b))
    A[:, i:, :j] = B - (times(B, y0) + rng.uniform(0.02, 1, (N, a)))[:, :, None]
    A[:, :i, j:] = D - (back(D, x0) - rng.uniform(0.02, 1, (N, b)))[:, None, :]
    A[:, i:, j:] = rng.normal(size=(N, a, b))
    pad = lambda z, k: np.concatenate([z, np.zeros((N, k))], 1)
    return A, pad(x0, a), pad(y0, b)


def share(S):
    s = S.sum(1, keepdims=True)
    return np.where(s > 0, S / np.where(s > 0, s, 1), 1 / S.shape[1])


def passes(A, rule, sim, count, start=(0.0, 0.0)):
    """Yields after each pass a dictionary with everything the proofs speak of. Sums in the weights of the first pass: R and Q, w the weight of this pass"""
    floor, alpha, bet, theta = RULES[rule]
    N, n, m = A.shape
    R, Q, w = np.zeros((N, n)) + start[0], np.zeros((N, m)) + start[1], 1.0
    mr, mq = np.zeros((N, n)), np.zeros((N, m))
    for t in range(1, count + 1):
        R0, Q0 = R, Q
        if alpha is not None and t > 1:                          # positive sums keep their size, debts shrink, new regrets count more
            up, down = [(t - 1.0) ** e / ((t - 1.0) ** e + 1) for e in (alpha, bet)]
            w = w / up
            R, Q = [np.where(S > 0, S, S * down / up) for S in (R, Q)]
        x, y = share(plus(R + theta * w * mr)), share(plus(Q + theta * w * mq))
        u = times(A, y)
        mr = u - dot(x, u)[:, None]
        R1 = R + w * mr
        R1 = plus(R1) if floor else R1
        x1 = share(plus(R1 + theta * w * mr))
        v = -back(A, x if sim else x1)
        mq = v - dot(y, v)[:, None]
        Q1 = Q + w * mq
        Q1 = plus(Q1) if floor else Q1
        yield dict(t=t, w=w, R0=R0, Q0=Q0, R=R1, Q=Q1, x=x, y=y, x1=x1, y1=share(plus(Q1 + theta * w * mq)), r=mr, q=mq,
                   k=R1 - R0 - w * mr, l=Q1 - Q0 - w * mq)       # k, l: what cuts and forgiven debts added
        R, Q = R1, Q1


def error(A, x, y):
    return times(A, y).max(1) - back(A, x).min(1)


def steps():
    rng = np.random.default_rng(936100)
    size = lambda S: np.sqrt((plus(S) ** 2).sum(1))
    for rot in (False, True):
        A, x0, y0 = games(rng, 300, 3, 3, 2, 2, rot)
        for rule in ("CFR", "CFR+", "DCFR"):
            for sim in (False, True):
                bad = dict.fromkeys(["1 account", "2 gain of the mover", "3 length never falls", "4 growth of one move", "5 gain against length", "6 cuts"], -np.inf)
                note = lambda key, v: bad.__setitem__(key, max(bad[key], float(np.max(v))))
                for p in passes(A, rule, sim, 400):
                    G1 = dot(p["x1"], p["r"])
                    grown = dot(x0, p["R"] - p["R0"]) + dot(y0, p["Q"] - p["Q0"])
                    paid = dot(x0, times(A, p["y"])) - dot((p["x"] if sim else p["x1"]), times(A, y0))
                    note("1 account", abs(grown - p["w"] * paid - (0 if sim else p["w"] * G1) - dot(x0, p["k"]) - dot(y0, p["l"])) / (1 + size(p["R"]) + size(p["Q"])))
                    note("2 gain of the mover", -G1)
                    for S0, S, r in ((p["R0"], p["R"], p["w"] * p["r"]), (p["Q0"], p["Q"], p["w"] * p["q"])):
                        note("3 length never falls", (size(S0) - size(S)) / (1 + size(S)))
                        g = plus(S) ** 2 - plus(S0) ** 2 - 2 * plus(S0) * r
                        note("4 growth of one move", np.maximum(-g, g - np.minimum(r ** 2, 2 * abs(r) * np.maximum(plus(S0), plus(S)))) / (1 + size(S) ** 2)[:, None])
                    if rule == "CFR+":
                        note("5 gain against length", (plus(p["R"]).sum(1) * p["w"] * G1 - size(p["R"]) ** 2 + size(p["R0"]) ** 2) / (1 + size(p["R"]) ** 2))
                    note("6 cuts", np.maximum(-p["k"], np.where(p["k"] > 1e-12, plus(np.minimum(p["R0"], p["R"])), 0)))
                print(f"rotations {str(rot):5s} {rule:5s} {'at once' if sim else 'in turn'}: worst violation " + ", ".join(f"{k} {max(v, 0):.0e}" for k, v in bad.items() if v > -np.inf))
    # Theorem B, games without a rotation, at once: a run is exact from the very pass on after which no move is played that loses against the run's own end
    A, x0, y0 = games(rng, 300, 3, 3, 2, 2)
    for rule in ("CFR", "CFR+", "DCFR"):
        runs = list(passes(A, rule, True, 1500))
        x, y = runs[-1]["x1"], runs[-1]["y1"]
        lose = np.array([((p["x1"] > 0) & (times(A, y) < -1e-9)).any(1) | ((p["y1"] > 0) & (back(A, x) > 1e-9)).any(1) for p in runs])
        off = np.array([error(A, p["x1"], p["y1"]) > 1e-13 for p in runs])
        first = lambda b: np.where(b.any(0), len(runs) - b[::-1].argmax(0), 0)
        done = ~off[-1]
        print(f"Theorem B at once, {rule}: {done.sum()} of 300 exact at the end, {int((first(off) <= first(lose))[done].sum())} of them as soon as the last losing move is gone")
    # Games with rotations, passes in which only used moves are played and nothing is cut: at once F never falls. In turn H = F + w (u - v) / 2 changes by exactly
    # |x0| (growth of the length) - w G / 2 for both players, and the growth pays for G |x0| / (2 |new play|)
    A, x0, y0 = games(rng, 300, 3, 3, 2, 2, True)
    value = lambda x, y: dot(x, times(A, y))
    n0, n1 = np.linalg.norm(x0, axis=1), np.linalg.norm(y0, axis=1)
    F = lambda R, Q: n0 * size(R) - dot(x0, R) + n1 * size(Q) - dot(y0, Q)
    for rule in ("CFR", "CFR+", "DCFR"):
        for sim in (True, False):
            seen, fall, off, short = 0, -np.inf, 0.0, -np.inf
            for p in passes(A, rule, sim, 3000):
                quiet = (~((p["x"][:, 3:] > 0).any(1) | (p["x1"][:, 3:] > 0).any(1) | (p["y"][:, 3:] > 0).any(1) | (p["y1"][:, 3:] > 0).any(1))
                         & (np.minimum(p["R0"], p["R"])[:, :3] > 0).all(1) & (np.minimum(p["Q0"], p["Q"])[:, :3] > 0).all(1) & (p["t"] > 1))
                if not quiet.any():
                    continue
                seen += int(quiet.sum())
                d1, d2, dF = size(p["R"]) - size(p["R0"]), size(p["Q"]) - size(p["Q0"]), F(p["R"], p["Q"]) - F(p["R0"], p["Q0"])
                if sim:
                    fall = max(fall, float((-dF / (1 + size(p["R"])))[quiet].max()))
                else:
                    G1, G2 = value(p["x1"], p["y"]) - value(p["x"], p["y"]), value(p["x1"], p["y"]) - value(p["x1"], p["y1"])
                    dH = dF + p["w"] * (value(p["x1"], p["y1"]) - value(p["x"], p["y"])) / 2
                    off = max(off, float(abs((dH - n0 * d1 - n1 * d2 + p["w"] * (G1 + G2) / 2) / (1 + size(p["R"])))[quiet].max()))
                    short = max(short, float(((p["w"] * G1 / (2 * np.linalg.norm(p["x1"], axis=1)) - d1) / (1 + size(p["R"])))[quiet].max()))
            print(f"Games with rotations, {rule}, {seen} quiet passes: " + (f"at once F falls by at most {max(fall, 0):.0e}" if sim else
                  f"in turn the balance of H is off by {off:.0e}, the growth falls short of the gain by {max(short, 0):.0e}"))


def ends():
    rng = np.random.default_rng(936101)
    print("Without a rotation, 200 games a shape: not exact after 3,000 passes, and the passes that half, 90% and 99% of the games needed")
    for shape in ((1, 1, 2, 2), (2, 2, 1, 1), (2, 2, 2, 2), (3, 3, 3, 3), (4, 2, 3, 4)):
        A = games(rng, 200, *shape)[0]
        for rule in RULES:
            for sim in (False, True):
                when = np.zeros(200)
                for p in passes(A, rule, sim, 3000):
                    off = (p["x1"][:, shape[0]:] > 0).any(1) | (p["y1"][:, shape[1]:] > 0).any(1) | (error(A, p["x1"], p["y1"]) > 1e-13)
                    when = np.where(off, np.inf, np.where(np.isinf(when) | (when == 0), p["t"], when))
                q = np.quantile(when, [0.5, 0.9, 0.99], method="higher")
                print(f"  used {shape[:2]} unused {shape[2:]} {rule:5s} {'at once' if sim else 'in turn'}: {int(np.isinf(when).sum()):3d}; {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}")
    print("With rotations, 200 games a shape, in turn: exact at pass 20,000 (error at most 1e-13)? Median error, and the errors added up over each tenfold stretch")
    for shape in ((2, 2, 1, 1), (3, 3, 2, 2)):
        A = games(rng, 200, *shape, True)[0]
        for rule in RULES:
            total, sums = np.zeros(200), {}
            for p in passes(A, rule, False, 20000):
                e = error(A, p["x1"], p["y1"])
                total += np.maximum(e, 0)
                if p["t"] in (20, 200, 2000, 20000):
                    sums[p["t"]], total = np.median(total), np.zeros(200)
            print(f"  used {shape[:2]} {rule:5s}: {int((e <= 1e-13).sum()):3d} exact, median error {np.median(e):.0e}; sums {', '.join(f'to {t}: {v:.1e}' for t, v in sums.items())}")


def trees():
    t, rng = P.table(), np.random.default_rng(936102)
    t = t[t.half != "large"]
    worst, least, low = 0.0, np.inf, []
    for i in t.index:
        game, s = P.load(i)
        off = 0.0
        for _ in range(5):                                       # two plans at random among the used actions
            x = game.plans([side.share(np.where(u, rng.exponential(size=side.n), 0.0)) for side, u in zip(game.side, s.used)])
            off = max(off, abs(game.value(game.only(x, s.used)) - s.value) / game.range)
        if t.rotations[i] == 0:
            worst = max(worst, off)
        else:
            least = min(least, off)
        if t.rotations[i] == 0 and t.half[i] == "look":
            own = [np.flatnonzero(s.x[p][side.parent] > 0) for p, side in enumerate(game.side)]
            reach, run, still = 1.0, G.State(game, G.RULES["plus"]), 0
            for _ in range(300):
                run.step()
                now = game.plans(run.current())
                reach = min([reach] + [float(now[p][side.parent[own[p]]].min(initial=1.0)) for p, side in enumerate(game.side)])
                still = still + 1 if game.nash_conv(now) <= 1e-13 * game.range else 0
                if still >= 20:
                    break
            low.append((i, reach, run.t - still + 1 if still else np.inf))
    print(f"Lemma 0: two plans on used actions miss the value by at most {worst:.0e} of the range in the trees without a rotation, by at least {least:.0e} in the others")
    r, when = np.array([v[1] for v in low]), np.array([v[2] for v in low])
    print(f"Reach condition, CFR+, {len(low)} look trees without a rotation: the smallest own reach of a place that solutions reach, over the whole run: least {r.min():.1e},"
          f" 0 in {int((r == 0).sum())}, under 0.001 in {int((r < 1e-3).sum())}, median {np.median(r):.3f}. Exact within 300 passes: {int(np.isfinite(when).sum())}, median pass {np.median(when):.0f}")
    print("Trees where it is 0:", *[f"{v[0]} (exact from {v[2]})" for v in low if v[1] == 0][:12])


if __name__ == "__main__":
    {"steps": steps, "ends": ends, "trees": trees}.get(sys.argv[1] if len(sys.argv) == 2 else "", lambda: sys.exit(__doc__))()
