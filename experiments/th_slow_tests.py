"""Tests of th_slow.py. Each one compares with an answer from elsewhere: reader 4's program for tiny trees (another method, no shared
code), Kuhn poker with its line of solutions known by hand, and runs that slide on critique 4's trees.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who tests --most 60 -- $PY experiments/th_slow_tests.py          # some 20 s. Names: only these tests
"""

import math
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True

import th_games as G
import th_pool as P
import th_slow as S
import numpy as np
import scipy.sparse as sp

THEORY = Path(__file__).resolve().parents[3] / "topics" / "theory" / "batch-01"
sys.path += [str(THEORY / "reading-4-scripts"), str(THEORY / "critique-4-scripts")]
SLIDES = "F:/claude-hdd-scratch/theory/draft-B/"                 # critique 4's trees
HALF = G.Rule(floor=True, theta=0.5, gamma=2)
TESTS = []
test = lambda f: TESTS.append(f) or f


def close(a, b, within, what=""):
    off = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)), initial=0.0))
    assert off <= within, f"{what}: off by {off:.1e}, allowed {within:.0e}"
    return off


def tiny_game(P1, P2, A):
    """Reader 4's small trees (a Plex a player and a matrix by sequence) as th_slow wants a game"""
    def side(Q):
        depth = []
        for a in Q.parent:
            depth.append(0 if a == 0 else depth[Q.info[a]] + 1)
        return G.Side(Q.parent, Q.count, np.array(depth), list(range(Q.m)), [tuple(range(c)) for c in Q.count], np.arange(Q.m))
    A = sp.csr_matrix(A)
    return SimpleNamespace(side=[side(P1), side(P2)], A=A, AT=A.T.tocsr(), size=abs(A).max())


def a_state(Q, rng):
    H = np.r_[0.0, rng.normal(size=Q.n - 1)]
    H[1:][rng.random(Q.n - 1) < 0.2] *= 0.01
    return H, Q.norms(np.maximum(H, 0.0)) + 0.01 * rng.random(Q.m)


@test
def the_closed_recursion():
    """No plan is better than `soft`'s, and its own is worth what it says"""
    rng, worst = np.random.default_rng(921_001), 0.0
    for name in ("leduc-049", "goofspiel-006"):
        game, _ = P.load(name)
        for side in game.side:
            for _ in range(20):
                U, rho = rng.normal(size=side.n), rng.exponential(size=side.m) * (rng.random(side.m) < 0.9)
                worth = lambda x: U @ x - rho @ S.length(side, x)
                top, sigma, sums = S.soft(side, U, rho)
                worst = max(worst, close(worth(side.plan(sigma)), top, 1e-10 * side.m, "own plan"))
                for near in (0.0, 0.9, 0.999):
                    other = side.share(np.r_[0.0, rng.exponential(size=side.n - 1)]) * (1 - near) + near * sigma
                    assert worth(side.plan(other)) <= top + 1e-10 * side.m, "a better plan"
                close(S.length(side, np.maximum(sums, 0.0)), rho, 1e-9, "lengths")
    return f"own value to {worst:.0e}"


@test
def against_reader_4():
    """The same plan and the same average play of the opponent as reader 4's barrier method over all pure plans"""
    from build import SHAPES
    from slow import Guarantee
    rng, worst, games = np.random.default_rng(921_002), 0.0, 0
    for P1, P2 in SHAPES.values():
        for _ in range(8):
            A, (H, rho) = rng.normal(size=(P1.n, P2.n)), a_state(P1, rng)
            theirs, w = Guarantee(P1, P2, A), S.Slide(tiny_game(P1, P2, A), 0)
            for clock in (0.3, 3.0, 30.0, 1e4):
                (x, _), r = theirs.forecast(H, rho, clock), w.at(H, rho, clock)
                worst, games = max(worst, close(r.x, x, 1e-6, "plan")), games + 1
                close(r.gap, 0, 1e-9 + 1e-11 * clock, "gap")
    return f"{games} plans, largest difference {worst:.0e}"


@test
def clock_without_end():
    """The most among the solutions only, against reader 4's program on the solution set itself, and against a long clock"""
    from build import SHAPES, near
    rng, worst, far, games = np.random.default_rng(921_003), 0.0, 0.0, 0
    for P1, P2 in SHAPES.values():
        for n in (1, 2):
            for _ in range(4):
                b, (H, rho) = near(P1, P2, rng, n), a_state(P1, rng)
                w = S.Slide(tiny_game(P1, P2, b["A0"]), 0)
                r = w.end(H, rho, SimpleNamespace(used=[b["used1"], b["used2"]], value=b["v"]))
                worst = max(worst, close(r.x, b["E"].maximum(H, rho)[0], 1e-6, "plan"))
                far = max(far, close(r.x, w.at(H, rho, 1e6).x, 1e-6, "a long clock"))
                close(r.worth, b["v"], 1e-9, "not a solution")
                games += 1
    return f"{games} games, {worst:.0e} from reader 4's, {far:.0e} from clock 1e6"


@test
def where_nothing_is_tied():
    """Two look trees on which the other player's used moves pay the same whatever a player does with its own used moves. The program
    of `end` then has multipliers without any hold, and its first version fell over (T5 found it). The gap is a proof: no solution has
    more. It would lie if the multipliers were huge"""
    gaps, errors = [], []
    for name in ("leduc-038", "liars-dice-059"):
        game, s = P.load(name)
        for p, side in enumerate(game.side):
            for seed in (0, 1):
                H = np.random.default_rng([921_990, seed]).normal(size=side.n)
                rho = S.length(side, np.maximum(H, 0.0))
                r = S.Slide(game, p).end(H, rho, s)
                gaps.append(abs(r.gap) / rho.max())
                errors.append(game.nash_conv([r.x, s.x[1]] if p == 0 else [s.x[0], r.x]) / game.range)
                assert gaps[-1] < 1e-8 and errors[-1] < 1e-9 and abs(r.other).max() < 1e6, (name, p, seed, r.gap, errors[-1], abs(r.other).max())
    return f"{len(gaps)} ends on 2 trees, largest gap {max(gaps):.0e} of the sums, largest error {max(errors):.0e} of the range"


@test
def kuhn_by_hand():
    """Kuhn's first player solves the game with every a from 0 to 1/3 (bets the jack so often): the end from a run's state against
    a search along that line. And with a bonus d for the jack's bet, the slide up the line pass by pass"""
    from slide_kuhn import kuhn, line
    game, said = kuhn(0.0), []
    side, s = game.side[0], G.solve(game, inner=True)
    for rule in (G.RULES["pcfr+"], HALF, G.RULES["plus"]):
        for passes in (5, 40):
            H, rho = S.start(G.run(game, rule, passes))
            r = S.Slide(game, 0).end(H[0], rho[0], s)
            worth = lambda a: H[0] @ line(side, a) - rho[0] @ S.length(side, line(side, a))
            a = np.linspace(0, 1 / 3, 20001)
            said.append(close(r.x[side.find("J", "bet")], a[np.argmax([worth(v) for v in a])], 5e-5, "a"))
    for d, T0, T, within in ((1e-3, 100, 900, 0.012), (1e-4, 300, 2300, 5e-4)):
        game = kuhn(d)
        seen, bet = {}, game.side[0].find("J", "bet")
        def look(t, state):
            seen[t] = S.start(state) if t == T0 else game.plans(state.current())[0][bet]
        G.run(game, HALF, T, look)
        w = S.Slide(game, 0)
        miss = [abs(w.at(seen[T0][0][0], seen[T0][1][0], t - T0).x[bet] - seen[t]) for t in np.linspace(T0, T, 9).astype(int)[1:]]
        said.append(close(max(miss), 0, within, f"slide with d = {d}"))
    return f"ends to {max(said[:6]):.0e}, slides to {said[6]:.0e} and {said[7]:.0e}"


@test
def slides_of_critique_4():
    """Poker trees of 1,873 nodes: when the slide is over, told from one early state, and when it is over in the run"""
    tied, said = G.solve(G.Game.load(SLIDES + "b_gap0e+00.tree"), inner=True), []
    for name, T0, T, rule in (("b_gap1e-04", 300, 1100, G.RULES["pcfr+"]), ("b_gap1e-04", 300, 500, HALF),
                              ("b_share1e-03", 250, 2600, G.RULES["pcfr+"]), ("b_share1e-03", 250, 2100, HALF)):
        game = G.Game.load(f"{SLIDES}{name}.tree")
        s, seen, came = G.solve(game, inner=True), {}, []
        if "gap" in name:                                        # the owner of a nearly tied move slides until it is gone
            q = [i for i in (0, 1) if (tied.used[i] & ~s.used[i] & (tied.x[i] > 0)).any()][0]
            k = np.flatnonzero(tied.used[q] & ~s.used[q] & (tied.x[q] > 0))[0]
            over = lambda x, last: x[k] <= 1e-9
        else:                                                    # the opponent of a rare move slides until it pays
            here = [s.used[p] & np.r_[False, np.repeat(game.reach(p, s.x) > 0, game.side[p].count)] for p in (0, 1)]
            q = 1 - int(np.argmin([s.sigma[p][here[p]].min() for p in (0, 1)]))
            over = lambda x, last: abs(x - last).max() <= 1e-3
        def look(t, state):
            seen[t] = game.plans(state.current())[q]
            if t == T0:
                seen["H"], seen["rho"] = (v[q] for v in S.start(state))
        G.run(game, rule, T, look)
        told = lambda c: S.Slide(game, q).at(seen["H"], seen["rho"], c).x
        last, low, high = told(1e5), 1.0, 1e5
        while high - low > 0.5:
            middle = (low + high) / 2
            low, high = (low, middle) if over(told(middle), last) else (middle, high)
        came = next(t for t in range(T0, T + 1) if over(seen[t], last))
        close(T0 + high, came, 2, f"{name}, end of the slide")
        said.append(f"{T0 + high:.0f}/{came}")
    return "told/came: " + ", ".join(said)


@test
def whole_trees():
    """Look-half trees of every family and size: the check on the whole tree, few sequences against all, the end against a long clock"""
    said, slowest = [], 0.0
    for name in ("duel-083", "signal-101", "liars-dice-041", "leduc-049", "goofspiel-006", "leduc-086"):
        game, s = P.load(name)
        H, rho = S.start(G.run(game, HALF, 100))
        for p in (0, 1):
            few, size = S.Slide(game, p), rho[p].max()
            for clock in (30.0, 3e3, 1e5):
                t = time.perf_counter()
                r = few.at(H[p], rho[p], clock)
                slowest = max(slowest, time.perf_counter() - t)
                close(r.gap / size, 0, 1e-9 + 1e-11 * clock, f"{name}, clock {clock}: gap")
                if game.side[0].n + game.side[1].n > S.SMALL and name != "leduc-086":
                    every = S.Slide(game, p, [np.ones(side.n, bool) for side in (few.own, few.foe)]).at(H[p], rho[p], clock)
                    close(every.worth, r.worth, 1e-9 * game.size, "few sequences and all")
            end = few.end(H[p], rho[p], s)
            close(end.worth, s.value * (1 - 2 * p), 1e-10 * game.size, f"{name}: not a solution")
            close(end.gap / size, 0, 1e-9, f"{name}: gap at the end")
            said.append(close(few.at(H[p], rho[p], 1e6).worth, end.worth, 1e-10 * game.size, f"{name}: long clock"))
    return f"slowest program {slowest:.2f} s"


@test
def largest_and_arrival():
    """h as th_games works it out, and the arrival against a scan of the forecast"""
    game, _ = P.load("signal-101")
    H, rho = S.start(state := G.run(game, HALF, 100))
    x = game.plans(state.current())
    close(S.largest(game, x, rho), np.linalg.svd(G.coupling(game, x, [r / S.length(side, sigma) for side, sigma, r in zip(game.side, state.current(), rho)]), compute_uv=False)[0], 1e-9)
    game = G.Game.load(SLIDES + "b_share1e-03.tree")
    H, rho = S.start(G.run(game, HALF, 250))
    line = 3e-7 * game.range
    told, _ = S.arrival(game, H, rho, line, floor=False)
    f = S.Forecast(game, H, rho, floor=False)
    before, after = (game.nash_conv([q.x for q in f.look(told[0] * k)]) for k in (0.96, 1.0))
    assert after <= line < before, (before, line, after)
    return f"error {3e-7:.0e} of the range at clock {told[0]:.0f}"


@test
def both_players():
    """`Course`: each step against the closed recursion on the whole tree. Then its arrivals against runs in which both players slide,
    on two trees with noise, for the first two draws each of which it says that no rotation gets over the edge"""
    said, worst = [], 0.0
    for name, seeds in (("signal-079", range(921_010, 921_020)), ("leduc-018", range(921_020, 921_030))):
        done = 0
        for seed in seeds:
            game, seen = G.Game.lab(P.noisy(name, 1e-3, seed)), []
            error, rule = lambda state: game.nash_conv(game.plans(state.current())), G.Rule(alpha=2.3, floor=True, theta=0.5)
            state = G.run(game, rule, 2000, lambda t, state: error(state) <= 1e-4 * game.range)
            H, rho = S.start(state)
            if not done:
                b = S.Both(game, H, rho)
                for d in (3.0, 30.0, 300.0):
                    before = b.H
                    b.go(d)
                    for p, side in enumerate(game.side):
                        U = before[p] + d * game.gradient(p, b.x[1 - p])
                        worst = max(worst, close(U @ b.x[p] - b.rho[p] @ S.length(side, b.x[p]), S.soft(side, U, b.rho[p])[0], 1e-8 * b.size, "a step"))
            line = 1e-6 * game.range
            c = S.Course(game, H, rho, 1e4, 0.5 * line)
            if c.high > S.edge(0.5):
                continue
            told = state.t + c.reaches(line, 0.5)[0]
            came = G.run(game, rule, int(2 * told), lambda t, state: error(state) <= line, start=state).t
            said.append(f"{told:.0f}/{came}")
            done += 1
            if done == 2:
                break
        assert done == 2, f"{name}: every draw is over the edge"
    told, came = np.array([[float(v) for v in w.split("/")] for w in said]).T
    close(np.log(told), np.log(came), math.log(1.5), "arrivals " + ", ".join(said))
    return f"steps to {worst:.0e}, told/came: " + ", ".join(said)


@test
def the_last_turn():
    """Pennies from a start with large sums: how long a slow rotation takes to die down"""
    game, rule, said = G.Game.matrix(np.array([[1.0, -1.0], [-1.0, 1.0]])), G.Rule(floor=True, theta=0.5), []
    for sums in (8.0, 30.0):
        state = G.State(game, rule, [np.r_[1.0, 0.6, 0.4], np.r_[1.0, 0.5, 0.5]], sums)
        H, rho = S.start(state)
        c = S.Course(game, H, rho, 1e5, 1e-6)
        told, e = c.reaches(1e-3 * c.error[0], 0.5)[0], []
        G.run(game, rule, int(1.5 * told), lambda t, state: e.append(game.nash_conv(game.plans(state.current()))), start=state)
        came = 1 + max(t for t, v in enumerate(e) if v > 1e-3 * c.error[0])
        said.append(f"{told:.0f}/{came} (h {c.h[-1][-1]:.3f})")
        close(math.log(told), math.log(came), 0.1, "the wait")
    return "told/came: " + ", ".join(said)


if __name__ == "__main__":
    bad = 0
    for f in TESTS:
        if sys.argv[1:] and f.__name__ not in sys.argv[1:]:
            continue
        t = time.perf_counter()
        try:
            words = f() or ""
        except Exception:
            bad += 1
            words = "FAILED\n" + traceback.format_exc()
        print(f"{f.__name__}: {words} ({time.perf_counter() - t:.1f} s)", flush=True)
    print(f"{bad} failed" if bad else "all passed")
    sys.exit(bad > 0)
