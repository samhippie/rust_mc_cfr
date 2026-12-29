"""Tests of th05_free.py and th05_read.py. Each compares with an answer from elsewhere: worked out by hand, all pure plans listed one by one, th_games' own runs, or an
exact solution of the changed game.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who T05 --most 60 -- $PY experiments/th05_tests.py         # some 10 s. Names: only these tests
"""

import copy
import itertools
import sys
import time
import traceback
import warnings

sys.dont_write_bytecode = True

import th_games as G
import th_pool as P
import th_slow as S
import th05_free as F
import th05_read as R
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.optimize import linprog, minimize

TESTS = []
test = lambda f: TESTS.append(f) or f


def close(a, b, within, what=""):
    off = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)), initial=0.0))
    assert off <= within, f"{what}: off by {off:.1e}, allowed {within:.0e}"
    return off


def erring(game, s, **more):
    return F.Erring(game, s, dict(even=game.plans(game.uniform()), **more))


@test
def a_line_by_hand():
    """Three rows, three columns. The rows (p, 2p, 1 - 3p) solve it for every p from 0 to 1/3. The third column is a mistake that pays 1 + 6p. Against
    even play such a plan wins 2/9 + 2p of 2 that can be won. The columns have one solution, which wins nothing there of 2/9 that can be won. So with both
    seats it is 2/9 + 2p of 20/9, and 2(1/3 - p) of 20/9 are wasted"""
    game = G.Game.matrix([[3, -1, 5], [-1, 1, 2], [1 / 3, 1 / 3, 1]])
    s = G.solve(game, inner=True)
    close(s.value, 1 / 3, 1e-12, "value")
    assert s.free == [1, 0]
    w = erring(game, s)
    for p in (0.0, 0.1, 0.3, 1 / 3):
        x = [np.array([1, p, 2 * p, 1 - 3 * p]), s.x[1]]
        close(w.win(x)["even"], (2 / 9 + 2 * p) / (20 / 9), 1e-12, "win")
        close(w.waste(x, "even"), 2 * (1 / 3 - p) / (20 / 9), 1e-7, "waste")
    c = w.pay["even"][0]
    close(F.best(game, s, 0, c)[1:], [1 / 3, 2 / 3, 0], 1e-9, "best")
    close(F.best(game, s, 0, c, -1)[1:], [0, 0, 1], 1e-9, "worst")


def kuhn():
    def after(mine, theirs):
        worth = 1 if "JQK".index(mine) > "JQK".index(theirs) else -1
        call = lambda player, key, first: G.Decision(player, key, {"call": G.End(2 * worth), "fold": G.End(first)})
        return G.Decision(0, mine, {"bet": call(1, theirs + " bet at", 1),
                                    "check": G.Decision(1, theirs + " checked to", {"bet": call(0, mine + " bet at", -1), "check": G.End(worth)})})
    return G.Game.from_tree(G.Chance([(1 / 6, after(a, b)) for a, b in itertools.permutations("JQK", 2)]), "kuhn by hand")


@test
def kuhn_by_hand():
    """The first player bets the jack with chance a from 0 to 1/3, calls with the queen a + 1/3, bets the king 3a. No a dominates another: folding the
    king pays for a large a, betting the queen after a check for a small one. Against even play a plan wins a/3 more than a = 0"""
    game = kuhn()
    s, side = G.solve(game, inner=True), game.side[0]
    assert s.free == [1, 0]
    w = erring(game, s)
    def plan(a):
        sigma = np.zeros(side.n)
        sigma[0] = 1.0
        for key, move, share in (("J", "bet", a), ("Q", "bet", 0), ("K", "bet", 3 * a), ("J bet at", "call", 0), ("Q bet at", "call", a + 1 / 3),
                                 ("K bet at", "call", 1)):
            sigma[side.find(key, move)] = share
            sigma[side.find(key, {"bet": "check", "call": "fold"}[move])] = 1 - share
        return [side.plan(sigma), s.x[1]]
    for a in (0.0, 0.1, 0.25, 1 / 3):
        close(game.nash_conv(plan(a)), 0, 1e-12, "a solution")
        close(w.waste(plan(a), "even"), 0, 1e-7, "waste")
        close((w.win(plan(a))["even"] - w.win(plan(0))["even"]) * w.can["even"], a / 3, 1e-12, "win")
    close(F.best(game, s, 0, w.pay["even"][0]), plan(1 / 3)[0], 1e-9, "best")


@test
def the_game_with_three_ends():
    """Critic 3's: the first player stays out (0) or comes in, and then we take c (1) or d (2). Every plan of ours solves it, only d isn't dominated. The
    first player's coming in is never a best answer, so no pass teaches us anything: half prediction, CFR+ and CFR stay where they begin, at one half. The
    partner brings them to d"""
    game = G.Game.from_tree(G.Decision(0, "start", {"out": G.End(0), "in": G.Decision(1, "then", {"c": G.End(-1), "d": G.End(-2)})}), "three ends")
    s = G.solve(game, inner=True)
    w, d = erring(game, s), game.side[1].find("then", "d")
    for share in (0.0, 0.5, 1.0):
        x = [s.x[0], np.zeros(3)]
        x[1][0], x[1][d], x[1][3 - d] = 1, share, 1 - share
        close(w.waste(x, "even"), (1 - share) / 2 / w.can["even"], 1e-7, "waste")
    ends = []
    for rule in (F.HALF, G.RULES["plus"], G.RULES["cfr"]):
        plain, cured = F.run([game], [(0, rule, 0, 0, 0, [1000]), (0, rule, F.SHARE, 250, 0, [1000])])
        ends.append((F.last(game, rule, plain[1000], 1000)[1][d], F.last(game, rule, cured[1000], 1000)[1][d]))
    assert all(a == 0.5 and b > 0.999 for a, b in ends), ends
    return "share of d without and with the partner: " + ", ".join(f"{a:.2f} {b:.2f}" for a, b in ends)


@test
def repairs_against_all_pure_plans():
    """`repair` against the same program written with every pure plan of the other player, one row each, on small trees and arbitrary plans"""
    rng, worst, seen = np.random.default_rng(939_001), 0.0, 0
    for name in ("kuhn", "duel:seed=939011", "duel:seed=939012", "signal:seed=939013", "signal:seed=939014"):
        game = G.Game.lab(name)
        for p in (0, 1):
            own, foe = game.side[p], game.side[1 - p]
            if np.prod(foe.count.astype(float)) > 5000:
                continue
            pure = []
            for moves in itertools.product(*(range(k) for k in foe.count)):
                sigma = np.zeros(foe.n)
                sigma[np.r_[0, foe.start + np.array(moves)]] = 1.0
                pure.append(foe.plan(sigma))
            pay = np.array([game.gradient(p, y) for y in np.unique(pure, axis=0)])
            for _ in range(3):
                x, c = own.plan(own.share(np.r_[0.0, rng.exponential(size=own.n - 1) ** 3])), game.gradient(p, foe.plan(foe.uniform))
                r = linprog(-c, -pay, -(pay @ x) + 1e-9 * G._unit(game), own.flow(), np.eye(1, 1 + own.m)[0], method="highs")
                worst, seen = max(worst, close(c @ F.repair(game, p, x, c), -r.fun, 1e-7 * game.size, name)), seen + 1
    assert seen >= 15, seen
    return f"{seen} plans, largest difference {worst:.0e}"


LOOK = ("signal-101", "duel-083", "leduc-049", "liars-dice-028")


@test
def the_runner_against_the_toolkit():
    """R, m and X after passes 1, 2, 7 and 40, and the next strategies, for five rules on four trees"""
    games, worst, at = [P.load(t)[0] for t in LOOK], 0.0, [1, 2, 7, 40]
    for rule in [G.RULES[k] for k in ("cfr", "dcfr", "plus", "pcfr+")] + [F.HALF]:
        for game, states in zip(games, F.run(games, [(i, rule, 0, 0, 0, at) for i in range(len(games))])):
            def look(t, state):
                if t in at:
                    for a, b in zip(states[t], (state.R, state.m, state.X)):
                        for u, v in zip(a, b):
                            nonlocal worst
                            worst = max(worst, close(u / abs(v).max(), v / abs(v).max(), 1e-9, f"{game.name}, pass {t}"))
                    close(np.concatenate(F.last(game, rule, states[t], t)), np.concatenate(game.plans(state.current())), 1e-9, "next plans")
            G.run(game, rule, 40, look)
    return f"largest relative difference {worst:.0e}"


def with_partner(game, share):
    """The game that a run with a lasting partner plays: (1 - e) u(x, y) + e u(x, even) + e u(even, y), one bonus after each own sequence"""
    even, new = game.plans(game.uniform()), copy.copy(game)
    A = (1 - share) * game.A.tolil()
    A[:, 0] += share * (game.A @ even[1])[:, None]
    A[0, :] += share * (game.AT @ even[0])[None, :]
    new.A = sp.csr_matrix(A)
    new.AT = new.A.T.tocsr()
    return new


@test
def the_partner():
    """With a lasting partner a run solves the game `with_partner`, whose exact solutions a linear program finds. Its plans waste nothing in the first
    game, however large the share, and with a small share they are the best solutions there against even play"""
    said, games = [], [P.load(t) for t in LOOK]
    out = F.run([g for g, _ in games], [(i, F.HALF, 0.1, 10_000, 0, [10_000]) for i in range(len(games))])
    for (game, s), states in zip(games, out):
        w, x = erring(game, s), F.last(game, F.HALF, states[10_000], 10_000)
        said += [close(with_partner(game, 0.1).nash_conv(x) / game.range, 0, 1e-5, f"{game.name}: the run solves the changed game"),
                 game.nash_conv(x) / game.range]
        for share in (0.3, 0.1, 1e-3, 1e-5):
            x = G.solve(with_partner(game, share)).x
            close(w.waste(x, "even"), 0, 1e-6, f"{game.name}, share {share}: waste")
        pick = [F.best(game, s, p, w.pay["even"][p]) for p in (0, 1)]
        close(w.win(x)["even"], w.win(pick)["even"], 1e-3, f"{game.name}: the best solution")
    return "errors in the changed game and in the first: " + ", ".join(f"{e:.0e}" for e in said)


def again(game, p, x, passes=1000, rule=G.RULES["plus"]):
    """Player p's answer of a second run against the first answer x, made as th05_free.measure_again does"""
    new = F.over(game, p, x)
    states = F.run([new], [(0, rule, F.SHARE, passes // F.PART, 0, [passes // 2, passes])])[0]
    return (F.last(new, rule, states[passes], passes) if rule is F.HALF else F.average(new, states[passes], states[passes // 2]))[p]


@test
def the_second_run_by_hand():
    """In the matrix game it goes from any p to 1/3, in critic 3's game from any share to d. In Kuhn no plan does as well as another one against every
    opponent, so from any a it has to come back to a, although the partner likes 1/3. CFR+ stops short in the matrix game: it still swings when the
    partner leaves, and its cuts at zero forget a part of the pull. It has to get past 1/4 there"""
    game, short = G.Game.matrix([[3, -1, 5], [-1, 1, 2], [1 / 3, 1 / 3, 1]]), []
    for p in (0.0, 0.2):
        first = np.array([1, p, 2 * p, 1 - 3 * p])
        close(again(game, 0, first, 1000, F.HALF)[1:], [1 / 3, 2 / 3, 0], 1e-3, "matrix")
        short.append(again(game, 0, first)[1])
    assert min(short) > 0.25, short
    game = G.Game.from_tree(G.Decision(0, "start", {"out": G.End(0), "in": G.Decision(1, "then", {"c": G.End(-1), "d": G.End(-2)})}), "three ends")
    close(again(game, 1, np.array([1, 0.5, 0.5]))[game.side[1].find("then", "d")], 1, 1e-9, "three ends")
    game, off = kuhn(), []
    s = G.solve(game, inner=True)
    for q in (0.0, 0.5, 1.0):
        x = (1 - q) * F.best(game, s, 0, game.gradient(0, game.plans(game.uniform())[1]), -1) + q * F.best(game, s, 0, game.gradient(0, game.plans(game.uniform())[1]))
        off.append(close(again(game, 0, x, 10_000), x, 2e-3, "Kuhn"))
    return f"Kuhn comes back to {max(off):.0e}, CFR+ in the matrix game to {short[0]:.3f} and {short[1]:.3f} in place of 0.333"


@test
def the_second_run_on_trees():
    """`over` pays what it should. Against 100 players drawn by lot the answer is never behind the first one by more than `back` says, and that is little.
    And from even play it wins what the linear program does, but for the order of the partner's share, 0.02 of what can be won: the run
    with the partner settles where the game with the partner is solved, and goes on to a solution nearby when the partner leaves"""
    rng, said = np.random.default_rng(939_002), []
    draw = lambda side: side.plan(side.share(np.r_[0.0, rng.exponential(size=side.n - 1) ** 3]))
    games = [P.load(t) for t in LOOK]
    states = F.run([g for g, _ in games], [(i, G.RULES["plus"], 0, 0, 0, [500, 1000]) for i in range(len(games))])
    for (game, s), state in zip(games, states):
        first, w = F.average(game, state[1000], state[500]), erring(game, s)
        for p in (0, 1):
            if not s.free[p]:
                continue
            other, z, y = game.side[1 - p], draw(game.side[p]), draw(game.side[1 - p])
            close(F.over(game, p, first[p]).gradient(p, y) @ z, game.gradient(p, y) @ (z - first[p]), 1e-9 * game.size, "over")
            x = again(game, p, first[p])
            less = game.gradient(1 - p, x) - game.gradient(1 - p, first[p])                      # what the other player gets more than before
            back = other.values(less)[0][0]
            assert max(less @ draw(other) for _ in range(100)) <= back + 1e-12 and back < 1e-3 * game.range, (game.name, back)
            c = w.pay["even"][p]
            can, most = game.side[p].values(c)[0][0] - (s.value, -s.value)[p], c @ F.repair(game, p, first[p], c)
            said.append(((most - c @ first[p]) / can, (most - c @ x) / can))
            assert -10 * back / can - 1e-6 < said[-1][1] < F.SHARE, (game.name, p, said[-1], back / can)     # ahead only by what it gives up
    return "behind the program, first and second answer: " + ", ".join(f"{a:.3f} {b:.3f}" for a, b in said)


@test
def best_replies():
    """`reply` gets the most that can be got, and is even at ties: against one's own even play every move of the last two rows is as good"""
    for t in LOOK:
        game = P.load(t)[0]
        even = game.plans(game.uniform())
        for p, x in enumerate(F.reply(game, even)):
            c = game.gradient(p, even[1 - p])
            close(c @ x, game.side[p].values(c)[0][0], 1e-9 * game.size, "worth")
    game = G.Game.matrix([[0, 0], [2, 1], [1, 2]])
    close(F.reply(game, game.plans(game.uniform()))[0], [1, 0, 0.5, 0.5], 1e-12, "ties")


def own_way(game, s, p, H, rho, rounds=200):
    """The most H.x - sum of rho |x| over the solutions, without th_slow: linear programs find corners of the set, one after the other, and a small convex
    program the best mix of those found. Returns (x, its worth, how much more any solution could have at most)"""
    side, size = game.side[p], rho.max()
    worth = lambda x: (H @ x - rho @ S.length(side, x)) / size
    def slope(x):
        n = S.length(side, x)
        return (H - np.r_[0.0, np.repeat(np.divide(rho, n, out=np.zeros(side.m), where=n > 0), side.count)] * x) / size
    corners, mix = [s.x[p]], np.ones(1)
    for _ in range(rounds):
        A = np.array(corners)
        if len(A) > 1:
            r = minimize(lambda w: -worth(w @ A), np.r_[mix, 0.0], jac=lambda w: -(A @ slope(w @ A)), bounds=[(0, 1)] * len(A), method="SLSQP",
                         constraints=dict(type="eq", fun=lambda w: w.sum() - 1, jac=np.ones_like), options=dict(maxiter=500, ftol=1e-15))
            mix = np.maximum(r.x, 0.0) / np.maximum(r.x, 0.0).sum()
        x = mix @ A
        corner = F.best(game, s, p, slope(x))
        more = float(slope(x) @ (corner - x))
        if more < 1e-9:
            break
        corners.append(corner)
    return x, worth(x), more


@test
def the_shared_tool_my_own_way():
    """th_slow's `end` against `own_way` on look trees with up to 12 free directions: the same worth, and the same shares wherever there are sums"""
    d, n, worst = F.trees_of("look").iloc[::9], 0, [0.0, 0.0]
    d = d[d[["free_all0", "free_all1"]].max(axis=1) <= 12]
    games = [P.load(t) for t in d.index]
    for (game, s), states in zip(games, F.run([g for g, _ in games], [(i, F.HALF, 0, 0, 0, [30]) for i in range(len(games))])):
        for p in (0, 1):
            if s.free[p]:
                H = F.HALF.discounted(states[30][0][p], 30) + F.HALF.theta * states[30][1][p]
                H, rho = S.even_out(game.side[p], H, S.length(game.side[p], np.maximum(H, 0.0)))
                x, worth, more = own_way(game, s, p, H, rho)
                r = S.Slide(game, p).end(H, rho, s)
                theirs = (H @ r.x - rho @ S.length(game.side[p], r.x)) / rho.max()
                assert worth <= theirs + 1e-8 and theirs <= worth + more + 1e-8, (game.name, p, worth, theirs, more)
                there = np.r_[False, np.repeat(rho > 1e-3 * rho.max(), game.side[p].count)]
                if more < 1e-8:
                    worst[1] = max(worst[1], close(r.x[there], x[there], 1e-2, f"{game.name}, player {p}: shares"))
                worst[0], n = max(worst[0], abs(worth - theirs)), n + 1
    assert n >= 10, n
    return f"{n} programs, worth to {worst[0]:.0e} of the largest sum, shares to {worst[1]:.0e}"


@test
def answers_of_the_labs_program():
    """The plans read from the lab's program have the errors it says: UC on four trees, against th_pool's stored runs"""
    games = [P.load(t)[0] for t in LOOK]
    stored = P.runs("look").query("rule == 'UC'").groupby("id")[["average", "last"]].min().min(axis=1)
    errors = [game.nash_conv(x) / game.range for game, x in zip(games, F.answers(games, F.LAB["UC"]))]
    assert all(e <= 1.1e-12 or e <= 2 * stored[t] for e, t in zip(errors, LOOK)), errors
    return "errors " + ", ".join(f"{e:.0e}" for e in errors)


@test
def the_bands():
    """One tree for each base game: the usual t band. Each tree twice: the same band, not a narrower one. A base game drawn twice: as if it were two"""
    x = np.random.default_rng(939_003).exponential(size=40)
    frame = lambda values, bases: (pd.Series(values, range(len(values))), pd.Series(bases, range(len(values))))
    usual = [x.mean(), *stats.t.interval(0.98, 39, x.mean(), stats.sem(x))]
    for values, bases in ((x, np.arange(40)), (np.repeat(x, 2), np.repeat(np.arange(40), 2))):
        close(np.ravel(R.ends(*frame(values, bases), 0.98)), usual, 1e-12, "t band")
    close(np.ravel(R.ends(*frame(x, np.arange(40)), 0.95, np.r_[2.0, np.ones(39)][None])), np.ravel(R.ends(*frame(np.r_[x, x[0]], np.arange(41)), 0.95)), 1e-12)


@test
def the_lines_on_made_up_tables():
    """The look half's table with answers changed by hand: three points more from every stranger is a yes, one point a no, a loss in every tenth tree harms,
    and where nothing was foretold the forecast is wrong"""
    t = R.table("look")
    base = P.table().base[t["error"].index]
    said = lambda t, k: int(R.answer(R.lines(t)[k], base)[1][0])
    def changed(by, arm="CFR+ 1000 again", first="CFR+ 1000"):
        new = {k: v.copy() for k, v in t.items()}
        for k in R.PLAYERS:
            new[f"win_{k}"][arm] = new[f"win_{k}"][first] + by
        return new
    every_tenth = np.where(np.arange(len(base)) % 10 == 0, -0.02, 0.03)
    assert [said(changed(by), 0) for by in (0.03, 0.01)] == [1, -1] and [said(changed(by), 1) for by in (0.03, every_tenth)] == [1, -1]
    blind = {k: v.copy() for k, v in t.items()}
    for k in ("error", *(f"win_{foe}" for foe in R.PLAYERS)):
        blind[k]["half told 30"] = np.nan
    assert said(blind, 7) == -1


if __name__ == "__main__":
    warnings.simplefilter("ignore")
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
