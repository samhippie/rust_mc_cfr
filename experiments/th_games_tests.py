"""Tests of th_games.py. Each one compares with an answer from elsewhere: a number worked out by hand, a count that shares no
code with the one under test, or the lab's program.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who tests --most 100 -- $PY experiments/th_games_tests.py 1     # games and solutions
    $PY experiments/th_slot.py --who tests --most 100 -- $PY experiments/th_games_tests.py 2     # rules, against the lab's program

Each part takes less than a minute. Names after the number: only these tests. Exit code 1 if one fails.
"""

import csv
import gzip
import itertools
import math
import sys
import tempfile
import time
import traceback
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True

import th_games as G
import numpy as np

TESTS = {1: [], 2: []}
NINE = ["kuhn", "leduc", "duel:seed=24", "duel:seed=9", "signal:seed=63", "signal:seed=1777", "goofspiel:4", "matrix:seed=1", "matrix:seed=2"]


def test(part):
    return lambda f: TESTS[part].append(f) or f


def close(a, b, within, what=""):
    off = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)), initial=0.0))
    assert off <= within, f"{what}: off by {off:.1e}, allowed {within:.0e}"
    return off


def refused(f, words):
    try:
        f()
    except ValueError as e:
        assert words in str(e), f"another complaint than {words!r}: {e}"
        return
    raise AssertionError(f"nothing refused, expected: {words}")


# ------------------------------------------------------------------------------------------------ 1: games and solutions


def kuhn():
    """Kuhn poker: each player gets one of the cards J, Q, K and has put in 1. One bet of 1 is allowed"""
    def deal(a, b):
        win = 1 if a > b else -1
        facing = lambda player, key, folded: G.Decision(player, key, {"fold": G.End(folded), "call": G.End(2 * win)})
        mine, yours = "JQK"[a], "JQK"[b]
        checked = G.Decision(1, yours + ", checked to", {"check": G.End(win), "bet": facing(0, mine + ", bet into", -1)})
        return G.Decision(0, mine, {"check": checked, "bet": facing(1, yours + ", bet into", 1)})
    return G.Chance([(1 / 6, deal(a, b)) for a in range(3) for b in range(3) if a != b])


@test(1)
def kuhn_by_hand():
    """The value and all solutions of Kuhn poker (Kuhn 1950). Player 0 bets the jack with a chance t from 0 to 1/3, the king
    with 3t, never the queen, and calls with the queen with t + 1/3. Player 1 has one solution"""
    game = G.Game.from_tree(kuhn(), "kuhn by hand")
    s = G.solve(game, inner=True)
    close(s.value, -1 / 18, 1e-15, "value")
    assert s.free == [1, 0], s.free
    a, b = game.side
    unit = lambda side, key, action: np.eye(side.n)[side.find(key, action)]
    bet, king, call = unit(a, "J", "bet"), unit(a, "K", "bet"), unit(a, "Q, bet into", "call")
    close(G.extent(game, s, 0, bet), [0, 1 / 3], 1e-9, "bets with the jack")
    close(G.extent(game, s, 0, king - 3 * bet), 0, 1e-9, "bets with the king less three times that")
    close(G.extent(game, s, 0, call - bet), 1 / 3, 1e-9, "calls with the queen less that")
    never = [("Q", "bet"), ("J, bet into", "call"), ("K, bet into", "fold")]
    assert set(np.flatnonzero(~s.used[0])) == {a.find(*n) for n in never}
    only = {("J, bet into", "call"): 0, ("Q, bet into", "call"): 1 / 3, ("K, bet into", "call"): 1,
            ("J, checked to", "bet"): 1 / 3, ("Q, checked to", "bet"): 0, ("K, checked to", "bet"): 1}
    close([s.sigma[1][b.find(*k)] for k in only], list(only.values()), 1e-15, "player 1")
    # Betting the queen wins 1 from the jack, loses 2 to the king: -1/2. Checking is worth -1/3. The queen comes with 1/3
    close(s.loss[0][a.find("Q", "bet")], 1 / 18, 1e-15, "loss of a bet with the queen")
    # Calling a bet with the jack costs 1 more than folding, and a bet comes with 1/3 (the jack) x 1/2 (the king) x 3t
    close(G.largest_loss(game, s, 1, b.find("J, bet into", "call")), 1 / 6, 1e-9, "largest loss of a call with the jack")
    assert a.name(a.find("Q, bet into", "call")) == "Q:check > Q, bet into:call"
    return f"value -1/18, player 0's solutions one line from t = 0 to 1/3, player 1's a point"


def pure_plans(side):
    """All plans with chances 0 and 1"""
    def after(s):
        plans = [np.eye(side.n)[s]]
        for k in np.flatnonzero(side.parent == s):
            below = [y for t in range(side.start[k], side.start[k] + side.count[k]) for y in after(t)]
            plans = [x + y for x in plans for y in below]
        return plans
    return np.array(after(0))


def corners(B):
    """(the value, the corners of the set of best mixes) for the row player of the whole-number matrix B, by trying every
    choice of constraints that could hold exactly: a row unused, or a column that takes the mix down to the value"""
    n, k = B.shape
    rows = np.vstack([np.hstack([np.eye(n), np.zeros((n, 1))]), np.hstack([B.T, -np.ones((k, 1))])])     # @ (mix, value) >= 0
    M = rows[np.array(list(itertools.combinations(range(n + k), n)))]
    M = np.concatenate([M, np.tile(np.r_[np.ones(n), 0.0], (len(M), 1, 1))], axis=1)
    M = M[abs(np.linalg.det(M)) > 0.5]                           # whole numbers inside, so a determinant is 0 or at least 1
    z = np.linalg.solve(M, np.eye(1, n + 1, n)[0][None, :, None].repeat(len(M), 0))[:, :, 0]
    z = z[(z @ rows.T >= -1e-9).all(1)]
    best = z[:, n].max()
    return best, np.unique(z[z[:, n] > best - 1e-9][:, :n].round(12), axis=0)


def small_tree(rng, before=""):
    """Player 0 holds one of two cards and picks an action. Player 1 sees the action, not the card, and answers. After some
    of these pairs player 0 decides once more. Payoffs are whole numbers from -2 to 2, so ties and many solutions are common"""
    end = lambda: G.End(int(rng.integers(-2, 3)))
    more, quiet = rng.random((2, 2)) < 0.3, rng.random(2) < 0.2
    def answer(card, a):
        reply = lambda b: G.Decision(0, (before, card, a, b), {"x": end(), "y": end()}) if more[a, b] else end()
        return end() if quiet[a] else G.Decision(1, (before, a), {b: reply(b) for b in (0, 1)})
    return G.Chance([(0.5, G.Decision(0, (before, card), {a: answer(card, a) for a in (0, 1)})) for card in (0, 1)])


@test(1)
def all_solutions():
    """Value, support, number of free directions, the least and most of a weight and the largest loss of the unused actions,
    against a list of all corners of the set of solutions"""
    rng, several, unused, off = np.random.default_rng(990001), 0, 0, 0.0
    games = [(G.Game.matrix(rng.integers(-2, 3, rng.integers(2, 6, 2))), 1) for _ in range(60)]
    trees = (G.Game.from_tree(small_tree(rng)) for _ in itertools.count())
    few = lambda game: math.comb(sum(n := [len(pure_plans(side)) for side in game.side]), n[0]) < 5000
    games += [(game, 2) for game in itertools.islice(filter(few, trees), 60)]
    for game, cards in games:
        s, pure = G.solve(game, inner=True), [pure_plans(side) for side in game.side]
        B = np.rint(pure[0] @ (game.A @ pure[1].T) * cards)
        listed = [corners(B), corners(-B.T)]
        for p, (value, mixes) in enumerate(listed):
            plans, theirs = mixes @ pure[p], listed[1 - p][1] @ pure[1 - p]
            off = max(off, close(s.value * (1 - 2 * p), value / cards, 1e-12, "value"))
            assert ((plans > 1e-9).any(0) == s.used[p]).all(), f"support {s.used[p]}, listed {plans}"
            free = np.linalg.matrix_rank(plans - plans[0], 1e-9)
            assert free == s.free[p], f"free {s.free[p]}, listed {free}"
            c = rng.normal(size=plans.shape[1])
            off = max(off, close(G.extent(game, s, p, c), [(plans @ c).min(), (plans @ c).max()], 1e-8, "extent"))
            several += free > 0
            side = game.side[p]                                  # an action that ends the player's part loses most at a corner
            losses = np.max([game.losses(p, [plans[0], y] if p == 0 else [y, plans[0]]) for y in theirs], axis=0)
            for k in np.flatnonzero(~s.used[p] & s.used[p][side.above]):
                if k not in side.parent:
                    off = max(off, close(G.largest_loss(game, s, p, k), losses[k], 1e-8, "largest loss"))
                    unused += 1
    assert several > 40 and unused > 100
    return f"{len(games)} games, {several} of {2 * len(games)} players with several solutions, {unused} unused actions; largest difference {off:.0e}"


@test(1)
def known_values():
    """Leduc against wiki/exact.py, dice and Goofspiel against theory. NashConv is the proof in each case"""
    known = {"leduc": -0.085606424078, "leduc:cap=1": -0.0781063433444, "liars-dice:3": 1 / 9, "liars-dice:4": 1 / 16, "goofspiel:4": 0}
    out = []
    for name, value in known.items():
        game = G.Game.lab(name)
        s = G.solve(game)
        close(s.value, value, 1e-12, name)
        close(s.nash_conv, 0, 1e-15 * game.range, name)
        out.append(f"{name} {s.value:.12f}")
    return ", ".join(out)


@test(1)
def lab_info():
    """Sizes, payoffs and the NashConv of uniform play against what the lab's program says about nine games"""
    off, (head, *rows) = 0.0, [line.split(", ") for line in G.lab("info", *NINE).splitlines()]
    for name, row in zip(NINE, rows, strict=True):
        want, game = dict(zip(head, row)), G.Game.lab(name)
        sizes = [len(game.nodes), len(game.end_value), game.side[0].m, game.side[1].m]
        assert sizes == [int(want[c]) for c in ("nodes", "terminals", "infosets_p1", "infosets_p2")], (name, sizes, want)
        close([game.low, game.high], [float(want["payoff_min"]), float(want["payoff_max"])], 1e-6, name)
        got = game.nash_conv(game.plans(game.uniform()))
        off = max(off, close(got, float(want["uniform_nash_conv"]), 5.1e-7, name))
    return f"{len(NINE)} games, NashConv of uniform play to the six decimals that it prints ({off:.0e})"


@test(1)
def round_trip():
    """A tree of our own to a file, back, and through the lab's program"""
    rng = np.random.default_rng(990002)
    first = G.Decision(1, "first", {a: small_tree(rng, a) for a in "abc"})
    game = G.Game.from_tree(G.Chance([(0.25, first), (0.75, kuhn())]), "round trip")
    with tempfile.TemporaryDirectory(dir=G.TREES) as folder:   # where this branch may write
        path = game.save(Path(folder, "mine.tree")).as_posix()
        again = G.Game.load(path)
        for a, b in ((game.nodes, again.nodes), (game.child, again.child), (game.prob, again.prob), (game.A.toarray(), again.A.toarray())):
            assert (a == b).all()
        rows = G.lab_run(["file:" + path], G.RULES["dcfr"], 100)["file:" + path]
    mine = []
    s = G.run(again, G.RULES["dcfr"], 100, lambda t, r: mine.append(r.errors()), exact=True)
    off = close(mine / rows[:, 1:3], 1, 1e-9, "NashConv")
    close(again.value(again.plans(s.average())), rows[-1, 3], 1e-9, "value")
    return f"{game}; 100 passes by the lab's program agree to a relative {off:.0e}"


@test(1)
def refusals():
    """What isn't a game with perfect recall, or isn't a plan, is refused"""
    E, D = G.End(1), G.Decision
    tree = G.Game.from_tree
    refused(lambda: tree(G.Chance([(0.5, E), (0.4, E)])), "add up to 1")
    refused(lambda: tree(G.Chance([(1.5, E), (-0.5, E)])), "negative")
    refused(lambda: tree(G.Chance([(0.5, D(0, "k", {"a": E, "b": E})), (0.5, D(0, "k", {"b": E, "a": E}))])), "elsewhere")
    refused(lambda: tree(D(0, "k", {a: D(0, "later", {"c": E, "d": E}) for a in "ab"})), "perfect recall")
    refused(lambda: tree(D(0, "k", {"a": D(0, "k", {"a": E})})), "perfect recall")
    refused(lambda: tree(D(2, "k", {"a": E})), "players are 0 and 1")
    game = tree(kuhn())
    refused(lambda: game.nash_conv(game.uniform()), "not a plan")
    lonely = G.solve(tree(G.Chance([(0.5, D(0, "k", {"a": E, "b": G.End(3)})), (0.5, G.End(0))])), inner=True)
    assert lonely.value == 1.5 and lonely.free == [0, 0]         # a game in which player 1 never moves is fine
    return "seven kinds of mistakes"


@test(1)
def two_by_two():
    """Couplings that can be worked out by hand"""
    rng, off = np.random.default_rng(990003), 0.0
    for d, e in rng.uniform(0.1, 0.9, (20, 2)):                  # A[i, j] = (i - d)(j - e): player 0 plays row 1 with chance d
        game = G.Game.matrix(np.outer([-d, 1 - d], [-e, 1 - e]))
        s = G.solve(game, inner=True)
        close(s.x[0][1:], [1 - d, d], 1e-12, "plan")
        hand = np.hypot(d, 1 - d) * np.hypot(e, 1 - e)
        off = max(off, close(G.couplings(game, s.x), [hand], 1e-12, "coupling"))
        off = max(off, close(G.couplings(game, s.x, [[4.0], [9.0]]), [hand / 6], 1e-12, "coupling with sums"))
    return f"20 games to {off:.0e}"


@test(1)
def law_of_the_end():
    """One pass of predictive CFR near a solution, differentiated by trying small changes, must have the factors that
    wiki/concepts/end-of-run-law.md works out from the couplings h: the roots z of z (z - 1)^2 = -h^2 ((1 + theta) z - theta)^2"""
    rng, off, seen = np.random.default_rng(990004), 0.0, 0
    for name, size in (("kuhn", 1.0), ("matrix:seed=1", 1.0), ("duel:seed=24", 0.05), ("duel:seed=1689", 0.05)):
        game = G.Game.lab(name)
        s = G.solve(game, inner=True)
        on = [np.flatnonzero(u)[1:] for u in s.used]
        S = [size * game.range * rng.uniform(1, 2, side.m) for side in game.side]
        h = G.couplings(game, s.x, S)
        cut = np.cumsum([len(on[0]), len(on[1]), len(on[0])])
        for theta in (0.0, 0.5, 1.0):
            def after(change):
                r = G.State(game, G.Rule(theta=theta), s.sigma, S)
                for v, k, d in zip((*r.R, *r.m), (*on, *on), np.split(change, cut)):
                    v[k] += d
                r.step()
                return np.concatenate([v[k] for v, k in zip((*r.R, *r.m), (*on, *on))])
            small = 1e-5 * size * game.range * min(s.sigma[p][on[p]].min() for p in (0, 1))
            J = np.array([after(small * e) - after(-small * e) for e in np.eye(2 * cut[1])]).T / (2 * small)
            found = np.linalg.eigvals(J)
            for v in h:
                law = np.roots(np.polyadd([1, -2, 1, 0], v**2 * np.poly1d([1 + theta, -theta])**2))
                off = max(off, max(abs(found - z).min() for z in law))
                seen += 1
    assert off < 1e-5, f"a factor of the law is {off:.0e} away from every factor of the pass"
    return f"{seen} couplings; the law's factors are among those of the pass, to {off:.0e}"


@test(1)
def published_couplings():
    """The largest h after 10,000 passes of PDCFR+ against the lab's own table, results/t18-edge.csv.gz, made by other code"""
    off, rows = 0.0, list(csv.DictReader(gzip.open(Path(__file__).parents[1] / "results/t18-edge.csv.gz", "rt")))
    for row in rows:
        if row["game"] in ("duel:seed=9", "duel:seed=68", "duel:seed=10") and row["theta"] == "1.0":
            game = G.Game.lab(row["game"])
            r = G.run(game, G.RULES["pdcfr+"], 10000)
            s = G.solve(game, inner=True)
            x = s.x if s.free == [0, 0] else game.only(game.plans(r.average()), s.used)
            off = max(off, close(G.couplings(game, x, r.sums())[0], float(row["h_max_10000"]), 2e-6, row["game"]))
    return f"three duels, one of them with many solutions, to {off:.0e}"


@test(1)
def solutions_stay():
    """A start other than uniform. From a solution with large sums no rule moves away, for as long as nothing is discounted"""
    off = 0.0
    for name in ("kuhn", "leduc:cap=1", "duel:seed=24"):
        game = G.Game.lab(name)
        s = G.solve(game, inner=True)
        for rule in ("cfr", "plus", "pcfr+"):
            r = G.run(game, G.RULES[rule], 50, start=G.State(game, G.RULES[rule], s.sigma, 100 * game.range))
            off = max(off, close(np.divide(r.errors(), game.range), 0, 1e-13, f"{name} {rule}"))
        halves = G.run(game, G.RULES["pdcfr+"], 20, start=G.run(game, G.RULES["pdcfr+"], 30))
        assert halves.t == 50 and halves.errors() == G.run(game, G.RULES["pdcfr+"], 50).errors()
    return f"NashConv stays below {off:.0e} of the range for 50 passes; 30 + 20 passes are 50"


@test(1)
def widest_support():
    """On larger games: exact, a clear gap between used and unused actions, and for a few of them the most weight that any
    plan can give them that is optimal by the definition alone (it guarantees the value)"""
    names = ["leduc:cap=1", "leduc", "signal:seed=63", "signal:seed=1777", "duel:seed=8977", "duel:seed=8327", "liars-dice:4", "goofspiel:4"]
    rng, used, unused, wrong, asked = np.random.default_rng(990005), 0.0, np.inf, 0, 0
    for name in names:
        game = G.Game.lab(name)
        s = G.solve(game, inner=True)
        close(s.nash_conv, 0, 2e-15 * game.range, name)
        for p, side in enumerate(game.side):
            reach = np.r_[0.0, np.repeat(game.reach(p, s.x), side.count)] * game.range
            here = s.used[p][side.above] & (reach > 0)
            loss = s.loss[p][here] / reach[here]
            used = max(used, loss[s.used[p][here]].max())
            unused = min(unused, loss[~s.used[p][here]].min(initial=np.inf))
            if name not in names[:3]:
                continue
            other = game.side[1 - p]                             # plans y and w with E y = e, (payoffs)'y >= F'w, w[0] >= value
            pay = game.AT if p == 0 else -game.A
            rows = G.sp.hstack([-pay, other.flow().T])
            flow = G.sp.hstack([side.flow(), G.sp.csr_matrix((1 + side.m, 1 + other.m))])
            low = np.r_[np.zeros(side.n), s.value * (1 - 2 * p) - 1e-11, np.full(other.m, -np.inf)]
            for k in rng.choice(np.flatnonzero(here), 12, replace=False):
                goal = -np.eye(1, len(low), k)[0]
                most = -G._program(goal, rows, np.zeros(other.n), flow, np.eye(1, 1 + side.m)[0], low, np.full(len(low), np.inf)).fun
                wrong += (most > 1e-5) != s.used[p][k]
                asked += 1
    assert wrong == 0, f"{wrong} of {asked} actions sorted wrongly"
    assert used < 1e-13 and unused > 1e-10
    return f"{len(names)} games: used actions lose at most {used:.0e} of what is at stake there, unused ones at least {unused:.0e}; {asked} actions asked one by one"


@test(1)
def leaving_early():
    """`free` where a used action ends the game before the other player has moved, or pays 0 everywhere. Chance deals player 0
    one of two cards, it leaves for a payment or stays, and both then choose at the same time. Until 29 December 2026 rounding
    passed for couplings here (found by critic 2 of theory batch 1). The other count comes from all pure plans: the solutions
    of the big matrix, whose rank on the used plans needs no scaling, in exact fractions"""
    def rank(M):
        M, r = [[Fraction(v).limit_denominator(64) for v in row] for row in M], 0
        for c in range(len(M[0]) if M else 0):
            k = next((i for i in range(r, len(M)) if M[i][c]), None)
            if k is None:
                continue
            M[r], M[k] = M[k], M[r]
            for i in range(r + 1, len(M)):
                f = M[i][c] / M[r][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
            r += 1
        return r
    rng, games, early = np.random.default_rng(990006), 0, 0
    for k in range(300):
        leave = float(rng.choice([0.0, 0.5]))
        def card(name, pay):
            stay = {a: G.Decision(1, "answer", {b: G.End(float(pay[a, b])) for b in (0, 1)}) for a in (0, 1)}
            return G.Decision(0, name, {"leave": G.End(leave), "stay": G.Decision(0, name + " stays", stay)})
        game = G.Game.from_tree(G.Chance([(0.5, card(n, rng.integers(-1, 2, (2, 2)))) for n in ("red", "black")]), f"leave or stay {k}")
        s = G.solve(game, inner=True)
        plans = [np.array([x for x in pure_plans(side) if not (x > 0)[~u].any()], float) for side, u in zip(game.side, s.used)]
        pay = plans[0] @ game.A.toarray() @ plans[1].T           # what each pair of plans on used actions pays
        turns = rank((pay - pay[:1])[1:] - (pay - pay[:1])[1:, :1])
        for p in (0, 1):
            shares = np.linalg.matrix_rank(plans[p] - plans[p][0], 1e-9)
            assert s.free[p] == shares - turns, f"{game.name}, player {p}: free {s.free[p]}, counted {shares - turns}"
        games, early = games + 1, early + any(s.used[0][i] for i in (1, 2, 3, 4) if game.side[0].name(i).endswith("leave"))
    return f"{games} games, in {early} of them a used action leaves early: free counted right"


# ------------------------------------------------------------------------------------------------ 2: rules


P = G.RULES["pdcfr+"]
RULES = {**G.RULES, "pdcfr+ theta .5": replace(P, theta=0.5), "pdcfr+ theta 2": replace(P, theta=2.0), "pdcfr+ sim": replace(P, sim=True),
         "cfr sim": G.Rule(sim=True), "dcfr 2 .5 1": G.Rule(2, 0.5, 1), "dcfr .75 .3 2": G.Rule(0.75, 0.3, 2), "dcfr .5 .5 1": G.Rule(0.5, 0.5, 1),
         "plus delay 20": replace(G.RULES["plus"], delay=20), "pcfr": G.Rule(theta=1), "dcfr 1.5 -.5 2 theta 1": G.Rule(1.5, -0.5, 2, theta=1)}


def nash_conv_in_fractions(game, sigma):
    """NashConv with exact numbers, from the tree file's arrays: chances as they stand, divided by their sum at each node"""
    kind, edges = game.nodes["kind"], game.nodes["edges"].astype(int)
    first, info, total = np.cumsum(edges) - edges, game.nodes["info"], Fraction(0)
    share = [Fraction(0)] * len(game.child)
    for h in np.flatnonzero(kind):
        e = range(first[h], first[h] + edges[h])
        w = [Fraction(float(game.prob[j] if kind[h] == 1 else sigma[kind[h] - 2][game.step[j]])) for j in e]
        for j, v in zip(e, w):
            share[j] = v / sum(w)
    for p in (0, 1):                                             # best answers of player p, its sets from the deepest up
        worth, reach = [None] * len(kind), [Fraction(1)] * len(kind)
        for h in range(len(kind)):                               # preorder: parents first
            for j in range(first[h], first[h] + edges[h]):
                reach[game.child[j]] = reach[h] * (1 if kind[h] == 2 + p else share[j])
        members, chosen = {}, {}
        for h in np.flatnonzero(kind == 2 + p):
            members.setdefault(info[h], []).append(h)

        def value(h):                                            # times reach, for player p
            if worth[h] is None:
                kids = [game.child[j] for j in range(first[h], first[h] + edges[h])]
                if kind[h] == 0:
                    worth[h] = reach[h] * Fraction(float(game.nodes["value"][h])) * (1 - 2 * p)
                elif kind[h] == 2 + p:
                    if info[h] not in chosen:
                        sums = [sum(value(game.child[first[i] + a]) for i in members[info[h]]) for a in range(edges[h])]
                        chosen[info[h]] = sums.index(max(sums))
                    worth[h] = value(kids[chosen[info[h]]])
                else:
                    worth[h] = sum(value(c) for c in kids)
            return worth[h]
        total += value(0)
    return total


def lab_average(game, w, sigma, Y):
    """Y plus this pass's part of the average, added as the lab's program does: once for each node of an information set"""
    for p, side in enumerate(game.side):
        s = game.step[game.back[p]]
        part = (w * side.plan(sigma[p])[side.above]) * sigma[p]
        Y[p] = np.bincount(np.r_[np.arange(side.n), s], np.r_[Y[p], part[s]], side.n)
    return Y


@test(2)
def every_pass():
    """THE test: NashConv of the average and of the last strategies after each of the first 200 passes, for 17 rules on nine
    games, against `lab run`, to a relative 1e-9. Where that is less than a sum of doubles can tell (errors below about 1e-7 of
    the range), both are counted again with exact fractions"""
    worst, apart, again, points, smallest = 0.0, 0.0, 0, 0, 1.0
    for name, rule in RULES.items():
        want = G.lab_run(NINE, rule, 200)
        for g in NINE:
            game, rows = G.Game.lab(g), want[g]
            assert (rows[:, 0] == np.arange(1, 201)).all()
            state = G.State(game, rule, exact=True)
            Y, plays = [np.zeros(side.n) for side in game.side], state.current()
            for t, average, last, _ in rows:
                lab_average(game, rule.weight(int(t)), plays, Y)
                state.step()
                plays = state.current()
                for got, wanted, sigma in zip(state.errors(), (average, last), (None, plays)):
                    points, off = points + 1, abs(got - wanted)
                    apart = max(apart, off / game.range)
                    if not off <= 1e-9 * wanted:
                        assert wanted < 1e-6 * game.range, f"{name}, {g}, pass {t:.0f}: {got} instead of {wanted}"
                        got = nash_conv_in_fractions(game, [side.share(y) for side, y in zip(game.side, Y)] if sigma is None else sigma)
                        off = float(abs(got - Fraction(wanted)))
                        again, smallest = again + 1, min(smallest, wanted / game.range)
                        assert off <= 1e-9 * wanted, f"{name}, {g}, pass {t:.0f}: {float(got)} instead of {wanted}, in fractions"
                        worst = max(worst, off / wanted if wanted else 0.0)
    return (f"{points} points, all within a relative 1e-9 and {apart:.0e} of the range; {again} of them only in fractions "
            f"(NashConv down to {smallest:.0e} of the range), these to {worst:.0e}")


@test(2)
def long_runs():
    """The same bits after thousands of passes, too, also where the run never settles (duel:seed=9, Leduc)"""
    at, worst = [500, 1023, 1024, 1025, 2000], 0.0
    for name in ("pdcfr+", "dcfr", "dcfr .75 .3 2"):
        for g in ("leduc:cap=1", "duel:seed=9"):
            game, got = G.Game.lab(g), []
            want = G.lab_run([g], RULES[name], 2000, at)[g][:, 1:3]
            G.run(game, RULES[name], 2000, lambda t, r: got.append(r.errors()) if t in at else None, exact=True)
            worst = max(worst, close(np.array(got) / game.range, want / game.range, 1e-14, f"{name}, {g}"))
    return f"3 rules, 2 games, 2,000 passes: NashConv to {worst:.0e} of the range"


@test(2)
def fast_engine():
    """The formulas of class Rule, added up by sequence instead of node by node: from every state of an exact run one pass gives
    the same regrets and strategies up to rounding. Whole runs agree where they settle"""
    one, whole = 0.0, 0.0
    for name, rule in RULES.items():
        for g in NINE:
            game = G.Game.lab(g)
            exact, fast = G.State(game, rule, exact=True), G.State(game, rule)
            for _ in range(60):
                fast.t, fast.R, fast.m, fast.X = exact.t, [v.copy() for v in exact.R], [v.copy() for v in exact.m], [v.copy() for v in exact.X]
                exact.step(), fast.step()
                for p in (0, 1):
                    one = max(one, close(fast.R[p], exact.R[p], 2e-14 * game.range * exact.t, f"{name}, {g}, R"),
                              close(fast.m[p], exact.m[p], 2e-14 * game.range, f"{name}, {g}, m"))
        for g in ("kuhn", "goofspiel:4", "matrix:seed=1", "matrix:seed=2") if name in ("cfr", "plus", "pcfr+", "dcfr+", "pdcfr+") else ():
            game = G.Game.lab(g)
            a, b = (G.run(game, rule, 200, exact=e).errors() for e in (False, True))
            whole = max(whole, close(np.divide(a, game.range), np.divide(b, game.range), 1e-12, f"{name}, {g}, whole run"))
    return f"one pass to {one:.0e} of the range, 20 whole runs of 200 passes that settle to {whole:.0e}"


@test(2)
def speed():
    """Only the clock: less than 10 ms a pass"""
    out = []
    for g in ("leduc:cap=1", "leduc", "signal:seed=63"):
        t0 = time.perf_counter()
        game = G.Game.lab(g)
        t1 = time.perf_counter()
        each = []
        for exact in (False, True):
            t = time.perf_counter()
            G.run(game, P, 300, exact=exact)
            each.append((time.perf_counter() - t) / 300 * 1e3)
        t2 = time.perf_counter()
        G.solve(game)
        t3 = time.perf_counter()
        G.solve(game, inner=True)
        t4 = time.perf_counter()
        out.append(f"{g} ({len(game.nodes)} nodes) read {t1 - t0:.3f} s, a pass {each[0]:.2f} ms (exact {each[1]:.2f}), solve {t3 - t2:.3f} s, inner {t4 - t3:.3f} s")
        assert max(each) < 10, out[-1]
    return "; ".join(out)


def main():
    part, names = int(sys.argv[1]), sys.argv[2:]
    failed, start = 0, time.perf_counter()
    for f in TESTS[part]:
        if names and f.__name__ not in names:
            continue
        t = time.perf_counter()
        try:
            word, said = "ok    ", f()
        except Exception as e:
            failed += 1
            word, said = "FAILED", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        print(f"{word} {f.__name__:18} {time.perf_counter() - t:5.1f} s   {said}", flush=True)
    print(f"part {part}: {failed} failed, {time.perf_counter() - start:.0f} s")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
