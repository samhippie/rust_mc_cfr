"""Topic 102, part 2: tests            (C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe)

    python t102_dial_tests.py join       the halves' join against a plain loop over all endings of the learner's file, with made-up plays (three-sided dice, a Goofspiel of topic 81): worths, b, the states of common knowledge; and the solved turn
                                         stands still under the loop's own worths, for me, for the free foe and for its opt-out
    python t102_dial_tests.py exact      S50 without the solver's code: each turn's game written down by the plain loop and solved by a linear program. What S50 is sure of there, against any answer of the free foe, may fall short of the
                                         program's best only by what the pull costs, and by less and less at a weaker pull. The network, p = 0 and p = 1 beside it
    python t102_dial_tests.py one        p = 1 is the pulled step on the picture's worths, and with a hundredth of the pull a best answer of one turn, by another route: the whole game's value with one place changed
    python t102_dial_tests.py zero       p = 0 is topic 81's stored S, and the jump with the network itself as the picture its stored J, on two opened games, both seeds, both pulls in training
    python t102_dial_tests.py repeat     p = 0 against the numbers stored for topic 72's networks (Amendment 2, point 5) on two of the 16 games
    python t102_dial_tests.py files      the whole of `run` for the two opened games into HOME/tests, then `check`, and what it cost
    python t102_dial_tests.py all        every one of them
Nothing here prints what a new player wins or loses. Each line says ok or FAIL.
"""

import json
import shutil
import sys
import time
from collections import defaultdict

sys.dont_write_bytecode = True
import t102_dial_core as D
import t102_dial_run as R
from t102_dial_core import C, K

import numpy as np

OPENED = ("liars-dice:4+skew:0.5:13341+noise:0.02:13341", "goofspiel:4:info=winners+noise:0.2:14297")
SMALL = ("liars-dice:3+skew:0.5:64991+noise:0.02:64991", OPENED[1])
AGAIN = ("liars-dice:4+skew:0.5:33221+noise:0.02:33221", "goofspiel:4:info=winners+noise:0.2:11055")
OK = []


def say(name, good, text=""):
    OK.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)


def made_up(g, seed, hard=False):
    """Any play; `hard`: one move for sure at two places of three, so that many places never come up"""
    rng = np.random.default_rng([102, seed])
    x = np.where(g.ok, rng.exponential(size=g.ok.shape) ** 2 + 1e-9, 0)
    x /= x.sum(1, keepdims=True)
    if hard:
        sure = rng.random(g.n) < 2 / 3
        x[sure] = np.eye(g.A)[x[sure].argmax(1)]
    return x


class Plain:
    """The learner's file read without t81_core: endings as lists of (seat, number, place, move) in the order of play"""

    def __init__(s, path):
        j = json.loads(open(path, encoding="utf-8").read())
        s.A, s.dice, s.legal = j["actions"], j["game"].startswith("liars"), j["legal"]
        unit = 2 / (max(j["value"]) - min(j["value"]))
        s.ends = []
        for own, c, v in zip(j["own"], j["chance"], j["value"]):
            way = [[(p, k, x // s.A, x % s.A) for k, x in enumerate(own[p])] for p in (0, 1)]
            hands = [tuple(j["inputs"][own[p][0] // s.A][1:1 + (s.A - 1) // 2]) if s.dice else () for p in (0, 1)]
            s.ends.append((way, hands, c, v * unit))
        if not s.dice:                                                      # common knowledge: what one seat knows and what the other one knows belong together if one ending has both, and so on from there
            s.common = {}
            for k in range(len(s.ends[0][0][0])):
                near = defaultdict(set)
                for way, _, _, _ in s.ends:
                    a, b = ((seat, s.rounds(way, k), tuple(m[3] for m in way[seat][:k])) for seat in (0, 1))
                    near[a].add(b)
                    near[b].add(a)
                for start in near:
                    todo = [] if start in s.common else [start]
                    while todo:
                        if (at := todo.pop()) not in s.common:
                            s.common[at] = start
                            todo += near[at]

    def rounds(s, way, k):
        return tuple(int(np.sign(way[0][i][3] - way[1][i][3])) for i in range(k))

    def known(s, way, hands, seat, k):
        """What all know before seat's decision k, and what the foe knows then"""
        q = 1 - seat
        if s.dice:                                                          # seat 0 begins, then in turn
            before = [k, k + (q == 0)][q == 0]
            all_know = tuple(way[0][i][3] for i in range(k)), tuple(way[1][i][3] for i in range(k)), way[0][k][3] if seat == 1 else None
            return all_know, (hands[q], all_know), before
        foe = q, s.rounds(way, k), tuple(m[3] for m in way[q][:k])
        return s.common[foe], foe, k

    def turn(s, N, X, p, seat, k, x, y, z):
        """Q and b of my places, the free foe's worths and its worth of going on less its worth under N. y: its answer, place x moves; z: {what it knows: chance of going on}"""
        q, sign = 1 - seat, 1 - 2 * seat
        F, Fv, G, Gv = (defaultdict(float) for _ in range(4))
        mf, mx, state = defaultdict(float), defaultdict(float), {}
        u, um, go, under, mass = (defaultdict(float) for _ in range(5))
        for way, hands, c, v in s.ends:
            if len(way[seat]) <= k:
                continue
            _, _, I, a = way[seat][k]
            all_know, foe_knows, f = s.known(way, hands, seat, k)
            assert state.setdefault(I, all_know) == all_know
            mine = c
            for _, i, place, move in way[seat]:
                if i != k:
                    mine *= N[place][move]
            later, whole = 1.0, 1.0
            for _, i, place, move in way[q]:
                whole *= X[place][move]
                if i > f:
                    later *= N[place][move]
            J, b = way[q][f][2:] if len(way[q]) > f else (None, None)
            w, ny, by = mine * later, 1.0 if J is None else N[J][b], 1.0 if J is None else y[J][b]
            F[I, a] += w * ny
            Fv[I, a] += w * by * z[foe_knows] * v * sign
            G[I, a] += mine * whole
            Gv[I, a] += mine * whole * v * sign
            if J is not None:
                u[J, b] -= w * x[I][a] * v * sign
                um[J, b] += w * x[I][a]
            go[foe_knows] -= w * x[I][a] * by * v * sign
            under[foe_knows] -= w * N[I][a] * ny * v * sign
            mass[foe_knows] += w * N[I][a] * ny
        for (I, a), m in F.items():
            mf[I] = m
            mx[I] = G[I, a]
        MF, MX = defaultdict(float), defaultdict(float)
        for I in mf:
            MF[state[I]] += mf[I]
            MX[state[I]] += mx[I]
        b = {}
        for I in mf:
            one = p * mx[I] / MX[state[I]] if mx[I] else 0.0
            two = (1 - p) * mf[I] / MF[state[I]]
            b[I] = one / (one + two) if one else 0.0
        Q = {(I, a): (1 - b[I]) * Fv[I, a] / F[I, a] + (b[I] * Gv[I, a] / G[I, a] if b[I] else 0.0) for I, a in F}
        return Q, b, state, {k: u[k] / um[k] for k in u}, {r: (go[r] - under[r]) / mass[r] for r in go}


def names(g, plain, seat, k):
    """What the foe knows, the loop's name of it -> the number the code gives it. Both ways one to one"""
    e = np.flatnonzero(g.L[seat] > k)
    number = np.unique(g.foe_knows(seat, k, e), return_inverse=True)[1].ravel()
    out = {}
    for i, n in zip(e, number):
        way, hands, _, _ = plain.ends[i]
        assert out.setdefault(plain.known(way, hands, seat, k)[1], int(n)) == n
    assert len(set(out.values())) == len(out) == number.max() + 1
    return out


def join():
    for game in SMALL:
        path = K.file(game)
        g, plain = D.Game(path), Plain(path)
        N, X = made_up(g, 1), made_up(g, 2)
        for what, X, p in (("any picture", X, 0.5), ("any picture", X, 0.75), ("a picture that never comes to many places", made_up(g, 3, True), 0.5)):
            far, still, never, states, spread, gaps = [], [], 0, True, [], []
            Qx = g.pictured(N, X)[0]

            def look(t, seat, k, U, b, x, y, z):
                nonlocal never, states
                rng, number = np.random.default_rng([seat, k]), names(g, plain, seat, k)
                # any answer of the foe, any chance of going on
                y1, z1 = made_up(g, 10 + k), rng.random(t.R)
                Q, b1, state, _, _ = plain.turn(N, X, p, seat, k, made_up(g, 20 + k), y1, {r: z1[n] for r, n in number.items()})
                got = D.joined(t, np.append(np.where(t.ok2, y1[t.theirs], 0).ravel(), np.ones(t.R)), z1, Qx[t.mine], b)
                row = {int(I): i for i, I in enumerate(t.mine)}
                far.append(max(abs(got[row[I], a] - v) for (I, a), v in Q.items()))
                far.append(max(abs(b[row[I]] - v) for I, v in b1.items()))
                assert len(b1) == len(t.mine)
                never += sum(v == 0 for v in b1.values())
                spread.extend(b1.values())
                pairs = {(state[int(I)], int(u)) for I, u in zip(t.mine, U)}
                states &= len(pairs) == len({a for a, _ in pairs}) == len({b for _, b in pairs})
                # the solved turn under the loop's own worths
                x1, y1 = np.zeros_like(N), np.zeros_like(N)
                x1[t.mine], y1[t.theirs] = x, y
                Q, _, _, u, go = plain.turn(N, X, p, seat, k, x1, y1, {r: z[n] for r, n in number.items()})
                for worth, play in ((Q, x1), (u, y1)):
                    A = np.full(N.shape, -np.inf)
                    for (I, a), v in worth.items():
                        A[I, a] = np.log(N[I, a]) + v / K.PULL
                    at = np.isfinite(A).any(1)
                    if at.any():
                        still.append(np.abs(K._soft(A[at] - A[at].max(1, keepdims=True)) - play[at]).max())
                still.append(max(abs(1 / (1 + np.exp(-go[r] / K.PULL)) - z[n]) for r, n in number.items()))

            _, notes = g.dial(N, X, p, stop=1e-11, look=look)
            gaps = max(n[3] for n in notes)
            say(f"join, {g.name[:24]}, p = {p}, {what}", max(far) < 1e-11 and states, f"worths and b off by {max(far):.0e} at most, states of common knowledge {'the same' if states else 'NOT the same'}; b from {min(spread):.2f} to {max(spread):.2f}, 0 at {never} of {len(spread)} places")
            say(f"  the solved turn stands still", max(still) < 1e-3, f"a play moves by {max(still):.0e} at most (gap {gaps:.0e})")


class Program:
    """One turn's game of S_p, zero sum and without a pull, from Plain's endings alone. Each state of common knowledge counts once. The free foe answers at best, or opts out at best before the turn"""

    def __init__(s, plain, N, X, p, seat, k):
        q, sign = 1 - seat, 1 - 2 * seat
        free, seen, mf, mx, state, root = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float), {}, {}
        stay, under = defaultdict(float), {}
        for way, hands, c, v in plain.ends:
            if len(way[seat]) <= k:
                continue
            _, _, I, a = way[seat][k]
            U, r, f = plain.known(way, hands, seat, k)
            mine, later, whole = c, 1.0, 1.0
            for _, i, place, move in way[seat]:
                mine *= N[place][move] if i != k else 1
            for _, i, place, move in way[q]:
                whole *= X[place][move]
                later *= N[place][move] if i > f else 1
            J, b = way[q][f][2:] if len(way[q]) > f else (None, None)
            ny = 1.0 if J is None else N[J][b]
            state[I], root[r] = U, U
            if J is not None:
                assert under.setdefault(J, r) == r
            free[(I, a), (r, J, b)] += mine * later * v * sign
            seen[I, a] += mine * whole * v * sign
            stay[r] += mine * later * N[I][a] * ny * v * sign
            mf[U] += mine * later * N[I][a] * ny
            mx[U] += mine * whole * N[I][a]
        here = lambda U: 1.0 if mx[U] else 0.0                               # noqa: E731, where the picture never comes the foe is free
        s.slots = sorted(seen)
        s.gift = np.array([p * seen[x] / mx[state[x[0]]] if mx[state[x[0]]] else 0.0 for x in s.slots])
        part = {r: (1 - p * here(U)) / mf[U] for r, U in root.items()}
        s.roots, s.places = sorted(root, key=repr), sorted(under)
        s.stay = np.array([part[r] * stay[r] for r in s.roots])
        s.under = np.array([s.roots.index(under[J]) for J in s.places], int)
        at = {x: i for i, x in enumerate(s.slots)}
        s.answers = sorted({(J, b) for _, (r, J, b) in free if J is not None})
        row, R, P = {x: i for i, x in enumerate(s.answers)}, {r: i for i, r in enumerate(s.roots)}, {J: i for i, J in enumerate(s.places)}
        s.pay, s.end = np.zeros((len(s.answers), len(s.slots))), np.zeros((len(s.roots), len(s.slots)))      # my payoff for each answer at each place of the foe, and where the turn ends without one
        for (x, (r, J, b)), v in free.items():
            if J is None:
                s.end[R[r], at[x]] += part[r] * v
            else:
                s.pay[row[J, b], at[x]] += part[r] * v
        s.owner = np.array([P[J] for J, _ in s.answers], int)

    def sure(s, x):
        """What the play x (places x moves) is sure of, the free foe answering at best"""
        x = np.array([x[I][a] for I, a in s.slots])
        low = np.full(len(s.places), np.inf)
        np.minimum.at(low, s.owner, s.pay @ x)
        go = s.end @ x
        np.add.at(go, s.under, low)
        return float(s.gift @ x + np.minimum(go, s.stay).sum())

    def best(s):
        """The most any play is sure of, by a linear program over my moves, the worth of each place of the foe and of each thing it knows"""
        from scipy.optimize import linprog
        n, m, r = len(s.slots), len(s.places), len(s.roots)
        own = np.zeros((len(s.answers), m))
        own[np.arange(len(s.answers)), s.owner] = 1
        below = np.zeros((r, m))
        below[s.under, np.arange(m)] = 1
        A = np.vstack([np.hstack([-s.pay, own, np.zeros((len(s.answers), r))]), np.hstack([-s.end, -below, np.eye(r)])])
        mine = sorted({I for I, _ in s.slots})
        E = np.zeros((len(mine), n + m + r))
        for i, (I, _) in enumerate(s.slots):
            E[mine.index(I), i] = 1
        z = linprog(np.r_[-s.gift, np.zeros(m), -np.ones(r)], A_ub=A, b_ub=np.zeros(len(A)), A_eq=E, b_eq=np.ones(len(mine)), bounds=[(0, 1)] * n + [(None, None)] * m + [(None, v) for v in s.stay], method="highs")
        assert z.status == 0, z.message
        return -z.fun


def exact():
    for game in SMALL:
        path = K.file(game)
        g, plain = D.Game(path), Plain(path)
        N, X = (0.5 * made_up(g, i) + 0.5 * g.even for i in (1, 2))         # no move too rare, so that the pull costs little
        turns = [(Program(plain, N, X, 0.5, seat, k), seat, k) for seat, k, _, _ in g.decisions()]
        best = np.array([t.best() for t, _, _ in turns])
        short = {what: best - np.array([t.sure(x) for t, _, _ in turns]) for what, x in dict(
            {f"pull {pull}": g.dial(N, X, 0.5, pull, stop=pull / 1e4)[0] for pull in (0.01, 0.003, 0.001)}, network=N, zero=g.dial(N, X, 0)[0], one=g.dial(N, X, 1)[0]).items()}
        states = np.array([len({plain.known(way, hands, seat, k)[0] for way, hands, _, _ in plain.ends if len(way[seat]) > k}) for _, seat, k in turns])
        most = np.log(1 / N[g.ok].min())
        bound = lambda pull: pull * states * (2 * most + np.log(2)) + 1e-6   # noqa: E731, the pull's cost: mine, the foe's and the opt-out's
        say(f"S50 against a linear program, {g.name[:24]}", all((-1e-9 < short[f"pull {x}"]).all() and (short[f"pull {x}"] <= bound(x)).all() for x in (0.01, 0.003, 0.001)) and short["pull 0.001"].sum() < 0.3 * short["pull 0.01"].sum() < 0.3 * min(short[k].sum() for k in ("network", "zero", "one")),
            f"{len(turns)} turns' games; short of the program's best, all turns added: " + ", ".join(f"{k} {v.sum():.5f}" for k, v in short.items()) + f" (best {best.sum():.3f})")


def one():
    for game in SMALL:
        g = D.Game(K.file(game))
        N, X = made_up(g, 1), made_up(g, 2)
        # worths by another route: the value of the whole game with one place of mine changed to one move, over the chance to get there
        P, Y = g.probs(N), g.probs(X)
        Q, come = np.zeros((g.n, g.A)), np.zeros(g.n)
        for i in range(g.n):
            seat = g.who[i]
            here = (g.S[seat] // g.A == i).any(1)
            for a in np.flatnonzero(g.ok[i]):
                M = N.copy()
                M[i] = np.eye(g.A)[a]
                w = g.c * g.probs(M)[seat].prod(1) * Y[1 - seat].prod(1) * here
                Q[i, a], come[i] = (1 - 2 * seat) * (w * g.v).sum() / w.sum(), w.sum()
        off = np.abs(np.where(g.ok, Q - g.pictured(N, X)[0], 0)).max()
        say(f"the picture's worths, {g.name[:24]}", off < 1e-11, f"off by {off:.0e} at {g.n} places")
        x, notes = g.dial(N, X, 1.0, stop=1e-10)
        z = np.where(g.ok, K.LOG(N) + Q / K.PULL, -np.inf)
        off = np.abs(x - K._soft(z - z.max(1, keepdims=True))).max()
        say("  p = 1 is the pulled step on them", off < 2e-4, f"off by {off:.0e}, gap {max(n[3] for n in notes):.0e}")
        pull = K.PULL / 100                                                 # its end isn't waited for: after 4,000 passes the play leans on the worths like one with a pull of 1/3,300
        x = np.zeros_like(N)
        for t, (seat, k, e, _) in zip(g.turns(N), g.decisions(), strict=True):
            x[t.mine] = D.solve(t, g.pictured(N, X)[0][t.mine], np.ones(len(t.mine)), pull, stop=0, passes=4000)[0]
        top = np.where(g.ok, Q, -np.inf)
        best, given = top.argmax(1), top.max(1) - (x * Q).sum(1)
        lead = top.max(1) - np.partition(top, -2, 1)[:, -2]
        clear = g.choice & (lead > 0.01)
        say("  p = 1 at a hundredth of the pull is a best answer of one turn", given[g.choice].max() < 5e-3 and (x[clear, best[clear]] > 0.999).all(), f"gives away {given.max():.0e} at most at a place; the best move alone at all {clear.sum()} of {g.choice.sum()} places with a choice where it leads by over 0.01")


def zero():
    for game in OPENED:
        g = D.Game(K.file(game))
        for arm in ("P", K.STRONG[g.family]):
            for r in (1, 2):
                x, j = K.kept(K.C.DATA / "t81/plays" / f"{C.file_of(game)}-{arm}-{r}-exact")
                other = K.kept(K.C.DATA / "t81/plays" / f"{C.file_of(game)}-{arm}-{3 - r}-exact")[0]["N"]
                S, notes = g.dial(x["N"], other, 0)
                off, jump = np.abs(S - x["S"]).max(), np.abs(g.jump_at(x["N"], x["N"]) - x["J"]).max()
                rows = {z["player"]: z for z in C.rows_of(K.C.DATA / "t81/scores" / f"{C.file_of(game)}-{arm}-{r}-exact.csv")}
                same = max(n[3] for n in notes) == float(rows["S"]["gap"]) and max(n[4] for n in notes) == int(rows["S"]["passes"])
                say(f"p = 0 is topic 81's stored S, {game[:22]}, {arm}, seed {r}", off < 1e-12, f"play off by {off:.0e}, gap and passes {'the same' if same else 'not the same'}")
                say("  the jump with itself as the picture is the stored J", jump < 1e-12, f"play off by {jump:.0e}, a jump at {(np.abs(x['J'] - x['N']).max(1) > 0).sum()} places")


def repeat():
    stored = R.stored_numbers()
    for game in AGAIN:
        g = D.Game(K.file(game))
        nets = R.networks(game, g)
        for r in R.SEEDS:
            N = nets[r, 1000]
            S, notes = g.dial(N, N, 0)
            far = R.off(g, N, S, nets[3 - r, 1000], stored[game, r])
            say(f"p = 0 repeats the stored numbers, {game[:22]}, seed {r}", all(a < b for a, b in zip(far, R.LIMITS)), f"ratio {stored[game, r][0]:.3f}, off by {far[0]:.1%}; its wins from N and from the other seed off by {far[1]:.0e} and {far[2]:.0e}; gap {max(n[3] for n in notes):.0e}")


def networks(game, g):
    """t102_dial_run.networks for topic 81's games"""
    d = K.stored(K.part(game, "P"), g)
    return {(r, a): d["avg", r, a] for r in R.SEEDS for a in R.AGES}


def numbers():
    """t102_dial_run.stored_numbers for topic 81's games: its own scores"""
    rows = [(game, r, next(z for z in C.rows_of(C.DATA / "t81/scores" / f"{C.file_of(game)}-P-{r}-exact.csv") if z["player"] == "S")) for game in OPENED for r in R.SEEDS]
    return {(game, r): (float(z["perfect"]) / float(z["base"]), float(z["wins"]), float(z["other"])) for game, r, z in rows}


def files():
    home = D.HOME / "tests"
    if home.exists():
        shutil.rmtree(home)                                                  # only this test writes there
    kept, R.networks, R.stored_numbers = (R.networks, R.stored_numbers), networks, numbers
    try:
        for game in OPENED:
            begun = time.process_time()
            say(f"p = 0 as the first stage of `run`, {game[:22]}", R.zero(home, game))
            R.piece(home, game)
            print(f"     {(time.process_time() - begun) / 2:.2f} core-seconds a run, both stages")
            x, zero_ = K.kept(R.stem(home, game, 1))[0], K.kept(home / "zero" / C.file_of(game))[0]
            say("  the players hold it", (x["S0"] == zero_["S0-1"]).all())
            x["S0"] = x["S50-F200"]                                         # a file with a wrong solve must be found
            K.keep(home / "wrong/plays" / R.stem(home, game, 1).name, x, **{k: v for k, v in K.kept(R.stem(home, game, 1))[1].items() if k not in ("index", "shape")})
        say("the files of two opened games", R.check(home, OPENED))
        say("a wrong S0 and missing files are found", not R.check(home / "wrong", OPENED))
    finally:
        R.networks, R.stored_numbers = kept


if __name__ == "__main__":
    stages = dict(join=join, exact=exact, one=one, zero=zero, repeat=repeat, files=files)
    what = sys.argv[1:] if sys.argv[1:] != ["all"] else list(stages)
    if not what or any(w not in stages for w in what):
        sys.exit(__doc__)
    D.begin(f"tests {' '.join(what)}")
    for w in what:
        with C.lock(60):
            stages[w]()
    print(f"{sum(OK)} of {len(OK)} hold; {C.spent() + C.JOB.seconds() - C.JOB.noted:.0f} core-seconds of {C.MOST:.0f}")
    sys.exit(not all(OK))
