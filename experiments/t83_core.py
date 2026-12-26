"""Topic 83, "How often may the reference be renewed?": the games, the exact update in its three ways, and what is measured            (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan and amendments: research_topics_11/83-how-often-to-renew.md in claude-scratch. Used by t83_games.py (the draw), t83_tests.py, t83_run.py and t83_read.py; does nothing by itself.

WORDS. Play: a chance for every legal move of every place (information set). A move's worth: what it earns its player on average, given that the place is reached, if both go on playing as they do; payoffs are scaled to a range of 2 (amendment 2).
A PASS is one step of every place:   new log play = (log play + step * pull * log reference + step * worth) / (1 + step * pull), normalised.
A HOLD is the number of passes with the same reference. WAYS:
    at once    both seats' worths come from the same play; the reference becomes the last play of the hold
    in turn    seat 1 moves first, seat 2's worths come from seat 1's new play; the reference becomes the last play
    mean       at once; the reference becomes the mean of the hold's log plays (normalised), play goes on from where it is
EVEN: this share of even play is mixed into every new reference (0 or 0.05).
CHASE h: the largest imaginary part of the derivative of the worths by the logits (moves over 0.1% at places with 100 visits in 49,880 games), as `jac` in the plan's renew_circles.py. Share = step * h^2 / (2 * pull), N = 1 / (step * pull),
b = sqrt(3 N + 3).
DRIFT: root of the sum over places and moves of visits * chance * (worth less the worth at rest, less its mean over the place's chances)^2; visits and chances are those at rest.

Play is kept as logs, so nothing is cut off, however rare a move gets. Inside, moves are numbered seat by seat, each seat's places by the number of its own moves before them; `table` gives the lab's usual array, places x actions.
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t71_core as C                                                        # sets one thread before numpy is there

C.BUDGET["t83"] = 0.3 * 3600                                                # core-seconds, the draw and the tests among them
C.use("t83")
C.CORE, C.LOCK = 20, C.DATA / "lock20"                                      # the other lab agent works on 22

import numpy as np
import scipy.sparse as sp

PULL, SHARE, EVEN = 0.045, 0.7, 0.05
GAMES, LEAST_VISITS, LEAST_CHANCE = 49_880, 100, 1e-3
HOLDS = (0.15, 0.4, 0.8, 1.6, 4)                                            # in b
WAYS = ("at once", "in turn", "mean")
LEAST_CHASE = 5 * PULL
NOISE = 0.01
STEP, EVERY, PASSES = 1.0, 100, 3000                                        # how a solution is found: in turn
TINY = 1e-300


# ---------------------------------------------------------------- a game


class Seat:
    """One seat's moves: `k` of them, and number k stands for "no move yet". `up`: a place's own last move before it. levels: (first place, end, first move, end) by the number of own moves before"""


def summed(at, w, n):
    if np.iscomplexobj(w):
        return np.bincount(at, w.real, n) + 1j * np.bincount(at, w.imag, n)
    return np.bincount(at, w, n)


class Game:
    def __init__(s, path, scaled=True):
        g = json.loads(open(path, encoding="utf-8").read())
        s.name, s.n, s.A, s.legal = g["game"], len(g["player"]), g["actions"], [sorted(x) for x in g["legal"]]
        assert s.name not in C.HELD
        player, before = np.array(g["player"]), np.array(g["before"])
        chance, value = np.array(g["chance"], float), np.array(g["value"], float)
        s.unit = 2 / np.ptp(value) if scaled else 1.0
        value = value * s.unit
        depth = np.zeros(s.n, int)
        for i in range(s.n):
            j = before[i]
            while j >= 0:
                depth[i], j = depth[i] + 1, before[j // s.A]
        s.seats, own = [], np.full((2, s.n * s.A + 1), -1)
        for p in (0, 1):
            t = Seat()
            t.places = np.array(sorted(np.flatnonzero(player == p), key=lambda i: (depth[i], i)), int)
            t.count = np.array([len(s.legal[i]) for i in t.places], int)
            t.start = np.cumsum(t.count) - t.count
            t.k, t.at = int(t.count.sum()), np.repeat(np.arange(len(t.places)), t.count)
            t.slot = np.array([i * s.A + a for i in t.places for a in s.legal[i]], int)      # the lab's number of a move
            own[p, t.slot], own[p, -1] = np.arange(t.k), t.k
            t.up = np.array([own[p, before[i]] if before[i] >= 0 else t.k for i in t.places], int)
            t.upper = t.up[t.at]
            t.levels = []
            for d in range(depth[t.places].max() + 1 if len(t.places) else 0):
                x = np.flatnonzero(depth[t.places] == d)
                t.levels.append((x[0], x[-1] + 1, t.start[x[0]], t.start[x[-1]] + t.count[x[-1]]))
            t.even = 1.0 / t.count[t.at]
            t.log_count = np.log(t.count)[t.at]
            t.choice = t.count > 1
            s.seats.append(t)
        last = np.array([[own[p, o[p][-1]] if o[p] else s.seats[p].k for o in g["own"]] for p in (0, 1)])
        assert (last >= 0).all()
        for p, t in enumerate(s.seats):
            o, u = s.seats[1 - p], (1 - 2 * p) * value
            t.pay = sp.csr_matrix((chance * u, (last[p], last[1 - p])), shape=(t.k + 1, o.k + 1))
            rows, cols, w = [], [], []                                      # how often chance and the other seat let a place come up: own later moves only split it, so any play of one's own will do
            for z, x in enumerate(g["own"]):
                c = chance[z]
                for j in reversed(x[p]):
                    m = own[p, j]
                    c *= t.even[m]
                    rows.append(t.at[m]), cols.append(last[1 - p][z]), w.append(c)
            t.come = sp.csr_matrix((w, (rows, cols)), shape=(len(t.places), o.k + 1))
        assert abs(s.value([t.even for t in s.seats], np.ones(len(chance)), chance, last) - 1) < 1e-9
        s.sizes = dict(places=s.n, choices=sum(int(t.choice.sum()) for t in s.seats), moves=sum(t.k for t in s.seats), endings=len(value))

    def value(s, x, u, chance, last):
        r = [s.plan(p, x[p]) for p in (0, 1)]
        return float((chance * u * r[0][last[0]] * r[1][last[1]]).sum())

    def plan(s, p, x):
        """The chance that the seat's own moves up to and with this one are made; a 1 at the end"""
        t = s.seats[p]
        r = np.empty(t.k + 1, x.dtype)
        r[t.k] = 1
        for _, _, a, b in t.levels:
            r[a:b] = r[t.upper[a:b]] * x[a:b]
        return r

    def worth(s, p, x, other):
        """Every move's worth when the seat plays x and the other seat has the plan `other`"""
        t = s.seats[p]
        T = t.pay @ other
        if x.dtype != T.dtype:                                              # the derivative's step, in one of the two alone
            T = T.astype(complex)
        for d in range(len(t.levels) - 1, 0, -1):
            i, j, a, b = t.levels[d]
            _, _, u, v = t.levels[d - 1]
            T[u:v] += summed(t.up[i:j] - u, np.add.reduceat(T[a:b] * x[a:b], t.start[i:j] - a), v - u)
        B = t.come @ other
        return T[:t.k] / (np.maximum(B, TINY) if B.dtype == float else np.where(np.abs(B) > TINY, B, TINY))[t.at]

    def best(s, p, other):
        """What the seat gets with its best answer"""
        t = s.seats[p]
        T = t.pay @ other
        for d in range(len(t.levels) - 1, -1, -1):
            i, j, a, b = t.levels[d]
            top = np.maximum.reduceat(T[a:b], t.start[i:j] - a)
            if d == 0:
                T[t.k] += top.sum()
            else:
                _, _, u, v = t.levels[d - 1]
                T[u:v] += np.bincount(t.up[i:j] - u, top, v - u)
        return T[t.k]

    def error(s, plans):
        """The whole error: what both could still win with best answers, together"""
        return float(s.best(0, plans[1]) + s.best(1, plans[0]))

    def normal(s, p, z):
        """Logits -> (log play, play)"""
        t = s.seats[p]
        z = z - np.maximum.reduceat(z, t.start)[t.at]
        e = np.exp(z)
        total = np.add.reduceat(e, t.start)[t.at]
        return z - np.log(total), e / total

    def played(s, p, plan):
        """The play that a sum of plans makes; even play where the seat never comes"""
        t, r = s.seats[p], plan[:-1]
        total = np.add.reduceat(r, t.start)[t.at]
        return np.where(total > 0, r / np.where(total > 0, total, 1), t.even)

    def table(s, x):
        """Play -> places x actions, 0 at moves that aren't legal"""
        out = np.zeros(s.n * s.A)
        for t, y in zip(s.seats, x):
            out[t.slot] = y
        return out.reshape(s.n, s.A)

    def flat(s, table):
        return [np.asarray(table).reshape(-1)[t.slot] for t in s.seats]

    def even(s):
        return [-t.log_count for t in s.seats]

    def visits(s, x):
        """How often each place comes up in a game, by seat"""
        r = [s.plan(p, x[p]) for p in (0, 1)]
        return [r[p][t.up] * (t.come @ r[1 - p]) for p, t in enumerate(s.seats)]


# ---------------------------------------------------------------- the update


def mixed(g, p, logs, x, even):
    """The log of a new reference"""
    return np.log((1 - even) * x + even * g.seats[p].even) if even else logs


def run(g, start, passes, step, hold, way, even=0.0, pull=PULL, average_from=None, looks=(), seen=None):
    """`passes` passes from `start` (log play by seat), the first reference is `start` itself with the even share -> dict: last (log play), play, and if asked for: average (play, by reach, passes after `average_from`),
    errors (of the play after the passes in `looks`). seen: called with (pass, play) after every pass"""
    turn, mean, f = way == "in turn", way == "mean", 1 / (1 + step * pull)
    assert way in WAYS
    L = [np.array(z, float) for z in start]
    x = [np.exp(z) for z in L]
    r = [g.plan(p, x[p]) for p in (0, 1)]
    ref = [mixed(g, p, L[p], x[p], even) for p in (0, 1)]
    logs = [0.0, 0.0]
    total, looks, errors = [0.0, 0.0], set(looks), []
    for t in range(1, passes + 1):
        if turn:
            for p in (0, 1):
                L[p], x[p] = g.normal(p, f * (L[p] + step * pull * ref[p] + step * g.worth(p, x[p], r[1 - p])))
                r[p] = g.plan(p, x[p])
        else:
            q = [g.worth(p, x[p], r[1 - p]) for p in (0, 1)]
            for p in (0, 1):
                L[p], x[p] = g.normal(p, f * (L[p] + step * pull * ref[p] + step * q[p]))
                r[p] = g.plan(p, x[p])
        if mean:
            logs = [a + b for a, b in zip(logs, L)]
        if average_from is not None and t > average_from:
            total = [a + b for a, b in zip(total, r)]
        if t in looks:
            errors.append(g.error(r))
        if seen is not None:
            seen(t, x)
        if t % hold == 0:
            for p in (0, 1):
                ref[p] = mixed(g, p, *(g.normal(p, logs[p] / hold) if mean else (L[p], x[p])), even)
            logs = [0.0, 0.0]
    out = dict(last=L, play=x, errors=errors)
    if average_from is not None:
        out["average"] = [g.played(p, total[p]) for p in (0, 1)]
    return out


def whole(g, x):
    return g.error([g.plan(p, x[p]) for p in (0, 1)])


# ---------------------------------------------------------------- at rest


class Rest:
    """A rest point and the distance from it"""

    def __init__(s, g, logs):
        s.g, s.logs, s.x = g, logs, [np.exp(z) for z in logs]
        s.q = s.worths(s.x)
        s.weight = [v[t.at] * y for t, v, y in zip(g.seats, g.visits(s.x), s.x)]

    def worths(s, x):
        r = [s.g.plan(p, x[p]) for p in (0, 1)]
        return [s.g.worth(p, x[p], r[1 - p]) for p in (0, 1)]

    def drift(s, x):
        total = 0.0
        for t, new, old, y, w in zip(s.g.seats, s.worths(x), s.q, s.x, s.weight):
            d = new - old
            total += (w * (d - np.add.reduceat(d * y, t.start)[t.at]) ** 2).sum()
        return math.sqrt(total)


def noisy(g, rest, rng):
    """Beside the rest point: normal noise on the log of every move over 0.1%"""
    return [g.normal(p, z + NOISE * rng.normal(size=len(z)) * (x > LEAST_CHANCE))[0] for p, (z, x) in enumerate(zip(rest.logs, rest.x))]


def starts(g, rest, seed, n=3):
    """The same for all ways: drawn from the game's seed"""
    rng = np.random.default_rng([83, seed])
    return [noisy(g, rest, rng) for _ in range(n)]


def solution(g, seed, even=0.0):
    """-> (Rest, passes, drift before the noise, mean drift after it, whether the first is under a tenth of the second). The drift before is the distance that 3,000 more passes still go"""
    logs = run(g, g.even(), PASSES, STEP, EVERY, "in turn", even)["last"]
    for passes in (PASSES, 2 * PASSES):
        rest, more = Rest(g, logs), run(g, logs, PASSES, STEP, EVERY, "in turn", even)["last"]
        before = rest.drift([np.exp(z) for z in more])
        after = float(np.mean([rest.drift([np.exp(z) for z in y]) for y in starts(g, rest, seed)]))
        if before < after / 10:
            return rest, passes, before, after, True
        logs = more
    return rest, passes, before, after, False


def derivative(g, x, least=LEAST_VISITS, low=LEAST_CHANCE):
    """d worth / d logit, exact, for the moves over `low` at places with a choice and `least` visits in 49,880 games -> (matrix, the lab's numbers of the moves)"""
    v, at = g.visits(x), []
    for p, t in enumerate(g.seats):
        good = t.choice[t.at] & (v[p][t.at] * GAMES >= least) & (x[p] > low)
        at += [(int(t.slot[m]), p, m) for m in np.flatnonzero(good)]
    at.sort()
    pick = [np.array([m for _, q, m in at if q == p], int) for p in (0, 1)]
    row = [np.array([i for i, a in enumerate(at) if a[1] == p], int) for p in (0, 1)]
    J, e = np.zeros((len(at),) * 2), 1e-20
    plain = [g.plan(p, x[p]) for p in (0, 1)]
    for c, (_, p, m) in enumerate(at):
        t = g.seats[p]
        i = t.at[m]
        a, b = t.start[i], t.start[i] + t.count[i]
        d = -x[p][a:b] * x[p][m]
        d[m - a] += x[p][m]
        y = x[p].astype(complex)
        y[a:b] += 1j * e * d
        J[row[p], c] = g.worth(p, y, plain[1 - p]).imag[pick[p]] / e
        J[row[1 - p], c] = g.worth(1 - p, x[1 - p], g.plan(p, y)).imag[pick[1 - p]] / e
    return J, np.array([a[0] for a in at])


# ---------------------------------------------------------------- the setting of a game, and the forecast from its circles


def setting(chase, share=SHARE, pull=PULL):
    """-> step, N, b"""
    step = share * 2 * pull / chase ** 2
    N = 1 / (step * pull)
    return step, N, math.sqrt(3 * N + 3)


def length(b, f):
    """A hold of f times b"""
    return max(2, round(f * b))


def holds(N, hold, times):
    """Whole holds, at least two, for `times` N passes"""
    return max(2, math.ceil(times * N / hold))


def after(step, h, hold, n, way, even, pull=PULL):
    """One circle of chase h, both seats and reference kicked alike: the size of its play after n holds, exact linear steps. The plan's renew_lib.hold and renew_forecast_core.after, written anew (t83_tests.py compares)"""
    r, e, one = 1 / (1 + step * pull), step * h / (1 + step * pull), np.eye(2)
    m = np.array([[r, e], [-r * e, r - e * e]]) if way == "in turn" else np.array([[r, e], [-e, r]])
    rest = np.linalg.solve(pull * one - h * np.array([[0, 1], [-1, 0]]), pull * one)
    last = np.linalg.matrix_power(m, hold)
    copied = sum(np.linalg.matrix_power(m, k) for k in range(1, hold + 1)) / hold if way == "mean" else last
    P = np.block([[last, (one - last) @ rest], [(1 - even) * copied, (1 - even) * (one - copied) @ rest]])
    return np.linalg.norm((np.linalg.matrix_power(P, n) @ np.vstack([one, (1 - even) * one]))[:2]) / math.sqrt(2)


def forecast(circles, step, hold, n, way, even=0.0, pull=PULL):
    """End over start of the drift: circles over a tenth of the pull, weighted by the square of their chase"""
    h = np.array([x for x in circles if x > 0.1 * pull])
    F = np.array([after(step, x, hold, n, way, even) for x in h])
    return float(np.sqrt((h ** 2 * F ** 2).sum() / (h ** 2).sum()))


class Linear:
    """Exact linear steps from a rest point: what a run from close beside it must give, whatever the kick. All moves over 1e-9 at all places that come up; the others are taken as gone"""

    def __init__(s, g, rest, even=0.0):
        s.g, s.rest = g, rest
        s.J, slots = derivative(g, rest.x, 0, 1e-9)
        full = lambda f: np.concatenate([f(p, t) for p, t in enumerate(g.seats)])      # noqa: E731
        order = np.empty(g.n * g.A, int)
        order[full(lambda p, t: t.slot)] = np.arange(sum(t.k for t in g.seats))
        s.pick = order[slots]
        s.one, s.x, s.weight, place = (full(f)[s.pick] for f in (lambda p, t: np.full(t.k, p == 0), lambda p, t: rest.x[p], lambda p, t: rest.weight[p], lambda p, t: t.places[t.at]))
        _, s.at = np.unique(place, return_inverse=True)
        s.keeps = (1 - even) * s.x / ((1 - even) * s.x + even * full(lambda p, t: t.even)[s.pick])      # how much of a small change of log play gets into the reference

    def centred(s, z):
        return z - np.bincount(s.at, s.x * z)[s.at]

    def drift(s, z):
        return math.sqrt((s.weight * s.centred(s.J @ z) ** 2).sum())

    def kick(s, start):
        """A start's difference from the rest point, move by move"""
        return s.centred(np.concatenate([a - b for a, b in zip(start, s.rest.logs)])[s.pick])

    def ratio(s, z, step, hold, n, way, pull=PULL):
        """End over start of the drift after n holds"""
        first, r, ref = s.drift(z), 1 / (1 + step * pull), s.keeps * s.centred(z)
        for _ in range(n):
            total = 0.0
            for _ in range(hold):
                new = r * (z + step * pull * ref + step * (s.J @ z))
                if way == "in turn":
                    new = np.where(s.one, new, r * (z + step * pull * ref + step * (s.J @ np.where(s.one, new, z))))
                z = new
                total = total + z
            ref = s.keeps * s.centred(total / hold if way == "mean" else z)
        return s.drift(z) / first


# ---------------------------------------------------------------- files


def json_of(game):
    return C.HOME / "games" / (C.file_of(game) + ".json")


def keep(stem, plays, **more):
    """{(what, ...): play} -> STEM.f64 (places x actions, one after the other) and STEM.json, whose `index` names them in this order"""
    C.write(f"{stem}.json", json.dumps(dict(more, index=[list(k) for k in plays])))
    tmp = C.Path(f"{stem}.f64.tmp")
    np.stack(list(plays.values())).astype("<f8").tofile(tmp)
    tmp.replace(f"{stem}.f64")


def kept(stem, g):
    index = json.loads(open(f"{stem}.json").read())["index"]
    return dict(zip(map(tuple, index), np.fromfile(f"{stem}.f64").reshape(len(index), g.n, g.A)))
