"""Topic 80, "Positions that never return": the game "four against four", its draws, and everything that is exact about it            (no program; both environments import it)

Plan and amendments: research_topics_11/80-positions-that-never-return.md in claude-scratch. Used by t80_learn.py (with PyTorch, which has no numpy here), t80_read.py and t80_tests.py (with numpy). Every
function takes arrays of either kind and answers in the same kind; only `rest` needs numpy. The coordinator's own solver, t80_own.py, shares no line with this file.

THE GAME. A draw is a table M of 16 numbers, even on -1 to 1: what seat 1's fighter i wins against seat 2's fighter j. In three rounds both send one out at once, nobody twice. Seat 1 gets the mean of the
three numbers, seat 2 its negative. All worths are of what is still to come: what the rounds before have brought doesn't count, since no player's choice can change it and the network doesn't see it.

SHAPES. A state is who is left on both sides, 53 in all: number 0 is the start, 1 to 16 are round 2 (1 + 4 i + j: i and j are gone), 17 to 52 round 3 (17 + 6 a + b, by PAIRS). A policy is
draws x 2 seats x 53 states x 4 fighters, 0 for a fighter who is gone.

DRAWS. Each kind from a random stream of its own, named by words: `draws(256, "test")`, `draws(4, "four", SEED)`. Those of the training and of the gauge are in t80_learn.py.
"""

import itertools
import math
import random
import sys

STATES, TEST, FOURS, BARS, SUNK, LED = 53, 256, 10, (0.08, 0.04), 1e-3, 0.04
PULLS, SHARE, COPIES = (0.0045, 0.010, 0.022, 0.05), 0.05, 8
PAIRS = list(itertools.combinations(range(4), 2))
_but = lambda i: tuple(k for k in range(4) if k != i)                       # noqa: E731
LEFT = [((0, 1, 2, 3), (0, 1, 2, 3))] + [(_but(i), _but(j)) for i in range(4) for j in range(4)] + list(itertools.product(PAIRS, PAIRS))      # who is left, seat 1 and seat 2
ROUNDS = ((0, 1), (1, 17), (17, 53))                                        # the states of each round
NEXT = [[[STATES] * 4 for _ in range(4)] for _ in LEFT]                     # the state after fighters i and j have met; STATES: none, or one of them is gone
for _s, (_a, _b) in enumerate(LEFT[:17]):
    for _i, _j in itertools.product(_a, _b):
        NEXT[_s][_i][_j] = LEFT.index((tuple(k for k in _a if k != _i), tuple(k for k in _b if k != _j)))
SIDES = [[[float(k in s[p]) for k in range(4)] for s in LEFT] for p in (0, 1)]      # 1 for a fighter who is still there: seat, state, fighter
SEES = [[SIDES[p][s] + SIDES[1 - p][s] for s in range(STATES)] for p in (0, 1)]      # the last 8 of a network's 24 inputs: own side, other side


def draws(n, *words):
    """n draws from the stream of these words, as plain lists, the same in every environment"""
    r = random.Random(" ".join(map(str, ("t80", *words))))
    return [[[r.uniform(-1, 1) for _ in range(4)] for _ in range(4)] for _ in range(n)]


def scored():
    """The draws every run is scored on: the 256 test draws, then the 40 of the *Four* runs, seed by seed"""
    return draws(TEST, "test") + [m for s in range(1, FOURS + 1) for m in draws(4, "four", s)]


SETS = {"test": (0, TEST), "forty": (TEST, TEST + 4 * FOURS)}


def own_four(seed):
    """Where a *Four* run's own draws stand in `scored`"""
    return TEST + 4 * (seed - 1), TEST + 4 * seed


# ---------------------------------------------------------------- exact, for many draws at once


_kept = {}


def _tables(like):
    """The library an array belongs to, and the game's tables in its kind"""
    X = sys.modules[type(like).__module__.split(".")[0]]
    if X not in _kept:
        make = X.array if X.__name__ == "numpy" else X.tensor
        flow = [[float(NEXT[1 + k // 16][k // 4 % 4][k % 4] == 17 + s) for s in range(36)] for k in range(256)]
        _kept[X] = make(NEXT), make(SIDES) > 0, make(flow, dtype=X.float64)
    return X, *_kept[X]


def sweep(M, P, best=None):
    """Works back from the last round. Both go on as P; with `best` (0 or 1) that seat answers best instead, wherever it chooses.
    -> what every state is worth to seat 1 (draws x 54, the last one 0), and every move's worth to its own player, given that the foe plays P now (like P; -inf for a fighter who is gone)"""
    X, after, there, _ = _tables(M)
    V, W = X.zeros((len(M), STATES + 1), dtype=X.float64), X.zeros((len(M), 2, STATES, 4), dtype=X.float64)
    for a, b in reversed(ROUNDS):
        Q = M[:, None] / 3 + V[:, after[a:b]]
        for p in (0, 1):
            q = X.einsum("dsij,dsj->dsi", Q, P[:, 1, a:b]) if p == 0 else -X.einsum("dsij,dsi->dsj", Q, P[:, 0, a:b])
            W[:, p, a:b] = X.where(there[p, a:b], q, -math.inf)
            if p == (best or 0):
                V[:, a:b] = (1 - 2 * p) * ((q * P[:, p, a:b]).sum(2) if best is None else X.amax(W[:, p, a:b], 2))
    return V, W


def gains(M, P):
    """What the best answer of seat 1 gets against P, and that of seat 2"""
    return sweep(M, P, 0)[0][:, 0], -sweep(M, P, 1)[0][:, 0]


def error(M, P):
    """Both best answers' gains added, by draw. 0 in the solution, 0.28 for even play on average"""
    return sum(gains(M, P))


def value(M, A, B):
    """What seat 1 gets when it plays A and seat 2 plays B"""
    X, after, _, _ = _tables(M)
    V = X.zeros((len(M), STATES + 1), dtype=X.float64)
    for a, b in reversed(ROUNDS):
        V[:, a:b] = (((M[:, None] / 3 + V[:, after[a:b]]) @ B[:, 1, a:b, :, None])[..., 0] * A[:, 0, a:b]).sum(2)
    return V[:, 0]


def win(M, A, B):
    """What A wins from B, mean of both seats"""
    return (value(M, A, B) - value(M, B, A)) / 2


def visits(P):
    """How often a game reaches each state (draws x 53). Each round adds up to 1"""
    X, _, _, flow = _tables(P)
    one = (P[:, 0, 0, :, None] * P[:, 1, 0, None, :]).reshape(-1, 16)
    met = one[:, :, None, None] * P[:, 0, 1:17, :, None] * P[:, 1, 1:17, None, :]
    return X.concatenate([X.ones((len(P), 1), dtype=X.float64), one, met.reshape(-1, 256) @ flow], 1)


def even(like):
    """Even play for as many draws as `like` has"""
    X, _, there, _ = _tables(like)
    q = X.where(there, 1.0, 0.0) / there.sum(2)[:, :, None]
    return X.stack([q] * len(like), 0)


def exact_gain(M, old, new):
    """The gain of the gauge without luck, by draw: mean over a game's six decisions, as often as OLD meets them, of (new / old chance - 1) x advantage, the advantage being the move's worth less OLD's play there. In payoffs"""
    X, _, there, _ = _tables(M)
    W = X.where(there, sweep(M, old)[1], 0.0)
    return ((((new - old) * (W - (W * old).sum(3)[..., None])).sum(3)).sum(1) * visits(old)).sum(1) / 6


# ---------------------------------------------------------------- the player who looks ahead


class Ahead:
    """The player who knows P and all exact worths, and leaves P's play only where another move leads by more than `bar`: at all its places at once, both sides going on as P.
    lead: a move's worth less the mean worth of P's play there. b: the best move. go: where it jumps. sunk: jumps to moves that P gives under 0.1%"""

    def __init__(s, M, P, bar):
        X, _, s.there, _ = _tables(M)
        s.X, s.M, s.P, s.bar = X, M, P, bar
        W = X.where(s.there, sweep(M, P)[1], 0.0)
        s.lead = X.where(s.there, W - (W * P).sum(3)[..., None], -math.inf)
        s.b = X.argmax(s.lead, 3)
        s.high = X.amax(s.lead, 3)
        s.go = s.high > bar
        s.jump = X.where(s.b[..., None] == X.arange(4), 1.0, 0.0)
        s.sunk = s.go & ((P * s.jump).sum(3) < SUNK)
        s.visits = visits(P)

    def player(s, go):
        """P with the jumps at the places `go`"""
        return s.X.where(go[..., None], s.jump, s.P)

    def round(s, k):
        """The jumps of round k alone (0 to 2)"""
        a, b = ROUNDS[k]
        go = s.go & False
        go[:, :, a:b] = s.go[:, :, a:b]
        return go

    def wins(s, go):
        return win(s.M, s.player(go), s.P)

    def share(s, go):
        """Of a game's six decisions, by draw"""
        return (go * s.visits[:, None]).sum(2).sum(1) / 6


# ---------------------------------------------------------------- the floor of a pull


def settled(Q, there, reference, pull, near=1e-9):
    """Small matrix games, each held near a reference by its pull: both seats' play at rest. Q: seat 1's payoffs, games x 4 x 4, 0 where a fighter is gone; there and reference: games x 8, seat 1's four, then
    seat 2's. At rest every logit is the reference's plus the move's worth over the pull. Rounds of the exact update, the seats in turn, then Newton steps where they help"""
    import numpy as np
    seats = slice(0, 4), slice(4, 8)
    G = np.zeros((len(Q), 8, 8))
    G[:, :4, 4:], G[:, 4:, :4] = Q, -Q.transpose(0, 2, 1)                  # every move's worth to its own player = G @ both plays

    def play(z, ok):
        y = np.empty_like(z)
        for s in seats:
            e = np.exp(z[:, s] - np.where(ok[:, s], z[:, s], -np.inf).max(1, keepdims=True)) * ok[:, s]
            y[:, s] = e / e.sum(1, keepdims=True)
        return y

    def off(z, k):
        y = play(z, there[k])
        return pull * (z - r[k]) - (G[k] @ y[:, :, None])[:, :, 0], y
    r = np.log(np.where(there, reference, 1.0))
    z, every = r.copy(), np.arange(len(Q))
    for _ in range(500):
        for _ in range(40):
            for s in seats:
                z[:, s] = (z[:, s] + 3 * (pull * r[:, s] + (G[:, s] @ play(z, there)[:, :, None])[:, :, 0])) / (1 + 3 * pull)
        far = np.abs(off(z, every)[0]).max(1)
        for _ in range(8):
            k = np.nonzero(far > near)[0]
            if not len(k):
                return play(z, there)
            f, y = off(z[k], k)
            J = np.zeros((len(k), 8, 8))
            for s in seats:
                J[:, s, s] = y[:, s, None] * np.eye(4) - y[:, s, None] * y[:, None, s]
            new = z[k] - np.linalg.solve(pull * np.eye(8) - G[k] @ J, f[:, :, None])[:, :, 0]
            much = np.abs(off(new, k)[0]).max(1)
            good = much < far[k]
            z[k[good]], far[k[good]] = new[good], much[good]
    raise ArithmeticError(f"{(far > near).sum()} games don't rest, off by {far.max():.1e}")


def rest(M, pull, share=SHARE, copies=COPIES):
    """The exact update with a pull toward a copy, left alone until it rests, before each of `copies` copies; the first one is even play, and `share` of even play is mixed into each. No network and no luck:
    the error that remains comes from the pull. -> the play at rest under each copy, a list. As in the trainer, a worth is of payoffs alone: what the pull costs in later rounds isn't in it"""
    import numpy as np
    _, after, there, _ = _tables(M)
    n, flat, kept = len(M), even(M), []
    copy = flat
    for _ in range(copies):
        P, V = np.zeros_like(flat), np.zeros((n, STATES + 1))
        for a, b in reversed(ROUNDS):
            Q = (M[:, None] / 3 + V[:, after[a:b]]) * there[0, a:b, :, None] * there[1, a:b, None, :]
            ok = np.broadcast_to(np.concatenate([there[0, a:b], there[1, a:b]], 1), (n, b - a, 8)).reshape(-1, 8)
            y = settled(Q.reshape(-1, 4, 4), ok, np.concatenate([copy[:, 0, a:b], copy[:, 1, a:b]], 2).reshape(-1, 8), pull).reshape(n, b - a, 8)
            P[:, 0, a:b], P[:, 1, a:b] = y[..., :4], y[..., 4:]
            V[:, a:b] = np.einsum("dsi,dsij,dsj->ds", y[..., :4], Q, y[..., 4:])
        kept.append(P)
        copy = (1 - share) * P + share * flat
    return kept
