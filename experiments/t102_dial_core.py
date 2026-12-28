"""Topic 102, part 2, "Can a player win from a foe it knows and stay hard to beat?": the solved turn with a dial, S_p, and the jump with a picture            (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan: research_topics_15/102-looking-ahead-when-surprised-or-with-a-picture.md in claude-scratch, part 2 and amendment 2. Used by t102_dial_run.py and t102_dial_tests.py; does nothing by itself.
Words, games, the free half and all scoring are topic 81's (t81_core.py, unchanged). Exact worths, payoffs of range 2.

S_p. N is the player's network, X the PICTURE of the foe, a whole policy. Each turn's game is topic 81's: my move at all my places of one number, then the foe's next decision (at once: the same turn). But the foe is drawn before the turn:
  with chance p      the picture: what it holds goes by X's play so far, its answer and all later moves are X's. It can't answer otherwise and can't opt out
  with chance 1 - p  free, as in topic 81: what it holds goes by deduction (chance alone), it may answer in any way (pull towards N) and opt out, later it plays N
I don't know which. My own past and later moves are N's in both. Only my part of the answer is played, always from N.

HOW THE HALVES JOIN. e: an ending through my place I and my move a. v: my payoff there. y: the free foe's answer, z: the chance that it doesn't opt out (both by e)
  F(e) = chance x N(my other moves) x N(the foe's moves after its answer)            the foe's past is left out: deduction
  G(e) = chance x N(my other moves) x X(all moves of the foe)
  mF(I) = sum of F(e) N(the foe's answer),  mX(I) = sum of G(e)                      over the endings through I and one move a; the same for every a
  Qf(I, a) = sum of F(e) y(e) z(e) v(e) / mF(I)                                      topic 81's worth. The opt-out's own part is the same for all a and is left out, as there
  Qx(I, a) = sum of G(e) v(e) / mX(I)                                                a fixed number: the picture doesn't react
  U(I)  the state of common knowledge before the turn: places of mine and things the foe can know, joined wherever one ending has both. In dice the bids so far. In Goofspiel who won the rounds
        so far and the cards of tied rounds, which both have seen (after one round 6 states: won, lost, four ties; after two 32)
  MF(U), MX(U) = sums of mF, mX over my places in U
  b(I) = p mX(I) / MX(U)  /  ( p mX(I) / MX(U) + (1 - p) mF(I) / MF(U) )             the chance that I face the picture, given what I see: p anew at every U, then each half by its own chance of bringing me to I
  Q(I, a) = (1 - b(I)) Qf(I, a) + b(I) Qx(I, a),   x(I, a) ~ N(I, a) e^(Q(I, a) / pull)
  The free foe's side is topic 81's word for word (its worths are given that it is free). So p = 0 is topic 81's S, and p = 1 is x ~ N e^(Qx / pull).
  Where the picture never comes (mX(I) = 0) b is 0, also at p = 1.
Decided by the coordinator on 2026-12-28, before any run: this join (not b = p at every place, not a chance carried on from turn to turn), deduction in the free half (not N's play), and topic 81's pull of 0.01.

J WITH A PICTURE: topic 81's jump (bar 0.08 over N's mix) on the worths Qx. With X = N it is topic 81's J. No jump where the picture never comes.
"""

import os
import sys
import time

sys.dont_write_bytecode = True
import t81_core as K                                                        # sets one thread before numpy is there
from t81_core import C

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

C.BUDGET["t102"] = 0.35 * 3600                                               # core-seconds, tests and all
C.use("t102")
HOME, DATA = C.HOME, C.DATA


def begin(what):
    """Every computing script's first call: idle priority, one of the two processors, the count"""
    C.use("t102")
    C.CORE = int(os.environ.get("T102_CORE", 0)) or K.free_core()
    assert C.CORE in (20, 22)
    C.LOCK = DATA / f"lock{C.CORE}"
    C.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {C.CORE}; {C.spent():.0f} core-seconds of {C.MOST:.0f} so far", flush=True)


class Game(K.Game):
    def decisions(s):
        """(seat, number, endings, my slots) of each turn's game, in the order of K.Game.turns"""
        for p in (0, 1):
            for k in range(s.D):
                e = np.flatnonzero(s.L[p] > k)
                if len(e):
                    yield p, k, e, s.S[p, e, k]

    def pictured(s, N, X):
        """Qx and mX of every place"""
        P, R = s.probs(N), s.probs(X)
        pay, come = np.zeros(s.N + 1), np.zeros(s.N + 1)
        for p, k, e, x in s.decisions():
            w = s.c[e] * P[p][e][:, :k].prod(1) * P[p][e][:, k + 1:].prod(1) * R[1 - p][e].prod(1)
            pay += np.bincount(x, w * (1 - 2 * p) * s.v[e], s.N + 1)
            come += np.bincount(x, w, s.N + 1)
        pay, come = pay[:-1].reshape(s.n, s.A), come[:-1].reshape(s.n, s.A)
        Q = np.where(s.ok & (come > K.TINY), pay / np.maximum(come, K.TINY), 0)
        m = (come * N).sum(1)                                               # as t81_core.Turn.come
        assert (np.where(s.ok, np.abs(come - m[:, None]), 0) <= 1e-5 * m[:, None]).all()      # the same for every move; stored plays add up to 1 within 2e-7 a place
        return Q, m

    def jump_at(s, N, X):
        """J with the picture X. A place where it never comes has worths of 0 and so no jump"""
        return s.jump(N, s.pictured(N, X)[0])

    def common(s, p, k, e, mine):
        """The number of the state of common knowledge of each place in `mine`"""
        row = np.searchsorted(mine, s.S[p, e, k] // s.A)
        knows = np.unique(s.foe_knows(p, k, e), return_inverse=True)[1].ravel()
        n = len(mine)
        size = n + knows.max() + 1
        return connected_components(coo_matrix((np.ones(len(e)), (row, n + knows)), (size, size)), directed=False)[1][:n]

    def dial(s, N, X, p, pull=K.PULL, stop=K.STOP, passes=K.PASSES, look=None):
        """S_p -> the play, [(seat, number, places, gap, passes) of each turn's game]. `look`, for tests: called with each turn's inner numbers"""
        assert 0 <= p <= 1
        Q, m = s.pictured(N, X)
        out, notes = N.copy(), []
        for t, (seat, k, e, _) in zip(s.turns(N), s.decisions(), strict=True):
            assert t.p == seat
            U = s.common(seat, k, e, t.mine)
            b = shares(p, m[t.mine], t.come, U)
            x, y, z, gap, n = solve(t, Q[t.mine], b, pull, stop, passes)
            out[t.mine] = x
            notes.append((seat, k, len(t.mine), gap, n))
            if look:
                look(t, seat, k, U, b, x, y, z)
        return out, notes


def shares(p, m_x, m_f, U):
    """b: the chance that a place of mine faces the picture"""
    part = lambda m: m / np.maximum(np.bincount(U, m), K.TINY)[U]          # noqa: E731
    a, b = p * part(m_x), (1 - p) * part(m_f)
    return np.divide(a, a + b, out=np.zeros(len(a)), where=a + b > 0)


def joined(t, flat, z, seen, b):
    """Q of my places: topic 81's worth and the picture's. `flat`: the free foe's answer, `z` the chance of going on"""
    free = (t.pay @ (flat * z[t.root])).reshape(-1, t.A) / np.maximum(t.come, K.TINY)[:, None]
    return (1 - b)[:, None] * free + b[:, None] * seen


def solve(t, seen, b, pull, stop=K.STOP, passes=K.PASSES):
    """t81_core.Turn.solve with opt-out and answer, line by line; only q1 is `joined` instead -> (my play, the free foe's answer, its chance of going on, gap, passes)"""
    A0, B0 = np.where(t.ok, K.LOG(t.N), -np.inf), np.where(t.ok2, K.LOG(t.N2), -np.inf)
    l1, l2, lz = A0.copy(), B0.copy(), np.zeros(t.R)
    old, step, best, since = None, 1.0, np.inf, 0
    for n in range(1, passes + 1):
        x, y = K._soft(l1), K._soft(l2)
        z = 1 / (1 + np.exp(-np.clip(lz, -700, 700)))
        flat = np.append(y.ravel(), np.ones(t.R))
        q1 = joined(t, flat, z, seen, b)
        got = -(t.pay2 @ x.ravel())
        go = np.bincount(t.root, got * flat, t.R) / np.maximum(t.weight, K.TINY) - t.stay
        q2 = got[:t.J * t.A].reshape(-1, t.A) / np.maximum(t.theirs_come @ x.ravel(), K.TINY)[:, None]
        if n % K.LOOK == 0 or n == passes:
            gap = max(K._left(x, A0, q1, pull), K._left(y, B0, q2, pull) if t.J else 0.0, K._left_out(z, go, pull))
            if gap < stop:
                break
            if gap < best / 2:
                best, since = gap, n
            elif n - since >= 2500:
                step, best, since = step / 2, gap, n
        h1, h2, hz = (q1, q2, go) if old is None else (2 * q1 - old[0], 2 * q2 - old[1], 2 * go - old[2])
        old, f = (q1, q2, go), 1 / (1 + step * pull)
        l1 = K._top(f * (l1 + step * h1 + step * pull * A0))
        l2 = K._top(f * (l2 + step * h2 + step * pull * B0))
        lz = f * (lz + step * hz)
    return np.where(t.ok, x, 0), np.where(t.ok2, y, 0), z, float(gap), n
