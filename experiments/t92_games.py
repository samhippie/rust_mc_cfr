"""Topic 92: the games and the still players in numpy: what the teaching reads (packs), exact worths (truth), the guessed credit            (C:/Users/Sam/.venvs/cfr-lab; called by t92_runs.py and t92_tests.py under their lock)

Written from the learner's file format. t92_tests.py holds it against the analysis session's vlib.py and against slow calculations.
"""

import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import t92_core as K

A, N, C = K.MOVES, K.PLACES, K.CARDS
SIGN = np.array([1.0, -1.0])


class Game:
    def __init__(s, bet):
        g = json.loads(K.game(bet).read_text())
        s.bet, s.seat, s.before, s.x = bet, np.array(g["player"]), np.array(g["before"]), np.array(g["inputs"], float)
        s.luck, s.pay = np.array(g["chance"], float), np.array(g["value"], float)
        assert len(s.seat) == N and g["actions"] == A and g["empty_from"] == K.REAL and s.x.shape == (N, K.INPUTS) and s.pay.max() == 1 and s.pay.min() == -1
        s.ok = np.zeros((N, A), bool)
        for i, l in enumerate(g["legal"]):
            s.ok[i, l] = True
        s.free = s.ok.sum(1) > 1
        assert s.free[:K.REAL].all() and not s.free[K.REAL:].any()
        s.E, s.D = len(s.pay), max(len(o) for e in g["own"] for o in e)
        s.slot = np.array([[o[p] + [N * A] * (s.D - len(o[p])) for o in g["own"]] for p in (0, 1)])      # seats x ends x own decisions
        s.on = s.slot < N * A
        s.at = np.where(s.on, s.slot // A, N)
        s.real = np.append(s.free, False)[s.at]                             # a decision with more than one legal move
        s.own = s.x[:, 3:3 + C].argmax(1)                                   # own card of a place, public one or -1
        s.open = np.where(s.x[:, 2] > 0, s.x[:, 3 + C:3 + 2 * C].argmax(1), -1)
        s.when = s.x[:, 3 + 2 * C:3 + 2 * C + 12].sum(1).astype(int)        # how many moves everybody has made before a place
        assert s.on[:, :, 0].all() and (s.x[:, 3:3 + C].sum(1) == 1).all()
        s.card = s.own[s.at[:, :, 0]]                                       # seats x ends
        assert all((np.append(s.own, -1)[s.at[p, :, k]] == s.card[p])[s.on[p, :, k]].all() for p in (0, 1) for k in range(s.D))

    def facts(s):
        """Pair with the public card; chance to beat an even hand of the foe. All cards are drawn anew from 20 ranks, so his is even whatever the seat holds; a pair beats every high card, equal hands share"""
        foe = np.arange(C)
        a, b = s.own[:, None], s.open[:, None]
        mine, his = np.where(a == b, 100, 0) + a, np.where(foe == b, 100, 0) + foe
        chance = ((mine > his) + 0.5 * (mine == his)).mean(1)
        seen = s.open >= 0
        return np.column_stack([seen & (s.own == s.open), np.where(seen, chance, 0.0)])

    def chances(s, q):
        """Of the moves on the way: seats x ends x own decisions, 1 where there is none"""
        return np.append(np.where(s.ok, q, 0).ravel(), 1.0)[s.slot]

    def later(s, c, k):
        """Chance of all own moves after decision k"""
        return c[:, k + 1:].prod(1)

    def worths(s, q, V=None):
        """How often a game comes by each place, its worth, the worth of each move, counterfactual reach. With guesses V: the mean credit of each move instead of its worth, if the next own place says V and the result counts only where there is none.
        Moves of chance 0 have a worth, too: ends are weighed without the seat's own moves up to there"""
        c = s.chances(q)
        top, low, vis, up = np.zeros(N * A + 1), np.zeros(N * A + 1), np.zeros(N + 1), np.zeros(N + 1)
        reach = np.zeros(N + 1)
        for p in (0, 1):
            other = s.luck * c[1 - p].prod(1)
            for k in range(s.D):
                after = other * s.later(c[p], k)
                here = after * c[p][:, k]
                aim = SIGN[p] * s.pay if V is None or k + 1 == s.D else np.where(s.on[p, :, k + 1], np.append(V, 0.0)[s.at[p, :, k + 1]], SIGN[p] * s.pay)
                top += np.bincount(s.slot[p, :, k], after * aim, N * A + 1)
                low += np.bincount(s.slot[p, :, k], after, N * A + 1)
                up += np.bincount(s.at[p, :, k], here * aim, N + 1)
                reach += np.bincount(s.at[p, :, k], here, N + 1)
                vis += np.bincount(s.at[p, :, k], here * c[p][:, :k].prod(1), N + 1)
        move = np.divide(top, low, out=np.zeros_like(top), where=low > 0)[:-1].reshape(N, A)
        return vis[:-1], up[:-1] / reach[:-1], move, reach[:-1]

    def foe(s, q):
        """Chance of the foe's card at each place, given q: places x cards. Also the exact worth of each pair (0 where the pair can't be)"""
        c, w, v = s.chances(q), np.zeros((N + 1) * C), np.zeros((N + 1) * C)
        for p in (0, 1):
            other = s.luck * c[1 - p].prod(1)
            for k in range(s.D):
                here, key = other * c[p][:, k:].prod(1), s.at[p, :, k] * C + s.card[1 - p]
                w += np.bincount(key, here, (N + 1) * C)
                v += np.bincount(key, here * SIGN[p] * s.pay, (N + 1) * C)
        w, v = w.reshape(N + 1, C)[:N], v.reshape(N + 1, C)[:N]
        return w / w.sum(1, keepdims=True), np.divide(v, w, out=np.zeros_like(v), where=w > 0)

    def odd(s, q, share=K.ODD):
        """The games with a share of random real moves -> chance of each end; for each decision the chance that it was random, given which move it was; the weight of a lesson at each decision; the place each lesson belongs to"""
        even = s.ok / s.ok.sum(1, keepdims=True)
        mixed = np.where(s.free[:, None], (1 - share) * q + share * even, q)
        x = s.chances(mixed)
        flag = np.where(s.real, share * s.chances(even) / x, 0.0)
        mine = s.real[:, :, ::-1].cumsum(2)[:, :, ::-1]                     # own real moves from a decision on
        up = (1 - share) ** -(mine + s.real[::-1].sum(2)[:, :, None])
        return s.luck * x.prod((0, 2)), flag, np.where(s.on, up, 0.0)


def play(p):
    """The still player's play: the stored latest policy after pass 1,000, each place brought to a sum of 1 in doubles (it is single precision there)"""
    stem = str(K.stored(p))
    j = json.loads(open(stem + ".json").read())
    x = np.memmap(stem + ".f64", "<f8", "r").reshape(len(j["index"]), N, A)
    q = np.array(x[j["index"].index(["net", p["seed"], 1000])])
    assert abs(q.sum(1) - 1).max() < 1e-5 and j["lambda"] == 0 and j["file"].endswith(K.game(p["bet"]).name)
    return q / q.sum(1, keepdims=True)


def common(g):
    """What all players of a game share"""
    K.pack(K.HOME / "packs" / f"{K.game(g.bet).stem}.pack", inputs=g.x, facts=g.facts(), legal=g.ok, places=g.at.reshape(2 * g.E, g.D), final=np.concatenate([g.pay, -g.pay]), foe=g.card[::-1].ravel(), own=g.card.ravel())


def pack(g, p):
    """What the teaching reads, and what is exact about this player"""
    q = play(p)
    c = g.chances(q)
    ends, flag, up = g.odd(q)
    weight, _ = g.foe(q)
    vis, worth, move, reach = g.worths(q)
    K.pack(K.HOME / "packs" / f"{p['name']}.pack", ends=(g.luck * c.prod((0, 2))).cumsum(), odd_ends=ends.cumsum(), flag=flag.reshape(2 * g.E, g.D), up=up.reshape(2 * g.E, g.D), weight=weight, play=q)
    out = K.HOME / "truth" / f"{p['name']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, play=q, legal=g.ok, visits=vis, reach=reach, worth=worth, move_worth=move, foe=weight, before=g.before, seat=g.seat)
    tmp.replace(out)


def hole(g, q, V):
    """For the STORED players alone (test 1). -> weight of the hole under 0.5%, the part of it where the guess gives the good move no lead"""
    vis, worth, move, _ = g.worths(q)
    credit = g.worths(q, V)[2]
    best, r = np.where(g.ok, move, -9).argmax(1), np.arange(N)
    lead, seen = move[r, best] - worth, credit[r, best] - (credit * np.where(g.ok, q, 0)).sum(1)
    here = g.free & (lead > 0.08) & (q[r, best] < 0.005)
    w = np.where(here, vis * lead, 0)
    return w.sum(), w[seen <= 0].sum()
