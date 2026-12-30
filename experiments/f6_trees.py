"""Easy trees of the five families, and small changes of them, for follow-up F6 (topics/theory/side-2/F6.md).

    rows = draw("test", 12)                       # names by lot, with what became of each
    g = changed(name, "noise", size, seed)
A tree is easy if half prediction's error is at 1e-6 of the range within EASY passes and stays there. NODES nodes, both players have a choice, each tree once.
KINDS: noise (every payoff), price (one move costs its owner), deal (every chance of a card or a roll), rare (with chance `size` the payoffs are other ones, and player 1 alone knows)."""
import hashlib
import random
import sys

sys.dont_write_bytecode = True

import numpy as np
import f6_run as R
import th_games as G
import th_pool as P

FAMILIES = ("signal", "duel", "leduc", "liars-dice", "goofspiel")
KINDS = ("noise", "price", "deal", "rare")
NODES, EASY = (60, 700), 300


class Lot(random.Random):
    """The pool's lot draws its seeds as SEEDS + randint(1000, 9999): here 1,056,000 to 1,057,999, for trials 1,058,900 to 1,058,999"""
    trial = False

    def randint(self, a, b):
        if (a, b) != (1000, 9999):
            return super().randint(a, b)
        return super().randint(4900, 4999) if self.trial else super().randint(2000, 3999)


def drawn(family, r):
    keep, P.SEEDS = P.SEEDS, 1_054_000
    try:
        return P.draw(family, r)
    finally:
        P.SEEDS = keep


def mark(g):
    return hashlib.sha1(b"".join(np.asarray(a).tobytes() for a in (g.nodes, g.prob, g.owner))).hexdigest()


def draw(kind, each, seen=()):
    rows, seen = [], set(seen)
    for f, family in enumerate(FAMILIES):
        r, kept, n = Lot({"test": 1_058_000, "trial": 1_058_950}[kind] + f), 0, 0
        r.trial = kind == "trial"
        while kept < each and n < 400:
            name, n = drawn(family, r), n + 1
            row = dict(family=family, draw=n, name=name, nodes=0, half="", became="")
            rows.append(row)
            try:
                text = G.lab("info", name).splitlines()
                row["nodes"] = int(dict(zip(text[0].split(", "), text[1].split(", ")))["nodes"])
            except RuntimeError:
                row["became"] = "refused"
                continue
            if not NODES[0] <= row["nodes"] <= NODES[1]:
                row["became"] = "size"
                continue
            g = G.Game.lab(name)
            if not all((side.count > 1).any() for side in g.side):
                row["became"] = "one player has no choice"
            elif (m := mark(g)) in seen:
                row["became"] = "seen"
            else:
                seen.add(m)
                p = R.passes(R.runs([g], 2 * EASY, arms={"half": R.ARMS["half"]})[0]["half"], (1e-6,))[0]
                row["half"] = p or ""
                row["became"] = "kept" if p and p <= EASY else "slow"
                kept += row["became"] == "kept"
    return rows


def with_values(g, nodes=None, prob=None, name="changed"):
    return G.Game(g.nodes.copy() if nodes is None else nodes, g.child, g.prob if prob is None else prob, g.owner, g.tags, name)


def below(side, s):
    """Which sequences are s or come after it"""
    out = np.zeros(side.n, bool)
    out[s] = True
    for a in range(s + 1, side.n):                                          # numbered by depth, so parents come first
        out[a] = out[side.above[a]]
    return out


def changed(name, kind, size, seed):
    """size: the largest change of a payoff over the range (noise, price), of a chance by its own size (deal), the chance of the other payoffs (rare)"""
    g = G.Game.lab(name)
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    end = np.flatnonzero(g.nodes["kind"] == 0)
    if kind == "noise":
        z = rng.uniform(-1, 1, len(end))
        nodes = g.nodes.copy()
        nodes["value"][end] += size * g.range * z / abs(z).max()
        return with_values(g, nodes)
    if kind == "price":
        p = int(rng.integers(2))
        choice = np.flatnonzero(g.side[p].count[g.side[p].info[1:]] > 1) + 1
        on = below(g.side[p], int(rng.choice(choice)))
        nodes = g.nodes.copy()
        nodes["value"][end] -= size * g.range * (1 if p == 0 else -1) * on[g.end_seq[p]]
        return with_values(g, nodes)
    if kind == "deal":
        prob, at = g.prob.copy(), np.flatnonzero(g.mover == 1)
        if len(at) == 0:
            return None
        prob[at] *= 1 + size * rng.uniform(-1, 1, len(at))
        prob[at] /= np.bincount(g.source[at], prob[at], len(g.nodes))[g.source[at]]
        return with_values(g, prob=prob)
    # rare: the tree twice below a draw of its own. In the second copy the payoffs are drawn anew from the range, and player 0's sets are new ones
    n, m = len(g.nodes), len(g.owner)
    first = np.zeros(1, G.NODE)
    first["kind"], first["edges"], first["info"] = 1, 2, G.NONE
    usual, other = g.nodes.copy(), g.nodes.copy()
    other["value"][end] = rng.uniform(g.low, g.high, len(end))
    mine = np.flatnonzero(g.owner == 0)
    new = np.arange(m)
    new[mine] = m + np.arange(len(mine))
    turn = other["kind"] >= 2
    other["info"][turn] = new[other["info"][turn]]
    child = np.r_[1, 1 + n, g.child + 1, g.child + 1 + n]
    return G.Game(np.r_[first, usual, other], child, np.r_[1 - size, size, g.prob, g.prob], np.r_[g.owner, g.owner[mine]], None, "changed")
