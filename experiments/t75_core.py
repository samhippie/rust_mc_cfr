"""Topic 75, "Which simplification keeps the answer?": trees, cuts, translations, scoring                (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan, amendments and answer: research_topics_10/75-which-cut-keeps-the-answer.md in claude-scratch.

WORDS. A place: an information set. A slot: one move of one place; a strategy is an array over slots, place by place, as the lab numbers them in the tree file. The full game: as the generator makes it.
A VERSION is a tree that is solved, with a map from the full game's slots to its own:
    full       the full game
    fewer      cards: the same seed with one raise a round (`cap=1`)
    fewer-1    the full game in which only player 1 is bound: may raise only while nobody has raised in this round
    fewer-2    the same for player 2
    less       seen less. Cards: the full tree, places that differ in the public card alone are one. Duels: the same seed with `see=0`, the same tree node by node
    less-1, less-2     the same merging for one player's places only
THE MAP, `take`: for each slot of the full game the slot of the version it gets its chance from, or ZERO (a move the version doesn't have at this place), or EVEN (the version has no such place; even play).
    fewer: in each round two or more raises are read as one raise by whoever raised last; the calls and checks stay. A finished round is shortened the same way before the next one is looked up.
WHOLE ERROR: what each player could still win against the other's strategy with a best answer, summed over both seats, in the game's own payoffs.
CONTROL: (the value to player 1 with only player 2 bound) less (the value to player 1 with only player 1 bound): the smallest whole error in the full game of any two strategies that both keep to the cut.
"""

import csv
import re
import struct
import sys

sys.dont_write_bytecode = True
import t71_core as C

C.BUDGET["t75"] = 0.4 * 3600                                                # core-seconds; 0.15 core-hours are planned
C.use("t75")
C.CORE, C.LOCK = 20, C.DATA / "lock20"                                      # the other lab agent works on 22
C.LAB, C.VIEWS = C.OLD_LAB, C.OLD_VIEWS                                     # topic 35's and 29's stored programs; only called

import numpy as np
import pandas as pd
from t70_core import tree as read_tree, tree_hash

SOLVER = C.HOME / "bin/t75_solve.exe"
RULES = {"UC": C.UC, "half": "pdcfr+/guess:cur:1:0.5"}
STOP, LIMIT = 1e-9, 20_000
ZERO, EVEN, NONE = -1, -2, 0xFFFFFFFF


def rows_text(text):
    """The table a program printed"""
    return list(csv.DictReader(x for x in text.splitlines() if x and not x.startswith("#")))


# ---------------------------------------------------------------- trees


class Tree:
    """Nodes in preorder: kind (0 end, 1 chance, 2 and 3 the players), edges, info, value; edges: child, chance; owner of each place"""

    def __init__(s, kind, edges, info, value, child, chance, owner):
        s.kind, s.edges, s.info, s.value = np.asarray(kind, int), np.asarray(edges, int), np.asarray(info, np.int64), np.asarray(value, float)
        s.child, s.chance, s.owner = np.asarray(child, int), np.asarray(chance, float), np.asarray(owner, int)
        n, m = len(s.kind), len(s.child)
        s.first = np.cumsum(s.edges) - s.edges
        s.up = np.repeat(np.arange(n), s.edges)                             # an edge's upper node, and its number there
        s.nth = np.arange(m) - s.first[s.up]
        s.count = np.zeros(len(s.owner), int)
        at = s.kind >= 2
        s.count[s.info[at]] = s.edges[at]
        s.start = np.cumsum(s.count) - s.count
        s.slots = int(s.count.sum())
        s.slot = np.where(s.kind[s.up] >= 2, s.start[np.where(s.kind[s.up] >= 2, s.info[s.up], 0)] + s.nth, -1)
        s.place = np.repeat(np.arange(len(s.owner)), s.count)               # a slot's place
        depth, before = np.zeros(n, int), [0]
        s.steps = []                                                        # edges by the upper node's depth
        while len(before):
            before = np.asarray(before)
            k = s.edges[before]
            e = np.repeat(s.first[before] - (np.cumsum(k) - k), k) + np.arange(k.sum())
            if not len(e):
                break
            s.steps.append(e)
            depth[s.child[e]] = depth[s.up[e]] + 1
            before = s.child[e]
        s.depth = depth
        s.last = np.full((n, 2), -1)                                        # each player's own last slot on the way to a node
        s.luck = np.ones(n)
        for e in s.steps:
            c, u = s.child[e], s.up[e]
            s.last[c] = s.last[u]
            for p in (0, 1):
                mine = s.kind[u] == 2 + p
                s.last[c[mine], p] = s.slot[e[mine]]
            s.luck[c] = s.luck[u] * np.where(s.kind[u] == 1, s.chance[e], 1.0)

    def recall(s):
        """Each place's own last slot, the same at all its nodes: perfect recall, by induction from the root. Raises if not"""
        at = np.flatnonzero(s.kind >= 2)
        assert (s.owner[s.info[at]] == s.kind[at] - 2).all(), "a place with two owners"
        assert (s.edges[at] == s.count[s.info[at]]).all(), "a place with different moves"
        last = s.last[at, s.kind[at] - 2]
        out = np.full(len(s.owner), -9)
        out[s.info[at]] = last
        assert (out[s.info[at]] == last).all(), "no perfect recall"
        assert (out != -9).all(), "a place without nodes"
        return out

    def score(s, x):
        """(what player 1's best answer to x wins, player 2's, player 1's payoff when both play x). Sequence form"""
        if not hasattr(s, "before"):
            s.before = s.recall()
            s.rank = np.zeros(len(s.owner), int)
            for i in range(len(s.owner)):
                j, k = s.before[i], 0
                while j >= 0:
                    j, k = s.before[s.place[j]], k + 1
                s.rank[i] = k
            ends = np.flatnonzero(s.kind == 0)
            s.worth, s.ends = s.luck[ends] * s.value[ends], s.last[ends]
        plan = []
        for p in (0, 1):
            r = np.ones(s.slots + 1)                                        # index -1: no move of one's own yet
            for k in range(s.rank.max() + 1):
                j = np.flatnonzero((s.rank == k)[s.place] & (s.owner[s.place] == p))
                r[j] = r[s.before[s.place[j]]] * x[j]
            plan.append(r)
        best = []
        for p in (0, 1):
            a, b = s.ends[:, p], s.ends[:, 1 - p]
            u = np.bincount(a + 1, (1 - 2 * p) * s.worth * plan[1 - p][b], minlength=s.slots + 1)      # by slot + 1; 0: no move of one's own
            for k in range(s.rank.max(), -1, -1):
                i = np.flatnonzero((s.rank == k) & (s.owner == p))
                if len(i):
                    top = np.full(len(s.owner), -np.inf)
                    j = np.flatnonzero((s.rank == k)[s.place] & (s.owner[s.place] == p))
                    np.maximum.at(top, s.place[j], u[j + 1])
                    np.add.at(u, s.before[i] + 1, top[i])
            best.append(u[0])
        return best[0], best[1], float((s.worth * plan[0][s.ends[:, 0]] * plan[1][s.ends[:, 1]]).sum())

    def error(s, x):
        a, b, _ = s.score(x)
        return a + b

    def visits(s, x):
        """How often each place comes up when both play x"""
        r = np.ones(len(s.kind))
        for e in s.steps:
            j = s.slot[e]
            r[s.child[e]] = r[s.up[e]] * np.where(j >= 0, x[j], s.chance[e])
        at = np.flatnonzero(s.kind >= 2)
        return np.bincount(s.info[at], r[at], minlength=len(s.owner))

    def even(s):
        return 1.0 / s.count[s.place]

    def range(s):
        v = s.value[s.kind == 0]
        return float(v.max() - v.min())

    def save(s, path, name):
        rec = np.zeros(len(s.kind), np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]))
        rec["k"], rec["e"], rec["i"], rec["v"] = s.kind, s.edges, np.where(s.kind >= 2, s.info, NONE), s.value
        nb = name.encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(b"CFRTREE1" + struct.pack("<4Q", len(nb), len(s.kind), len(s.child), len(s.owner)) + nb + rec.tobytes() + s.child.astype("<u4").tobytes() + s.chance.astype("<f8").tobytes()
                        + s.owner.astype("u1").tobytes() + np.arange(1, len(s.owner) + 1, dtype="<u8").tobytes())
        tmp.replace(path)


def load(path):
    rec, ch, pr, owner = read_tree(path)
    return Tree(rec["k"], rec["e"], np.where(rec["k"] >= 2, rec["i"], 0), rec["v"], ch, pr, owner)


def export(name, path):
    """The lab's tree of a game"""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        C.program("export", name, tmp)
        tmp.replace(path)
    return load(path)


# ---------------------------------------------------------------- what a place knows


LETTER = {"Call": "c", "Raise": "r", "Fold": "f"}
CARD = re.compile(r"cards: Some\(\((\d+), (\d+)\)\).*public: \[(.*?)\].*histories: \[(.*)\], contributions")
DUEL = re.compile(r"types: Some\(\((\d+), (\d+)\)\).*levels: \[(.*?)\], choices: \(\[(.*?)\], \[(.*?)\]\)")
numbers = lambda text: tuple(int(x) for x in re.findall(r"\d+", text))      # noqa: E731


def places(name, t):
    """What each place of a game knows, by the lab's own account of the state (t29_views).
    Cards: (player, own card, public card or -1, moves of round 1, moves of round 2). Duels: (player, own type, levels so far, own choices, the other's choices)"""
    out, cards = [None] * len(t.owner), name.startswith("signal")
    for line in C.program(name, exe=C.VIEWS).splitlines()[1:]:
        node, info, player, moves, state = line.split("\t")
        node, info, p = int(node), int(info), int(player)
        assert t.info[node] == info and t.kind[node] == 2 + p and t.edges[node] == moves.count(",") + 1
        if cards:
            a, b, public, rounds = CARD.search(state).groups()
            rounds = ["".join(LETTER[x] for x in re.findall(r"\w+", r)) for r in re.findall(r"\[(.*?)\]", rounds)]
            key = (p, int((a, b)[p]), (*numbers(public), -1)[0], *rounds)
            assert len(rounds) == 2 and finished(rounds[0]) == (key[2] >= 0) and moves.replace(",", "") == moves_of(key, t.count[info])
        else:
            m = DUEL.search(state).groups()
            key = (p, int(m[p]), numbers(m[2]), numbers(m[3 + p]), numbers(m[4 - p]))
        assert out[info] in (None, key), (info, out[info], key)
        out[info] = key
    assert None not in out and len(set(out)) == len(out)
    return out


def finished(h):
    """Whether a round is over (nobody has folded, or there would be no place after it)"""
    return h == "cc" or "r" in h and h[-1] == "c"


def round_of(key):
    """The moves so far of the round in which a card place stands"""
    return key[4] if finished(key[3]) else key[3]


def moves_of(key, count):
    """The letters of a card place's moves, in the lab's order"""
    return ("f" if "r" in round_of(key) else "") + "cr"[:count - ("r" in round_of(key))]


def one_raise(h, over):
    """A round's moves as the game with one raise knows them. h: letters, player 1 first; over: the round is finished"""
    if h.count("r") <= 1:
        return h
    last = h.rindex("r") % 2                                                # who raised last: 0 for player 1
    return ("r" if last == 0 else "cr") + ("c" if over else "")


def without_other(key):
    """What a place knows if the public card isn't shown (cards), or the other's past choices aren't (duels)"""
    return (key[0], key[1], None, *key[3:]) if isinstance(key[3], str) else (*key[:4], None)


# ---------------------------------------------------------------- versions


def pruned(t, gone):
    """The tree without the edges `gone` (a mask) and what is below them -> (tree, take). `gone` must be the same at all nodes of a place"""
    stay = np.ones(len(t.kind), bool)
    for e in t.steps:
        stay[t.child[e]] = stay[t.up[e]] & ~gone[e]
    edge = stay[t.up] & ~gone
    node = np.cumsum(stay) - 1
    at = stay & (t.kind >= 2)
    old, first = np.unique(t.info[at], return_index=True)                   # places that are left, numbered as they are first met
    new = np.full(len(t.owner), -1)
    new[old[np.argsort(first)]] = np.arange(len(old))
    owner = np.zeros(len(old), int)
    owner[new[old]] = t.owner[old]
    small = Tree(t.kind[stay], np.bincount(node[t.up[edge]], minlength=stay.sum()), np.where(t.kind[stay] >= 2, new[t.info[stay]], 0), t.value[stay], node[t.child[edge]], t.chance[edge], owner)
    take = np.where(new[t.place] < 0, EVEN, ZERO)
    was, now = t.slot[edge], small.slot
    take[was[was >= 0]] = now[was >= 0]
    return small, take


def merged(t, keys):
    """The same tree with the places of equal key as one -> (tree, take)"""
    at = np.flatnonzero(t.kind >= 2)
    ids = {}
    for i in t.info[at]:
        ids.setdefault(keys[i], len(ids))
    new = np.array([ids[k] for k in keys])
    owner = np.zeros(len(ids), int)
    owner[new] = t.owner
    small = Tree(t.kind, t.edges, np.where(t.kind >= 2, new[np.where(t.kind >= 2, t.info, 0)], 0), t.value, t.child, t.chance, owner)
    return small, small.start[new[t.place]] + np.arange(t.slots) - t.start[t.place]


def bound(t, keys, players):
    """Edges that a bound player may not take: raising when somebody has raised in this round"""
    no = np.zeros(t.slots, bool)
    for i, k in enumerate(keys):
        if t.owner[i] in players and "r" in round_of(k) and moves_of(k, t.count[i])[-1] == "r":
            no[t.start[i] + t.count[i] - 1] = True
    return (t.slot >= 0) & no[t.slot]


def translated(t, take, x):
    """A version's strategy x as one for the full game"""
    out = np.where(take >= 0, x[np.maximum(take, 0)], 0.0)
    even = take == EVEN
    out[even] = t.even()[even]
    total = np.bincount(t.place, out, minlength=len(t.owner))
    assert np.abs(total - 1).max() < 1e-12
    return out


def safe(name):
    return re.sub(r"[^A-Za-z0-9.=]+", "-", name)


class Game:
    """One full game with its versions; trees in FOLDER/trees/GAME/VERSION.tree, what the places know in FOLDER/places/GAME/VERSION.csv"""

    def __init__(s, name, folder=None):
        s.name, s.folder = name, folder or C.HOME
        s.family = name.split(":")[0]
        s.kinds = ("fewer", "less") if s.family == "signal" else ("less",)
        s.trees = s.folder / "trees" / safe(name)
        s.take = {}
        s.full = export(name, s.trees / "full.tree")
        s.keys = places(name, s.full)
        s.version = {"full": s.full}
        s.take["full"] = np.arange(s.full.slots)
        s.key = {"full": s.keys}
        for p in (1, 2):
            if "fewer" in s.kinds:
                s.put(f"fewer-{p}", *pruned(s.full, bound(s.full, s.keys, {p - 1})))
            s.put(f"less-{p}", *merged(s.full, [without_other(k) if k[0] == p - 1 else k for k in s.keys]))
        if "fewer" in s.kinds:
            s.fewer(re.sub(r"cap=\d+", "cap=1", name))
            s.put("less", *merged(s.full, [without_other(k) for k in s.keys]))
        else:
            s.unseen(name.replace("see=1", "see=0"))

    def put(s, version, t, take):
        path = s.trees / f"{version}.tree"
        if not path.exists():
            t.save(path, version)
        t.recall()
        s.version[version], s.take[version] = t, take
        if version not in s.key:
            key = [None] * len(t.owner)                                     # an example: the first place of the full game that takes its play from here
            for i in range(len(s.keys)):
                j = take[s.full.start[i]:s.full.start[i] + s.full.count[i]].max()
                if j >= 0 and key[t.place[j]] is None:
                    key[t.place[j]] = without_other(s.keys[i]) if version == "less" or version == f"less-{s.keys[i][0] + 1}" else s.keys[i]
            s.key[version] = key

    def fewer(s, name):
        """The seed's own game with one raise, places found by what they know"""
        assert "cap=1" in name
        t = export(name, s.trees / "fewer.tree")
        s.key["fewer"] = places(name, t)
        at, take = {k: i for i, k in enumerate(s.key["fewer"])}, np.empty(s.full.slots, int)
        for i, k in enumerate(s.keys):
            p, card, public, one, two = k
            j = at[p, card, public, one_raise(one, finished(one)), one_raise(two, False)]
            have = moves_of(s.key["fewer"][j], t.count[j])
            for n, letter in enumerate(moves_of(k, s.full.count[i])):
                take[s.full.start[i] + n] = t.start[j] + have.index(letter) if letter in have else ZERO
        s.put("fewer", t, take)

    def unseen(s, name):
        """The seed's own game in which the other's choices aren't shown: the same tree, so places are matched node by node"""
        assert "see=0" in name
        t, f = export(name, s.trees / "less.tree"), s.full
        assert all(np.array_equal(a, b) for a, b in ((t.kind, f.kind), (t.edges, f.edges), (t.child, f.child), (t.value, f.value), (t.chance, f.chance)))
        at = f.kind >= 2
        new = np.full(len(f.owner), -1)
        new[f.info[at]] = t.info[at]
        assert (new[f.info[at]] == t.info[at]).all()
        s.put("less", t, t.start[new[f.place]] + np.arange(f.slots) - f.start[f.place])

    def file(s, version):
        return s.trees / f"{version}.tree"

    def answer(s, version, rule):
        return s.folder / "answers" / safe(s.name) / f"{version}-{rule}.f64"

    def play(s, version, rule):
        """The version's exact answer, as a strategy for the full game"""
        return translated(s.full, s.take[version], np.fromfile(s.answer(version, rule)))

    def write_places(s):
        """The key to the answers' rows"""
        for v, t in s.version.items():
            rows = []
            for i in range(len(t.owner)):
                k = s.key[v][i]
                row = dict(place=i, first_row=t.start[i], rows=t.count[i], player=t.owner[i] + 1)
                if s.family == "signal":
                    row |= dict(moves=moves_of(k, t.count[i]), card=k[1], public="not shown" if k[2] is None else k[2], round1=k[3], round2=k[4])
                else:
                    row |= dict(type=k[1], levels=" ".join(map(str, k[2])), own=" ".join(map(str, k[3])), other="not shown" if k[4] is None else " ".join(map(str, k[4])))
                rows.append(row)
            C.table(s.folder / "places" / safe(s.name) / f"{v}.csv", rows)
        rows = [dict(row=j, place=s.full.place[j], **{v: s.take[v][j] for v in s.version if v != "full"}) for j in range(s.full.slots)]
        C.table(s.folder / "places" / safe(s.name) / "take.csv", rows)
