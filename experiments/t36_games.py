"""Topic 36: a poker game with one thing taken away, or with the numbers in its rules changed

    python experiments/t36_games.py list GAME...    the rules, whether the hands are independent, and how many removals there are
    python experiments/t36_games.py check [all]     the tests, about a minute; `all`: every removal of the exploring games, a few minutes

    base(game) -> Raw              the lab's tree, folded: the same game with fewer nodes
    removals(game)                 [dict(n, kind, what)]; n = 0 is `nothing`
    removed(game, n) -> Raw        the game without that, folded
    chosen(game, most, seed)       every removal of the rare kinds, and a draw from `history` and `action`
    rules(game, e, seed) -> Raw    ante, raise sizes and the transform's numbers, each times its own 1 + e u
    nudge(raw, k) -> Raw           copy k: every payoff times its own 1 + 1e-13 u

A Raw also has `range` (the ORIGINAL tree's payoff range, in every changed game), `ids` (each infoset's number in the lab's original tree),
`labels` (player, private rank, public ranks, betting per round) and `acts` (its actions: f fold, c check or call, r raise, m the mistake).
`save` writes a tree file; infosets are numbered again there, from 0 in order of appearance.

Every change is made on the lab's own exported tree, card by card, and the folding comes last. `walk` goes down that tree with the rules of
src/lab/games/poker.rs beside it and stops at any difference in turns, actions, infosets or payoffs, so a label is a checked fact.

Kinds of removal: `rank` (out of the deck), `deal` (one pair of private ranks), `board` (one rank as public card), `merge` (two ranks one
player can't tell apart), `raises` (all of one round), `round` (the last one with its public card: the showdown is on what is there before),
`transform`, `history` (an action after one public history, public card included, whatever the player holds), `action` (at one infoset),
`unused` (all actions the equilibrium leaves out, from t36_traits.unused). Chance is renormalised at every node, cards still being cards.
"""
import copy as copying
import ctypes
import functools
import itertools
import math
import os
import struct
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import t17_runs

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t36")
LAB, IDLE = t17_runs.LAB, 0x40
NODE = np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")])
NONE, ONCE = 0xFFFFFFFF, threading.Lock()
EXPLORE = ["leduc:ranks=4:cap=1+skew:1:2880", "signal:seed=1777+skew:2:8787"]
SPARE = ["leduc:cap=1+mistake:15:1:1876", "signal:seed=3066+noise:0.03:8102"]


def idle():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes, k.GetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32], [ctypes.c_void_p]
    k.SetPriorityClass(k.GetCurrentProcess(), IDLE)
    assert k.GetPriorityClass(k.GetCurrentProcess()) == IDLE


# ---------------------------------------------------------------- trees


class Raw:
    """A tree file's arrays (from research_topics_3/36-pilot-common.py); `save` writes them back"""

    def __init__(s, path):
        b = Path(path).read_bytes()
        assert b[:8] == b"CFRTREE1"
        name, n, e, m = struct.unpack("<4Q", b[8:40])
        at = 40 + name
        s.nd = np.frombuffer(b, NODE, n, at).copy()
        at += s.nd.nbytes
        s.ch = np.frombuffer(b, "<u4", e, at).copy()
        at += 4 * e
        s.pr = np.frombuffer(b, "<f8", e, at).copy()
        at += 8 * e
        s.who, s.ids = np.frombuffer(b, "u1", m, at).copy(), np.frombuffer(b, "<u8", m, at + m).copy()
        s.at = np.r_[0, np.cumsum(s.nd["e"].astype(np.int64))]
        v = s.nd["v"][s.nd["k"] == 0]
        s.range = float(v.max() - v.min())

    def save(s, path):
        with open(path, "wb") as f:
            f.write(b"CFRTREE1" + struct.pack("<4Q", 1, len(s.nd), len(s.ch), len(s.who)) + b"x")
            for a in (s.nd, s.ch, s.pr, s.who, s.ids):
                f.write(a.tobytes())
        return path

    def sequences(s):
        """Every infoset's actions, both players together (without the two empty sequences)"""
        return sum(map(len, s.acts))


class Node:
    """k: 0 end, 1 chance, 2 and 3 the players. `i` the infoset, `p` chance's probabilities, `v` the payoff. `names`: the actions' letters, or
    the ranks chance deals. `tag`: at an end (sign, chips), at a public card (ranks, board, chips, the lab's node number)"""
    __slots__ = ("k", "i", "kids", "p", "v", "names", "tag", "sig")

    def __init__(s, k, i=None, kids=(), p=None, v=0.0, names=(), tag=None):
        s.k, s.i, s.kids, s.p, s.v, s.names, s.tag, s.sig = k, i, kids, p, v, names, tag, None

    def but(s, **new):
        t = copying.copy(s)
        for a, b in new.items():
            setattr(t, a, b)
        return t


def temp(tail="tree"):
    (HOME / "trees").mkdir(parents=True, exist_ok=True)
    return HOME / "trees" / f"{os.getpid()}-{threading.get_ident()}.{tail}"


def export(game):
    p = temp("export")
    subprocess.run([LAB, "export", game, str(p)], check=True, capture_output=True, creationflags=IDLE)
    r = Raw(p)
    p.unlink()
    return r


def merge(sigs, parts):
    """One subtree for several that are the same to the players; parts: (weight, node)"""
    w, t = sum(a for a, _ in parts), parts[0][1]
    if t.k == 0 or len(parts) == 1:
        return t
    if t.k > 1:
        return t.but(kids=[merge(sigs, [(a, x.kids[j]) for a, x in parts]) for j in range(len(t.kids))])
    below = {y.sig: [] for y in t.kids}
    for a, x in parts:
        for q, y in zip(x.p, x.kids):
            below[y.sig].append((a * q, y))
    return t.but(p=[sum(a for a, _ in b) / w for b in below.values()], kids=[merge(sigs, b) for b in below.values()])


def fold(t):
    """Children of a chance node that are the same to the players become one; then a chance node with only ends below becomes their mean"""
    sigs = {}

    def same(t):
        kids = [same(x) for x in t.kids]
        key = (0, t.v) if t.k == 0 else (1, frozenset(x.sig for x in kids)) if t.k == 1 else (t.k, t.i, *(x.sig for x in kids))
        t = t.but(kids=kids, sig=sigs.setdefault(key, len(sigs)))
        if t.k == 1:
            groups = {}
            for q, x, name in zip(t.p, kids, t.names):
                groups.setdefault(x.sig, []).append((q, x, name))
            t.p, t.names = [sum(g[0] for g in b) for b in groups.values()], [b[0][2] for b in groups.values()]
            t.kids = [merge(sigs, [g[:2] for g in b]) for b in groups.values()]
        return t

    def mean(t):
        kids = [mean(x) for x in t.kids]
        if t.k == 1 and all(x.k == 0 for x in kids):
            return Node(0, v=math.fsum(q * x.v for q, x in zip(t.p, kids)))
        return t.but(kids=kids)
    return mean(same(t))


def flat(t, span, labels):
    """Nodes in preorder as arrays, infosets renumbered in order of appearance"""
    r = Raw.__new__(Raw)
    nd, below, pr, ids, stack = [], [], [], {}, [(t, None)]
    acts = []
    while stack:
        t, slot = stack.pop()
        if slot is not None:
            below[slot] = len(nd)
        if t.k > 1 and t.i not in ids:
            ids[t.i] = len(ids)
            acts.append("".join(t.names))
        nd.append((t.k, len(t.kids), ids[t.i] if t.k > 1 else NONE, t.v if t.k == 0 else 0.0))
        first = len(below)
        below += [0] * len(t.kids)
        pr += t.p if t.k == 1 else [0.0] * len(t.kids)
        stack += [(x, first + j) for j, x in reversed(list(enumerate(t.kids)))]
    r.nd, r.ch, r.pr, r.ids = np.array(nd, NODE), np.array(below, "<u4"), np.array(pr, "<f8"), np.array(list(ids), "<u8")
    r.at, r.range = np.r_[0, np.cumsum(r.nd["e"].astype(np.int64))], span
    r.labels, r.acts = [labels[i] for i in ids], acts
    r.who = np.array([x[0] for x in r.labels], "u1")
    return r


def nudge(raw, k):
    """Copy k (t21_half.copy's draw, over all nodes of this tree)"""
    r = copying.copy(raw)
    r.nd = raw.nd.copy()
    r.nd["v"] *= 1 + 1e-13 * np.random.default_rng(k).uniform(-1, 1, len(r.nd))
    return r


# ---------------------------------------------------------------- the rules, as in src/lab/games/poker.rs and tree.rs


def mix(words):
    h, m = 0x243F6A8885A308D3, (1 << 64) - 1
    for w in words:
        h = ((h ^ w) + 0x9E3779B97F4A7C15) & m
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & m
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & m
        h ^= h >> 31
    return h


def gaussian(words):
    h = mix(words)
    u, v = ((h >> 11) + 0.5) / 2 ** 53, (mix([h]) >> 11) / 2 ** 53
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def drawn(game):
    """The base game's rules, as a dict"""
    family, _, rest = game.split("+")[0].partition(":")
    given = dict(x.split("=") for x in rest.split(":") if x)
    if family == "signal":
        seed = int(given.pop("seed"))

        def draw(what, n): return mix([seed, what, 0x5167]) % n
        rounds = 1 + draw(3, 2)
        g = dict(ranks=2 + draw(1, 4), suits=1 + draw(2, 3), rounds=rounds, bets=[1 + draw(10 + r, 4) for r in range(rounds)], cap=1 + draw(4, 3), ante=1,
                 independent=draw(5, 4) == 0, table=mix([seed, 7]) if draw(6, 3) < 2 else None)
        if not g["independent"] and g["ranks"] * g["suits"] < 1 + rounds:
            g["suits"] += 1
    else:
        assert family == "leduc", game
        g = dict(ranks=3, suits=2, rounds=2, bets=[2, 4], cap=2, ante=1, independent=False, table=None)
    for key, x in given.items():
        assert key in g, f"{key}: hints and other keys aren't handled"
        g[key] = [int(b) for b in x.split("-")] if key == "bets" else x == "1" if key == "independent" else int(x)
    g["bets"] = [g["bets"][min(r, len(g["bets"]) - 1)] for r in range(g["rounds"])]
    return g


def transforms(game):
    """[(name, numbers)] in order"""
    return [(t.split(":")[0], [float(x) for x in t.split(":")[1:]]) for t in game.split("+")[1:]]


def strength(g, rank, board):
    if g["table"] is not None:
        return mix([g["table"], rank, *sorted(board)])
    return board.count(rank) * g["ranks"] + rank


def pays(tag, sizes):
    """An end's payoff from the chips: sign times (ante, raises of round 1, of round 2) at these sizes"""
    return float(tag[0] * sum(n * s for n, s in zip(tag[1], sizes)))


class Walked:
    """The lab's tree as Nodes, with every infoset's label: `root`, `labels` {infoset: label}, `g` the rules, `range`"""

    def __init__(s, game):
        raw = export(game)
        s.game, s.g, s.range, s.labels, s.raw = game, drawn(game), raw.range, {}, raw
        g, t = s.g, dict(transforms(game))
        assert set(t) <= {"skew", "noise", "mistake"}, game
        s.sizes = [g["ante"], *g["bets"]]
        deck, back = range(g["ranks"] * g["suits"]), {}
        rank = [c // g["suits"] for c in deck]
        start = (1,) + (0,) * g["rounds"]

        def end(x, sign, chips):
            assert raw.nd["k"][x] == 0
            v, tag = float(raw.nd["v"][x]), (sign, chips)
            by = t["noise"][0] * gaussian([int(t["noise"][1]), x]) if "noise" in t else 0.0
            assert v == pays(tag, s.sizes) + by or "noise" in t and abs(v - pays(tag, s.sizes) - by) < 1e-12, (game, x, v, tag)
            return Node(0, v=v, tag=tag)

        def go(x, cards, board, bets, chips, who):
            """bets: a string of f, c, r for each round begun; chips: both players' (ante, raises of each round)"""
            k, now = int(raw.nd["k"][x]), len(bets) - 1
            kids, p = raw.ch[raw.at[x]:raw.at[x + 1]].tolist(), raw.pr[raw.at[x]:raw.at[x + 1]].tolist()
            ranks = tuple(rank[c] for c in cards)
            if not cards or len(board) < now:                              # a deal, or the public card that opens round `now`
                out = ([(a, b) for a in deck for b in deck if g["independent"] or a != b] if not cards else
                       [c for c in deck if g["independent"] or c not in cards + board])
                assert k == 1 and len(kids) == len(out), (game, x)
                if not cards:
                    return Node(1, kids=[go(y, c, (), bets, chips, 0) for y, c in zip(kids, out)], p=p, names=[(rank[a], rank[b]) for a, b in out])
                return Node(1, kids=[go(y, cards, board + (c,), bets, chips, 0) for y, c in zip(kids, out)], p=p, names=[rank[c] for c in out],
                            tag=(ranks, tuple(rank[c] for c in board), chips[0], x))
            here, seen = bets[-1], tuple(rank[c] for c in board)
            if here.endswith("f"):
                return end(x, 1 if who == 0 else -1, chips[1 - who])       # the other player folded, and `who` would be next
            if here == "cc" or "r" in here and here.endswith("c"):
                if now == g["rounds"] - 1:
                    a, b = (strength(g, r, seen) for r in ranks)
                    return end(x, (a > b) - (a < b), chips[0])
                return go(x, cards, board, bets + ("",), chips, 0)
            names = ("f" if here.endswith("r") else "") + "c" + ("r" if here.count("r") < g["cap"] else "")
            label = (who, ranks[who], seen, bets)
            i = int(raw.nd["i"][x])
            assert k == 2 + who and s.labels.setdefault(i, label) == label and back.setdefault(label, i) == i, (game, x)
            if len(kids) > len(names):
                assert "mistake" in t and len(kids) == len(names) + 1 and raw.nd["v"][kids[-1]] == (2 * who - 1) * t["mistake"][0], (game, x)
            below = []
            for a, y in zip(names, kids):
                top, mine = max(chips, key=lambda n: n[1:][::-1]), list(chips)
                if a != "f":
                    mine[who] = tuple(n + (a == "r" and j == now + 1) for j, n in enumerate(top))
                below.append(go(y, cards, board, bets[:-1] + (here + a,), tuple(mine), 1 - who))
            if len(kids) > len(names):
                below.append(Node(0, v=float(raw.nd["v"][kids[-1]]), tag=("lost", 2 * who - 1)))
                names += "m"
            return Node(k, i, below, names=names)
        s.root = go(0, (), (), ("",), (start, start), 0)
        assert len(s.labels) == len(raw.who) == len(set(s.labels.values()))


walked = functools.lru_cache(maxsize=8)(Walked)


@functools.lru_cache(maxsize=16)
def base(game):
    w = walked(game)
    return flat(fold(w.root), w.range, w.labels)


# ---------------------------------------------------------------- one thing less


def cut(t, drop):
    """The tree without the edges for which drop(node, name) holds; chance's other outcomes keep their proportions"""
    if t.k == 0:
        return t
    keep = [j for j, name in enumerate(t.names) if not drop(t, name)]
    assert keep, "nothing left at a node"
    names = "".join(t.names[j] for j in keep) if t.k > 1 else [t.names[j] for j in keep]
    p = t.p
    if t.k == 1 and len(keep) < len(p):
        total = math.fsum(p[j] for j in keep)
        p = [p[j] / total for j in keep]
    return t.but(kids=[cut(t.kids[j], drop) for j in keep], p=p, names=names)


def join(t, to):
    """Infosets renamed by `to`. Two that become one must have the same actions; a mistake only one of them has goes"""
    if t.k == 0:
        return t
    keep = [j for j, name in enumerate(t.names) if t.k == 1 or name != "m" or to[t.i][1]]
    t = t.but(kids=[join(t.kids[j], to) for j in keep], names=t.names if t.k == 1 else "".join(t.names[j] for j in keep))
    return t if t.k == 1 else t.but(i=to[t.i][0])


def shorter(w, t):
    """Without the last public card and the betting after it: the showdown is on the cards there are"""
    if t.k == 1 and t.tag and len(t.tag[1]) == w.g["rounds"] - 2:
        ranks, board, chips, x = t.tag
        a, b = (strength(w.g, r, board) for r in ranks)
        tag, noise = ((a > b) - (a < b), chips), dict(transforms(w.game)).get("noise")
        return Node(0, v=pays(tag, w.sizes) + (noise[0] * gaussian([int(noise[1]), x]) if noise else 0.0), tag=tag)
    return t.but(kids=[shorter(w, x) for x in t.kids])


def names_of(w):
    """{infoset: its actions}"""
    out, stack = {}, [w.root]
    while stack:
        t = stack.pop()
        stack += t.kids
        if t.k > 1:
            out[t.i] = t.names
    return out


def spoken(label, rank=True):
    p, r, board, bets = label
    return f"P{p + 1}" + (f" with {r}" if rank else "") + (f", board {'-'.join(map(str, board))}" if board else "") + f", after {'/'.join(b or '-' for b in bets)}"


def traits():
    """t36_traits.unused, or None while it isn't there"""
    try:
        from t36_traits import unused
        return unused
    except ImportError as e:
        print(f"`unused` left out: {e}", file=sys.stderr)


@functools.lru_cache(maxsize=8)
def unused_of(game):
    """{(infoset of the lab's tree, letter)}. Slow the first time: the traits' code runs UCF"""
    b, p = base(game), temp("unused")
    b.save(p)
    out = defaultdict(set)
    for i, a in traits()(p, span=b.range):
        out[int(i)].add(b.acts[int(i)][int(a)])
    p.unlink()
    # an infoset with no used action isn't reached by its player: it goes with the action above it
    return {(int(b.ids[i]), a) for i, names in out.items() if len(names) < len(b.acts[i]) for a in names}


@functools.lru_cache(maxsize=8)
def plans(game):
    """[(kind, what, a function that makes the changed Nodes)], `nothing` first, `unused` last, so a number never changes its meaning"""
    w = walked(game)
    g, L, acts, out = w.g, w.labels, names_of(w), [("nothing", "nothing", lambda: w.root)]

    def add(kind, what, drop): out.append((kind, what, lambda: cut(w.root, drop)))
    ranks = range(g["ranks"])
    for r in ranks:
        add("rank", f"rank {r}", lambda t, c, r=r: t.k == 1 and (r in c if t.tag is None else r == c))
    for d in sorted(set(w.root.names)):
        add("deal", f"P1 has {d[0]} and P2 {d[1]}", lambda t, c, d=d: t.k == 1 and t.tag is None and c == d)
    for r in ranks if g["rounds"] > 1 else ():
        add("board", f"rank {r} as public card", lambda t, c, r=r: t.k == 1 and t.tag is not None and c == r)
    for p in (0, 1):
        for a, b in itertools.combinations(ranks, 2):
            def glue(p=p, a=a, b=b):
                first, both, to = {}, {}, {}
                for i, x in L.items():
                    key = (x[0], a if x[0] == p and x[1] == b else x[1], *x[2:])
                    to[i] = first.setdefault(key, i)
                    both[to[i]] = both.get(to[i], True) and "m" in acts[i]
                return join(w.root, {i: (j, both[j]) for i, j in to.items()})
            out.append(("merge", f"P{p + 1} can't tell {a} from {b}", glue))
    for r in range(g["rounds"]) if g["cap"] else ():
        add("raises", f"raises of round {r + 1}", lambda t, c, r=r: t.k > 1 and c == "r" and len(L[t.i][3]) == r + 1)
    if g["rounds"] > 1:
        out.append(("round", f"round {g['rounds']}", lambda: shorter(w, w.root)))
    parts = game.split("+")
    for j in range(1, len(parts)):
        out.append(("transform", parts[j], lambda j=j: walked("+".join(parts[:j] + parts[j + 1:])).root))
    spots = {}
    for i in sorted(L):
        for a in acts[i]:
            spots.setdefault(((L[i][0], None, *L[i][2:]), a), set()).add(i)
    for (x, a), at in spots.items():
        if all(len(acts[i]) > 1 for i in at) and len({L[i][1] for i in at}) > 1:
            add("history", f"{a} of {spoken(x, False)}", lambda t, c, a=a, at=at: t.k > 1 and c == a and t.i in at)
    for i in sorted(L):
        for a in acts[i] if len(acts[i]) > 1 else ():
            add("action", f"{a} of {spoken(L[i])}", lambda t, c, a=a, i=i: t.k > 1 and c == a and t.i == i)
    if traits():
        def spare():
            with ONCE:
                gone = unused_of(game)
            return cut(w.root, lambda t, c: t.k > 1 and (t.i, c) in gone)
        out.append(("unused", "all unused actions", spare))
    return out


def removals(game):
    return [dict(n=n, kind=kind, what=what) for n, (kind, what, _) in enumerate(plans(game))]


def removed(game, n):
    w = walked(game)
    return flat(fold(plans(game)[n][2]()), w.range, w.labels)


def chosen(game, most=80, seed=36):
    """Without `nothing`. The draw is the start of one random order, so it hardly changes when `unused` comes in"""
    all_ = removals(game)[1:]
    rare, common = [r for r in all_ if r["kind"] not in ("history", "action")], [r for r in all_ if r["kind"] in ("history", "action")]
    order = np.random.default_rng(seed).permutation(len(common))[:max(0, most - len(rare))]
    return rare + [common[j] for j in sorted(order)]


# ---------------------------------------------------------------- other numbers in the rules


def rules(game, e, seed):
    """u is drawn in this order: ante, each round's raise, skew (a number for each outcome, per kind of chance node), mistake, noise"""
    w, rng = walked(game), np.random.default_rng(seed)
    t = dict(transforms(game))
    sizes = [s * (1 + e * rng.uniform(-1, 1)) for s in w.sizes]
    kinds, stack = set(), [w.root]
    while stack and "skew" in t:
        x = stack.pop()
        stack += x.kids
        if x.k == 1:
            kinds.add(len(x.kids))
    weight = {n: 1 + e * rng.uniform(-1, 1, n) for n in sorted(kinds, reverse=True)}      # the deal first
    loss, noise = 1 + e * rng.uniform(-1, 1), e * rng.uniform(-1, 1)

    def go(x):
        if x.k == 0:
            if x.tag[0] == "lost":
                return x.but(v=x.v * loss)
            old = pays(x.tag, w.sizes)
            return x.but(v=x.v + (pays(x.tag, sizes) - old) + ((x.v - old) * noise if "noise" in t else 0.0))
        kids = [go(y) for y in x.kids]
        if x.k == 1 and "skew" in t:
            p = [q * f for q, f in zip(x.p, weight[len(x.p)])]
            return x.but(kids=kids, p=[q / math.fsum(p) for q in p] if e else x.p)
        return x.but(kids=kids)
    return flat(fold(go(w.root)), w.range, w.labels)


# ---------------------------------------------------------------- tests


def hands(game):
    """P(ranks of P1, ranks of P2) and how far it is from independent: the largest |P - product of the shares|"""
    w = walked(game)
    P = np.zeros((w.g["ranks"],) * 2)
    for q, d in zip(w.root.p, w.root.names):
        P[d] += q
    return P, float(np.abs(P - np.outer(P.sum(1), P.sum(0))).max())


def matrix(raw):
    """{(sequence of P1, sequence of P2): chance times payoff}, read by t22_solve from the file; a sequence is (label, letter), or None"""
    import t22_solve
    p = raw.save(temp("matrix"))
    m = t22_solve.Game("t36", p)
    p.unlink()
    names = []
    for sd in m.side:
        names.append([None] + [(raw.labels[i], a) for i in sd.ids for a in raw.acts[i]])
        assert len(names[-1]) == sd.n
    a = m.A.tocoo()
    return {(names[0][i], names[1][j]): v for i, j, v in zip(a.row, a.col, a.data)}, m


def apart(a, b):
    """The largest difference of two matrices; inf if they don't have the same pairs of sequences"""
    return max((abs(v - b[k]) for k, v in a.items()), default=0.0) if a.keys() == b.keys() else math.inf


def joint(w, drop):
    """{(ranks, board or None): probability}, from the lab's chance numbers without going through `cut`: drop(cards dealt, rank or None)"""
    out = Counter()
    total = math.fsum(q for q, d in zip(w.root.p, w.root.names) if not drop(d, None))
    for q, d, t in zip(w.root.p, w.root.names, w.root.kids):
        if drop(d, None):
            continue
        out[d, ()] += q / total
        while t.k > 1:
            t = t.kids["".join(t.names).index("c")]                       # check, check: to the public card
        if t.k == 1:
            free = math.fsum(z for z, c in zip(t.p, t.names) if not drop(d, c))
            for z, c in zip(t.p, t.names):
                if not drop(d, c):
                    out[d, (c,)] += q / total * z / free
    return out


def expected(game, kind, what, was):
    """The changed game's matrix, made from the unchanged one `was` without the changed tree; None where there is another game to compare with"""
    w, word = walked(game), what.split()
    if kind in ("rank", "deal", "board"):
        r = int(word[1]) if kind != "deal" else None
        drop = {"rank": lambda d, c: r in d or r == c, "deal": lambda d, c: d == (int(word[2]), int(word[-1])), "board": lambda d, c: c == r}[kind]
        old, new = joint(w, lambda d, c: False), joint(w, drop)
        out = {}
        for (x, y), v in was.items():
            hand = [s and s[0][1] for s in (x, y)]                         # None: this player hasn't acted, any hand
            card = max((s[0][2] for s in (x, y) if s), key=len)
            a, b = (sum(q for (d, c), q in z.items() if c == card and all(h in (None, k) for h, k in zip(hand, d))) for z in (new, old))
            if a:
                out[x, y] = v * a / b
        return out
    if kind == "merge":
        return glued(what, was)
    return None


def glued(what, m):
    """The matrix with one player's two ranks written as the first, and the pairs that become one added up"""
    word = what.split()
    p, a, b = int(word[0][1]) - 1, int(word[3]), int(word[5])
    sums = defaultdict(float)
    for pair, v in m.items():
        pair = list(pair)
        if pair[p] and pair[p][0][1] == b:
            pair[p] = ((p, a, *pair[p][0][2:]), pair[p][1])
        sums[tuple(pair)] += v
    return sums


def value(raw):
    import t22_solve
    _, m = matrix(raw)
    plans_, _, rows = t22_solve.loop(m, t22_solve.full_set(m))
    assert rows[-1]["nc"] < 1e-11, rows[-1]["nc"]
    return float(plans_[0] @ (m.A @ plans_[1]))


def check(every=False):
    """`chosen` removals of all four games; every one of the exploring games with `every`"""
    trees, wrong = [], 0

    def say(ok, text):
        nonlocal wrong
        wrong += not ok
        print(("ok     " if ok else "WRONG  ") + text, flush=True)

    for game in EXPLORE + SPARE:
        w, b = walked(game), base(game)
        full = flat(w.root, w.range, w.labels)
        say(all(np.array_equal(getattr(full, a), getattr(w.raw, a)) for a in ("ch", "pr", "who")) and np.array_equal(full.nd, w.raw.nd),
            f"{game}: walking down the tree with the rules gives the lab's arrays back, bit for bit; {len(w.labels)} infosets, a label each")
        was, m = matrix(full)
        now, _ = matrix(b)
        say(apart(was, now) < 1e-13 * w.range, f"  folded {len(full.nd)} -> {len(b.nd)} nodes ({len(full.nd) / len(b.nd):.2f}x), payoff matrices differ by {apart(was, now):.1e}")
        t = rules(game, 0, 1)
        say(np.array_equal(t.nd, b.nd) and np.array_equal(t.pr, b.pr), "  rules changed by 0% are the game itself, bit for bit")
        big, small = rules(game, 0.05, 3), rules(game, 0.01, 3)
        say(big.acts == b.acts and big.nd.shape == b.nd.shape == small.nd.shape and not np.array_equal(big.nd["v"], small.nd["v"]), "  rules changed by 1% and 5%: same infosets and folding, other payoffs")
        trees += [b, big, small, nudge(b, 1)]
        worst, off, count, short = 0.0, [], Counter(), 0
        todo = removals(game)[1:] if every and game in EXPLORE else chosen(game)
        todo = [r for r in todo if game in EXPLORE or r["kind"] != "unused"]
        for r in todo:
            c = removed(game, r["n"])
            trees.append(c)
            have, _ = matrix(c)
            letters = Counter(a for x in c.acts for a in x)
            want = expected(game, r["kind"], r["what"], now)
            if r["kind"] in ("action", "history", "raises", "unused"):        # what is left of the matrix when the sequences go
                gone = {(w.labels[i], a) for i, a in dropped(game, r)}
                want = {k: v for k, v in now.items() if not any(under(x, gone) for x in k if x)}
            elif want is None and r["kind"] == "transform":
                want, _ = matrix(flat(walked("+".join(x for x in game.split("+") if x != r["what"])).root, w.range, w.labels))
            elif want is None:                                               # the last round: the lab's game with one round fewer
                if "noise" in game or "mistake" in game:
                    continue
                name, _, tail = game.partition("+")
                want, _ = matrix(base(f"{name}:rounds={w.g['rounds'] - 1}+{tail}"))
            if r["kind"] == "merge":
                have = glued(r["what"], have)
            if r["kind"] == "merge" and "mistake" in game and any("m" not in a for a in b.acts):
                want = have                                                  # the mistake that goes changes more than the sum
            far, seqs = apart(want, have), len({x for k in want for x in above(k)})
            worst = max(worst, far)
            count[r["kind"]] += 1
            short += seqs != sum(letters.values())
            if far > 1e-13 * w.range or seqs != sum(letters.values()):
                off.append((r, far, seqs, sum(letters.values())))
        say(not off, f"  {len(todo)} removals {dict(count)}: matrix as computed without the changed tree, off by {worst:.1e} at most; number of sequences as expected in all but {short} {off[:2]}")
    # games the generator can build itself
    top = EXPLORE[0].split("+")[0], EXPLORE[1].split("+")[0]
    pairs = []
    for name in (*top, "leduc:cap=1", "leduc:", "signal:seed=3066"):
        g = drawn(name)
        find = {(r["kind"], r["what"]): r["n"] for r in removals(name)}
        pairs.append((f"{name} without its top rank", removed(name, find["rank", f"rank {g['ranks'] - 1}"]), f"{name.replace(':ranks=4', '')}:ranks={g['ranks'] - 1}".replace("::", ":")))
        pairs.append((f"{name} without round 2", removed(name, find["round", "round 2"]), f"{name}:rounds=1".replace("::", ":")))
        w = walked(name)
        bare = flat(fold(cut(w.root, lambda t, c: t.k > 1 and c == "r")), w.range, w.labels)
        pairs.append((f"{name} without raises in either round", bare, (name.replace(":cap=1", "") + ":cap=0").replace("::", ":")))
    for what, mine, name in pairs:
        ref = base(name)
        far, a, b = apart(matrix(mine)[0], matrix(ref)[0]), value(mine), value(ref)
        say(far < 1e-12 and abs(a - b) < 1e-11, f"{what} = {name}: matrices differ by {far:.1e}, values {a:.12f} and {b:.12f}")
        trees.append(mine)
    # the lab's own checks: preorder, actions, chance sums, perfect recall
    d = temp("d")
    d.mkdir(exist_ok=True)
    files = [str(t.save(d / f"{j}.tree")) for j, t in enumerate(trees)]
    bad = 0
    for j in range(0, len(files), 50):
        p = subprocess.run([LAB, "info", *(f"file:{f}" for f in files[j:j + 50])], capture_output=True, text=True, creationflags=IDLE)
        bad += p.returncode != 0
        if p.returncode:
            print(p.stderr[:300])
    for f in files:
        os.unlink(f)
    d.rmdir()
    say(bad == 0, f"the lab's binary reads all {len(files)} changed trees (preorder, equal actions in an infoset, chance sums, perfect recall)")
    say(all(abs(t.pr[t.at[x]:t.at[x + 1]].sum() - 1) < 1e-14 for t in trees for x in np.flatnonzero(t.nd["k"] == 1)), "chance sums to 1 within 1e-14 at every node of them")
    print("all right" if not wrong else f"{wrong} WRONG")
    return wrong


def dropped(game, r):
    """{(infoset, letter)} a removal of actions takes out, from its description alone"""
    w, acts = walked(game), names_of(walked(game))
    if r["kind"] == "unused":
        return unused_of(game)
    if r["kind"] == "raises":
        return {(i, "r") for i, x in w.labels.items() if "r" in acts[i] and len(x[3]) == int(r["what"].split()[-1])}
    a, text = r["what"].split(" of ", 1)
    return {(i, a) for i, x in w.labels.items() if spoken(x, r["kind"] == "action") == text and a in acts[i]}


def before(seq):
    """The same player's sequence before this one, read from the label (mistakes end the game, so they never come before)"""
    (p, r, board, bets), _ = seq
    for j in range(len(bets) - 1, -1, -1):
        mine = [k for k in range(len(bets[j]) - 1, -1, -1) if k % 2 == p]
        if mine:
            return (p, r, board[:j], bets[:j] + (bets[j][:mine[0]],)), bets[j][mine[0]]
    return None


def line(seq):
    while seq:
        yield seq
        seq = before(seq)


def under(seq, gone): return any(x in gone for x in line(seq))


def above(pair): return [x for seq in pair for x in line(seq)]


def show(game):
    g, (P, far) = drawn(game), hands(game)
    print(f"\n{game}\n  {g}")
    print(f"  nodes {len(walked(game).raw.nd)}, folded {len(base(game).nd)}; infosets {len(base(game).who)}, sequences {base(game).sequences()}, range {base(game).range:g}")
    print(f"  P(rank of P1, rank of P2), largest distance from independent {far:.4f} (without the transforms {hands(game.split('+')[0])[1]:.4f})")
    print("   ", str(P.round(4)).replace("\n", "\n    "))
    print(f"  removals: {dict(Counter(r['kind'] for r in removals(game)[1:]))}")
    print(f"  chosen:   {dict(Counter(r['kind'] for r in chosen(game)))}")


if __name__ == "__main__":
    idle()
    if sys.argv[1:] in (["check"], ["check", "all"]):
        sys.exit(check(len(sys.argv) > 2))
    elif len(sys.argv) > 2 and sys.argv[1] == "list":
        for name in sys.argv[2:]:
            show(name)
    else:
        sys.exit(__doc__)
