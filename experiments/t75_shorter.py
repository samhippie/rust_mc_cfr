"""Topic 75, third step, "Shorter": a duel of four stages solved in two halves of two                     (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan: research_topics_10/75-which-cut-keeps-the-answer.md in claude-scratch; the wording below is the analysis session's of 2026-12-26, before any run.

    python experiments/t75_shorter.py test         on used duels -> HOME/TESTED-shorter if all of it holds
    python experiments/t75_shorter.py run          topic 75's ten duels -> HOME/answers, HOME/translated, results/t75-shorter.csv, the verdict
    python experiments/t75_shorter.py verdict      the lines once more from the table

SECOND HALF. Stages 3 and 4, one game for each level that can stand after stage 2: the types are dealt anew with the deal's own chances, and nothing of stages 1 and 2 is known but the level.
FIRST HALF. Stages 1 and 2. Each end pays what the second half brings this pair of types from this level if both play its solved answer (of the same rule).
IN THE FULL GAME (`pasted`): the first half's play in stages 1 and 2. In stages 3 and 4 the second half's play for the level that stood after stage 2, by the own type and what was seen since; what was before is ignored.
WELL DEFINED? The chances of a move of the level hang on the two choices, the two types and the level, the payoff on the last level alone (src/lab/games/duel.rs). So what follows stage 2 is the same whatever led there. The
code doesn't take that for granted: every subtree of the full game that starts with the same types at the same level is compared with the one that is solved, and the program stops if one differs.
EXACT: as in t75_runs.py, UC and half prediction until 1e-9, 20,000 iterations at most. Here 1e-9 of the FULL game's payoff range for both halves, as their own ranges can be small.
COLUMNS of t75-shorter.csv. error, even_error: whole errors in the full game, in its payoffs. reached: 1 if the first half and every second half got to 1e-9. moved_first, moved_second: t75-cuts.csv's `moved` (against UC's
answer of the full game), over the places of stages 1 and 2, and of 3 and 4. error_first_fixed: the error left when stages 1 and 2 are played as in the full game's exact answer; error_second_fixed: the same for stages 3 and 4.
Of that exact answer some full games have only 1e-7 (t75_runs.py). And where its own first half never leads, its second half can be anything.
SEEN AFTER THE RUN: four of the ten duels have a single type (71548, 91510, 45098, 57623). There is nothing to learn in them, so their error is 0 by construction, as in the tests. `verdict` gives the other six beside; no line was
set for them beforehand.
"""

import json
import math
import re
import statistics
import sys

sys.dont_write_bytecode = True
import t75_core as K
import t75_runs as R
from t75_core import C

import numpy as np
import pandas as pd

TABLE = C.RESULTS / "t75-shorter.csv"
SMALL = "actions=2:types=2:levels=5:see=1:draw=0:stay=0.2:spread=1:edge=0.5"      # topic 44's rules, which its duels 44001 to 44020 have been used with
USED = [f"duel:seed=44002:stages=2:{SMALL}", f"duel:seed=44004:stages=4:{SMALL}", f"duel:seed=44010:stages=4:{SMALL}", f"duel:seed=44007:stages=4:{SMALL}"]
OPEN = [f"duel:seed={s}:stages=4:{SMALL.replace('types=2', 'types=1')}" for s in (44002, 44004, 44010, 44001, 44003, 44005, 44007, 44009)]


class Halves:
    def __init__(s, name, folder=None):
        s.name, s.folder = name, folder or C.HOME
        s.stages = int(re.search(r"stages=(\d+)", name)[1])
        assert s.stages % 2 == 0 and "see=0" not in name
        s.half = s.stages // 2
        t = s.full = K.export(name, s.at("trees") / "full.tree")
        s.keys = K.places(name, t)
        s.late = np.array([len(k[2]) >= s.half for k in s.keys])            # places of the second half
        size = np.ones(len(t.kind), int)
        for e in reversed(t.steps):
            np.add.at(size, t.up[e], size[t.child[e]])
        s.end = np.arange(len(t.kind)) + size                               # a node's subtree: from it up to here, as the nodes are in preorder
        assert (t.child == np.where(t.nth == 0, t.up + 1, s.end[np.roll(t.child, 1)])).all()
        s.top = np.array([n for n in np.flatnonzero(t.kind == 2) if len(s.keys[t.info[n]][2]) == s.half])      # where stage 3 begins
        s.level = [s.keys[t.info[n]][2][-1] for n in s.top]
        s.types = [(s.keys[t.info[n]][1], s.keys[t.info[n + 1]][1]) for n in s.top]      # player 2's first place is the node after player 1's
        assert t.kind[0] == 1 and (t.kind[s.top + 1] == 3).all()
        s.deal = {}
        for e in range(t.edges[0]):
            n = t.child[e]
            s.deal[s.keys[t.info[n]][1], s.keys[t.info[n + 1]][1]] = t.chance[e]
        assert len(s.deal) == t.edges[0] and abs(sum(s.deal.values()) - 1) < 1e-12
        s.span = t.range()
        s.second = {z: s.build_second(z) for z in sorted(set(s.level))}
        s.source = np.full(t.slots, -1)                                     # for each slot of the full game its slot in the first half, or in the second half of its level
        s.where = np.full(t.slots, -1)                                      # that level; -1: first half
        ids = {z: {k: i for i, k in enumerate(keys)} for z, (_, keys) in s.second.items()}
        for i in np.flatnonzero(s.late):
            k = s.keys[i]
            z = k[2][s.half - 1]
            j, small = ids[z][s.since(k)], s.second[z][0]
            assert small.count[j] == t.count[i]
            own = np.arange(t.count[i])
            s.source[t.start[i] + own], s.where[t.start[i] + own] = small.start[j] + own, z

    def at(s, what):
        return s.folder / what / K.safe(s.name)

    def since(s, key):
        """What a place knows of what was seen since the second half began"""
        return (key[0], key[1], key[2][s.half:], key[3][s.half:], key[4][s.half:])

    def slices(s, n):
        """What is below a node, with nodes counted from it"""
        t, m = s.full, s.end[n]
        e = slice(t.first[n], t.first[m - 1] + t.edges[m - 1])
        return t.kind[n:m], t.edges[n:m], t.value[n:m], t.child[e] - n, t.chance[e]

    def build_second(s, z):
        """The second half from level z -> (tree, what its places know)"""
        t, one = s.full, {}
        for n, level, types in zip(s.top, s.level, s.types):
            if level == z:
                a = s.slices(n)
                b = one.setdefault(types, (n, a))[1]
                if not all(np.array_equal(x, y) for x, y in zip(a, b)):
                    sys.exit(f"STOP: {s.name}: what follows level {z} with types {types} isn't the same everywhere, so the halves aren't defined")
        if set(one) != set(s.deal):
            sys.exit(f"STOP: {s.name}: level {z} can't be reached with every pair of types, so 'types as dealt' isn't defined")
        kind, edges, value, child, chance, info, ids, offset, roots = [[1]], [[len(one)]], [[0.0]], [], [], [[0]], {}, 1, []
        for types in s.deal:
            n, (k, e, v, c, p) = one[types]
            own = [ids.setdefault(s.since(s.keys[i]), len(ids)) if q >= 2 else 0 for i, q in zip(t.info[n:s.end[n]], k)]
            kind.append(k)
            edges.append(e)
            value.append(v)
            child.append(c + offset)
            chance.append(p)
            info.append(own)
            roots.append(offset)
            offset += len(k)
        tree = K.Tree(np.concatenate(kind), np.concatenate(edges), np.concatenate(info), np.concatenate(value), np.concatenate([roots, *child]), np.concatenate([list(s.deal.values()), *chance]), [k[0] for k in ids])
        tree.recall()
        return tree, list(ids)

    def build_first(s, pays):
        """Stages 1 and 2 with `pays[level][types]` at the ends -> (tree, the full game's places in its order)"""
        t = s.full
        stay = np.ones(len(t.kind), bool)
        for n in s.top:
            stay[n + 1:s.end[n]] = False
        kind, value = t.kind.copy(), t.value.copy()
        kind[s.top] = 0
        value[s.top] = [pays[z][types] for z, types in zip(s.level, s.types)]
        node = np.cumsum(stay) - 1
        edge = stay[t.up] & (kind[t.up] != 0)
        own = np.flatnonzero(~s.late)                                       # the full game's places are numbered as they are first met, so these are in order
        new = np.full(len(t.owner), -1)
        new[own] = np.arange(len(own))
        edges = np.where(kind == 0, 0, t.edges)[stay]
        info = np.where(kind[stay] >= 2, new[np.where(kind >= 2, t.info, 0)[stay]], 0)
        tree = K.Tree(kind[stay], edges, info, value[stay], node[t.child[edge]], t.chance[edge], t.owner[own])
        tree.recall()
        assert (tree.count == t.count[own]).all()
        return tree, own

    def solve(s, version, tree, rule):
        """-> the answer, its row"""
        out = s.at("answers") / f"{version}-{rule}.f64"
        if not out.with_suffix(".json").exists():
            path, own = s.at("trees") / f"{version}.tree", tree.range()
            out.parent.mkdir(parents=True, exist_ok=True)
            tree.save(path, version)
            if own <= 1e-12 * s.span:                                       # every end pays the same
                tree.even().astype("<f8").tofile(out)
                row = dict(iterations=0, checks=0, nash_conv=tree.error(tree.even()), which="even", value=tree.score(tree.even())[2], range=own, reached=1, seconds=0)
            else:
                C.write(C.HOME / "list.txt", "\t".join((path.as_posix(), K.RULES[rule], str(K.LIMIT), repr(float(K.STOP * s.span / own)), out.as_posix())) + "\n")
                row = {k: v for k, v in K.rows_text(C.program("solve", C.HOME / "list.txt", exe=K.SOLVER))[0].items() if k != "out"}
            C.write(out.with_suffix(".json"), json.dumps(row))
        return np.fromfile(out), json.loads(out.with_suffix(".json").read_text())

    def pays(s, z, x):
        """{types: what the second half from level z brings player 1 if both play x}"""
        t = s.second[z][0]
        v = worth(t, x)
        return {types: v[t.child[e]] for e, types in enumerate(s.deal)}

    def answer(s, rule):
        """-> the pasted strategy, whether all got to 1e-9, the largest error of a second half, the first half's error, the first tree, its answer"""
        second = {z: s.solve(f"second-{z}", t, rule) for z, (t, _) in s.second.items()}
        first, own = s.build_first({z: s.pays(z, x) for z, (x, _) in second.items()})
        y, row = s.solve(f"first-of-{rule}", first, rule)
        t = s.full
        out = np.empty(t.slots)
        for j, i in enumerate(own):
            out[t.start[i]:t.start[i] + t.count[i]] = y[first.start[j]:first.start[j] + first.count[j]]
        for z, (x, _) in second.items():
            here = s.where == z
            out[here] = x[s.source[here]]
        assert np.abs(np.bincount(t.place, out) - 1).max() < 1e-12
        rows = [row, *(r for _, r in second.values())]
        return out, int(all(int(r["reached"]) for r in rows)), max(float(r["nash_conv"]) for r in rows[1:]), float(row["nash_conv"]), first, y


def worth(t, x):
    """What each node brings player 1 when both play x"""
    v = np.where(t.kind == 0, t.value, 0.0)
    for e in reversed(t.steps):
        j = t.slot[e]
        np.add.at(v, t.up[e], np.where(j >= 0, x[j], t.chance[e]) * v[t.child[e]])
    return v


def moved(h, x, y):
    """How far x is from y, for the first and the second half's places (t75_runs.moved)"""
    t = h.full
    apart, n = np.bincount(t.place, np.abs(x - y)) / 2, t.visits(x) + t.visits(y)
    return [float((apart * n)[m].sum() / n[m].sum()) for m in (~h.late, h.late)]


# ---------------------------------------------------------------- runs


def do(name):
    """The two rows of one duel"""
    h = Halves(name)
    t, rows = h.full, []
    exact, early = np.fromfile(h.at("answers") / "full-UC.f64"), ~h.late[t.place]
    h.at("translated").mkdir(parents=True, exist_ok=True)
    for rule in K.RULES:
        x, reached, low, top, _, _ = h.answer(rule)
        one, two = moved(h, x, exact)
        first_fixed, second_fixed = np.where(early, exact, x), np.where(early, x, exact)
        for what, q in (("", x), ("-first-fixed", first_fixed), ("-second-fixed", second_fixed)):
            q.astype("<f8").tofile(h.at("translated") / f"shorter-{rule}{what}.f64")
        rows.append(dict(game=name, rule=rule, error=t.error(x), even_error=t.error(t.even()), reached=reached, moved_first=one, moved_second=two, error_first_fixed=t.error(first_fixed), error_second_fixed=t.error(second_fixed)))
        print(f"  {name} {rule}: second halves from levels {sorted(h.second)}, largest own error {low:.0e}, first half's {top:.0e}, reached {reached}", flush=True)
    C.write(h.at("answers") / "shorter.json", json.dumps(rows))


def run():
    d = R.chosen()
    d = d[d.family == "duel"].sort_values("nodes")
    f = lambda n: C.HOME / "answers" / K.safe(n) / "shorter.json"            # noqa: E731
    C.turns([n for n in d.game if not f(n).exists()], do, 60)
    rows = [r for n in R.chosen().game if n.startswith("duel") for r in json.loads(f(n).read_text())]
    old = pd.read_csv(R.GAMES)
    old = old[old.family == "duel"].set_index("game").even_error
    assert all(abs(r["even_error"] - old[r["game"]]) < 1e-12 for r in rows)
    C.table(TABLE, rows)
    with C.lock(20):
        check(rows)
    verdict()


def check(rows, folder=None):
    """The table's errors against the lab's own Evaluator"""
    pairs, want = [], []
    for r in rows:
        for what, k in (("", "error"), ("-first-fixed", "error_first_fixed"), ("-second-fixed", "error_second_fixed")):
            pairs.append(((folder or C.HOME) / "trees" / K.safe(r["game"]) / "full.tree", (folder or C.HOME) / "translated" / K.safe(r["game"]) / f"shorter-{r['rule']}{what}.f64"))
            want.append(r[k])
    C.write(C.HOME / "score.txt", "".join(f"{a.as_posix()}\t{b.as_posix()}\n" for a, b in pairs))
    got = [float(x["nash_conv"]) for x in K.rows_text(C.program("score", C.HOME / "score.txt", exe=K.SOLVER))]
    print(f"{len(want)} errors, largest difference to the lab's Evaluator {max(abs(a - b) for a, b in zip(got, want, strict=True)):.1e}")


def verdict():
    d = pd.read_csv(TABLE)
    d["share"] = d.error / d.even_error
    d["first"], d["second"] = d.error_first_fixed / d.even_error, d.error_second_fixed / d.even_error
    words, sides = {"low": "keeps the answer", "high": "loses it", "between": "between the lines, sizes only"}, []
    u, h = (d[d.rule == r].set_index("game") for r in ("UC", "half"))
    for what, x in (("UC", u[u.reached == 1]), ("half", h[h.reached == 1]), ("UC, all", u), ("half, all", h)):
        if len(x):
            m = statistics.median(x.share)
            sides.append(R.side(m, R.KEEPS, R.LOSES))
            print(f"{what}: {len(x)} games, median {m:.3f}, {R.band(x.share)} ({x.share.min():.3f} to {x.share.max():.3f}): {sides[-1]}")
        else:
            print(f"{what}: no game")
    print("Shorter, duels:", words[sides[0]] if len(set(sides)) == 1 else "sizes only (the medians above lie on different sides of a line)")
    for r, x in (("UC", u), ("half", h)):
        print(f"{r}: play moved by {x.moved_first.median():.3f} in the first half, {x.moved_second.median():.3f} in the second; error over even play's, all games, as it is {x.share.median():.3f}, first half fixed {x['first'].median():.3f}, second half fixed {x['second'].median():.3f}")
    ratio = np.maximum(h.share / u.share, u.share / h.share)
    print(f"the two answers' errors, larger over smaller: median {ratio.median():.2f}, over 1.5 in {(ratio > 1.5).sum()} of {len(ratio)}")
    types = pd.Series({n: pd.read_csv(C.HOME / "places" / K.safe(n) / "full.csv").type.nunique() for n in u.index})
    for r, x in (("UC", u[types > 1]), ("half", h[types > 1])):             # added after the numbers were seen
        y = x[x.reached == 1]
        print(f"more than one type, {r}: {len(x)} games, median {x.share.median():.3f} (the {len(y)} at 1e-9: {y.share.median():.3f}), {R.band(x.share)}; moved {x.moved_first.median():.3f} and {x.moved_second.median():.3f}; first half fixed {x['first'].median():.3f}, second half fixed {x['second'].median():.3f}")
    t = pd.DataFrame({f"{c}{r}": x[k] for c, k in (("", "share"), ("reached ", "reached"), ("moved 1 ", "moved_first"), ("moved 2 ", "moved_second"), ("1 fixed ", "first"), ("2 fixed ", "second")) for r, x in (("UC", u), ("half", h))})
    t.insert(0, "even", u.even_error)
    t.insert(0, "types", types)
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))


# ---------------------------------------------------------------- tests


def walk(t, rules, start):
    """{node: (player, own type, levels since the start, own choices, the other's)} from the bare tree, the number of types, choices and levels, and the level it starts from; and the path [(node, edge)] behind each node"""
    out, back = {}, {0: []}
    types, levels, stay = int(rules["types"]), int(rules["levels"]), rules["stay"]
    todo = []
    for i, e in enumerate(range(t.edges[0])):
        back[t.child[e]] = [(0, e)]
        todo.append((t.child[e], divmod(i, types), start, (), (), ()))
    while todo:
        n, both, level, seen, a, b = todo.pop()
        if t.kind[n] == 0:
            continue
        assert t.kind[n] == 2
        out[n] = (0, both[0], seen, a, b)
        for x in range(t.edges[n]):
            e = t.first[n] + x
            m = t.child[e]
            back[m] = [*back[n], (n, e)]
            assert t.kind[m] == 3
            out[m] = (1, both[1], seen, b, a)
            for y in range(t.edges[m]):
                f = t.first[m] + y
                c = t.child[f]
                back[c] = [*back[m], (m, f)]
                next_ = list(dict.fromkeys([min(level + 1, levels - 1), max(level - 1, 0)] + [level] * (stay > 0)))
                assert t.kind[c] == 1 and t.edges[c] == len(next_)
                for k, z in enumerate(next_):
                    g = t.first[c] + k
                    back[t.child[g]] = [*back[c], (c, g)]
                    todo.append((t.child[g], both, z, (*seen, z), (*a, x), (*b, y)))
    return out, back


def test():
    from t75_tests import by_hand
    done, here = [], C.HOME / "tests"

    def ok(what, holds, more=""):
        print(f"  {'ok ' if holds else 'NO '} {what} {more}", flush=True)
        done.append(bool(holds))
    for name in USED + OPEN:
        with C.lock(60):
            h = Halves(name, here)
            t = h.full
            head = C.program(name, exe=C.VIEWS).splitlines()[0]
            rules = {k: float(re.search(rf"{k}: ([\d.]+)", head)[1]) for k in ("types", "actions", "levels", "stay")}
            middle = (int(rules["levels"]) - 1) // 2
            places, back = walk(t, rules, middle)
            print(f"{name}: {len(t.kind)} nodes, {len(h.top)} ends of the first half, second halves from levels {sorted(h.second)}")
            chance = lambda x, e: x[t.slot[e]] if t.slot[e] >= 0 else t.chance[e]      # noqa: E731
            for rule in K.RULES:
                x, reached, low, top, first, y = h.answer(rule)
                e = t.error(x)
                if name in OPEN:
                    ok(f"{rule}: one type, so nothing to learn: error {e:.1e}, at most {top + 2 * low:.1e} from the halves' own errors", e <= top + 2 * low + 1e-12, f"even play {t.error(t.even()):.3f}, reached {reached}")
                # the pasted strategy: every node's play looked up in walks of the halves' bare trees
                play = {}
                for n, k in walk(first, rules, middle)[0].items():
                    j = first.info[n]
                    play[k] = y[first.start[j]:first.start[j] + first.count[j]]
                for z in h.second:
                    small, q = h.second[z][0], np.fromfile(h.at("answers") / f"second-{z}-{rule}.f64")
                    for n, k in walk(small, rules, z)[0].items():
                        j = small.info[n]
                        play["late", z, k] = q[small.start[j]:small.start[j] + small.count[j]]
                good = sorted(places) == np.flatnonzero(t.kind >= 2).tolist()
                for n, (p, own, seen, a, b) in places.items():
                    want = play[p, own, seen, a, b] if len(seen) < h.half else play["late", seen[h.half - 1], (p, own, seen[h.half:], a[h.half:], b[h.half:])]
                    i = t.info[n]
                    good &= np.array_equal(x[t.start[i]:t.start[i] + t.count[i]], want)
                ok(f"{rule}: the pasted play at all {len(places)} nodes, by walks", good)
                # the first half's payoffs: the full game's ends below, each by the product along its own path
                pays, node = first.value[first.kind == 0], {n: k for k, n in enumerate(h.top)}
                direct = np.zeros(len(h.top))
                for n in np.flatnonzero(t.kind == 0):
                    p, up = 1.0, back[n]
                    k = next(k for k, (m, _) in enumerate(up) if m in node)
                    for m, edge in up[k:]:
                        p *= chance(x, edge)
                    direct[node[up[k][0]]] += p * t.value[n]
                ok(f"{rule}: the first half's payoffs, end by end: off by {np.abs(direct - pays).max():.1e}", np.abs(direct - pays).max() < 1e-12)
                a, b = first.score(y)[2], t.score(x)[2]
                ok(f"{rule}: the first half's value {a:.9f} is the pasted play's in the full game, {b:.9f}", abs(a - b) < 1e-12)
                h.at("translated").mkdir(parents=True, exist_ok=True)
                f = h.at("translated") / f"shorter-{rule}.f64"
                x.astype("<f8").tofile(f)
                C.write(C.HOME / "score.txt", f"{h.at('trees').as_posix()}/full.tree\t{f.as_posix()}\n")
                lab = float(K.rows_text(C.program("score", C.HOME / "score.txt", exe=K.SOLVER))[0]["nash_conv"])
                ok(f"{rule}: error {e:.9f}, the lab's Evaluator {lab:.9f}", abs(e - lab) < 1e-12, f"even play {t.error(t.even()):.3f}")
    with C.lock(10):                                                        # a second half by hand: the only one-stage game small enough for every pure strategy
        h = Halves(USED[0], here)
        z = min(h.second)
        small, q = h.second[z][0], np.fromfile(h.at("answers") / f"second-{z}-UC.f64")
        ok(f"a second half against every pure strategy: error {by_hand(small, q):.1e}", by_hand(small, q) <= 1.01 * K.STOP * h.span)
    print(f"{sum(done)} of {len(done)} hold")
    if not all(done):
        sys.exit("NOT ALL TESTS HOLD")
    C.write(C.HOME / "TESTED-shorter", "")


if __name__ == "__main__":
    if sys.argv[1:] == ["verdict"]:
        sys.exit(verdict())
    if sys.argv[1:] not in (["test"], ["run"]):
        sys.exit(__doc__)
    if sys.argv[1] == "run" and not (C.HOME / "TESTED-shorter").exists():
        sys.exit("the tests haven't passed, so no fresh game is touched")
    C.begin("shorter " + sys.argv[1])
    dict(test=test, run=run)[sys.argv[1]]()
