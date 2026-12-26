"""Topic 75: tests on used games                                                          (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t75_tests.py        -> HOME/TESTED if all of it holds; everything of the games in HOME/tests

 1  the stored 0.033 of topic 51, all 17 games, against candidates/e-scripts/fewer_raises.py's four digits
 2  what a place knows, once more: a walk over the bare tree (kinds, edges, chances and nothing else) that deals the cards and keeps the betting by itself; and the translation written a second time, from the raise that
    was last in the walk, looked up in a walk of the small game
 3  both players bound, the full tree is the seed's own game with one raise: nodes, payoffs, chances, places
 4  perfect recall: every node of a place has the same whole list of own places and moves behind it, in every version's file
 5  our scoring: against the lab's Evaluator on the same files, and on Kuhn poker against every pure strategy, which also settles whether the lab prints the sum of both seats or half of it
 6  the control: both bound answers played against each other in the full game have the control as their error; and it isn't larger than the cut's error
 7  a cut that takes nothing away has error 0 within the solver's tolerance: one raise for a game with one raise, choices hidden where they are hidden already
"""

import itertools
import re
import sys

sys.dont_write_bytecode = True
import t75_core as K
import t75_runs as R
from t75_core import C

import numpy as np

HERE = C.HOME / "tests"
CARDS = ["signal:seed=11829:ranks=3:cap=3:suits=1:rounds=2:independent=0", "signal:seed=11829:ranks=5:cap=3:suits=1:rounds=2:independent=0", "signal:seed=59824:ranks=5:cap=3:suits=1:rounds=2:independent=0"]
DUELS = ["duel:seed=44001:stages=2:see=1", "duel:seed=44004:stages=3:see=1", "duel:seed=44007:stages=2:see=1"]
NOTHING = ["signal:seed=11829:ranks=5:cap=1:suits=1:rounds=2:independent=0", "duel:seed=44001:stages=2:see=0"]
done = []


def ok(what, holds, more=""):
    print(f"  {'ok ' if holds else 'NO '} {what} {more}", flush=True)
    done.append(bool(holds))


def walk_cards(t, ranks):
    """node -> (player, own card, public card or -1, round 1, round 2, moves), from the tree's shape alone. Also each node's last raise of every round: 0 or 1 for the player, None"""
    out, deals = {}, [(a, b) for a in range(ranks) for b in range(ranks) if a != b]
    kids = lambda n: t.child[t.first[n]:t.first[n] + t.edges[n]]            # noqa: E731
    assert t.kind[0] == 1 and t.edges[0] == len(deals)

    def go(n, cards, public, rounds, who, raises, calls, last):
        if t.kind[n] == 0:
            return
        if t.kind[n] == 1:
            left = [c for c in range(ranks) if c not in cards]
            assert t.edges[n] == len(left) and public == -1
            for c, m in zip(left, kids(n)):
                go(m, cards, c, rounds, 0, 0, 0, last)
            return
        assert t.kind[n] == 2 + who
        moves = ("f" if raises else "") + "cr"
        moves = moves[:t.edges[n]]
        out[n] = (who, cards[who], public, *rounds, moves, tuple(last))
        now = 0 if public < 0 else 1
        for a, m in zip(moves, kids(n)):
            h = list(rounds)
            h[now] += a
            if a == "f":
                assert t.kind[m] == 0
            elif a == "r":
                go(m, cards, public, h, 1 - who, raises + 1, 0, [who if i == now else x for i, x in enumerate(last)])
            else:
                over = calls + 1 == (1 if raises else 2)
                assert not over or t.kind[m] == (1 if now == 0 else 0)
                go(m, cards, public, h, 1 - who, raises, calls + 1, last)
    for d, m in zip(deals, kids(0)):
        go(m, d, -1, ["", ""], 0, 0, 0, [None, None])
    return out


def walk_duel(t, rules):
    """node -> (player, own type, levels, own choices, the other's), from the tree's shape and the number of types and levels"""
    out = {}
    types, actions, levels, stay = (rules[k] for k in ("types", "actions", "levels", "stay"))
    kids = lambda n: t.child[t.first[n]:t.first[n] + t.edges[n]]            # noqa: E731

    def go(n, both, seen, a, b):
        if t.kind[n] == 0:
            return
        assert t.kind[n] == 2 and t.edges[n] == actions
        out[n] = (0, both[0], seen, a, b)
        for x, m in enumerate(kids(n)):
            assert t.kind[m] == 3 and t.edges[m] == actions
            out[m] = (1, both[1], seen, b, a)
            for y, c in enumerate(kids(m)):
                at = seen[-1] if seen else (levels - 1) // 2
                next_ = list(dict.fromkeys([min(at + 1, levels - 1), max(at - 1, 0)] + [at] * (stay > 0)))
                assert t.kind[c] == 1 and t.edges[c] == len(next_)
                for z, d in zip(next_, kids(c)):
                    go(d, both, seen + (z,), a + (x,), b + (y,))
    assert t.kind[0] == 1 and t.edges[0] == types ** 2
    for i, m in enumerate(kids(0)):
        go(m, divmod(i, types), (), (), ())
    return out


def same_parts(a, b):
    """Whether two labellings of the same nodes put the same ones together"""
    return len(set(a)) == len(set(b)) == len(set(zip(a, b)))


def test_walk(g):
    t, at = g.full, np.flatnonzero(g.full.kind >= 2)
    if g.family == "signal":
        ranks = int(re.search(r"ranks=(\d)", g.name)[1])
        w = walk_cards(t, ranks)
        ok(f"{g.name}: places by the walk", sorted(w) == at.tolist() and all(w[n][:5] == g.keys[t.info[n]] for n in at), f"({len(at)} nodes)")
        ok("  merged places by the walk", same_parts([(w[n][:2], w[n][3:5]) for n in at], g.version["less"].info[at].tolist()))
        for p in (0, 1):
            ok(f"  merged for player {p + 1} only", same_parts([(w[n][:2], w[n][3:5]) if w[n][0] == p else w[n][:5] for n in at], g.version[f"less-{p + 1}"].info[at].tolist()))
        small = g.version["fewer"]
        short = lambda x: (*x[:3], x[6], x[3] if x[2] < 0 and "r" not in x[3] else "", x[4] if "r" not in x[4] else "")      # noqa: E731
        v, find = walk_cards(small, ranks), {}
        for n, x in v.items():                                              # a place of the small game: card, public card, who bet in round 1 and 2, whose turn, whether anybody has moved in this round
            find.setdefault(short(x), set()).add((small.info[n], x[5]))
        assert all(len(s) == 1 for s in find.values())
        good = True
        for n in at:
            x = w[n]
            (j, m), = find[short(x)]
            want = [small.start[j] + m.index(a) if a in m else K.ZERO for a in x[5]]
            i = t.info[n]
            good &= g.take["fewer"][t.start[i]:t.start[i] + t.count[i]].tolist() == want
        ok("  the translation by who bet last, looked up in a walk of the small game", good)
        both, take = K.pruned(t, K.bound(t, g.keys, {0, 1}))
        same = all(np.array_equal(a, b) for a, b in ((both.kind, small.kind), (both.edges, small.edges), (both.child, small.child), (both.value, small.value), (both.chance, small.chance), (both.owner, small.owner)))
        ok("  both bound is the seed's game with one raise", same and np.array_equal(both.info[both.kind >= 2], small.info[small.kind >= 2]), f"({len(both.kind)} nodes, {len(both.owner)} places)")
    else:
        head = C.program(g.name, exe=C.VIEWS).splitlines()[0]
        rules = {k: float(re.search(rf"{k}: ([\d.]+)", head)[1]) for k in ("types", "actions", "levels", "stay")}
        w = walk_duel(t, {k: int(x) if k != "stay" else x for k, x in rules.items()})
        ok(f"{g.name}: places by the walk", sorted(w) == at.tolist() and all(w[n] == g.keys[t.info[n]] for n in at), f"({len(at)} nodes)")
        ok("  merged places by the walk", same_parts([w[n][:4] for n in at], g.version["less"].info[at].tolist()))
        for p in (0, 1):
            ok(f"  merged for player {p + 1} only", same_parts([w[n][:4] if w[n][0] == p else w[n] for n in at], g.version[f"less-{p + 1}"].info[at].tolist()))



def recall(t):
    """The whole list of own places and moves behind each node, compared within places"""
    past, seen = {0: ((), ())}, {}
    for n in range(len(t.kind)):
        me = past.pop(n)
        if t.kind[n] >= 2:
            p = t.kind[n] - 2
            if seen.setdefault(t.info[n], me[p]) != me[p]:
                return False
        for k in range(t.edges[n]):
            c = t.child[t.first[n] + k]
            past[c] = me if t.kind[n] < 2 else tuple(x + ((t.info[n], k),) if q == t.kind[n] - 2 else x for q, x in enumerate(me))
    return True


def by_hand(t, x):
    """The best a player can do against x, over all its pure strategies, both seats added up (small trees only)"""
    total = 0
    for p in (0, 1):
        mine = np.flatnonzero(t.owner == p)
        best = -np.inf
        for pick in itertools.product(*(range(t.count[i]) for i in mine)):
            y = x.copy()
            for i, k in zip(mine, pick):
                y[t.start[i]:t.start[i] + t.count[i]] = np.arange(t.count[i]) == k
            r = np.ones(len(t.kind))
            for n in range(len(t.kind)):
                for e in range(t.first[n], t.first[n] + t.edges[n]):
                    r[t.child[e]] = r[n] * (y[t.slot[e]] if t.kind[n] >= 2 else t.chance[e])
            best = max(best, (1 - 2 * p) * (r * t.value)[t.kind == 0].sum())
        total += best
    return total


def lab_scores(pairs):
    """The lab's Evaluator on (tree file, strategy file) pairs"""
    f = C.HOME / "score.txt"
    C.write(f, "".join(f"{a.as_posix()}\t{b.as_posix()}\n" for a, b in pairs))
    return [float(r["nash_conv"]) for r in K.rows_text(C.program("score", f, exe=K.SOLVER))]


def test_scores():
    t = K.export("kuhn", HERE / "trees/kuhn/full.tree")
    x = np.random.default_rng(1).random(t.slots)
    x /= np.bincount(t.place, x)[t.place]
    for what, q in (("even play", t.even()), ("a random strategy", x)):
        f = HERE / "kuhn.f64"
        q.tofile(f)
        hand, ours, lab = by_hand(t, q), t.error(q), lab_scores([(HERE / "trees/kuhn/full.tree", f)])[0]
        ok(f"Kuhn, {what}: all pure strategies {hand:.12f}, ours {ours:.12f}, the lab's Evaluator {lab:.12f}", abs(hand - ours) < 1e-12 and abs(hand - lab) < 1e-12)
    r = K.rows_text(C.program("run", "--games", "kuhn", "--algos", "cfr", "--est", "full", "--steps", 1, "--first", 1, "--points", 1, "--jobs", 1))[-1]
    ok(f"the lab program's nash_conv for even play in Kuhn (plain CFR's average after one pass): {float(r['nash_conv']):.12f}, the whole sum", abs(float(r["nash_conv"]) - by_hand(t, t.even())) < 1e-6, "(half would be " + f"{by_hand(t, t.even()) / 2:.6f})")


def main():
    with C.lock(60):
        print("1 the stored answers")
        want = "0.0356 0.0353 0.0275 0.0284 0.0357 0.0275 0.0421 0.0442 0.0393 0.0432 0.0233 0.0371 0.0054 0.0041 0.0660 0.0456 0.0178".split()      # printed by candidates/e-scripts/fewer_raises.py, 2026-12-26
        rows = R.stored()
        ok("all 17 games to four digits", ["%.4f" % r[2] for r in rows] == want, f"mean {np.mean([r[2] for r in rows]):.4f}")
    games = []
    for n in CARDS + DUELS:
        with C.lock(20):
            print("2, 3, 4", n)
            g = K.Game(n, HERE)
            games.append(g)
            test_walk(g)
            ok("  perfect recall in " + ", ".join(g.version), all(recall(t) for t in g.version.values()))
    with C.lock(20):
        print("5 the scores")
        test_scores()
    print("6 the control, and 5 on the answers")
    for g in games[1:]:
        with C.lock(120):
            R.solve(g)
            R.settled(g)
            _, a, b = R.measure(g.name, HERE)
            t, span = g.full, g.full.range()
            for k in g.kinds:
                x1, x2 = g.play(f"{k}-1", "UC"), g.play(f"{k}-2", "UC")
                both = np.where(t.owner[t.place] == 0, x1, x2)
                rows = [r for r in b if r["kind"] == k]
                control = rows[0]["control_error"]
                left = sum(R.row_of(g, f"{k}-{p}", "UC")["nash_conv"] for p in (1, 2))
                ok(f"{g.name}, {k}: control {control:.9f}, the bound answers against each other {t.error(both):.9f}", abs(control - t.error(both)) <= left + 1e-12 * span, f"(the two games' own errors {left:.0e})")
                ok("  not larger than the cut's error: " + ", ".join(f"{r['rule']} {r['cut_error']:.6f}" for r in rows), all(control <= r["cut_error"] + left for r in rows), f"even play {a[0]['even_error']:.4f}, reached {[r['reached'] for r in rows]}, passes {[r['passes'] for r in rows]}")
                files = [HERE / "translated" / K.safe(g.name) / f"{k}-{r}.f64" for r in K.RULES]
                lab = lab_scores([(g.file("full"), f) for f in files])
                ok("  the lab's Evaluator on the translated answers", all(abs(x - r["cut_error"]) < 1e-12 * span for x, r in zip(lab, rows)), " ".join(f"{abs(x - r['cut_error']):.0e}" for x, r in zip(lab, rows)))
    print("7 a cut that takes nothing away")
    for n in NOTHING:
        with C.lock(60):
            if n.startswith("signal"):
                g = K.Game(n, HERE)
                g.kinds = ("fewer",)
            else:                                                           # its own places, once more merged by what they know
                g = K.Game(n.replace("see=0", "see=1"), HERE)
                less = g.version["less"]
                g2, take = K.merged(less, [K.without_other(k) for k in g.key["less"]])
                ok("hidden choices hidden again: the same places", same_parts(g2.info[less.kind >= 2].tolist(), less.info[less.kind >= 2].tolist()) and len(g2.owner) == len(less.owner))
                x = np.fromfile(g.answer("less", "UC"))
                e = less.error(K.translated(less, take, np.array([x[np.flatnonzero(take == j)[0]] for j in range(g2.slots)])))
                ok(f"  error {e:.1e}, range {less.range():g}", 0 <= e + 1e-15 and e <= 1.01 * K.STOP * less.range())
                continue
            R.solve(g)
            for r in K.RULES:
                e = g.full.error(g.play("fewer", r))
                ok(f"{n}, {r}: error {e:.1e}, range {g.full.range():g}", e <= 1.01 * K.STOP * g.full.range(), f"reached {R.row_of(g, 'fewer', r)['reached']}")
            c = R.row_of(g, "fewer-2", "UC")["value"] - R.row_of(g, "fewer-1", "UC")["value"]
            ok(f"  its control {c:.1e}", abs(c) <= 2 * K.STOP * g.full.range())
    print(f"{sum(done)} of {len(done)} hold")
    if not all(done):
        sys.exit("NOT ALL TESTS HOLD")
    C.write(C.HOME / "TESTED", C.sha(C.ROOT / "experiments/t75_core.py") + "\n")


if __name__ == "__main__":
    C.begin("tests")
    main()
