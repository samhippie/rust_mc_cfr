"""Topic 77: its games and the learner's files            (C:/Users/Sam/.venvs/cfr-lab)

    python t77_games.py tables     the 512 tables of signs: how many must mix, the kinds and their numbers, solutions and answers, against what the plan says
    python t77_games.py choose     topic 52's duel places from 501 on, in order: the first of each kind A to D -> results/t77-games.csv, results/t77-walk.csv, the files of S1, S3 and of the lotteries S3L and GL

A LOTTERY's file is that of a game without luck with every ending twice: +1 with chance c (1 + 0.2 v) / 2 and -1 with c (1 - 0.2 v) / 2. What a move is worth on average is 0.2 of what it was, so best play stays, and at a fifth of the pull
the chase and a decision's worth in pulls stay, too. GL is made so from topic 72's eight Goofspiels, S3L from S3's duels.

The plan had S3L as S3 with spread=0.3. There the sizes behind the signs count as well: exact play has one answer at 80% or more in half of all decisions in kinds A and B, 0 in C and D, and the chase was 0.026, 0.065, 0.122 and 0.172
(results/t77-spread.csv, the first version of this file). So perfect play would have read as a fault. Changed to the lottery on 2026-12-26, 12:49, before any training.
"""

import json
import sys

sys.dont_write_bytecode = True
import t77_core as K                                                        # first: it sets the processor
from t77_core import C

import numpy as np

import t71_score as S
import t71_views                                                            # noqa: F401, sets the lab's program
import t29_views as V

V.VIEWS, V.path = str(C.VIEWS), K.file
N = 49_880


class Play:
    """What a move is worth, from the learner's file alone"""

    def __init__(self, path):
        g = json.loads(path.read_text())
        self.g, self.m = g, S.M.Game(str(path))
        self.choice = self.m.mask.sum(1) > 1

    def visits(self, p):
        return self.m.visits(p, N)

    def chase(self, q, step=1e-3):
        """The speed at which both plans circle: the largest imaginary part of the eigenvalues of (worth of every move) by (every move's logit), at places with 100 visits a pass or more, moves over 0.1%"""
        n, at = self.visits(q), []
        for i in np.flatnonzero(self.choice & (n >= 100)):
            at += [(i, a) for a in np.flatnonzero(self.m.mask[i] & (q[i] > 1e-3))]
        r, c = np.array(at).T
        J = np.zeros((len(at),) * 2)
        for k, (i, a) in enumerate(at):
            d = -q[i] * q[i, a]
            d[a] += q[i, a]
            up, down = q.copy(), q.copy()
            up[i] += step * d
            down[i] -= step * d
            J[:, k] = np.nan_to_num(self.m.worth(up)[r, c] - self.m.worth(down)[r, c]) / (2 * step)
        return float(np.abs(np.linalg.eigvals(J).imag).max())


def solved(path, a):
    """The table's solution at every place"""
    g = json.loads(path.read_text())
    _, mix, _ = K.solution(a)
    return np.array([mix[p] for p in g["player"]])


def say(name, good, text=""):
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)
    assert good


def tables():
    import itertools
    count = {}
    for b in itertools.product((-1, 1), repeat=9):
        k = K.kind((b[:3], b[3:6], b[6:]))
        count[k] = count.get(k, 0) + 1
    say("the numbers of the kinds", count == {None: 338, "A": 36, "B": 36, "C": 18, "D": 72, "even": 12}, str(count))
    want = dict(A=([[0], [1], [2]], [[0, 1], [2]]), B=([[0], [1], [2]], [[0], [1], [2]]), C=([[0, 1], [2]], [[0, 1], [2]]), D=([[0], [1], [2]], [[0, 2], [1]]))
    for k, a in K.FORMS.items():
        v, mix, groups = K.solution(a)
        m, u = np.array(a, float), np.ones(3) / 3
        lose = v - u @ m @ mix[1], np.array(mix[0]) @ m @ u - v
        say(f"kind {k}", v == 0 and tuple(groups) == want[k], f"solutions {mix}, added up {[[[i + 1 for i in x] for x in g] for g in groups]}; even play loses {lose[0]:.2f} and {lose[1]:.2f} against it")
        bad = [t for t in K.SETS[k] if any(abs(sum(K.solution(t)[1][p][i] for i in g) - 0.5) > 1e-9 and sum(K.solution(t)[1][p][i] for i in g) > 1e-9 for p in (0, 1) for g in K.solution(t)[2][p])]
        say(f"all {len(K.SETS[k])} tables of kind {k}", not bad, "each player's answers are half, half and in some a useless one")


def with_luck(old, game):
    j = json.loads(old.read_text())
    assert max(map(abs, j["value"])) * 0.2 < 1
    two = [(c * (1 + w * 0.2 * v) / 2, float(w), o) for c, v, o in zip(j["chance"], j["value"], j["own"]) for w in (1, -1)]
    C.write(K.file(game), json.dumps(j | dict(game=game, chance=[x[0] for x in two], value=[x[1] for x in two], own=[x[2] for x in two])))


def row(arm, k, s, g, text, a, pull):
    p, (_, _, groups) = Play(K.file(g)), K.solution(a)
    q, seat = solved(K.file(g), a), p.g["player"]
    error, n = 2 * p.m.error(q), p.visits(q)
    assert error < 1e-12, (g, error)                                       # the table's solution, played at every place, is the game's
    pure = np.array([max(sum(q[i, x]) for x in groups[seat[i]]) >= 0.8 for i in range(len(q))])
    return dict(arm=arm, kind=k, seed=s, game=g, table=text, added1=" ".join("+".join(str(i + 1) for i in x) for x in groups[0]), added2=" ".join("+".join(str(i + 1) for i in x) for x in groups[1]), places=len(q),
                endings=len(p.g["value"]), even_error=2 * p.m.error(p.m.mask / 3), best_play_pure=float(n[pure].sum() / n.sum()), chase=p.chase(q), pull=pull)


def choose():
    walk, found, turn = [], {}, C.Turn()
    for r in C.rows_of(C.RESULTS / "t52-seeds.csv"):
        if r["kind"] != "duel" or int(r["place"]) < 501 or len(found) == 4:
            continue
        turn.piece(4)
        s = int(r["seed"])
        g = K.DUEL.format(s, 1, K.NO_LUCK)
        V.prepare(g)
        a = K.signs(K.file(g))
        k = K.kind(a)
        text = "/".join("".join("+" if v > 0 else "-" for v in line) for line in a)
        walk.append(dict(place=r["place"], seed=s, table=text, kind=k or "best play can be pure", taken=int(k in K.FORMS and k not in found)))
        if walk[-1]["taken"]:
            found[k] = (s, a, text)
        else:
            K.file(g).unlink()
    assert len(found) == 4
    out = []
    for arm, stages in K.STAGES.items():
        for k in "ABCD":
            turn.piece(20)
            s, a, text = found[k]
            g = K.DUEL.format(s, stages, K.NO_LUCK)
            V.prepare(g)
            path, j = K.file(g), json.loads(K.file(g).read_text())
            assert set(j["chance"]) == {1.0} and max(j["value"]) == 1 and min(j["value"]) == -1 and len({tuple(x) for x in j["inputs"]}) == len(j["inputs"]) and all(len(x) == 3 for x in j["legal"])
            out.append(row(arm, k, s, g, text, a, 0.045))
    for r in [r for r in out if r["arm"] == "S3"]:
        turn.piece(20)
        g = K.lottery(r["game"])
        with_luck(K.file(r["game"]), g)
        out.append(row("S3L", r["kind"], r["seed"], g, r["table"], found[r["kind"]][1], 0.009))
        assert abs(out[-1]["chase"] - 0.2 * r["chase"]) < 1e-9 and abs(out[-1]["even_error"] - 0.2 * r["even_error"]) < 1e-12 and out[-1]["best_play_pure"] == 0
    for s in K.EIGHT:
        turn.piece(10)
        old = C.DATA / "t72/games" / f"{C.file_of(K.GOOF.format(s))}.json"
        g = K.lottery(K.GOOF.format(s))
        with_luck(old, g)
        p, q = Play(K.file(g)), S.M.Game(str(old))
        even = p.m.mask / p.m.mask.sum(1, keepdims=True)
        assert abs(2 * p.m.error(even) - 0.2 * q.range * q.error(even)) < 1e-12
        out.append(dict(arm="GL", kind="G", seed=s, game=g, places=len(even), endings=len(p.g["value"]), even_error=2 * p.m.error(even), pull=0.009))
    turn.end()
    columns = ["arm", "kind", "seed", "game", "pull", "table", "added1", "added2", "places", "endings", "even_error", "chase", "best_play_pure"]
    C.table(C.RESULTS / "t77-walk.csv", walk)
    C.table(K.TABLE, out, columns)
    for r in walk:
        print(r)
    for r in out:
        print({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in columns if k in r and k != "game"})


if __name__ == "__main__":
    stages = dict(tables=tables, choose=choose)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    if sys.argv[1] == "choose" and (C.HOME / "parts").exists():
        sys.exit("something has been trained on these games; they stay")
    C.begin(f"games {sys.argv[1]}")
    stages[sys.argv[1]]()
