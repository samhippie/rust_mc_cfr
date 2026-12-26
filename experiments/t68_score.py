"""Topic 68: the errors of kept policies, open and hidden            (C:/Users/Sam/.venvs/cfr-lab)

    python t68_score.py all                               every kept policy of every part with a network, and of the tables that are there -> HOME/scores, then results/t68-scores.csv; what is scored isn't scored again
    python t68_score.py old OUT.csv                       topic 52's stored networks, last round, last and averaged weights: the old result through the new measure, and where 0.079 and 0.082 come from
    python t68_score.py check                             this file against the critic's k_lib.py and against dropped_moves.py, on a few of these stored policies

Started by t68_runs.py. ALL ERRORS ARE IN PAYOFFS OF RANGE 2, both seats together: twice NashConv over the range.

A POLICY SET is one network at one round under D disguises (64, or 1). Each disguise is a game of its own, whose players know it. Every number is worked out for each disguise by itself, then the mean over the D is taken:
  err       what perfect answers win
  open      what perfect answers win that use only moves the player itself still plays at 0.1% or more under this disguise. `hidden` = err - open
  strict    the stricter hidden error (amendment 10): the perfect answer to each disguise may use every move but those given up, and given up are the moves under 0.1% in at least nine disguises of ten, 58 of 64
  always    the same, but given up are only the moves under 0.1% in all D disguises (amendment 7: always / hidden is the share of the hidden error in moves given up everywhere)
  nofold    err when the folds that can't be right are taken out and the other moves scaled up (topic 52's `nofold`)
  fold      mean chance of the fold at these places; folded: how many of them fold more often than not
  drop, lead        dropped moves of the follow-ups' definition (dropped_moves.py): places with 10 visits in 49,880 games or more where one move is worth at least 0.1 more than every other one while both go on as they play
                    now (`lead`), and that move has a chance under 0.1% (`drop`). drop4, lead4: 10 visits in a round of 4,000 games
And once for the set:
  mean_err, mean_hidden     err and hidden of the one policy that plays, at every place, the plain mean of the D policies there
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t68_core as K

import numpy as np
from scipy.sparse import coo_matrix

COLUMNS = ("err", "open", "hidden", "strict", "always", "nofold", "fold", "folded", "drop", "lead", "drop4", "lead4", "mean_err", "mean_hidden")
VISITS, LEAD, GAMES, ROUND = 10, 0.1, 49_880, 4_000


class Game:
    """Sequences: slot = place * A + move, the last one is `none`. U and W: payoff times chance, and chance, by player 1's and player 2's last slot"""

    def __init__(self, path):
        g = json.load(open(path))
        self.name, self.A, self.NI = g["game"], g["actions"], len(g["player"])
        A, NI, none = self.A, self.NI, self.A * len(g["player"])
        self.none, self.player = none, np.array(g["player"])
        self.up = np.array([b if b >= 0 else none for b in g["before"]])
        self.ok = np.zeros((NI, A), bool)
        for i, l in enumerate(g["legal"]):
            self.ok[i, l] = True
        value, chance = np.array(g["value"], float), np.array(g["chance"], float)
        value = 2 * value / (value.max() - value.min())
        k = np.array([[o[p][-1] if o[p] else none for p in (0, 1)] for o in g["own"]])
        make = lambda x: coo_matrix((x, (k[:, 0], k[:, 1])), (none + 1, none + 1)).tocsr()      # noqa: E731
        self.U, self.W = [make(chance * value), make(-chance * value).T.tocsr()], [make(chance), make(chance).T.tocsr()]
        depth = np.zeros(NI, int)
        for i in range(NI):
            b = g["before"][i]
            while b >= 0:
                depth[i] += 1
                b = g["before"][b // A]
        self.levels = [[np.flatnonzero((depth == d) & (self.player == p)) for d in range(depth.max() + 1)] for p in (0, 1)]
        self.levels = [[(x, coo_matrix((np.ones(len(x)), (self.up[x], np.arange(len(x)))), (none + 1, len(x))).tocsr()) for x in l if len(x)] for l in self.levels]
        self.slots = np.arange(none).reshape(NI, A)
        self.sure = np.array(K.sure_places(g))
        self.choice = self.ok.sum(1) > 1

    # q: places x moves x disguises, 0 at moves that aren't legal

    def plan(self, q, p):
        """The player's own chance of each slot"""
        x = np.zeros((self.none + 1, q.shape[2]))
        x[-1] = 1
        for places, _ in self.levels[p]:
            x[self.slots[places]] = x[self.up[places]][:, None] * q[places]
        return x

    def best(self, worth, allowed, p):
        """What a perfect answer gets that uses only allowed moves; worth: what each slot brings at once"""
        u = worth.copy()
        for places, up in reversed(self.levels[p]):
            u += up @ np.where(allowed[places], u[self.slots[places]], -np.inf).max(1)
        return u[-1]

    def going_on(self, worth, q, p):
        """What each slot brings if the player goes on as it plays"""
        u = worth.copy()
        for places, up in reversed(self.levels[p]):
            u += up @ (q[places] * u[self.slots[places]]).sum(1)
        return u[:-1].reshape(self.NI, self.A, -1)

    def errors(self, q, *allowed):
        """What both perfect answers win, for each list of allowed moves"""
        plans = [self.plan(q, p) for p in (0, 1)]
        worth = [self.U[p] @ plans[1 - p] for p in (0, 1)]
        return [self.best(worth[0], a, 0) + self.best(worth[1], a, 1) for a in allowed]

    def unfolded(self, q):
        h, s = q.copy(), self.sure
        h[s, 0] = 0
        rest = h[s].sum(1, keepdims=True)
        even = np.where(np.arange(self.A) > 0, self.ok[s], 0.0)[:, :, None]
        h[s] = np.where(rest > 0, h[s] / np.maximum(rest, 1e-300), even / np.maximum(even.sum(1, keepdims=True), 1))
        return h

    def leads(self, q):
        """Per place and disguise: the best move while both go on as they play, its lead in payoffs, and how often a game comes to the place"""
        best, lead, reach = np.zeros((self.NI, q.shape[2]), int), np.zeros((self.NI, q.shape[2])), np.zeros((self.NI, q.shape[2]))
        plans = [self.plan(q, p) for p in (0, 1)]
        for p in (0, 1):
            pays, there = (self.going_on(m[p] @ plans[1 - p], q, p) for m in (self.U, self.W))
            with np.errstate(all="ignore"):
                worth = np.where(self.ok[:, :, None] & (there > 1e-12), pays / there, -9.0)
            o, mine = np.sort(worth, 1), self.player == p
            gap = np.where(self.choice[:, None] & (o[:, -2] >= -8), o[:, -1] - o[:, -2], 0.0)
            best[mine], lead[mine] = worth.argmax(1)[mine], gap[mine]
            reach[mine] = (plans[p][self.up] * (q * there).sum(1))[mine]
        return best, lead, reach


def measure(g, policies):
    """COLUMNS for one policy set, disguises x places x moves"""
    q = np.where(g.ok, policies, 0).transpose(1, 2, 0)
    D, ok = q.shape[2], g.ok[:, :, None]
    low, whole = q < K.LOW, np.broadcast_to(ok, q.shape)
    count = low.sum(2)[:, :, None]
    err, open_, strict, always = g.errors(q, whole, ok & ~low, np.broadcast_to(ok & (count < K.need(D)), q.shape), np.broadcast_to(ok & (count < D), q.shape))
    nofold, = g.errors(g.unfolded(q), whole)
    fold = q[g.sure, 0] if g.sure.any() else np.full((1, D), np.nan)
    best, lead, reach = g.leads(q)
    chance = np.take_along_axis(q, best[:, None], 1)[:, 0]
    counts = []
    for games in (GAMES, ROUND):
        there = (reach * games >= VISITS) & (lead >= LEAD)
        counts += [(there & (chance < K.LOW)).sum(0).mean(), there.sum(0).mean()]
    m = q.mean(2, keepdims=True)
    mean_err, mean_open = g.errors(m, ok, ok & (m >= K.LOW))
    return dict(zip(COLUMNS, (err.mean(), open_.mean(), (err - open_).mean(), (err - strict).mean(), (err - always).mean(), nofold.mean(), fold.mean(), (fold > 0.5).sum(0).mean(), *counts, mean_err[0], (mean_err - mean_open)[0])))


def stored(stem):
    """The index and the policies, sets x disguises x places x moves"""
    m = json.load(open(str(stem) + ".json"))
    return m["index"], np.fromfile(str(stem) + ".f64").reshape(m["shape"])


def write(out, head, rows):
    with open(str(out) + ".tmp", "w") as f:
        f.write(",".join([*head, *COLUMNS]) + "\n")
        for keys, r in rows:
            f.write(",".join([*map(str, keys), *(f"{r[c]:.17g}" for c in COLUMNS)]) + "\n")
    os.replace(str(out) + ".tmp", out)


def part(out, path, stem):
    g = Game(path)
    index, q = stored(stem)
    write(out, ("set", "who", "seed", "t"), [(i, measure(g, x)) for i, x in zip(index, q)])


def all_():
    """Takes the processor's lock itself, for up to about a minute at a time"""
    folder = K.HOME / "scores"
    folder.mkdir(exist_ok=True)
    turns, files = K.C.Turns(), []
    for g, w, p in K.networks() + [x for x in K.tables() if K.there(*x)]:   # all networks have to be there; tables come last and may be missing
        stem = K.stem(g, w, p)
        files.append(((g, K.family(g), w, p), folder / f"{stem.name}.csv"))
        assert os.path.exists(f"{stem}.csv"), f"{stem.name} isn't there"
        if not files[-1][1].exists():
            with turns.piece(6):
                part(files[-1][1], K.json_of(g), stem)
    turns.end()
    head, lines = None, []
    for keys, f in files:
        first, *rows = f.read_text().splitlines()
        head = head or first
        assert head == first and rows
        lines += [",".join([*keys, r]) for r in rows]
    K.SCORES.write_text("\n".join(["game,family,wear,pull," + head, *lines]) + "\n", newline="\n")
    print(f"{len(files)} parts, {len(lines)} policy sets")


def old_stems():
    return sorted((K.T52 / "parts").glob("*-g4000-w64-p1-trunk.json"))


def old(out):
    rows = []
    for f in old_stems():
        name, wear = f.stem.split("-")[:2]
        g = Game(K.T52 / f"games/{name}.json")
        index, q = stored(str(f)[:-5])
        for (_, _, who, seed, t), x in zip(index, q):
            rows.append(((name, wear, who, seed, t, len(x)), measure(g, x)))
            if len(x) > 1:                                                  # the analysis session's script takes every fourth disguise
                r = measure(g, x[::4])
                low = (x < K.LOW).mean(0) >= K.OFTEN                        # but it counts over all 64
                y = np.where(g.ok, x[::4], 0).transpose(1, 2, 0)
                a, b = g.errors(y, np.broadcast_to(g.ok[:, :, None], y.shape), np.broadcast_to((g.ok & ~low)[:, :, None], y.shape))
                rows.append(((name, wear, who, seed, t, "every fourth"), r | dict(strict=(a - b).mean())))
    write(out, ("game", "wear", "who", "seed", "t", "disguises"), rows)


def check():
    """Against two scorers written by others"""
    import dropped_moves as M
    sys.path.insert(0, "C:/Users/Sam/repos/claude-scratch/research_topics_8/critic-scripts")
    import k_lib
    off, off2, n, places, sums, good = 0.0, 0.0, 0, 0, [0, 0], []
    files = [f for f in old_stems() if f.stem.split("-")[0] in ("signal_seed_10483", "signal_seed_25080", "signal_seed_39950", "duel_seed_54335")]
    for f in files:
        name = f.stem.split("-")[0]
        path = str(K.T52 / f"games/{name}.json")
        g, theirs, drops = Game(path), k_lib.Game(path), M.Game(path)
        index, q = stored(str(f)[:-5])
        for (_, _, who, seed, _), x in zip(index, q):
            for d in range(0, len(x), 16):
                r = measure(g, x[d:d + 1])
                e, h = theirs.errors(np.where(theirs.ok, x[d], 0))
                off = max(off, abs(r["err"] - e), abs(r["hidden"] - h), abs(r["open"] - (e - h)), abs(r["strict"] - h))
                n += 1
                off2 = max(off2, abs(r["err"] - 2 * drops.error(x[d])))
                for games, a, b in ((GAMES, "drop", "lead"), (ROUND, "drop4", "lead4")):
                    y = M.dropped(drops, x[d], games)
                    good.append((r[a], r[b]) == (y[0].sum(), y[1].sum()))
                    places += int(y[1].sum())
                    sums[0] += int(y[0].sum())
    print(f"{'ok  ' if off < 1e-12 else 'FAIL'} whole, open and hidden error against k_lib.py: {n} policies of {len(files)} stored runs, off by at most {off:.0e}")
    print(f"{'ok  ' if off2 < 1e-12 else 'FAIL'} whole error against dropped_moves.py: off by at most {off2:.0e}")
    print(f"{'ok  ' if all(good) and sums[0] else 'FAIL'} dropped moves against dropped_moves.py: {sum(good)} of {len(good)} counts the same, {sums[0]} dropped of {places} places with a lead")
    ok = [K.need(64) == 58, K.need(1) == 1, K.need(16) == 15]
    print(f"{'ok  ' if all(ok) else 'FAIL'} given up by the stricter count: under 0.1% in {K.need(64)} of 64 disguises, {K.need(1)} of 1")
    built = strict_by_hand()
    print(f"{'ok  ' if built else 'FAIL'} the stricter count on a stored policy with one move set to 0.05% in 57 and in 58 disguises")
    return off < 1e-12 and off2 < 1e-12 and all(good) and sums[0] > 0 and all(ok) and built


def strict_by_hand():
    """A place's best move, set to 0.05% under k of 64 disguises and to 5% under the others: the stricter count sees it from k = 58 on, the plain one in proportion to k, `always` only at 64"""
    path = K.T52 / "games/signal_seed_25080.json"
    g = Game(path)
    _, sets = stored(K.T52 / "parts/signal_seed_25080-one-g4000-w64-p1-trunk")
    base = np.where(g.ok, sets[-1][0], 0)
    base = np.where(g.ok, 0.9 * base + 0.1 * g.ok / g.ok.sum(1, keepdims=True), 0)      # no move is given up here
    best, lead, reach = g.leads(base[:, :, None])
    i = int((lead[:, 0] * reach[:, 0]).argmax())
    a, out = int(best[i, 0]), {}
    for k in (0, 32, 57, 58, 63, 64):
        q = np.repeat(base[None], 64, 0)
        for d in range(64):
            p = 0.0005 if d < k else 0.05
            q[d, i] = q[d, i] / (1 - q[d, i, a]) * (1 - p)
            q[d, i, a] = p
        out[k] = measure(g, q)
    one = out[64]["hidden"]
    print("  ", {k: tuple(round(r[c], 5) for c in ("hidden", "strict", "always")) for k, r in out.items()})
    return one > 1e-4 and all(abs(out[k]["hidden"] - one * k / 64) < 1e-9 for k in out) and all((out[k]["strict"] > 1e-5) == (k >= 58) for k in out) and all((out[k]["always"] > 1e-5) == (k == 64) for k in out)


if __name__ == "__main__":
    K.C.settle()
    what, *rest = sys.argv[1:]
    good = dict(all=all_, old=old, check=check)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
    sys.exit(good is False)
