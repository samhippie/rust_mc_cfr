"""Topic 81, "Look ahead, or solve the next turn?": the games, the solved turn, the jump, perfect answers and what the end of a turn is worth            (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan, amendments and answers: research_topics_11/81-look-ahead-or-solve.md in claude-scratch. Used by t81_value.py, t81_run.py, t81_read.py, t81_duel.py and t81_tests.py; does nothing by itself. Written from the plan's words; the
draft's solver (candidates/d-scripts/d_turn.py) is only compared with it (t81_tests.py). Everything is in payoffs of range 2.

WORDS. A place: an information set. A slot: one move of one place, place x actions + move; N stands for "none". An ending: one row of the learner's file (chance, payoff, both seats' slots in order).
N, the network's play, is a table places x actions.

S, THE SOLVED TURN. For each seat p and each number k of its decisions one game: p's move at all its places of that number, then the foe's next decision (where both move at once: the foe's of the same turn). Before it chance and
p's own play by N ("deduction"; right=True: the foe's play, too), after it both play N, or the turn's end is worth what `told` says. p plays its part of the answer, the foe's part is thrown away. Always from N, never from a solved place.
  pull      both sides play  own play in N x e^(worth / pull), the worth being what the place sees, given that it is reached
  opt-out   before the turn, at each thing the foe can know (own hand, all moves so far, open cards; where both move at once: its place), it may take what it gets under N by the same worths and odds. It goes on with a chance of
            1 / (1 + e^((worth under N - worth of going on) / pull)). As in the draft the worths are compared without the pull's own cost
  known     every place of p is a game of its own, so the foe answers and opts out as if it knew p's hand
  gap       the most that a place of either side, or the opt-out, could still gain in the pulled game, all alike

WHAT THE END OF A TURN IS WORTH (`told`; for seat 1 of the pair, ending by ending)
  None             exact: the real payoff, later play by N
  ("seats", V)     half the value V of p's next place, half that of the foe's with a minus sign; the real payoff for a seat that has none
  ("states", T)    T by state. A STATE is what both hands and all moves amount to: the place of whoever moves next, and the other seat's last slot. Where both move at once: both next places. Only states where both have moved
                   before are numbered; every solved turn ends in one, or the game is over (then the real payoff)
"""

import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
import t71_core as C                                                        # sets one thread before numpy is there

C.BUDGET["t81"] = 1.0 * 3600                                                 # core-seconds, everything counted; the coordinator lowered it from 1.2 on 2026-12-26, before any fresh game was scored
C.use("t81")

try:
    import numpy as np
    import scipy.sparse as sp
except ImportError:                                                         # PyTorch's environment has neither: t81_value.py takes only the lock, the names and `opened` from here
    np = sp = None

HOME, DATA = C.HOME, C.DATA
PARTS, SCHOOL, VALUES, SCORES, PLAYS, TESTS = (HOME / x for x in ("parts", "school", "values", "scores", "plays", "tests"))
GAMES = C.RESULTS / "t81-games.csv"                                         # the fresh games, by t81_games.py
SEEDS, FAMILIES = (1, 2), ("dice", "cards", "goofspiel")
STRONG = {"dice": "S2", "cards": "S1", "goofspiel": "S2"}                   # the arm with the stronger pull: 0.25, 0.1, 0.25
BAR, SOFT, PULL, WEAK, EVEN, PART = 0.08, 0.045, 0.01, 0.1, 0.05, 0.25
STOP, PASSES, LOOK = 1e-6, 6000, 25
TINY = 1e-300
LOG = lambda x: np.log(np.maximum(x, TINY))      # noqa: E731


def free_core():
    """22 or 20, whichever nobody holds at the moment (as t79_core.py)"""
    import msvcrt
    for core in (22, 20):
        with open(C.DATA / f"lock{core}", "a+b") as f:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                return core
            except OSError:
                continue
    return 22


def begin(what):
    """Every computing script's first call"""
    C.use("t81")
    C.CORE = int(os.environ.get("T81_CORE", 0)) or free_core()
    C.LOCK = C.DATA / f"lock{C.CORE}"
    os.environ["T51_CORE"] = str(C.CORE)                                    # the older trainers pin themselves to it
    C.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {C.CORE}; {C.spent():.0f} core-seconds of {C.MOST:.0f} so far", flush=True)


def file(game):
    """The learner's file, wherever it was made"""
    name = f"{C.file_of(game)}.json"
    return next(p for p in (DATA / t / "games" / name for t in ("t69", "t72", "t61", "t79", "t81")) if p.exists())


def part(game, arm):
    """The stem of a trained part: topic 79's for dice and cards, this topic's for Goofspiel. `used:ARM`: a part of an earlier topic on a used game"""
    name = C.file_of(game)
    if not arm.startswith("used:"):
        return (PARTS if family_of(game) == "goofspiel" else DATA / "t79/parts") / f"{name}-{arm}"
    arm = arm[5:]
    if family_of(game) == "cards":
        old = DATA / "t69/parts" / f"{name.split('_')[2]}-a"                 # topic 69 kept the weights, topic 61 only the play
        return old if arm == "P" and old.with_name(old.name + ".pt").exists() else DATA / "t61/parts" / f"{name.split('_')[2]}-{'a' if arm == 'P' else 'b'}"
    return DATA / (f"t72/parts/{name}-net" if arm == "P" else f"f8/parts/{name}-S-net")


def fresh(family=None):
    """The games of Part 1 in their order: topic 79's dice and cards, this topic's Goofspiels"""
    rows = [r["game"] for r in C.rows_of(DATA / "t79/chosen.csv") if r["dropped"] == ""] + [r["game"] for r in C.rows_of(GAMES) if r["kind"] == "goofspiel" and r["dropped"] == ""][:4]
    assert not set(rows) & C.HELD
    return [g for f in FAMILIES for g in rows if family_of(g) == f and family in (None, f)]


def opened(path):
    """What `pack` wrote -> (header, {name: (type, shape, first byte)}, the bytes)"""
    b = open(path, "rb").read()
    n = int.from_bytes(b[:8], "little")
    h = json.loads(b[8:8 + n])
    return h["header"], h["arrays"], b[8 + n:]


def pack(path, header, **arrays):
    """Arrays for PyTorch's environment, which has no numpy: a header and plain doubles or whole numbers one after the other"""
    where, body, at = {}, [], 0
    for k, x in arrays.items():
        x = np.asarray(x)
        x = np.ascontiguousarray(x, "<i8" if x.dtype.kind in "bi" else "<f8")
        where[k] = (x.dtype.kind, x.shape, at)
        body.append(x.tobytes())
        at += len(body[-1])
    head = json.dumps(dict(header=header, arrays=where)).encode()
    head += b" " * (-len(head) % 8)
    tmp = C.Path(f"{path}.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(len(head).to_bytes(8, "little") + head + b"".join(body))
    os.replace(tmp, path)


def family_of(game):
    return "goofspiel" if game.startswith("goofspiel") else "dice" if game.startswith("liars-dice") else "cards"


# ---------------------------------------------------------------- a game


class Game:
    def __init__(s, path):
        g = json.loads(open(path, encoding="utf-8").read())
        s.name, s.n, s.A = g["game"], len(g["player"]), g["actions"]
        assert s.name not in C.HELD
        s.family, s.N = family_of(s.name), s.n * s.A
        s.who, s.X = np.array(g["player"]), np.array(g["inputs"], float)
        s.ok = np.zeros((s.n, s.A), bool)
        for i, moves in enumerate(g["legal"]):
            s.ok[i, moves] = True
        s.choice = s.ok.sum(1) > 1
        s.even = s.ok / s.ok.sum(1, keepdims=True)
        v = np.array(g["value"], float)
        s.unit = 2 / np.ptp(v)
        s.v, s.c, s.E = v * s.unit, np.array(g["chance"], float), len(v)
        s.D = max(len(o[p]) for o in g["own"] for p in (0, 1))
        s.S = np.full((2, s.E, s.D + 1), s.N)                               # slots by seat, ending and number of the decision; the last column is always none
        for e, o in enumerate(g["own"]):
            for p in (0, 1):
                s.S[p, e, :len(o[p])] = o[p]
        s.L = (s.S < s.N).sum(2)
        s.at_once = s.family == "goofspiel"
        s.depth = np.full(s.n, -1)
        for k in range(s.D):
            for p in (0, 1):
                x = s.S[p, :, k]
                s.depth[x[x < s.N] // s.A] = k
        s.order()
        s.number_states()

    def order(s):
        """f[p][e, k]: how many decisions of the other seat come before seat p's number k. Places are ordered by how much has happened: every move and every open card is one more 1 in the inputs"""
        if s.at_once:
            assert (s.L[0] == s.D).all() and (s.L[1] == s.D).all()
            s.f = np.broadcast_to(np.arange(s.D), (2, s.E, s.D)).copy()
            s.steps = s.D
            return
        clock = np.append(s.X[:, 1:].sum(1), np.inf)
        t = clock[s.S // s.A]
        s.f = np.stack([(t[1 - p][:, None, :] < t[p][:, :s.D, None]).sum(2) for p in (0, 1)])
        real = s.S[:, :, :s.D] < s.N
        assert not ((t[0][:, :, None] == t[1][:, None, :]) & np.isfinite(t[0])[:, :, None]).any()
        s.f[~real] = 10 ** 6
        s.steps = int(s.L.sum(0).max())

    def number_states(s):
        """state[e, t]: number of the state after t decisions (turns, where both move at once), -1 where the game is over or a seat hasn't moved yet"""
        s.state, key = np.full((s.E, s.steps + 1), -1), {}
        s.prefix = np.zeros((2, s.E, s.steps + 1), int)                     # how many of them are seat p's
        rows = []
        if s.at_once:
            s.prefix[:] = np.arange(s.D + 1)
            for t in range(1, s.D):
                a, b = s.S[0, :, t] // s.A, s.S[1, :, t] // s.A
                rows += [(e, t, a[e], b[e], 0) for e in range(s.E)]
        else:
            for p in (0, 1):
                for k in range(s.D):
                    e = np.flatnonzero(s.L[p] > k)
                    t = k + s.f[p][e, k]                                    # decisions before this one
                    for j in range(s.steps + 1):
                        s.prefix[p, e, j] += j > t
                    f = s.f[p][e, k]
                    good = (f > 0) & (k > 0)                                # both have moved
                    rows += zip(e[good].tolist(), t[good].tolist(), (s.S[p, e, k] // s.A)[good].tolist(), s.S[1 - p, e, np.maximum(f - 1, 0)][good].tolist(), [p] * int(good.sum()))
        for e, t, a, b, p in rows:
            s.state[e, t] = key.setdefault((a, b, p), len(key))
        s.keys = np.array(list(key), int)                                   # next place, the other's last slot (at once: both next places), who moves next
        s.states = len(key)
        assert (s.state[np.arange(s.E), np.maximum(s.L.sum(0) if not s.at_once else s.L[0], 0)] == -1).all()

    # ------------------------------------------------------------ play

    def probs(s, x):
        """The chance of each slot of each ending, 1 where there is none"""
        return np.append(np.where(s.ok, x, 0).ravel(), 1.0)[s.S]

    def value(s, a, b):
        """What seat 1 gets if it plays a and seat 2 plays b"""
        return float((s.c * s.v * s.probs(a)[0].prod(1) * s.probs(b)[1].prod(1)).sum())

    def win(s, a, b):
        """What a wins from b, mean of both seats"""
        return (s.value(a, b) - s.value(b, a)) / 2

    def perfect(s, x):
        """What a perfect answer wins from x, mean of both seats"""
        total, P = 0.0, s.probs(x)
        for p in (0, 1):
            got = np.zeros(s.N + 1)                                         # what each own slot is worth, not divided by its reach; the last entry: the start
            last = np.where(s.L[p] > 0, s.S[p, np.arange(s.E), np.maximum(s.L[p] - 1, 0)], s.N)
            np.add.at(got, last, (1 - 2 * p) * s.c * s.v * P[1 - p].prod(1))
            for k in range(s.D - 1, -1, -1):
                e = np.flatnonzero(s.L[p] > k)
                place, first = np.unique(s.S[p, e, k] // s.A, return_index=True)
                before = s.S[p, e[first], k - 1] if k else np.full(len(first), s.N)
                top = np.where(s.ok[place], got[place[:, None] * s.A + np.arange(s.A)], -np.inf).max(1)
                np.add.at(got, before, top)
            total += got[-1]
        return float(total / 2)

    def visits(s, x):
        """How often each place comes up in a game of x against itself"""
        w = s.c * s.probs(x)[0].prod(1) * s.probs(x)[1].prod(1)
        return sum(np.bincount(s.S[p, :, k] // s.A, w, s.n + 1)[:s.n] for p in (0, 1) for k in range(s.D))

    # ------------------------------------------------------------ states

    def runs(s, x):
        """The chance of each step of each ending: both seats' moves of a turn together, where they move at once"""
        P = s.probs(x)
        if s.at_once:
            return P[0][:, :s.D] * P[1][:, :s.D]
        out = np.ones((s.E, s.steps))
        for p in (0, 1):
            for k in range(s.D):
                e = np.flatnonzero(s.L[p] > k)
                out[e, k + s.f[p][e, k]] = P[p][e, k]
        return out

    def after(s, x):
        """[e, t]: chance times all steps from t on"""
        r = s.runs(x)
        return s.c[:, None] * np.column_stack([np.cumprod(r[:, ::-1], 1)[:, ::-1], np.ones(s.E)])

    def exact_states(s, x):
        """T: what each state is worth to seat 1 if both go on as x"""
        w, on = s.after(x), s.state >= 0
        v = np.broadcast_to(s.v[:, None], w.shape)
        return np.bincount(s.state[on], (w * v)[on], s.states) / np.bincount(s.state[on], w[on], s.states)

    def state_visits(s, x):
        w, on = s.after(x)[:, :1], s.state >= 0
        return np.bincount(s.state[on], np.broadcast_to(w, s.state.shape)[on], s.states)

    def pictures(s):
        """What a value told both hands sees of each state: the inputs of the place that moves next, those of the other seat's last place, the move made there, and whose turn it is. Where both move at once: the inputs of both next places"""
        a, b, p = s.keys.T
        turn = np.column_stack([p == 0, p == 1]).astype(float)
        if s.at_once:
            return np.hstack([s.X[a], s.X[b], turn])
        return np.hstack([s.X[a], s.X[b // s.A], np.eye(s.A)[b % s.A], turn])

    def lesson(s, N):
        """How N's games are drawn if each move is even with a chance of 5% -> chance of each ending, summed up; for each of its steps the chance that an even move was among those made there; the weight of a lesson learned at each step.
        The weight is 1/0.95 for every move from there on: a state learns only from games without an even move after it, and long games lose more of those than short ones"""
        P, X = s.probs(N), s.probs((1 - EVEN) * N + EVEN * s.even)
        U = s.probs(s.even)
        own = (1 - EVEN) * P / np.maximum(X, TINY)                          # chance that a move was N's own, given which move it was
        own = np.where(s.S < s.N, own, 1.0)
        out, made = np.ones((s.E, s.steps)), np.zeros((s.E, s.steps))
        if s.at_once:
            out = own[0][:, :s.D] * own[1][:, :s.D]
            made = (s.S[:, :, :s.D] < s.N).sum(0)
        else:
            for p in (0, 1):
                for k in range(s.D):
                    e = np.flatnonzero(s.L[p] > k)
                    out[e, k + s.f[p][e, k]] = own[p][e, k]
                    made[e, k + s.f[p][e, k]] = 1
        assert np.allclose(np.where(s.S < s.N, (1 - EVEN) * P + EVEN * U, 1), X)
        later = np.column_stack([np.cumsum(made[:, ::-1], 1)[:, ::-1], np.zeros(s.E)])
        return np.cumsum(s.c * X[0].prod(1) * X[1].prod(1)), 1 - out, (1 - EVEN) ** -later

    # ------------------------------------------------------------ the turn's end

    def end(s, p, k, e, told):
        """What the turn of seat p's decision number k is worth to seat 1 in the endings e"""
        if told is None:
            return s.v[e]
        if callable(told):                                                  # for tests
            return told(s, p, k, e)
        q, f = 1 - p, s.f[p][e, k]
        if told[0] == "seats":
            V, out = np.append(told[1], 0.0), 0.0
            for seat, j in ((p, np.full(len(e), k + 1)), (q, f + 1)):
                slot = s.S[seat, e, np.minimum(j, s.D)]
                out = out + np.where(slot < s.N, (1 - 2 * seat) * V[slot // s.A], s.v[e]) / 2
            return out
        assert told[0] == "states"
        if s.at_once:
            t = np.full(len(e), k + 1)
        else:                                                               # the foe's answer is its number f; what comes up to it, my own later moves among them
            answers = f < s.L[q][e]
            t = np.where(answers, f + 1 + np.where(answers, s.f[q][e, np.minimum(f, s.D - 1)], 0), s.steps)
            assert (answers | (s.L[p][e] == k + 1)).all()                   # without an answer the game is over with my move
        z = s.state[e, t]
        return np.where(z >= 0, np.append(told[1], 0.0)[z], s.v[e])

    # ------------------------------------------------------------ the turn's game

    def foe_knows(s, p, k, e):
        """A number for what the foe knows before seat p's decision number k"""
        if s.at_once:
            return s.S[1 - p, e, k] // s.A
        hand = slice(1, 1 + (s.A - 1) // 2) if s.family == "dice" else slice(3, 3 + int(re.search(r"ranks=(\d+)", s.name + ":ranks=3")[1]))
        public = np.delete(s.X, np.r_[0, np.arange(s.X.shape[1])[hand]], 1)
        theirs, mine = s.S[1 - p, e, 0] // s.A, s.S[p, e, k] // s.A
        assert (theirs < s.n).all()
        return np.unique(np.column_stack([s.X[theirs][:, hand], public[mine]]), axis=0, return_inverse=True)[1].ravel()

    def turns(s, N, told=None, right=False, known=False):
        """The games of all turns, one after the other"""
        P = s.probs(N)
        for p in (0, 1):
            q = 1 - p
            for k in range(s.D):
                e = np.flatnonzero(s.L[p] > k)
                if not len(e):
                    continue
                f, J = s.f[p][e, k], np.arange(s.D + 1)
                x, y = s.S[p, e, k], s.S[q, e, np.minimum(f, s.D)]
                w = s.c[e] * P[p][e][:, :k].prod(1) * P[p][e][:, k + 1:].prod(1) * np.where(J > f[:, None], P[q][e], 1).prod(1)
                if right:
                    w = w * np.where(J < f[:, None], P[q][e], 1).prod(1)
                yield Turn(s, p, x, y, s.foe_knows(p, k, e), w, (1 - 2 * p) * s.end(p, k, e, told), N, known)

    def worths(s, N, told=None):
        """Every move's worth one turn ahead: the foe's hidden things weighed by its play in N (right odds), its answer and everything later by N"""
        Q = np.zeros((s.n, s.A))
        for t in s.turns(N, told, right=True):
            Q[t.mine] = t.look()
        return np.where(s.ok, Q, 0)

    def leads(s, N, Q):
        return np.where(s.ok, Q - (Q * N).sum(1, keepdims=True), 0)

    def jump(s, N, Q, bar=BAR):
        """J: the best move for sure where it beats N's mix by more than the bar, else N"""
        lead = np.where(s.ok, s.leads(N, Q), -np.inf)
        go, best, out = s.choice & (lead.max(1) > bar), lead.argmax(1), N.copy()
        out[go] = 0
        out[go, best[go]] = 1
        return out

    def soft(s, N, Q, pull=SOFT):
        z = np.where(s.ok, LOG(N) + s.leads(N, Q) / pull, -np.inf)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def solved(s, N, told=None, pull=PULL, right=False, opt_out=True, known=False, answer=True, stop=STOP, passes=PASSES):
        """S -> the play, [(seat, places, gap, passes) of each turn's game]"""
        out, notes = N.copy(), []
        for t in s.turns(N, told, right, known):
            out[t.mine], gap, n = t.solve(pull, opt_out, answer, stop, passes)
            notes.append((t.p, len(t.mine), gap, n))
        return out, notes


def mixed(a, b, part=PART):
    """a, but b in a part of the cases (drawn anew at every decision)"""
    return (1 - part) * a + part * b


class Turn:
    """One turn's game as a matrix: rows are p's slots, columns the foe's slots and, for each thing the foe can know, one column for "no answer" """

    def __init__(t, g, p, x, y, knows, w, v, N, known):
        A = t.A = g.A
        t.p, t.mine = p, np.unique(x // A)
        row = np.searchsorted(t.mine, x // A)
        if known:                                                           # what the foe knows takes in p's place, and so do its places
            knows = knows + (knows.max() + 1) * row
        t.R = len(np.unique(knows))
        knows = np.unique(knows, return_inverse=True)[1].ravel()
        there = y < g.N
        place = np.where(there, y // A, 0) + (row * g.n if known else 0)
        theirs, col = np.unique(place[there], return_inverse=True)
        t.theirs, J = theirs % g.n, len(theirs)
        c = J * A + knows
        c[there] = col.ravel() * A + y[there] % A
        t.root = np.empty(J * A + t.R, int)
        t.root[J * A:] = np.arange(t.R)
        one = np.full(J, -1)
        one[col] = knows[there]
        assert (one[col] == knows[there]).all()                             # what the foe knew before is part of what it knows when it answers
        t.root[:J * A] = np.repeat(one, A)
        shape = (len(t.mine) * A, J * A + t.R)
        r = row * A + x % A
        t.pay, t.weigh = (sp.coo_matrix((z, (r, c)), shape).tocsr() for z in (w * v, w))
        t.J = J
        t.ok, t.ok2 = g.ok[t.mine], g.ok[t.theirs]
        t.N, t.N2 = np.where(t.ok, N[t.mine], 0), np.where(t.ok2, N[t.theirs], 0)
        full = np.append(t.N2.ravel(), np.ones(t.R))
        t.full = full
        t.come = (t.weigh @ full).reshape(-1, A)
        t.come = np.divide((t.come * t.N).sum(1), 1.0)                       # chance x p's own past (x the foe's) of each place of p
        group = sp.csr_matrix((full[:J * A], (np.arange(J * A), np.repeat(np.arange(J), A))), shape=(shape[1], J))
        t.theirs_come = (t.weigh @ group).T.tocsr()                         # @ x: how often each place of the foe comes up
        t.pay2 = t.pay.T.tocsr()
        t.weight = np.bincount(t.root, (t.weigh.T @ t.N.ravel()) * full, t.R)
        t.stay = np.bincount(t.root, -(t.pay2 @ t.N.ravel()) * full, t.R) / np.maximum(t.weight, TINY)

    def look(t):
        """Every move's worth if the foe answers by N"""
        return ((t.pay @ t.full) / np.maximum(t.weigh @ t.full, TINY)).reshape(-1, t.A)

    def solve(t, pull, opt_out=True, answer=True, stop=STOP, passes=PASSES):
        """Mirror steps on the logs with a pull and one step's foresight -> (p's play, gap, passes). The step is halved whenever 2,500 passes haven't halved the gap. (Some turns
        stand still for a thousand passes and then go on; smaller steps only make that longer)"""
        a, b = np.where(t.ok, LOG(t.N), -np.inf), np.where(t.ok2, LOG(t.N2), -np.inf)
        l1, l2, lz = a.copy(), b.copy(), np.zeros(t.R)
        old, step, best, since, come = None, 1.0, np.inf, 0, np.maximum(t.come, TINY)[:, None]
        for n in range(1, passes + 1):
            x, y = _soft(l1), _soft(l2)
            z = 1 / (1 + np.exp(-np.clip(lz, -700, 700))) if opt_out else np.ones(t.R)
            flat = np.append(y.ravel(), np.ones(t.R))
            q1 = (t.pay @ (flat * z[t.root])).reshape(-1, t.A) / come
            got = -(t.pay2 @ x.ravel())
            go = np.bincount(t.root, got * flat, t.R) / np.maximum(t.weight, TINY) - t.stay
            q2 = got[:t.J * t.A].reshape(-1, t.A) / np.maximum(t.theirs_come @ x.ravel(), TINY)[:, None] if answer else np.zeros_like(l2)
            if n % LOOK == 0 or n == passes:
                gap = max(_left(x, a, q1, pull), _left(y, b, q2, pull) if answer and t.J else 0.0, _left_out(z, go, pull) if opt_out else 0.0)
                if gap < stop:
                    break
                if gap < best / 2:
                    best, since = gap, n
                elif n - since >= 2500:
                    step, best, since = step / 2, gap, n
            h1, h2, hz = (q1, q2, go) if old is None else (2 * q1 - old[0], 2 * q2 - old[1], 2 * go - old[2])
            old, f = (q1, q2, go), 1 / (1 + step * pull)
            l1 = _top(f * (l1 + step * h1 + step * pull * a))
            if answer:
                l2 = _top(f * (l2 + step * h2 + step * pull * b))
            lz = f * (lz + step * hz)
        return np.where(t.ok, x, 0), float(gap), n


def _soft(z):
    z = np.exp(z)
    return z / z.sum(1, keepdims=True)


def _top(z):
    return z - z.max(1, keepdims=True) if len(z) else z


def _left(x, a, q, pull):
    """The most a place could still gain in the pulled game"""
    q = np.where(np.isfinite(a), q, 0)
    t = a + q / pull
    m = t.max(1)
    best = pull * (np.log(np.exp(t - m[:, None]).sum(1)) + m)
    have = (x * (q - pull * (LOG(x) - np.where(np.isfinite(a), a, 0)))).sum(1)
    return float((best - have).max())


def _left_out(z, go, pull):
    m = np.maximum(go, 0)
    best = m + pull * np.log(0.5 * np.exp((go - m) / pull) + 0.5 * np.exp(-m / pull))
    have = z * go - pull * (z * LOG(2 * z) + (1 - z) * LOG(2 * (1 - z)))
    return float((best - have).max())


# ---------------------------------------------------------------- stored networks and files


def stored(stem, g):
    """{(who, seed, pass): play} of a trained part"""
    j = json.loads(open(f"{stem}.json", encoding="utf-8").read())
    assert C.file_of(j["game"]) == C.file_of(g.name)                        # some parts name the file, not the game
    x = np.fromfile(f"{stem}.f64").reshape(len(j["index"]), -1, g.n, g.A)[:, 0]
    return {tuple(k[-3:]): np.where(g.ok, p, 0) for k, p in zip(j["index"], x)}


def networks(stem, g):
    """{seed: play} of the averaged weights after the last pass; where they weren't kept, of the last weights"""
    d = stored(stem, g)
    last = max(k[2] for k in d)
    who = "avg" if any(k[0] == "avg" and k[2] == last for k in d) else "last" if any(k[0] == "last" for k in d) else "net"
    return {k[1]: x for k, x in d.items() if k[0] == who and k[2] == last}


def keep(stem, plays, **more):
    """{name: array} of equal shapes -> STEM.f64 (one after the other) and STEM.json, whose `index` names them in this order"""
    x = np.stack([np.asarray(p, float) for p in plays.values()])
    tmp = C.Path(f"{stem}.f64.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    x.astype("<f8").tofile(tmp)
    tmp.replace(f"{stem}.f64")
    C.write(f"{stem}.json", json.dumps(dict(more, shape=list(x.shape[1:]), index=list(plays))))


def kept(stem):
    j = json.loads(open(f"{stem}.json", encoding="utf-8").read())
    return dict(zip(j["index"], np.fromfile(f"{stem}.f64").reshape(-1, *j["shape"]))), j
