"""Topic 81: tests on USED games only            (C:/Users/Sam/.venvs/cfr-lab)

    python t81_tests.py order         the order of the decisions and the states against the game's own tree (topic 79's tree files), dice and cards
    python t81_tests.py code          perfect answers, wins and one-turn worths against the draft's own code (checks/lookahead_exploitable.py)
    python t81_tests.py turn          S against d_turn.py: play place by place at a gap of 1e-9, one network a family, every version
    python t81_tests.py numbers       S, J, Q and the sizes against the draft's stored tables: all 16 dice runs, all 16 Goofspiels, 8 of cards
    python t81_tests.py rest          S with the right odds from an exact answer stays there; S with the foe's answer fixed is the soft step
    python t81_tests.py told          worths told by the state give back S with exact worths; told by both next places they don't
    python t81_tests.py split         the errors of leading and of other moves by a plain loop (after t81_run.py time)
    python t81_tests.py value         the taught value's file: its aim, its picture of a state, and S with the value that was taught exact worths (after t81_run.py time)
    python t81_tests.py all           every one of them
Each prints ok or FAIL; the numbers beside them are for the report.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t81_core as K
import t81_run as R
from t81_core import C

import numpy as np

DRAFT = "C:/Users/Sam/repos/claude-scratch"
OK = []


def say(name, good, text=""):
    OK.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)


def network(family, seed=1):
    game = R.USED[family]
    g = K.Game(K.file(game))
    return g, K.networks(K.part(game, "used:P"), g)[seed]


def draft():
    """The draft's modules; they look for their files from claude-scratch"""
    os.chdir(DRAFT)
    sys.path[:0] = [f"{DRAFT}/research_topics_11/candidates/d-scripts", f"{DRAFT}/research_topics_11/checks"]
    import d_turn
    return d_turn


def order():
    for game in (R.TRIES[0], R.TRIES[1]):
        g, t = K.Game(K.file(game)), json.loads((C.DATA / "t79/trees" / f"{C.file_of(game)}.json").read_text())
        nodes, good, same = {}, True, True
        for e, at in enumerate(t["at"]):                                     # the states where each seat decided on the way to an ending; a state's number is lower than those below it
            path = sorted([(u, p, k) for p in (0, 1) for k, u in enumerate(at[p])])
            for n, (u, p, k) in enumerate(path):
                f = n - k
                good &= t["infoset"][u] == g.S[p, e, k] // g.A and g.f[p][e, k] == f and g.prefix[p, e, n] == k
                z = int(g.state[e, n])
                if k > 0 and f > 0:
                    same &= z >= 0 and nodes.setdefault(z, u) == u
                else:
                    same &= z == -1
            same &= bool((g.state[e, len(path):] == -1).all())
        say(f"order of the decisions, {game[:30]}", good, f"{len(t['at'])} endings, by the tree")
        say("states are the tree's", same and len(set(nodes.values())) == len(nodes) == g.states, f"{g.states} states, one node each")


def code():
    T = draft()
    import lookahead_exploitable as X
    for family in K.FAMILIES:
        g, N = network(family)
        old = X.Game(str(K.file(R.USED[family])))
        rng = np.random.default_rng(3)
        a = np.where(g.ok, rng.exponential(size=g.ok.shape), 0)
        a /= a.sum(1, keepdims=True)
        off = [abs(g.perfect(x) - old.best(x)) for x in (N, a)] + [abs(g.win(N, a) - old.win(N, a))]
        reached = old.worth(N, N, N, N)
        if old.order:                                                       # where the order can't be read from the lengths (cards), d_turn's own worths stand in the next test
            off.append(np.abs(np.where(g.ok, g.worths(N) - reached, 0)).max())
        say(f"perfect answer, win{', worths' if old.order else ''}, {family}", max(off) < 1e-10, " ".join(f"{x:.0e}" for x in off))
        end = T.Turn(str(K.file(R.USED[family])))
        end.__class__ = type("V", (T.Turn,), {"worth_v": __import__("d_turn_v").V.worth_v, "V": None})
        d = np.abs(np.where(g.ok, g.worths(N) - np.where(g.ok, end.worth_v(N), 0), 0)).max()
        say(f"one-turn worths against d_turn_v.worth_v, {family}", d < 1e-10, f"{d:.0e}")


def turn():
    T = draft()
    for family in K.FAMILIES:
        g, N = network(family)
        old = T.Turn(str(K.file(R.USED[family])))
        v = g.visits(N)
        for what, mine, theirs in (("S", {}, ("luck", True, False)), ("right odds", dict(right=True), ("right", True, False)), ("no opt-out", dict(opt_out=False), ("luck", False, False)), ("knows my hand", dict(known=True), ("luck", True, True))):
            tol = 1e-9 if what == "S" else 1e-7
            begun = time.process_time()
            x, notes = g.solved(N, stop=tol, **mine)
            mid = time.process_time()
            y, gap, n = old.solve(N, K.PULL, theirs[0], theirs[1], own=theirs[2], tol=tol)
            end = time.process_time()
            reach = max(z[2] for z in notes)
            d = np.abs(x - y).sum(1) / 2
            ratio = [g.perfect(z) / g.perfect(N) for z in (x, y)]
            allowed = 5 * np.sqrt(2 * max(tol, gap, reach) / K.PULL)         # a gap allows this much: pull x KL
            say(f"{what}, {family}", d.max() < allowed, f"play differs by {d.max():.1e} at most (gaps {reach:.0e} and {gap:.0e}, which allow about {allowed:.0e}), {(v * d).sum() / v.sum():.1e} by visits; ratio {ratio[0]:.4f} and {ratio[1]:.4f}; {mid - begun:.1f} and {end - mid:.1f} s")


def numbers():
    import pandas as pd
    T = draft()
    from lookahead_exploitable import jobs
    P = f"{DRAFT}/research_topics_11/candidates/d-scripts/"
    a, b, c = (pd.read_csv(P + f) for f in ("d-turn.csv", "d-turn-say.csv", "d-turn-more.csv"))
    a, b, c = a.assign(says="pair"), b, c[c.worths == "exact"].assign(says="pair")
    d = pd.concat([a, b, c]).drop_duplicates(["kind", "run", "says", "way"]).set_index(["kind", "run", "says", "way"])
    rows, turn_ = {}, C.Turn()
    for kind, runs in (("dice", 16), ("goofspiel", 16), ("signal", 8)):
        i, worst = 0, {}
        for f, stem in jobs(kind):
            if i >= runs:
                break
            g = K.Game(f)
            nets = K.networks(stem, g)
            for r in sorted(nets):
                if i >= runs:
                    break
                N = nets[r]
                turn_.piece(5)
                Q = g.worths(N)
                J, (S, _) = g.jump(N, Q), g.solved(N)
                x = {"jump": J, "jump in a quarter": K.mixed(N, J), "soft step 0.045": g.soft(N, Q), "solve 0.01 luck opt-out": S, "the same, jump in 0.25": K.mixed(S, J)}
                if i < 4:                                                   # the sizes on two games a family
                    x |= {"solve 0.1 luck opt-out": g.solved(N, pull=K.WEAK)[0], "solve 0.01 luck": g.solved(N, opt_out=False)[0], "solve 0.01 right opt-out": g.solved(N, right=True)[0], "own view 0.01 luck opt-out": g.solved(N, known=True)[0]}
                base = g.perfect(N)
                for w, p in x.items():
                    mine, old = g.perfect(p) / base, d.loc[(kind, i, "pair", w)]
                    rows.setdefault((kind, w), []).append((mine, old.perfect / old.base, g.win(p, N) - old.wins))
                i += 1
        for (k, w), z in rows.items():
            if k == kind:
                z = np.array(z)
                far = np.abs(np.log(z[:, 0] / z[:, 1])).max()
                m = np.exp(np.log(z[:, :2]).mean(0))
                say(f"{k}, {w}", far < 0.03 and np.abs(z[:, 2]).max() < 1e-3, f"{len(z)} runs, geometric mean {m[0]:.3f}, the draft's table {m[1]:.3f}; one run differs by {far:.1%} at most, its win by {np.abs(z[:, 2]).max():.0e}")
    turn_.end()
    # two seats: the draft's "net halves", four runs of dice and of Goofspiel, whose own values t81_value.py reads out
    for family in ("dice", "goofspiel"):
        i, z = 0, []
        for f, stem in jobs(family)[:2]:
            game = json.loads(open(f).read())["game"]
            home = C.HOME / "tests"
            with C.lock(10):
                R.own(home, game, ("used:P",))
                c = R.case(game, ("used:P",))
                for r in K.SEEDS:
                    end, N = R.told(home, game, "used:P", r, "seats"), c.nets["used:P", r]
                    S, old = c.g.solved(N, end)[0], b.set_index(["kind", "run", "says", "way"]).loc[(family, i, "net halves", "solve 0.01 luck opt-out")]
                    J, oldj = c.g.jump(N, c.g.worths(N, end)), b.set_index(["kind", "run", "says", "way"]).loc[(family, i, "net halves", "jump")]
                    z += [(c.g.perfect(S) / c.g.perfect(N), old.perfect / old.base), (c.g.perfect(J) / c.g.perfect(N), oldj.perfect / oldj.base)]
                    i += 1
        z = np.array(z)
        say(f"two seats, {family}: S and J", np.abs(np.log(z[:, 0] / z[:, 1])).max() < 0.03, "ratios " + ", ".join(f"{x:.2f} ({y:.2f})" for x, y in z))
    m = np.exp(np.log(np.array(rows["dice", "jump"])[:, 0]).mean()), np.exp(np.log(np.array(rows["dice", "solve 0.01 luck opt-out"])[:, 0]).mean())
    say("the plan's two numbers on stored dice", abs(m[0] - 5.05) < 0.03 and abs(m[1] - 0.61) < 0.015, f"J {m[0]:.2f} (5.05), S {m[1]:.2f} (0.61)")


def answer(g):
    """An exact answer of the whole game by two linear programs in sequence form, one a seat"""
    from scipy.optimize import linprog
    import scipy.sparse as sp
    out = np.zeros((g.n, g.A))
    last = [np.where(g.L[p] > 0, g.S[p, np.arange(g.E), np.maximum(g.L[p] - 1, 0)], g.N) for p in (0, 1)]
    before = np.full(g.n, g.N)
    for p in (0, 1):
        for k in range(1, g.D):
            x = g.S[p, :, k]
            on = x < g.N
            before[x[on] // g.A] = g.S[p, on, k - 1]
    for p in (0, 1):
        q, pay = 1 - p, sp.csr_matrix(((1 - 2 * p) * g.c * g.v, (last[p], last[1 - p])), (g.N + 1, g.N + 1))
        mine, theirs = np.flatnonzero(g.who == p), np.flatnonzero(g.who == q)
        s1 = np.r_[[i * g.A + a for i in mine for a in np.flatnonzero(g.ok[i])], g.N].astype(int)
        s2 = np.r_[[i * g.A + a for i in theirs for a in np.flatnonzero(g.ok[i])], g.N].astype(int)
        n1, n2 = len(s1), len(theirs)
        row = np.full(g.N + 1, -1)
        row[s2] = np.arange(len(s2))
        # u[j]: what the other seat holds me to at its place j; it may choose, so for each of its slots: my payoff + sum of u below it >= u at its place (start: >= the whole)
        below = sp.csr_matrix((np.ones(n2), (row[before[theirs]], np.arange(n2))), (len(s2), n2 + 1))
        here = np.full(g.n + 1, n2)
        here[theirs] = np.arange(n2)
        at = sp.csr_matrix((np.ones(len(s2)), (np.arange(len(s2)), here[s2 // g.A])), (len(s2), n2 + 1))
        A = sp.hstack([-pay[s1][:, s2].T, at - below])
        col = np.full(g.N + 1, -1)
        col[s1] = np.arange(n1)
        flow = sp.vstack([sp.csr_matrix((np.ones(n1 - 1), (np.searchsorted(mine, s1[:-1] // g.A), np.arange(n1 - 1))), (len(mine), n1)) - sp.csr_matrix((np.ones(len(mine)), (np.arange(len(mine)), col[before[mine]])), (len(mine), n1)),
                          sp.csr_matrix(([1.0], ([0], [n1 - 1])), (1, n1))])
        res = linprog(np.r_[np.zeros(n1 + n2), -1.0], A_ub=A.tocsr(), b_ub=np.zeros(len(s2)), A_eq=sp.hstack([flow, sp.csr_matrix((len(mine) + 1, n2 + 1))]).tocsr(), b_eq=np.r_[np.zeros(len(mine)), 1.0], bounds=[(0, None)] * n1 + [(None, None)] * (n2 + 1), method="highs")
        assert res.status == 0, res.message
        plan = np.zeros(g.N + 1)
        plan[s1] = np.maximum(res.x[:n1], 0)
        x = np.where(g.ok, plan[:-1].reshape(g.n, g.A), 0)
        total = x.sum(1, keepdims=True)
        out = np.where((g.who == p)[:, None], np.where(total > 1e-12, x / np.maximum(total, 1e-300), g.even), out)
    return out


def rest():
    for family in K.FAMILIES:
        g, N = network(family)
        x = answer(g)
        v, e = g.visits(x), g.perfect(x)
        S, notes = g.solved(x, right=True)
        d = np.abs(S - x).sum(1) / 2
        low = S[(x == 0) & g.ok]
        say(f"S with the right odds from an exact answer, {family}", (v * d).sum() < 1e-3 and d[v > 1e-6].max() < 1e-2 and g.perfect(S) < 1e-3,
            f"error of the answer {2 * e:.0e}; play moves by {d[v > 1e-6].max():.0e} at most at the {(v > 1e-6).sum()} places that come up ({d.max():.0e} at the others); a perfect answer wins {g.perfect(S):.1e} from S, {e:.1e} from the answer; unplayed moves stay at {low.max():.0e}")
        Q = g.worths(N)
        fixed, notes = g.solved(N, right=True, opt_out=False, answer=False, stop=1e-15, pull=K.PULL)
        off = np.abs(fixed - g.soft(N, Q, K.PULL)).max()
        say(f"S with the foe's answer fixed is the soft step, {family}", off < 1e-6, f"off by {off:.0e}, gap {max(n[2] for n in notes):.0e}")


def next_places(N):
    """Exact worth of (my next place, the foe's next place): what the plan's first wording would have told"""
    def told(g, p, k, e):
        q, f = 1 - p, g.f[p][e, k]
        a, b = g.S[p, e, k + 1] // g.A, g.S[q, e, np.minimum(f + 1, g.D)] // g.A
        P, J = g.probs(N), np.arange(g.D + 1)
        w = g.c[e] * np.where(J > k, P[p][e], 1).prod(1) * np.where(J > f[:, None], P[q][e], 1).prod(1)
        key = np.unique(a * (g.n + 1) + b, return_inverse=True)[1].ravel()
        m = np.bincount(key, w * g.v[e]) / np.bincount(key, w)
        return np.where((a < g.n) | (b < g.n), m[key], g.v[e])
    return told


def told():
    for family in K.FAMILIES:
        game = {"dice": R.USED["dice"], "cards": "signal:seed=30801:ranks=5:cap=3:suits=1:rounds=2:independent=0", "goofspiel": R.USED["goofspiel"]}[family]
        g = K.Game(K.file(game))
        for seed, N in sorted(K.networks(C.DATA / "t61/parts/30801-a" if family == "cards" else K.part(game, "used:P"), g).items()):
            S, base = g.solved(N)[0], g.perfect(N)
            x = g.solved(N, ("states", g.exact_states(N)))[0]
            y = g.solved(N, next_places(N))[0]
            say(f"told by the state, {family} seed {seed}", np.abs(x - S).max() < 1e-9, f"play off by {np.abs(x - S).max():.0e}; ratio {g.perfect(S) / base:.2f}, by the state {g.perfect(x) / base:.2f}, by both next places {g.perfect(y) / base:.2f}")


def split():
    """t81_run.errors by a plain loop over single moves"""
    for family in K.FAMILIES:
        game = R.USED[family]
        c = R.case(game, ("used:P",))
        g, N = c.g, c.nets["used:P", 1]
        V = K.kept(K.HOME / "rehearsal/values" / R.name(game, None, None, "taught"))[0]["used:P-1"]
        got, visits = R.errors(c, ("used:P", 1), ("states", V)), g.visits(N)
        Q, X, sums = g.worths(N), g.worths(N, ("states", V)), {}
        for i in range(g.n):
            legal = [a for a in range(g.A) if g.ok[i, a]]
            if len(legal) < 2:
                continue
            q, x = sum(N[i, a] * Q[i, a] for a in legal), sum(N[i, a] * X[i, a] for a in legal)
            for a in legal:
                true, wrong = Q[i, a] - q, (X[i, a] - x) - (Q[i, a] - q)
                for which in ("move", "lead" if true > 1e-12 else "other"):
                    for how, w in (("visits", visits[i] / len(legal)), ("alike", 1 / len(legal))):
                        z = sums.setdefault((which, how), [0.0, 0.0, 0.0, 0])
                        z[0] += w * wrong ** 2
                        z[1] += w * true ** 2
                        z[2] += w
                        z[3] += 1
        off = max(max(abs((z[0] / z[2]) ** .5 - got[f"{k}_{h}"]), abs((z[1] / z[2]) ** .5 - got[f"true_{k}_{h}"])) for (k, h), z in sums.items())
        say(f"errors of leading and other moves, by a loop, {family}", off < 1e-12 and len(sums) == 6, f"off by {off:.0e}; {sums['lead', 'alike'][3]} moves lead, {sums['other', 'alike'][3]} don't")


def value():
    # the picture of a state tells all states apart, and the aims are the exact worths
    for family in K.FAMILIES:
        g, N = network(family)
        x = g.pictures()
        say(f"no two states look alike, {family}", len(np.unique(x, axis=0)) == g.states, f"{g.states} states, {x.shape[1]} inputs")
        ends, flag, up = drawn = g.lesson(N)
        exact, w = g.exact_states(N), R.learns(g, *drawn)
        X = g.probs(0.95 * N + 0.05 * g.even)                               # each game's chance directly: the running sum `ends` rounds at 1e-16, too much for states that hardly ever come up
        chance = (g.c * X[0].prod(1) * X[1].prod(1))[:, None] * np.column_stack([np.cumprod((1 - flag)[:, ::-1], 1)[:, ::-1], np.ones(g.E)]) * up
        on, V = g.state >= 0, g.v[:, None]
        mass = np.bincount(g.state[on], chance[on], g.states)
        aim = np.bincount(g.state[on], (chance * V)[on], g.states) / mass
        often = g.state_visits(0.95 * N + 0.05 * g.even)
        off, miss = np.abs(aim - exact).max(), max(np.abs(w - often).max(), np.abs(mass - often).max())
        say(f"the expected aim is the exact worth, {family}", off < 1e-12 and miss < 1e-7, f"off by {off:.0e} at most, over all games there are; a state's lessons weigh as much as it comes up, off by {miss:.0e} (the stored chances miss 1 by {abs(ends[-1] - 1):.0e})")
        job = K.TESTS / f"drawn-{family}"
        K.pack(job, dict(out=f"{job}-out"), inputs=x, state=g.state, value=g.v, ends=ends[None], flag=flag[None], up=up)
        R.torch("drawn", job)
        got, _ = K.kept(f"{job}-out")
        n, two = 4e5, R.learns(g, *drawn, power=2)
        square = np.bincount(g.state[on], (chance * up * V ** 2)[on], g.states)
        many = w * n >= 20
        z = np.stack([np.concatenate([(got[f"weight {i}"] - n * w)[many] / np.sqrt(n * (two - w ** 2))[many], (got[f"sum {i}"] - n * w * exact)[many] / np.sqrt(n * (square - (w * exact) ** 2))[many]]) for i in (1, 2)])
        both = (z.sum(0) / np.sqrt(2))
        say(f"what the trainer draws, {family}", max(np.sqrt((y ** 2).mean()) for y in (*z, both)) < 1.2 and np.abs(z).min(0).max() < 4,
            f"{many.sum()} states that come up 20 times or more in 400,000 games: weight and weighted results are off by {np.sqrt((z[0] ** 2).mean()):.2f} and {np.sqrt((z[1] ** 2).mean()):.2f} of the expected noise in two draws, {np.sqrt((both ** 2).mean()):.2f} together (1 expected); largest {np.abs(z[0]).max():.1f} and {np.abs(z[1]).max():.1f}, in the same state at most {np.abs(z).min(0).max():.1f} both times")
    # S with a value that was taught exact worths, as `time` left it
    for family, way in (("dice", "caught"), ("dice", "met"), ("cards", "caught"), ("goofspiel", "caught")):
        game = R.USED[family]
        g, N = network(family)
        x, _ = K.kept(K.HOME / "rehearsal/values" / R.name(game, None, None, way))
        T, V, base = g.exact_states(N), x["used:P-1"], g.perfect(N)
        S = g.perfect(g.solved(N)[0]) / base
        C_ = g.perfect(g.solved(N, ("states", V))[0]) / base
        rng, err = np.random.default_rng(5), np.sqrt(((V - T) ** 2).mean())
        noise = [g.perfect(g.solved(N, ("states", T + err * rng.standard_normal(g.states)))[0]) / base for _ in range(3)]
        near = [g.perfect(g.solved(N, ("states", T + s * (V - T)))[0]) / base for s in (0.1, 0.01)]
        say(f"S with the value taught exact worths ({way}), {family}", abs(near[1] - S) < 0.02 and abs(near[0] - S) < 0.1,
            f"ratio {C_:.2f}, exact {S:.2f}; its error is {err:.3f} with all states alike, and noise of that size gives {', '.join(f'{z:.2f}' for z in noise)}; a tenth of its error gives {near[0]:.2f}, a hundredth {near[1]:.2f}")


if __name__ == "__main__":
    stages = dict(order=order, code=code, turn=turn, numbers=numbers, rest=rest, told=told, split=split, value=value)
    what = sys.argv[1:] if sys.argv[1:] != ["all"] else list(stages)
    if not what or any(w not in stages for w in what):
        sys.exit(__doc__)
    K.begin(f"tests {' '.join(what)}")
    for w in what:
        if w == "numbers":
            stages[w]()                                                     # takes the lock piece by piece
        else:
            with C.lock(40):
                stages[w]()
    print(f"{sum(OK)} of {len(OK)} hold; {C.spent() + C.JOB.seconds() - C.JOB.noted:.0f} core-seconds of {C.MOST:.0f}")
    sys.exit(not all(OK))
