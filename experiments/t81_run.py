"""Topic 81: the runs of Part 1            (C:/Users/Sam/.venvs/cfr-lab; it starts t81_value.py with PyTorch's Python by itself)

    python t81_run.py tries              the taught value at four rates on the two used games -> HOME/tries. Before RATE is set
    python t81_run.py time               one stored network of each family through all of Part 1 -> HOME/rehearsal and what a piece costs
    python t81_run.py left               what is missing and what it will cost. Computes nothing
    python t81_run.py gate               fresh dice and cards, PPO's networks, exact worths
    python t81_run.py rest               all other pieces: the networks' own values, the taught ones, then every player with them
    python t81_run.py cause              only if "taught" fails: the value taught by exact worths in two ways, one run a game, PPO's networks. If all four games a family don't fit into the budget, the first two (HOME/cause.json says which)
The last three need HOME/GO-GATE, which is written when the coordinator says so (HOME/GO is for t81_value.py train and t81_games.py weak). Every piece takes seconds, is skipped if it is there and is written in one step, so all can be stopped at any time (HOME/STOP, too). They print no result; t81_read.py reads.

A PIECE is one network with one kind of worths -> HOME/scores/GAME-ARM-SEED-WORTHS.csv (a line for each player; written last) and HOME/plays/ the same .f64 with .json (every player's play, places x actions as in the learner's file, moves that
aren't legal 0). ARMS: P is PPO's network, S1 or S2 the one with the stronger pull (t81_core.STRONG), `used:` stands before those of older topics. Values lie in HOME/values: GAME-own (each place's, for the seat that acts there) and
GAME-taught, GAME-caught, GAME-met (each state's, for seat 1; t81_core.Game.keys names the states).
WORTHS: exact; seats (the network's own value, asked from both seats); taught (told both hands, by N's games); caught (the same network taught by exact worths, all
states alike); met (by exact worths, each state as often as the games meet it).
PLAYERS, all from the network N: J, Q (J in a quarter of the cases), Soft; S, SQ (S, with J in a quarter); and for the sizes S-weak (pull 1/10), S-in (no opt-out), S-right (right odds), S-known (as if the foe knew p's hand).
J, Q and Soft look one turn ahead: right odds, the foe's answer by N, then the same worths.
COLUMNS. base: what a perfect answer wins from N, mean of both seats; perfect: from the player; wins: what the player wins from N; other: what it wins from the other seed's network, less what N wins from it; gap, passes: the worst of the turns.
"""

import json
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t81_core as K
from t81_core import C

import numpy as np

RATE = 0.01                                                                 # chosen by `tries` on the two used games before anything fresh was trained or scored, and fixed. It is the highest of the four: the best may lie higher still. (t81-tries-first.csv: three rates before the lessons were weighted, see t81_core.Game.lesson)
RATES = (0.0003, 0.001, 0.003, 0.01)                                        # the last one was added after the first three had been seen (plan, amendment 7), before anything fresh was trained or scored
TRIES = ("liars-dice:4+skew:0.5:66294+noise:0.02:66294", "signal:seed=68386:ranks=5:cap=3:suits=1:rounds=2:independent=0")
USED = {"dice": "liars-dice:4+skew:0.5:33221+noise:0.02:33221", "cards": "signal:seed=25566:ranks=5:cap=3:suits=1:rounds=2:independent=0", "goofspiel": "goofspiel:4:info=winners+noise:0.2:11055"}
WORTHS = ("exact", "seats", "taught")
CAUSES = {"caught": "exact", "met": "met"}                                   # the two ways of the extra run and what t81_value.py calls them
PRICE = {"score": 4, "own": 1, "taught": 25, "caught": 8, "met": 24}                   # core-seconds, before `time` measured them
TOOK = K.HOME / "took.jsonl"


def arms(game):
    return ("P", K.STRONG[K.family_of(game)])


def name(game, arm=None, seed=None, worths=None):
    return "-".join(str(x).replace(":", "_") for x in (C.file_of(game), arm, seed, worths) if x is not None)


class Case:
    """One game with its networks, kept as long as its pieces last"""

    def __init__(s, game, arms):
        s.game, s.g = game, K.Game(K.file(game))
        s.nets = {(a, r): x for a in arms for r, x in sorted(K.networks(K.part(game, a), s.g).items())}
        s.worth = {}

    def exact(s, key):
        """The exact worth of every state and of every move, for the errors"""
        if key not in s.worth:
            s.worth[key] = s.g.exact_states(s.nets[key]), s.g.worths(s.nets[key])
        return s.worth[key]


_case = None


def case(game, arms):
    global _case
    if _case is None or (_case.game, set(a for a, _ in _case.nets)) != (game, set(arms)):
        _case = Case(game, arms)
    return _case


def torch(command, job):
    """t81_value.py under this script's lock and count"""
    p = subprocess.run([C.TORCH, str(C.Path(__file__).with_name("t81_value.py")), command, str(job)], capture_output=True, creationflags=C.IDLE)
    if p.returncode:
        raise SystemExit(p.stderr.decode(errors="replace")[-1500:])


# ---------------------------------------------------------------- values


def own(home, game, arms):
    """The networks' own values, and the check that they are read rightly: the play that comes with them is the stored one"""
    out = home / "values" / name(game, None, None, "own")
    if C.Path(f"{out}.json").exists():
        return
    c = case(game, arms)
    seeds = {a: [r for b, r in c.nets if b == a] for a in arms}
    job = home / "school" / name(game, None, None, "own")
    K.pack(job, dict(out=f"{out}-raw", about=dict(game=game), parts=[dict(name=a, pt=f"{K.part(game, a)}.pt", seeds=seeds[a]) for a in arms]), inputs=c.g.X, ok=c.g.ok)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch("own", job)
    x, _ = K.kept(f"{out}-raw")
    y, _ = K.kept(f"{out}-raw-play")
    off = max(np.abs(np.where(c.g.ok, y[f"{a}-{r}"], 0) - n).max() for (a, r), n in c.nets.items())
    assert off < 1e-5, f"{game}: the weights don't play the stored play, off by {off}"
    K.keep(out, {f"{a}-{r}": x[f"{a}-{r}"] * c.g.unit for a, r in c.nets}, game=game, off=float(off), says="value of each place for the seat that acts there, payoffs of range 2")
    for tail in ("-raw", "-raw-play"):
        for e in (".f64", ".json"):
            C.Path(f"{out}{tail}{e}").unlink()
    job.unlink()


def lesson(home, game, arms, runs, out, passes=None):
    """runs: [(name, network, by, rate, seed)]"""
    c = case(game, arms)
    g, about = c.g, dict(game=game, says="value of each state for seat 1, payoffs of range 2")
    drawn = [g.lesson(c.nets[key]) for _, key, _, _, _ in runs]
    job = home / "school" / out.name
    K.pack(job, dict(out=str(out), about=about, runs=[dict(name=n, by=by, rate=rate, start=8100 + seed, games=18100 + seed) for n, _, by, rate, seed in runs], **({"passes": passes} if passes else {})), inputs=g.pictures(),
           sign=np.where(g.at_once, 1, 1 - 2 * g.keys[:, 2]), state=g.state, value=g.v, ends=np.stack([x[0] for x in drawn]), flag=np.stack([x[1] for x in drawn]), up=drawn[0][2], exact=np.stack([c.exact(key)[0] for _, key, _, _, _ in runs]), often=np.stack([learns(g, *x) for x in drawn]))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch("teach", job)
    job.unlink()


def taught(home, game, arms):
    out = home / "values" / name(game, None, None, "taught")
    if not C.Path(f"{out}.pt").exists():
        assert RATE, "first the tries"
        lesson(home, game, arms, [(f"{a}-{r}", (a, r), "games", RATE, 10 * k + r) for k, a in enumerate(arms) for r in K.SEEDS], out)


def by_exact(home, game, arms, way):
    out = home / "values" / name(game, None, None, way)
    if not C.Path(f"{out}.pt").exists():
        assert RATE, "first the tries"
        lesson(home, game, arms, [(f"{arms[0]}-1", (arms[0], 1), CAUSES[way], RATE, 1)], out)


def errors(c, key, told):
    """How wrong a value is, root mean squares in payoffs of range 2. state: the states' worths. move: the worths of a place's moves one turn ahead, less their mean as N plays them. Of these, lead: the moves whose exact lead is over 0;
    other: all the rest. true_ before a name: the exact leads themselves, for size. _visits: a state or place by how often it comes up in N's own games; _alike: all alike. A place's moves always alike; only places with a choice"""
    g, N = c.g, c.nets[key]
    T, Q = c.exact(key)
    rms = lambda z, w: float(np.sqrt((w * z ** 2).sum() / w.sum()))         # noqa: E731
    out, v = {}, g.state_visits(N)
    if told[0] == "states":
        out = dict(state_visits=rms(told[1] - T, v), state_alike=rms(told[1] - T, np.ones(g.states)), state_mean=float((v * (told[1] - T)).sum() / v.sum()))
    d, t = g.leads(N, g.worths(N, told) - Q), g.leads(N, Q)
    alike = g.ok / g.ok.sum(1, keepdims=True) * g.choice[:, None]
    for which, mask in (("move", g.ok), ("lead", t > 1e-12), ("other", t <= 1e-12)):      # 1e-12: a move as good as N's play doesn't lead by rounding
        for how, w in (("visits", alike * g.visits(N)[:, None] * mask), ("alike", alike * mask)):
            out |= {f"{which}_{how}": rms(d, w), f"true_{which}_{how}": rms(t, w)}
    return out


# ---------------------------------------------------------------- players


PLAYERS = ("N", "J", "Q", "Soft", "S", "SQ", "S-weak", "S-in", "S-right", "S-known")


def told(home, game, arm, seed, worths):
    if worths == "exact":
        return None
    x, _ = K.kept(home / "values" / name(game, None, None, "own" if worths == "seats" else worths))
    return ("seats" if worths == "seats" else "states", x[f"{arm}-{seed}"])


def score(home, game, arms, arm, seed, worths):
    out = home / "scores" / (name(game, arm, seed, worths) + ".csv")
    if out.exists():
        return
    c = case(game, arms)
    g, N, begun = c.g, c.nets[arm, seed], time.process_time()
    other, end = c.nets[arm, 3 - seed], told(home, game, arm, seed, worths)
    Q = g.worths(N, end)
    J, notes, x = g.jump(N, Q), {}, {"N": N}
    x["J"], x["Q"], x["Soft"] = J, K.mixed(N, J), g.soft(N, Q)
    for player, how in (("S", {}), ("S-weak", dict(pull=K.WEAK)), ("S-in", dict(opt_out=False)), ("S-right", dict(right=True)), ("S-known", dict(known=True))):
        x[player], notes[player] = g.solved(N, end, **how)
    x["SQ"], notes["SQ"] = K.mixed(x["S"], J), notes["S"]
    base, against = g.perfect(N), g.win(N, other)
    wrong = errors(c, (arm, seed), end) if end else {}
    head = dict(family=g.family, game=game, arm=arm, seed=seed, worths=worths)
    rows = [dict(head, player=p, base=base, perfect=g.perfect(x[p]), wins=g.win(x[p], N), other=g.win(x[p], other) - against, gap=max((n[2] for n in notes.get(p, ())), default=0.0), passes=max((n[3] for n in notes.get(p, ())), default=0))
            for p in PLAYERS]
    K.keep(home / "plays" / name(game, arm, seed, worths), {p: x[p] for p in PLAYERS}, **head)
    if wrong:
        C.write(home / "scores" / (name(game, arm, seed, worths) + ".json"), json.dumps(head | wrong))
    C.table(out, [dict(r, seconds=round(time.process_time() - begun, 2)) for r in rows])


# ---------------------------------------------------------------- stages


def pieces(games, what, arms_of=arms):
    """[(kind, function, its arguments, file that says it is there)] in the order in which they run"""
    out = []
    for g in games:
        a = arms_of(g)
        if what == "gate":
            if K.family_of(g) != "goofspiel":
                out += [("score", score, (g, a, a[0], r, "exact")) for r in K.SEEDS]
            continue
        if what == "cause":
            for way in CAUSES:
                out += [(way, by_exact, (g, a, way)), ("score", score, (g, a, a[0], 1, way))]
            continue
        out += [("own", own, (g, a)), ("taught", taught, (g, a))]
        out += [("score", score, (g, a, b, r, w)) for b in a for r in K.SEEDS for w in WORTHS]
    return out


def there(home, piece):
    kind, _, args = piece
    if kind == "score":
        g, _, arm, seed, worths = args
        return (home / "scores" / (name(g, arm, seed, worths) + ".csv")).exists()
    return C.Path(home / "values" / name(args[0], None, None, kind)).with_name(name(args[0], None, None, kind) + (".pt" if kind != "own" else ".json")).exists()


def price(kind, family=None):
    rows = [json.loads(x) for x in TOOK.read_text().splitlines()] if TOOK.exists() else []
    x = [r["cpu"] for r in rows if r["kind"] == kind and family in (None, r["family"])]
    return sum(x) / len(x) if x else PRICE[kind]


def do(home, todo):
    turn = C.Turn()
    for kind, f, args in todo:
        family = K.family_of(args[0])
        turn.piece(price(kind, family))
        before = C.JOB.seconds()
        f(home, *args)
        with open(TOOK, "a") as x:
            x.write(json.dumps(dict(kind=kind, family=family, worths=args[4] if kind == "score" else None, cpu=round(C.JOB.seconds() - before, 2), home=home.name, piece=name(args[0], *(args[2:] if kind == "score" else (None, None, kind))))) + "\n")
    turn.end()


def cause_games():
    """The games of the extra run: all, or the first two of each family if all don't fit into the budget (fewer games rather than fewer passes). Decided once"""
    f, games = K.HOME / "cause.json", K.fresh()
    if not f.exists():
        assert all(there(K.HOME, p) for p in pieces(games, "rest")), "first the rest"
        cost = 1.15 * sum(price(p[0], K.family_of(p[2][0])) for p in pieces(games, "cause"))
        n = 4 if C.spent() + cost <= C.MOST else 2
        C.write(f, json.dumps(dict(games_a_family=n, cost_of_all=round(cost), spent=round(C.spent()), games=[g for family in K.FAMILIES for g in K.fresh(family)[:n]])))
    return json.loads(f.read_text())["games"]


def left():
    total = 0
    for what in ("gate", "rest", "cause"):
        x = [p for p in pieces(K.fresh(), what) if not there(K.HOME, p)]
        if what == "rest":
            x = [p for p in x if p not in pieces(K.fresh(), "gate")]
        n = {k: sum(p[0] == k for p in x) for k in PRICE}
        cost = sum(price(p[0], K.family_of(p[2][0])) for p in x)
        total += cost
        print(f"{what:6} missing: " + ", ".join(f"{v} {k}" for k, v in n.items() if v) + f"; about {cost:.0f} core-seconds")
    print(f"about {total:.0f} core-seconds to come, {C.spent():.0f} spent, stop at {C.MOST:.0f}")


def tries():
    """The rate: by the error on new games. Expected, without the luck of a sample: the mean squared gap between value and exact worth over the states that learn in new games of the same kind; a sample of new games beside it"""
    home, rows = K.HOME / "tries", []
    for game in TRIES:
        a = ("used:P",)
        C.leave_if_quiet(60)
        with C.lock(60):
            T = {}
            for tail, rates in ((None, RATES[:3]), ("0.01", RATES[3:])):     # the fourth on its own, with the same starts and the same games
                out = home / "values" / name(game, tail)
                if not C.Path(f"{out}.pt").exists():
                    lesson(home, game, a, [(f"P-{r}-{rate}", (a[0], r), "games", rate, r) for rate in rates for r in K.SEEDS], out)
                T |= K.kept(out)[0]
            c = case(game, a)
            for r in K.SEEDS:
                N = c.nets[a[0], r]
                exact = c.exact((a[0], r))[0]
                drawn = c.g.lesson(N)
                w = learns(c.g, *drawn)
                sample = new_games(c.g, *drawn, 200_000, np.random.default_rng([81, r]))
                for rate in RATES:
                    t = T[f"P-{r}-{rate}"]
                    z, v, u = sample
                    rows.append(dict(game=game, seed=r, rate=rate, error=float(np.sqrt((w * (t - exact) ** 2).sum() / w.sum())), new_games=float(np.average((t[z] - v) ** 2, weights=u)), best_possible=float(np.average((exact[z] - v) ** 2, weights=u)), **errors(c, (a[0], r), ("states", t))))
    C.table(C.RESULTS / "t81-tries.csv", rows)
    for rate in RATES:
        x = [r for r in rows if r["rate"] == rate]
        print(f"rate {rate}: error on new games, geometric mean {np.exp(np.mean([np.log(r['error']) for r in x])):.4f} (" + ", ".join(f"{r['error']:.4f}" for r in x) + "); in a sample: " + ", ".join(f"{r['new_games'] - r['best_possible']:.5f}" for r in x)
              + "; states alike " + ", ".join(f"{r['state_alike']:.3f}" for r in x) + "; moves alike " + ", ".join(f"{r['move_alike']:.3f}" for r in x) + "; moves by visits " + ", ".join(f"{r['move_visits']:.3f}" for r in x))


def learns(g, ends, flag, up, power=1):
    """Weight of each state's lessons in a game, on average: as often as it comes up (power 2: the mean of the squared weight)"""
    w = np.diff(np.r_[0, ends])[:, None] * np.column_stack([np.cumprod((1 - flag)[:, ::-1], 1)[:, ::-1], np.ones(g.E)]) * up ** power
    on = g.state >= 0
    return np.bincount(g.state[on], w[on], g.states)


def new_games(g, ends, flag, up, n, rng):
    """(state, result, weight) of n new games, as t81_value.played draws them"""
    e = np.minimum(np.searchsorted(ends, rng.random(n) * ends[-1], side="right"), g.E - 1)
    clean = np.column_stack([np.cumprod((rng.random((n, g.steps)) >= flag[e])[:, ::-1], 1)[:, ::-1], np.ones(n)]) > 0
    i, t = np.nonzero((g.state[e] >= 0) & clean)
    return g.state[e][i, t], g.v[e][i], up[e][i, t]


def rehearse():
    """One used game a family with both arms, seed by seed as later. Of the cards no weights with the stronger pull were kept, so there PPO's alone"""
    home = K.HOME / "rehearsal"
    for game in USED.values():
        a = ("used:P", "used:S")[:1 if K.family_of(game) == "cards" else 2]
        todo = pieces([game], "rest", lambda g: a) + pieces([game], "cause", lambda g: a)
        do(home, [p for p in todo if not there(home, p) and (K.family_of(game) == "dice" or "met" not in (p[0], p[2][-1]))])      # the second way of the extra run on dice alone
    rows = [json.loads(x) for x in TOOK.read_text().splitlines()]
    for family in K.FAMILIES:
        print(family, {k: round(float(np.mean([r["cpu"] for r in rows if (r["kind"], r["family"]) == (k, family)])), 2) for k in PRICE if any((r["kind"], r["family"]) == (k, family) for r in rows)})


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("tries", "time", "left", "gate", "rest", "cause"):
        sys.exit(__doc__)
    if what == "left":
        sys.exit(left())
    K.begin(f"run {what}")
    if what in ("tries", "time"):
        dict(tries=tries, time=rehearse)[what]()
    else:
        if not (K.HOME / "GO-GATE").exists():                               # GO alone is for the training of the Goofspiels
            sys.exit("the coordinator hasn't said go for the gate")
        do(K.HOME, [p for p in pieces(cause_games() if what == "cause" else K.fresh(), what) if not there(K.HOME, p)])
    print(f"{C.spent() + C.JOB.seconds() - C.JOB.noted:.0f} core-seconds of {C.MOST:.0f}")
