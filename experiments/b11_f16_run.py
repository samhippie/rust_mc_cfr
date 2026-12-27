"""Follow-up F16 of batch 11: must the value behind a solved turn be told both hands, or only be accurate?            (C:/Users/Sam/.venvs/cfr-lab)

    python b11_f16_run.py time          the first game of each family, both seeds: taught, scored, timed (they count, and stay)
    python b11_f16_run.py run           everything that is missing
    python b11_f16_run.py left          what is missing and what it will cost. Computes nothing
    python b11_f16_run.py accuracy      the table of the values' errors from the pieces that are there. No player's score is read

Plan: research_topics_11/follow-ups.md, F16, in claude-scratch. Topic 81's modules are only imported. Its twelve fresh games, its stored networks at the usual pull (arm P, two seeds), its solves and its scorer (t81_run.score, so all of its
players; the line asks for S). Everything goes to HOME = F:/claude-hdd-scratch/rust_mc_cfr-lab/b11-f16; topic 81's folder is read, never written. Nothing here prints a score.

TWO NEW KINDS OF WORTHS
  onehand      a value network of its own that is told the seat's own hand and what is public. Topic 81's teaching of `taught` with the same settings (two layers of 64, rate 0.01, 200 passes of 4,000 games of the network against itself, the
               same starts and the same games), but the other seat's hand is blanked in the picture of each state; so the state looks the same to it whatever the other holds. A state teaches the seat that moves next, as before; in
               Goofspiel, where both move next, each of the two from its own side (`taught` learns seat 1's side only, as it is one number for both). So every place after a seat's first gets its lessons.
               The value belongs to a place. The solve asks it as topic 81 asked the network's own value ("seats"): half the value of my next place, half that of the foe's next place with a minus sign, the real payoff for a seat that has none
  taught-off   topic 81's stored `taught` value plus a normal error of 0.1 in each state, fixed for each game and network. AS IN t81_own.py, which drew it anew for every turn that is solved (seat p's decision number k): all of p's
               places, all endings and all solves of that turn see the same error of a state. Where a state ends two turns (Goofspiel: always one of each seat; cards: a few) it has two errors, one in each

FILES   values/GAME-onehand.{f64,json}: by place, for the seat that acts there, nan at first places (never asked, never taught); GAME-onehand-states.{f64,json,pt}: what the teaching wrote (by state, last and averaged weights; Goofspiel: seat 1's
        side, then seat 2's). values/GAME-taught-off: `P-SEED turn p-k`, by state, for seat 1. plays/ and scores/GAME-P-SEED-WORTHS as in topic 81. accuracy/GAME.json. cpu.jsonl, took.jsonl
"""

import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
import t81_core as K
import t81_run as R
from t81_core import C

import numpy as np

TOPIC = "b11-f16"
C.BUDGET[TOPIC] = 0.3 * 3600
C.use(TOPIC)
HOME, OLD = C.HOME, K.HOME                                                  # OLD: topic 81's, only read
assert HOME.name == TOPIC and OLD.name == "t81"
ARMS, SD, WORTHS = ("P",), 0.1, ("onehand", "taught-off")
PRICE = {"onehand": 12, "taught-off": 1, "score": 4, "accuracy": 3}         # core-seconds, before they are measured


def begin(what):
    C.use(TOPIC)
    C.CORE, C.LOCK = 20, C.DATA / "lock20"
    os.environ["T51_CORE"] = "20"
    C.begin(what)
    print(f"{what}: {C.spent():.0f} core-seconds of {C.MOST:.0f} so far", flush=True)


def torch(job):
    p = subprocess.run([C.TORCH, str(C.Path(__file__).with_name("b11_f16_value.py")), "teach", str(job)], capture_output=True, creationflags=C.IDLE)
    if p.returncode:
        raise SystemExit(p.stderr.decode(errors="replace")[-1500:])


# ---------------------------------------------------------------- one hand


def hidden(g):
    """The inputs of a place that only its seat knows. Dice: the die. Cards: the own card (the next five are the open one). Goofspiel: the cards left and the own bid of each past turn (who won it is open)"""
    if g.family == "dice":
        return np.arange(1, 5)
    if g.family == "cards":
        return np.arange(3, 8)
    return np.r_[5:9, 9:13, 16:20, 23:27]


def views(g, X=None):
    """What a one-handed value sees -> (inputs, sign, place): a row for each state, in Goofspiel first seat 1's, then seat 2's. The layout is t81_core.Game.pictures', so the network has the same size and the same start"""
    X, (a, b, p) = g.X if X is None else X, g.keys.T
    blank = X.copy()
    blank[:, hidden(g)] = 0
    if g.at_once:
        one, two = np.tile([1.0, 0.0], (len(a), 1)), np.tile([0.0, 1.0], (len(a), 1))
        return np.vstack([np.hstack([X[a], blank[b], one]), np.hstack([X[b], blank[a], two])]), np.repeat([1, -1], len(a)), np.r_[a, b]
    return np.hstack([X[a], blank[b // g.A], np.eye(g.A)[b % g.A], np.column_stack([p == 0, p == 1]).astype(float)]), 1 - 2 * p, a


def lesson(game, arms, runs, out, hands, passes=None):
    """t81_run.lesson for hands = 2 (its inputs, nothing else) and 1; without the exact worths, which `by games` doesn't use. runs: [(name, network, by, rate, seed)]"""
    c = R.case(game, arms)
    g = c.g
    x, sign, _ = views(g) if hands == 1 else (g.pictures(), np.where(g.at_once, 1, 1 - 2 * g.keys[:, 2]), None)
    drawn = [g.lesson(c.nets[key]) for _, key, _, _, _ in runs]
    assert all(by == "games" for _, _, by, _, _ in runs)
    job = HOME / "school" / out.name
    K.pack(job, dict(out=str(out), about=dict(game=game, hands=hands, says="value of each state for seat 1, payoffs of range 2"), twice=bool(hands == 1 and g.at_once), runs=[dict(name=n, by=by, rate=rate, start=8100 + seed, games=18100 + seed) for n, _, by, rate, seed in runs],
                        **({"passes": passes} if passes else {})), inputs=x, sign=sign, state=g.state, value=g.v, ends=np.stack([d[0] for d in drawn]), flag=np.stack([d[1] for d in drawn]), up=drawn[0][2])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch(job)
    job.unlink()


def by_place(g, x, own=True):
    """What the teaching wrote (for each view, for seat 1) -> the value of each place for the seat that acts there. Each place takes its first view's number, so it can't differ by the other's hand even in rounding; -> (values, the largest difference between views of a place)"""
    _, sign, place = views(g)
    v = x * sign
    out = np.full(g.n, np.nan)
    out[place[::-1]] = v[::-1]
    return out, float(np.abs(out[place] - v).max())


def onehand(home, game):
    out = home / "values" / R.name(game, None, None, "onehand")
    if C.Path(f"{out}.json").exists():
        return
    raw = out.with_name(out.name + "-states")
    lesson(game, ARMS, [(f"P-{r}", ("P", r), "games", R.RATE, r) for r in K.SEEDS], raw, 1)
    g = R.case(game, ARMS).g
    x = {k: by_place(g, v) for k, v in K.kept(raw)[0].items() if "last" not in k}
    assert set(x) == {"P-1", "P-2"}
    K.keep(out, {k: v for k, (v, _) in x.items()}, game=game, off=max(d for _, d in x.values()), says="value of each place for the seat that acts there, payoffs of range 2, told its own hand and what is public; nan: a seat's first place, never asked")


# ---------------------------------------------------------------- two hands and an error


class ByTurn:
    """`told` for t81_core: worths by state, a table of its own for each solved turn. (t81_run.errors looks at told[0]: with "by turn" it measures the moves and leaves the states out)"""

    def __init__(s, tables):
        s.tables = tables                                                   # seats x decisions x states, for seat 1

    def __call__(s, g, p, k, e):
        return g.end(p, k, e, ("states", s.tables[p, k]))

    def __getitem__(s, i):
        return ("by turn", s.tables)[i]


def with_errors(g, V, sd, key):
    return V + sd * np.random.default_rng(key).standard_normal((2, g.D, g.states))


def taught(game, arm, seed):
    """Topic 81's stored value"""
    return K.kept(OLD / "values" / R.name(game, None, None, "taught"))[0][f"{arm}-{seed}"]


def off(home, game, sd=SD):
    out = home / "values" / R.name(game, None, None, "taught-off")
    if C.Path(f"{out}.json").exists():
        return
    g, i = R.case(game, ARMS).g, K.fresh().index(game)
    tables = {r: with_errors(g, taught(game, "P", r), sd, [1116, i, r]) for r in K.SEEDS}
    K.keep(out, {f"P-{r} turn {p}-{k}": tables[r][p, k] for r in K.SEEDS for p in (0, 1) for k in range(g.D)}, game=game, sd=sd, seeds={r: [1116, i, r] for r in K.SEEDS},
           says="topic 81's taught value plus the error, by state, for seat 1; `turn p-k`: as told to the solve of seat p's decision number k (both from 0)")


def told(home, game, arm, seed, worths):
    """In place of t81_run.told"""
    values = lambda home, what: K.kept(home / "values" / R.name(game, None, None, what))[0]      # noqa: E731
    if worths == "exact":
        return None
    if worths == "seats":
        return "seats", values(OLD, "own")[f"{arm}-{seed}"]
    if worths == "taught":
        return "states", taught(game, arm, seed)
    if worths == "onehand":
        return "seats", values(home, "onehand")[f"{arm}-{seed}"]
    assert worths == "taught-off"
    x, g = values(home, "taught-off"), R.case(game, ARMS).g
    return ByTurn(np.stack([[x[f"{arm}-{seed} turn {p}-{k}"] for k in range(g.D)] for p in (0, 1)]))


R.told = told


# ---------------------------------------------------------------- how accurate


def at_ends(g):
    """For each solved turn: (seat, decision, endings that go on after it, the state each is in then, its column in g.state)"""
    for p in (0, 1):
        for k in range(g.D):
            e = np.flatnonzero(g.L[p] > k)
            if len(e):
                z = g.end(p, k, e, ("states", 1e6 + np.arange(g.states)))
                e, z = e[z > 1e5], (z[z > 1e5] - 1e6).astype(int)
                if len(e):
                    yield p, k, e, z, (g.state[e] == z[:, None]).argmax(1)


def distance(g, N, end):
    """Root mean square of what the solves are told about a state, less its exact worth. For `seats` and `onehand` a state's worth is the mean over the ways on from it, as N plays them: that is how the solve weighs them. Each state counts as often
    as N's games meet it, in every turn that ends in it"""
    T, v, later, top, low = g.exact_states(N), g.state_visits(N), g.after(N), 0.0, 0.0
    for p, k, e, z, t in at_ends(g):
        w = later[e, t]
        m = np.bincount(z, w, g.states)
        on = m > 0
        d = np.bincount(z, w * g.end(p, k, e, end), g.states)[on] / m[on] - T[on]
        top, low = top + (v[on] * d ** 2).sum(), low + v[on].sum()
    return float(np.sqrt(top / low))


def best_onehand(c, key):
    """What the lessons of `onehand` are worth on average at each place: no value told one hand can be nearer to them -> (worths, weights)"""
    g, N = c.g, c.nets[key]
    _, sign, place = views(g)
    w, T = R.learns(g, *g.lesson(N)), g.exact_states(N)
    w, T = np.tile(w, len(place) // g.states), np.tile(T, len(place) // g.states)
    m = np.bincount(place, w, g.n)
    return np.divide(np.bincount(place, w * sign * T, g.n), m, out=np.full(g.n, np.nan), where=m > 0), m


def accuracy(home, game):
    out = home / "accuracy" / (C.file_of(game) + ".json")
    if out.exists():
        return
    c, rows = R.case(game, ARMS), []
    g = c.g
    for r in K.SEEDS:
        N, (best, w) = c.nets["P", r], best_onehand(c, ("P", r))
        V = told(home, game, "P", r, "onehand")[1]
        on = w > 0
        row = {x: distance(g, N, told(home, game, "P", r, x)) for x in ("exact", "taught", "onehand", "taught-off", "seats")}
        assert row["exact"] < 1e-12
        rows.append(dict(row, family=g.family, game=game, seed=r, onehand_at_best=distance(g, N, ("seats", best)), onehand_from_its_best=float(np.sqrt((w[on] * (V - best)[on] ** 2).sum() / w.sum()))))
    C.write(out, json.dumps(rows, indent=1))


# ---------------------------------------------------------------- stages


def pieces(games):
    out = []
    for g in games:
        out += [("onehand", onehand, (g,)), ("taught-off", off, (g,))]
        out += [("score", R.score, (g, ARMS, "P", r, w)) for r in K.SEEDS for w in WORTHS]
        out += [("accuracy", accuracy, (g,))]
    return out


def there(piece):
    kind, _, (game, *rest) = piece
    if kind == "score":
        return (HOME / "scores" / (R.name(game, *rest[1:]) + ".csv")).exists()
    return (HOME / "accuracy" / (C.file_of(game) + ".json") if kind == "accuracy" else HOME / "values" / (R.name(game, None, None, kind) + ".json")).exists()


def price(kind, family):
    f = HOME / "took.jsonl"
    x = [r["cpu"] for r in map(json.loads, f.read_text().splitlines()) if (r["kind"], r["family"]) == (kind, family)] if f.exists() else []
    return sum(x) / len(x) if x else PRICE[kind]


def do(todo):
    turn = C.Turn()
    for kind, f, args in todo:
        family = K.family_of(args[0])
        turn.piece(price(kind, family))                                     # looks for STOP
        before = C.JOB.seconds()
        f(HOME, *args)
        with open(HOME / "took.jsonl", "a") as x:
            x.write(json.dumps(dict(kind=kind, family=family, cpu=round(C.JOB.seconds() - before, 2), piece=R.name(args[0], *(args[2:] if kind == "score" else (None, None, kind))))) + "\n")
    turn.end()


def left():
    x = [p for p in pieces(K.fresh()) if not there(p)]
    cost = sum(price(p[0], K.family_of(p[2][0])) for p in x)
    print({k: sum(p[0] == k for p in x) for k in PRICE}, f"missing, about {cost:.0f} core-seconds; {C.spent():.0f} spent, stop at {C.MOST:.0f}")
    return cost


def table():
    rows = [r for f in sorted((HOME / "accuracy").glob("*.json")) for r in json.loads(f.read_text())]
    C.table(HOME / "accuracy.csv", rows, ["family", "game", "seed", "taught", "onehand", "taught-off", "seats", "onehand_at_best", "onehand_from_its_best"])
    for f in K.FAMILIES:
        x = [r for r in rows if r["family"] == f]
        if x:
            rms = lambda k: float(np.sqrt(np.mean([r[k] ** 2 for r in x])))      # noqa: E731
            print(f"{f:9} {len(x)} runs: " + ", ".join(f"{k} {rms(k):.3f}" for k in ("taught", "onehand", "taught-off", "seats")) + f" | a one-handed value at its best {rms('onehand_at_best'):.3f}; onehand from that, by place {rms('onehand_from_its_best'):.3f}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("time", "run", "left", "accuracy"):
        sys.exit(__doc__)
    if what in ("left", "accuracy"):
        left() if what == "left" else table()
        sys.exit()
    x = json.loads((HOME / "tests/tested.json").read_text())
    assert x["go"] and x["sha"] == {n: C.sha(C.Path(__file__).with_name(n)) for n in x["sha"]}, "the tests come first"
    begin(what)
    games = K.fresh()
    assert len(games) == 12
    todo = [p for p in pieces([K.fresh(f)[0] for f in K.FAMILIES] if what == "time" else games) if not there(p)]
    cost = sum(price(p[0], K.family_of(p[2][0])) for p in todo)
    if C.spent() + cost > C.MOST:
        sys.exit(f"STOP: about {cost:.0f} more core-seconds would pass {C.MOST:.0f}")
    do(todo)
    print(f"{what} done: {C.spent() + C.JOB.seconds() - C.JOB.noted:.0f} core-seconds of {C.MOST:.0f}")
