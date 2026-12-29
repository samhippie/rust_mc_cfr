"""Topic T4 of the theory branch: the runs. Plan: topics/theory/batch-01/T4.md in the docs repository. Read by th04_read.py.

    python experiments/th04_run.py list              the parts, and which are done
    python experiments/th04_run.py PART ...          runs these parts, about a minute each. What is done is skipped
    python experiments/th04_run.py all 0             every second part (all 1: the others), for the two slots of th_slot.py
    python experiments/th04_run.py table             collects everything into results/th04-passes.csv.gz and results/th04-rare.csv
    python experiments/th04_run.py look              the rivals' settings and small first looks, on test seeds (935,000 to 935,099) -> results/th04-look*

A part keeps its errors at every look, and both players' plays at each game's first look below the line, in F:/claude-hdd-scratch/theory/T04/PART.npz.
Before the coordinator's go only `look` may run.
"""
import csv
import gzip
import io
import os
import sys
import time

from th04_games import *

HOME, RESULTS = "F:/claude-hdd-scratch/theory/T04", os.path.dirname(os.path.abspath(__file__)) + "/../results"
FORGET = replace(HALF, alpha=1.25)                                # first rival: sums times t^1.25 / (t^1.25 + 1). Chosen on the look games
WARM = dict(passes=30, share=2, clock=False)                      # second rival, chosen there, too (results/th04-look-settings.csv)
ONE, MORE = 12, 24                                                # draws of each family with one move, with several
DIAL = (0.1, 0.2, 0.4, 0.7, 1.0, 1.4, 2.0, 3.0)
LOOK = False                                                      # True: test seeds


def seed(kind, family, draw):
    """One move from 930,000, several moves 931,000, rare events 932,000, the dial 933,000, lots 933,500, random opponents 934,000"""
    first = dict(one=930000, more=931000, rare=932000, dial=933000, lot=933500, opponents=934000)
    return 935040 + draw if LOOK else first[kind] + 100 * family + draw


def arms(games, family, opponents):
    """(name, games with their trees, rule, state to go on from, passes already paid, seconds to draw one game's trees)"""
    lots = np.random.default_rng(seed("lot", 0, family))
    trees = {}
    for name, how in (("flat", None), ("fitted", fitted), ("derived", derived), ("halving", lambda V: halving(range(len(V))))):
        begun = time.perf_counter()
        trees[name] = [ask(g, how, None if opponents is None else opponents + 2 * d) for d, g in enumerate(games)] if how else None
        yield name, Many(games, trees[name]), HALF, None, 0.0, (time.perf_counter() - begun) / len(games)
    yield "lot", Many(games, [[{k: by_lot(t, lots) for k, t in q.items()} for q in pair] for pair in trees["fitted"]]), HALF, None, 0.0, 0.0
    yield "forget", Many(games), FORGET, None, 0.0, 0.0
    if opponents is None:
        many, state, paid = warm(games, HALF, **WARM)
        yield "warm", many, state.rule, state, paid, 0.0


def keep(out, name, many, rule, most, stop, state=None, paid=0.0, drawn=0.0):
    begun = time.perf_counter()
    at, e, plays = race(many, rule, most, stop, state)
    out |= {f"{name}|at": at + paid, f"{name}|errors": e.astype("f4"), f"{name}|seconds": np.array([drawn, (time.perf_counter() - begun) / at[-1] / many.count])}
    out |= {f"{name}|plays{p}": plays[p] for p in (0, 1)}


def one(family, sizes=(16, 64, 256)):
    """Set 1: everybody moves once. Half prediction to 0.1% of the payoff range"""
    f, out = list(ONE_MOVE).index(family), {}
    for n in sizes[:2] if LOOK or family in ("first-price", "all-pay") else sizes:      # with four private values 256 is too large
        games = [one_move(family, n, seed("one", f, d)) for d in range(4 if LOOK else ONE)]
        for name, many, rule, state, paid, drawn in arms(games, f, None):
            keep(out, f"{n}|{name}", many, rule, 5000 if n < 256 else 2000, 1e-3, state, paid, drawn)
    return out


def uc(family, sizes=(16, 64)):
    """Set 1 with UC, by the lab's program, to 10^-6: flat and fitted"""
    f, out = list(ONE_MOVE).index(family), {}
    for n in sizes[:1] if family in ("first-price", "all-pay") else sizes:
        games = [one_move(family, n, seed("one", f, d)) for d in range(4 if LOOK else ONE)]
        for name in ("flat", "fitted"):
            files = [f"{HOME}/{os.getpid()}-{d}.tree" for d in range(len(games))]
            for path, g in zip(files, games):
                write(path, g.tree(), ask(g, fitted) if name == "fitted" else [{}, {}])
            text = G.lab("run", "--games", ",".join("file:" + p for p in files), "--algos", UC, "--est", "full", "--steps", 5000, "--points", 20, "--stop", 1e-6, "--jobs", 1)
            rows = list(csv.DictReader(io.StringIO(text)))
            for d, path in enumerate(files):
                mine = [r for r in rows if r["game"] == "file:" + path]
                out[f"{n}|{name}|{d}"] = np.array([[float(r[c]) for c in ("steps", "nash_conv", "nash_conv_last", "seconds")] for r in mine])
                os.remove(path)
    return out


def more(family):
    """Set 2: several decisions. The trees come from the values against 16 random players"""
    f, out = list(SEVERAL).index(family), {}
    games = [SEVERAL[family](seed("more", 2 if family == "seen sizes" else f, d)) for d in range(4 if LOOK else MORE)]      # the draws of hidden sizes
    for name, many, rule, state, paid, drawn in arms(games, 20 + f, seed("opponents", f, 0)):
        keep(out, f"0|{name}", many, rule, 5000, 1e-3, state, paid, drawn)
    return out


def dial(k):
    """k groups of k actions a player, members eps times as far apart as the groups: flat, player 0's groups asked first, both players' groups asked
    first. `foretold`: flat's passes over this arm's by the law, for each game"""
    draws, out = 4 if LOOK else 48 if k == 4 else 24, {}
    drawn = [planted(k, k, eps, np.random.default_rng(seed("dial", k // 4, d))) for eps in DIAL for d in range(draws)]
    games = [Shot(A / np.ptp(A)) for A, _ in drawn]
    for name in ("flat", "one", "both"):
        trees = [[own[0] if name != "flat" else flat(k * k), own[1] if name == "both" else flat(k * k)] for _, own in drawn]
        keep(out, f"{k * k}|{name}", Many(games, [[{0: t} for t in pair] for pair in trees]), HALF, 30000 if k == 4 else 5000, 1e-6 if k == 4 else 1e-3)
        out[f"{k * k}|{name}|foretold"] = np.array([spread(g.pay[0, :, 0], t) for g, t in zip(games, trees)])
    return out


EVENTS = {"one": (["EN", "NE"], {0.1: 5000, 0.0316: 10000, 0.01: 30000}), "both": (["LN", "NL", "NN"], {0.1: 20000, 0.0316: 300000, 0.01: 20000})}
LINES = 10.0 ** -np.arange(1, 6)


def events(which):
    """Rare events. PDCFR+ as it stands, averages weighted by the pass. For each line and game the wait: the first look after the last one at which the
    event's own error, in the event's payoffs, was at or above the line. Looks every pass, later every 400th part of the passes so far. `split`: whoever
    answers two questions in one move is asked the usual one first, then the event's. `law`: ln 10 / (weakest rotation)^2 with the regret sums reached"""
    who, plan = EVENTS[which]
    draws, out = 2 if LOOK else 12, {}
    parts = [(w, draw_event(seed("rare", PATTERNS.index(w), d))) for w in who for d in range(draws)]
    for eps, most in plan.items():
        if LOOK and which == "both" and eps == 0.0316:
            continue
        built = [rare(w, eps, *p) for w, p in parts]
        games, alone = [b[0] for b in built], Many([b[1] for b in built])
        out[f"{eps}|foretold"] = np.array([passes_a_digit(b[0], b[2]) for b in built])
        pairs = [[{k: ((0, 1), (2, 3)) for k, n in enumerate(s.count) if n == 4} for s in g.side] for g in games]
        for arm in ("one move", "split"):
            many = Many(games, pairs if arm == "split" else None)
            state, wait, look = G.State(many, replace(G.RULES["pdcfr+"], gamma=1)), np.ones((2, len(LINES), len(games))), 1
            while state.t < (most if arm == "one move" else 5000):
                state.step()
                if state.t >= look:
                    look = state.t + max(1, state.t // 400)
                    e = np.stack([alone.errors(x) / eps for x in plays(many, state)])
                    wait = np.where(e[:, None] >= LINES[:, None], look, wait)
                    if (e[1] < 1e-7).all() and (e[0] < 1e-2).all():
                        break
            out |= {f"{eps}|{arm}|wait": wait, f"{eps}|{arm}|end": np.array([state.t])}
            if arm == "one move":
                out[f"{eps}|law"] = np.array([np.log(10) / G.couplings(g, b[2], [np.maximum(S, 1e-15) for S in sums])[-1] ** 2
                                              for g, b, sums in zip(games, built, reached(many, state, games))])
    return out | {"who": np.array([w for w, _ in parts])}


PARTS = {f"one-{f}": (one, f) for f in ONE_MOVE} | {f"more-{f}": (more, f) for f in SEVERAL} | {"dial-16": (dial, 4), "dial-64": (dial, 8)} \
    | {f"events-{w}": (events, w) for w in EVENTS} | {f"uc-{f}": (uc, f) for f in ONE_MOVE}
place = lambda part: f"{HOME}/{'look-' if LOOK else ''}{part.replace(' ', '-')}.npz"


def run(part):
    if os.path.exists(place(part)):
        return
    begun, (work, what) = time.perf_counter(), PARTS[part]
    out = work(what)
    os.makedirs(HOME, exist_ok=True)
    fresh = place(part) + f".{os.getpid()}.npz"
    np.savez_compressed(fresh, **out)
    os.replace(fresh, place(part))
    print(f"{part}: {time.perf_counter() - begun:.1f} s", flush=True)


def table():
    """One row for each game, arm and line: the first look with an error below it, for the better of average and last strategy, and for each alone"""
    rows, rare_rows = [], []
    for part, (work, what) in PARTS.items():
        if not os.path.exists(place(part)):
            continue
        z = np.load(place(part))
        if work is events:
            for eps in [e for e in EVENTS[what][1] if f"{e}|law" in z]:
                for arm in ("one move", "split"):
                    for g, w in enumerate(z["who"]):
                        rare_rows.append([w, g, eps, arm] + [f"{z[f'{eps}|{c}'][g]:.6g}" for c in ("foretold", "law")] + [int(z[f"{eps}|{arm}|end"][0])]
                                         + z[f"{eps}|{arm}|wait"][:, :, g].astype(int).ravel().tolist())
            continue
        for key in z.files:
            n, *arm = key.split("|")
            if work is uc:
                at, e, ways, took = z[key][:, 0], z[key][:, None, 1:3], [(int(arm[1]), 0)], (0, z[key][-1, 3] / z[key][-1, 0])
                arm = ["UC " + arm[0]]
            elif arm and arm[-1] == "errors":
                at, e, took = z[f"{n}|{arm[0]}|at"], z[key], z[f"{n}|{arm[0]}|seconds"]
                ways = [(d, d) for d in range(e.shape[1])]
            else:
                continue
            law = np.log(z[f"{n}|flat|foretold"] / z[f"{n}|{arm[0]}|foretold"]) if work is dial else None
            for line in (1e-2, 1e-3, 1e-6):
                if line == 1e-6 and work is not uc and part != "dial-16":
                    continue
                first = first_below(at, e, line)
                for draw, g in ways:
                    rows.append([part, n, draw, arm[0], line] + [f"{v:.6g}" for v in first[g]] + [f"{at[-1]:.6g}"] + [f"{v:.3g}" for v in took] + ["" if law is None else f"{law[draw]:.4f}"])
    os.makedirs(RESULTS, exist_ok=True)
    with gzip.open(f"{RESULTS}/th04-{'look' if LOOK else 'passes'}.csv.gz", "wt", newline="") as f:
        csv.writer(f).writerows([["part", "actions", "draw", "arm", "line", "better", "average", "last", "end", "seconds to draw", "seconds a pass", "log gain foretold"]] + rows)
    with open(f"{RESULTS}/th04-{'look-' * LOOK}rare.csv", "w", newline="") as f:
        csv.writer(f).writerows([["who", "game", "eps", "arm", "foretold", "law", "end"] + [f"{w} {x:g}" for w in ("average", "last") for x in LINES]] + rare_rows)
    print(len(rows), "rows,", len(rare_rows), "of rare events")


def settings():
    """The two rivals on 28 look games (four draws of each family with alike actions, 64 actions): what makes them fastest to 0.1%?"""
    from th04_read import band
    games = {f: [one_move(f, 64, seed("one", 0, d)) for d in range(4)] for f in ALIKE}
    ways = {"flat": lambda g: (Many(g), HALF, None, 0.0)}
    for a, c in ((0.5, 5), (1, 5), (1, 2), (1.25, 5), (1.5, 5), (1.75, 5), (2, 5)):
        ways[f"forget: exponent {a}, average t^{c}"] = lambda g, a=a, c=c: (Many(g), replace(HALF, alpha=a, gamma=c), None, 0.0)
    for passes, share, clock in ((30, 4, True), (100, 4, True), (30, 4, False), (100, 4, False), (10, 4, False), (30, 2, False), (30, 8, False), (30, 16, False)):
        ways[f"warm: {passes} passes, n/{share} groups, clock {'goes on' if clock else 'begins anew'}"] = \
            lambda g, w=(passes, share, clock): (lambda many, state, paid: (many, state.rule, state, paid))(*warm(g, HALF, *w))
    rows, first = [["setting", "median passes", "flat over it", "not there after 3,000"]], None
    for name, way in ways.items():
        took = []
        for f in ALIKE:
            many, rule, state, paid = way(games[f])
            at, e, _ = race(many, rule, 3000, 1e-3, state)
            took.append(first_below(at + paid, e, 1e-3)[:, 0])
        took = np.concatenate(took)
        logs = np.log(np.minimum(took, 3000))
        first = logs if first is None else first
        rows.append([name, f"{np.median(took):.0f}", band(first - logs), int(np.isinf(took).sum())])
    with open(f"{RESULTS}/th04-look-settings.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)


def look():
    global LOOK
    LOOK = True
    if not os.path.exists(f"{RESULTS}/th04-look-settings.csv"):
        settings()
    for part in PARTS:
        run(part)
    table()


if __name__ == "__main__":
    what = sys.argv[1:] or ["list"]
    if what == ["look"]:
        look()
    elif what == ["table"]:
        table()
    elif what == ["list"]:
        print("\n".join(f"{'done' if os.path.exists(place(p)) else '-':5} {p}" for p in PARTS))
    else:
        for part in list(PARTS)[int(what[1])::2] if what[0] == "all" else what:
            run(part)
