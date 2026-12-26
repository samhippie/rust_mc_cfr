"""Topic 83: its nine fresh games, their solutions, and the forecast of the check runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t83_games.py draw          -> results/t83-games.csv (every candidate and what became of it), HOME/games (the learner's files of the nine), HOME/rest (their rest points)
    python experiments/t83_games.py slow          the eleven that weren't at rest, once more, for a list of their own (amendment 9) -> HOME/slow/games and HOME/slow/rest
    python experiments/t83_games.py forecast      -> HOME/circles.jsonl and results/t83-forecast.txt, by the plan's renew_forecast_83.py. Before any arm runs

GAMES, three of each kind: `goofspiel:4:info=winners+noise:0.2:S`, `liars-dice:4+skew:0.5:S+noise:0.02:S` as in topic 72, `duel:seed=S` with 1,000 to 20,000 nodes as in follow-up F5. S from random.Random("t83 KIND").randrange(10000, 100000)
in their order, without repeats; the first three for which none of these reasons applies, looked at in this order
  name       the game, or its seed in this family, is in a result table of the lab, in the wiki's lists or in the notes of batches 10 and 11
  not built, size, choice (one seat has none)
  tree       of a game the lab knows
  settled    plain CFR's last strategy after 5,000 full passes is at most 1e-12 of the range
  twin       a used game has as many nodes and the same last error
  chase      under 5 pulls (amendment 1: asked of all nine)
  not at rest
AT REST: the solution (in turn, step 1, a copy every 100 passes, 3,000 passes) moves its worths in 3,000 MORE passes by less than a tenth of the drift that the check runs' noise makes; else the same with 6,000 passes; else the game is
passed over. Asked of both rest points, without and with 5% even play. `moves_in_a_run` stands beside it: how far the solution goes in 134 passes, which is the time (passes times step) a check run lasts; no line.
"""

import contextlib
import io
import json
import math
import random
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t75_runs as R                                                        # first: it sets topic 75's folder, t83_core then ours
import t83_core as K
from t83_core import C

import numpy as np

import t29_views
import t71_views as V

NOTES = C.Path("C:/Users/Sam/repos/claude-scratch")
TABLE, FORECAST, CIRCLES, SO_FAR = C.RESULTS / "t83-games.csv", C.RESULTS / "t83-forecast.txt", C.HOME / "circles.jsonl", C.HOME / "draw-so-far.csv"
KINDS = {"goofspiel": ("goofspiel:4:info=winners+noise:0.2:{0}", "G"), "dice": ("liars-dice:4+skew:0.5:{0}+noise:0.02:{0}", "D4"), "duel": ("duel:seed={0}", "duel")}
WANTED, NODES, MOST = 3, (1_000, 20_000), 750                                 # MOST: core-seconds after which the draw stops, so that enough is left for the runs
VIEWS = C.BIN / "t29_views-212e47f+turn.exe"                                # topic 71's, which knows dice and Goofspiel; only called
FULL = {"goofspiel": (738, 162), "dice": (1024, 512)}                       # places, and those with a choice


def chosen():
    return [r for r in C.rows_of(TABLE) if r["dropped"] == ""]


def used():
    """trees, {(nodes, last error): game}, names, {kind: seeds}"""
    have, twins, names = R.known()
    more = json.loads((C.DATA / "t71/known.json").read_text())
    have, names = more["trees"] | have, names | set(more["names"])
    for f in (R.CHOSEN, R.GAMES):                                           # `known` leaves topic 75's own out
        for r in C.rows_of(f):
            names.add(r["game"])
            if r.get("tree"):
                have.setdefault(r["tree"], r["game"])
            if r.get("cfr_last") and r.get("nodes"):
                twins[int(r["nodes"]), float(r["cfr_last"])] = r["game"]
    files = [*C.RESULTS.glob("*.csv"), *(NOTES / "wiki/games").glob("*.md"), *(NOTES / "research_topics_10").rglob("*.md"), *(NOTES / "research_topics_11").rglob("*.md")]
    text = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files) + "\n".join(names)
    seeds = {k: {int(s) for s in re.findall(rf"{word}[^\s,;|\"`]*?(?:noise|skew|mistake|drop|dup):[\d.:]*?(\d+)(?![\d.])", text)} for k, word in (("goofspiel", "goofspiel"), ("dice", "liars-dice"))}
    wiki = "\n".join(f.read_text(encoding="utf-8") for f in (NOTES / "wiki/games").glob("used-games*.md"))
    numbers = {int(x) for x in re.findall(r"\b\d{5}\b", wiki)}              # every five-digit number on the two pages, more than is needed: topic 72's seeds stand there without their names
    return have, twins, names, {k: s | numbers for k, s in seeds.items()} | {"duel": R.taken(names)}


def draws(label):
    rng, had = random.Random(label), set()
    while True:
        s = rng.randrange(10_000, 100_000)
        if s not in had:
            had.add(s)
            yield s


def solve(seed, path):
    """The two rest points -> what the table says of them, why the game doesn't count, the plays to keep, the eigenvalues"""
    g, begun = K.Game(path), time.process_time()
    plays, out, good = {}, {}, True
    for even, tail in ((0.0, ""), (K.EVEN, "_even")):
        rest, passes, before, after, still = K.solution(g, seed, even)
        near = []
        K.run(g, rest.logs, 134, K.STEP, K.EVERY, "in turn", even, seen=lambda t, x: near.append(rest.drift(x)) if t == 134 else None)      # noqa: B023
        out |= {f"passes{tail}": passes, f"before{tail}": before, f"after{tail}": after, f"moves_in_a_run{tail}": near[0], f"error{tail}": K.whole(g, rest.x)}
        plays["rest", even, passes, "play"], plays["rest", even, passes, "log"] = g.table(rest.x), g.table(rest.logs)
        good &= still
        if not even:
            J, slots = K.derivative(g, rest.x)
            circles = np.linalg.eigvals(J)
            h = circles.imag.max()
            step, N, b = K.setting(h) if h > 0 else (0, 0, 0)
            out |= dict(chase=h / K.PULL, step=step, N=N, b=b, moves=len(slots))
            if h < K.LEAST_CHASE:
                break
    out["ms"] = 1000 * (time.process_time() - begun)
    return out, "chase" if out["chase"] < 5 else "" if good else "not at rest", plays, circles


def prepare(kind, game, home):
    """The learner's file -> home/games"""
    if kind == "duel":
        t29_views.HOME = home
        with contextlib.redirect_stdout(io.StringIO()):
            t29_views.prepare(game)
    else:
        t = V.prepare(game, home / "games" / (C.file_of(game) + ".json"), VIEWS)
        assert (t.NI, int((t.nact > 1).sum())) == FULL[kind]


def keep(home, game, plays, circles):
    K.keep(home / "rest" / C.file_of(game), plays, game=game, pull=K.PULL, chase=float(circles.imag.max()), circles_real=circles.real.tolist(), circles=circles.imag.tolist())


def slow():
    home, turn, rows = C.HOME / "slow", C.Turn(), [r for r in C.rows_of(TABLE) if r["dropped"] == "not at rest"]
    assert len(rows) == 11
    for r in rows:
        turn.piece(12)
        prepare(r["kind"], r["game"], home)
        new, why, plays, circles = solve(int(r["seed"]), home / "games" / (C.file_of(r["game"]) + ".json"))
        assert why == "not at rest" and all(math.isclose(new[k], float(r[k]), rel_tol=1e-9) for k in ("chase", "before", "after", "error", "before_even", "after_even"))
        keep(home, r["game"], plays, circles)
        print(f"  {r['game']}: as in the table; chase {new['chase']:.2f} pulls, drift before over after {new['before'] / new['after']:.3f}, with 5% {new['before_even'] / new['after_even']:.3f}", flush=True)
    turn.end()


def draw():
    assert not TABLE.exists(), "the games are chosen"
    C.RESULTS.mkdir(exist_ok=True)
    turn, rows = C.Turn(), []
    turn.piece(60)
    have, twins, names, off = used()
    print({k: len(s) for k, s in off.items()}, "seeds taken by family,", len(have), "trees known", flush=True)
    if SO_FAR.exists():                                                     # it can be ended and goes on where it was
        rows = [{k: v for k, v in r.items() if v != "" or k == "dropped"} for r in C.rows_of(SO_FAR)]
        for r in rows:
            if "tree" in r:
                have.setdefault(r["tree"], r["game"])
            if "cfr_last" in r:
                twins[int(r["nodes"]), float(r["cfr_last"])] = r["game"]
    for kind, (name, _) in KINDS.items():
        old = [r for r in rows if r["kind"] == kind]
        got = sum(r["dropped"] == "" for r in old)
        for n, seed in enumerate(draws(f"t83 {kind}"), 1):
            if got == WANTED:
                break
            if n <= len(old):
                assert int(old[n - 1]["seed"]) == seed
                continue
            turn.piece(12)
            game = name.format(seed)
            r = dict(kind=kind, draw=n, seed=seed, game=game, dropped="")
            rows.append(r)
            if game in names or game in C.HELD or seed in off[kind]:
                r["dropped"] = "name"
                continue
            h, nodes, places, span, choice = R.look(game)
            r |= dict(nodes=nodes, places=places, tree=h if nodes else "", range=span)
            r["dropped"] = f"not built: {h}" if not nodes else "size" if not NODES[0] <= nodes <= NODES[1] else "choice" if not choice else f"tree of {have[h]}" if h in have else ""
            if nodes:
                have.setdefault(h, game)
            if not r["dropped"]:
                _, x = R.plain_cfr(game, span, nodes)
                same = [g for (k, y), g in twins.items() if k == nodes and math.isclose(x, y, rel_tol=1e-6)] if x > R.SETTLED else []
                r |= dict(cfr_last=x, dropped="settled" if not x > R.SETTLED else f"twin of {same[0]}" if same else "")
                twins[nodes, x] = game
            if not r["dropped"]:
                if kind == "duel":
                    rules = C.program(game, exe=t29_views.VIEWS).splitlines()[0]
                    r |= {k: re.search(rf"\b{k}: ([\w.]+)", rules)[1] for k in ("stages", "actions", "types", "see")}
                try:
                    prepare(kind, game, C.HOME)
                except AssertionError as e:                                 # its inputs can't tell two places apart: the lab's file can't hold it
                    r["dropped"] = f"not read: {e}"
                    continue
                more, r["dropped"], plays, circles = solve(seed, K.json_of(game))
                r |= more
                if r["dropped"]:
                    K.json_of(game).unlink()
                else:
                    keep(C.HOME, game, plays, circles)
                print(f"  {kind} draw {n}: {game}: {r['dropped'] or 'COUNTS'}; {nodes} nodes, chase {r['chase']:.2f} pulls, drift before over after {r['before'] / r['after']:.3f} at {r['passes']} passes"
                      + (f", with 5% {r['before_even'] / r['after_even']:.3f} at {r['passes_even']}" if "before_even" in r else ""), flush=True)
            got += r["dropped"] == ""
            C.table(SO_FAR, rows, COLUMNS)
            if C.spent() + C.JOB.seconds() - C.JOB.noted > MOST:
                turn.end()
                sys.exit(f"{MOST} core-seconds are used and the games aren't complete: {kind} has {got}")
    turn.end()
    C.table(TABLE, rows, COLUMNS)


COLUMNS = ("kind draw seed game dropped nodes places range tree cfr_last stages actions types see chase moves step N b passes error before after moves_in_a_run passes_even error_even before_even after_even moves_in_a_run_even ms").split()


def forecast():
    assert not (C.HOME / "runs").exists(), "an arm has run"
    lines = []
    for r in chosen():
        j = json.loads((C.HOME / "rest" / f"{C.file_of(r['game'])}.json").read_text())
        lines.append(json.dumps(dict(kind=KINDS[r["kind"]][1], game=r["seed"], im=j["circles"], re=j["circles_real"])))
    C.write(CIRCLES, "\n".join(lines) + "\n")
    p = subprocess.run([sys.executable, "-B", "research_topics_11/candidates/c-scripts/renew_forecast_83.py", str(CIRCLES)], cwd=NOTES, capture_output=True, text=True, encoding="utf-8", creationflags=C.IDLE, check=True)
    C.write(FORECAST, p.stdout)
    print(p.stdout)


if __name__ == "__main__":
    stages = dict(draw=draw, slow=slow, forecast=forecast)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    C.begin(f"games {sys.argv[1]}")
    stages[sys.argv[1]]()
    print(f"{C.spent():.0f} core-seconds before this script")
