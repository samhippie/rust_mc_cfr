"""Topic 83: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t83_run.py kicks           before any run: what exact linear steps say about each row of runs 2 and 3, from the very starts they will have -> results/t83-forecast-kicks.csv
    python experiments/t83_run.py rehearse        everything on three used games -> HOME/rehearsal, with the time
    python experiments/t83_run.py 2               from beside the solution, share 0.7, no even play, 6 N passes: at once and mean from one start, in turn from three -> results/t83-drift.csv
    python experiments/t83_run.py 1               from even play, 5% even play in the reference, 6 N passes -> results/t83-even.csv
    python experiments/t83_run.py 3               duels, at once, share 0.03, 0.4 b, 12 N passes, without and with 5% even play, three starts each -> results/t83-drift.csv
    python experiments/t83_run.py slow            run 1 on the eleven games that were passed over because they weren't at rest (amendment 9; t83_games.py slow first) -> results/t83-even-slow.csv, HOME/slow
    python experiments/t83_run.py dice            run 1 on the three dice games with the step from the chase at ALL places at run 1's rest point (amendment 10) -> results/t83-even-dice.csv, HOME/dice
They refuse to start before the forecast is committed. t83_read.py gives the verdicts; its sha256 at the start of run 1 is in HOME/reader-before-run-1.txt.

COLUMNS. `planned`: the hold in b as the plan names it; `hold` in passes; `really`: hold over b. t83-drift.csv: `start` 1 to 3; `drift_start`, `drift_end`, `ratio` of the two; `by_circles`: the plan's forecast; `by_kick`: exact linear steps from
this start (t83-forecast-kicks.csv). t83-even.csv: `average`: whole error of the play averaged by reach over the passes after N; `last`: mean whole error of the last play at ten passes over the last N; `floor`: whole error at the rest point
with 5% even play; `at_floor`: the average's error is within a tenth of it.
KEPT for others to score, places x actions as in the learner's files: HOME/rest/GAME (rest points: play and its log), HOME/runs/GAME-drift (run, way, planned hold, start, "start" or "end"), HOME/runs/GAME-even (way, planned hold, "average" or
"last", pass; "even" or "rest" with 5%). GAMES' FILES in HOME/games keep their own payoffs; everything here multiplies them by 2 over their range.
"""

import json
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t83_core as K
from t83_core import C

import numpy as np

GAMES, FORECAST, KICKS, DRIFT, AVERAGED = (C.RESULTS / f"t83-{x}" for x in ("games.csv", "forecast.txt", "forecast-kicks.csv", "drift.csv", "even.csv"))
USED = [("goofspiel", 57825, C.DATA / "t72/games/goofspiel_4_info_winners_noise_0.2_57825.json"), ("dice", 44630, C.DATA / "t72/games/liars_dice_4_skew_0.5_44630_noise_0.02_44630.json"), ("duel", 55245, C.DATA / "f5/games/duel_seed_55245.json")]
ARMS1 = [("at once", 0.4), ("at once", 1.6), ("at once", 4), ("in turn", 0.4), ("in turn", 4), ("mean", 0.4)]
SMALL = 0.03
exp = lambda logs: [np.exp(z) for z in logs]                                # noqa: E731


class Case:
    """One game with its rest points and circles"""

    def __init__(s, kind, seed, path, rest):
        s.kind, s.seed, s.g = kind, int(seed), K.Game(path)
        x = K.kept(rest, s.g)
        s.rest = {even: K.Rest(s.g, s.g.flat(next(v for k, v in x.items() if k[1] == even and k[3] == "log"))) for even in (0.0, K.EVEN)}
        s.passes = {k[1]: k[2] for k in x}
        s.circles = np.array(json.loads(open(f"{rest}.json").read())["circles"])
        s.chase = s.circles.max()

    def row(s, run, way, planned, share, even, times):
        step, N, b = K.setting(s.chase, share)
        hold = K.length(b, planned)
        n = K.holds(N, hold, times)
        return dict(run=run, kind=s.kind, seed=s.seed, game=s.g.name, way=way, even=even, share=share, chase=s.chase / K.PULL, step=step, N=N, b=b, planned=planned, hold=hold, really=hold / b, holds=n, passes=hold * n)

    def beside(s, run):
        """[(row, start's number, start)] of run 2 or 3"""
        plan = [("at once", 0.7, 0.0, f, 1) for f in K.HOLDS] + [("in turn", 0.7, 0.0, f, 3) for f in K.HOLDS] + [("mean", 0.7, 0.0, f, 1) for f in K.HOLDS] if run == 2 else [("at once", SMALL, even, 0.4, 3) for even in (0.0, K.EVEN)]
        for way, share, even, f, n in plan:
            for i, start in enumerate(K.starts(s.g, s.rest[even], s.seed)[:n], 1):
                yield s.row(run, way, f, share, even, 6 if run == 2 else 12) | dict(start=i), start


def cases(which=None):
    """The nine; or `used`, the rehearsal's; `slow`, those not at rest; `dice`, the three with their chase at all places"""
    if which == "slow":
        home = C.HOME / "slow"
        return [Case(r["kind"], r["seed"], home / "games" / (C.file_of(r["game"]) + ".json"), home / "rest" / C.file_of(r["game"])) for r in C.rows_of(GAMES) if r["dropped"] == "not at rest"]
    if which == "dice":
        them = [c for c in cases() if c.kind == "dice"]
        for c in them:
            c.chase = float(np.linalg.eigvals(K.Linear(c.g, c.rest[K.EVEN], K.EVEN).J).imag.max())
        return them
    if which == "used":
        return [Case(k, s, path, C.HOME / "rehearsal/rest" / C.file_of(path.stem)) for k, s, path in USED]
    return [Case(r["kind"], r["seed"], K.json_of(r["game"]), C.HOME / "rest" / C.file_of(r["game"])) for r in C.rows_of(GAMES) if r["dropped"] == ""]


def runs_of(case):
    return (2, 3) if case.kind == "duel" else (2,)


def kicks(them, path):
    rows, turn = [], C.Turn()
    for c in them:
        turn.piece(15)
        line = {even: K.Linear(c.g, c.rest[even], even) for even in ((0.0, K.EVEN) if c.kind == "duel" else (0.0,))}
        everywhere = {even: float(np.linalg.eigvals(x.J).imag.max()) for even, x in line.items()}
        for run in runs_of(c):
            for r, start in c.beside(run):
                x = line[r["even"]]
                r |= dict(by_circles=K.forecast(c.circles, r["step"], r["hold"], r["holds"], r["way"], r["even"]), by_kick=x.ratio(x.kick(start), r["step"], r["hold"], r["holds"], r["way"]),
                          chase_anywhere=everywhere[r["even"]] / K.PULL, share_anywhere=r["share"] * (everywhere[r["even"]] / c.chase) ** 2)
                rows.append(r)
        print(f"  {c.g.name}: chase {c.chase / K.PULL:.2f} pulls, at rare places and moves, too, {everywhere[0.0] / K.PULL:.2f}", flush=True)
    turn.end()
    C.table(path, rows)


def beside(case, run, known, folder):
    """Runs 2 and 3 of one game"""
    rows, plays = [], {}
    for r, start in case.beside(run):
        rest, x = case.rest[r["even"]], K.run(case.g, start, r["passes"], r["step"], r["hold"], r["way"], r["even"])["play"]
        r |= dict(drift_start=rest.drift(exp(start)), drift_end=rest.drift(x))
        r |= dict(ratio=r["drift_end"] / r["drift_start"], **known[run, case.g.name, r["way"], r["even"], r["planned"], r["start"]], rest_passes=case.passes[r["even"]])
        rows.append(r)
        plays[run, r["way"], r["planned"], r["even"], r["start"], "start"], plays[run, r["way"], r["planned"], r["even"], r["start"], "end"] = case.g.table(exp(start)), case.g.table(x)
    K.keep(folder / "runs" / f"{C.file_of(case.g.name)}-drift{run}", plays, game=case.g.name)
    return rows


def from_even(case, folder):
    """Run 1 of one game"""
    g, rows, floor, zero = case.g, [], K.whole(case.g, case.rest[K.EVEN].x), [t.even for t in case.g.seats]
    plays = {("even", 0, "even", 0): g.table(zero), ("rest", 0, "rest", case.passes[K.EVEN]): g.table(case.rest[K.EVEN].x)}
    for way, f in ARMS1:
        r = case.row(1, way, f, K.SHARE, K.EVEN, 6)
        N = round(r["N"])
        r["passes"] = passes = max(6 * N, 2 * r["hold"])                    # from here as in the plan's renew_even.py: not whole holds
        r["holds"], looks = passes / r["hold"], np.linspace(passes - N + 1, passes, 10).round().astype(int)
        x = K.run(g, g.even(), passes, r["step"], r["hold"], way, K.EVEN, average_from=N, looks=looks, seen=lambda t, x: plays.update({(way, f, "last", int(t)): g.table(x)}) if t in looks else None)      # noqa: B023
        plays[way, f, "average", passes] = g.table(x["average"])
        average = K.whole(g, x["average"])
        rows.append(r | dict(average=average, last=float(np.mean(x["errors"])), last_least=min(x["errors"]), last_most=max(x["errors"]), even_error=K.whole(g, zero), floor=floor, at_floor=int(abs(average / floor - 1) <= 0.1)))
    K.keep(folder / "runs" / f"{C.file_of(g.name)}-even", plays, game=g.name)
    return rows


def known(path):
    return {(int(r["run"]), r["game"], r["way"], float(r["even"]), float(r["planned"]), int(r["start"])): dict(by_circles=float(r["by_circles"]), by_kick=float(r["by_kick"])) for r in C.rows_of(path)}


def do(run, them, folder, drift, averaged, forecasts):
    turn, rows = C.Turn(), []
    for c in them:
        if run == 3 and c.kind != "duel":
            continue
        turn.piece(30)
        begun = time.process_time()
        new = from_even(c, folder) if run == 1 else beside(c, run, known(forecasts), folder)
        used = time.process_time() - begun
        rows += new
        print(f"  run {run}, {c.g.name}: {sum(r['passes'] for r in new):,} passes, {used:.1f} s, {1000 * used / sum(r['passes'] for r in new):.2f} ms a pass", flush=True)
    turn.end()
    path = averaged if run == 1 else drift
    if run != 1 and path.exists():
        old = [r for r in C.rows_of(path) if int(r["run"]) != run]
        rows = old + rows
    C.table(path, rows)


def committed():
    for f in (FORECAST, KICKS, GAMES):
        name = f.relative_to(C.ROOT).as_posix()
        good = [subprocess.run(["git", "-C", str(C.ROOT), *a, name], capture_output=True).returncode == 0 for a in (("ls-files", "--error-unmatch", "--"), ("diff", "--quiet", "HEAD", "--"))]
        assert all(good), f"{name} isn't committed as it stands"


def rehearse():
    home, turn = C.HOME / "rehearsal", C.Turn()
    for kind, seed, path in USED:
        turn.piece(20)
        g, plays = K.Game(path), {}
        for even in (0.0, K.EVEN):
            rest, passes, _, _, _ = K.solution(g, seed, even)
            plays["rest", even, passes, "play"], plays["rest", even, passes, "log"] = g.table(rest.x), g.table(rest.logs)
            if not even:
                circles = np.linalg.eigvals(K.derivative(g, rest.x)[0]).imag
        K.keep(home / "rest" / C.file_of(path.stem), plays, game=g.name, circles=circles.tolist())
    turn.end()
    them = cases("used")
    kicks(them, home / "kicks.csv")
    for run in (2, 1, 3):
        do(run, them, home, home / "drift.csv", home / "even.csv", home / "kicks.csv")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("kicks", "rehearse", "1", "2", "3", "slow", "dice"):
        sys.exit(__doc__)
    C.begin(f"run {what}")
    if what == "rehearse":
        rehearse()
    elif what == "kicks":
        assert not (C.HOME / "runs").exists(), "an arm has run"
        kicks(cases(), KICKS)
    elif what in ("slow", "dice"):
        committed()
        assert AVERAGED.exists(), "run 1 comes first"
        do(1, cases(what), C.HOME / what, None, C.RESULTS / f"t83-even-{what}.csv", None)
    else:
        committed()
        if what == "1":
            C.write(C.HOME / "reader-before-run-1.txt", f"{time.strftime('%Y-%m-%d %H:%M:%S')} {C.sha(C.ROOT / 'experiments/t83_read.py')}\n")
        do(int(what), cases(), C.HOME, DRIFT, AVERAGED, KICKS)
    C.note(f"run {what}")
    print(f"{C.spent():.0f} core-seconds in all")
