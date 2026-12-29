"""Topic T1, weak holds: the runs. Plan and lines: topics/theory/batch-01/T1.md. What they say by the lines: th01_read.py.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who T01 --most 600 -- $PY experiments/th01_run.py look 500       # goes on where it was, for 500 s
    ... th01_run.py test 550                                     # the deciding runs, after the opening. Again until it says: all done
    ... th01_run.py look 60 --only signal-079,leduc-018          # these trees alone

A JOB is a tree and a dose: its own payoffs (dose 0), or these with normal noise on every payoff, `dose` times the payoff range in
size. Trees whose solution leaves a player free where play gets to have doses 0, 1e-2, 1e-3, 1e-4 and 1e-5, the others 0 and 1e-3.
One draw of noise a tree, the same at all its doses but for the size. Every fourth tree of up to 2,500 nodes also has the "dose" -1:
independent normal payoffs in place of its own. For each job, in this order:
    1. half prediction, pass by pass, until the error of its current play is 1e-4 of the payoff range (pass T0, at most EARLY)
    2. from that state alone the forecast (th_slow.Course): when does the error get to each of LINES? It is written to the file
       told-HALF.jsonl, and the file is closed
    3. only then the same rule by the lab's program, from the start to PASSES (bit for bit the same run), and at doses 0, 1e-3 and
       -1 RSHALF and UC. Into came-HALF.jsonl
Both files are under HOME, a line [key, row] a job, key "tree dose". Errors are NashConv over the payoff range of the game that is run.
If the forecast's program fails or takes more than MOST seconds, its row says so under `failed`, nothing is told, and the rules run all the
same (OPEN.md, 3).
"""

import io
import json
import math
import msvcrt
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import th_games as G
import th_pool as P
import th_slow as S

HOME = Path("F:/claude-hdd-scratch/theory/T01")
HALF = G.Rule(alpha=2.3, floor=True, theta=0.5, gamma=5)         # pdcfr+/guess:cur:1:0.5
SEEDS = {"look": 921_100, "test": 925_000}                       # plus the tree's number in the pool's table
DOSES, FRESH = (0.0, 1e-2, 1e-3, 1e-4, 1e-5), -1.0
START, LINES = 1e-4, (1e-5, 1e-6, 1e-7)                          # errors
EARLY, PASSES = 3_000, 100_000
MOST = 120                                                       # the processor's seconds for one forecast. The look half's longest: 4


def jobs(half):
    """[(tree, dose)], small trees first, all doses of a tree together"""
    t = P.table()
    t = t[t.half == half].sort_values("nodes", kind="stable")
    free = dict(zip(t.index, t.free_path0 + t.free_path1 > 0))
    some = set(t.index[t.nodes <= 2500][::4])
    return [(tree, d) for tree in t.index for d in (DOSES if free[tree] else (0.0, 1e-3)) + (FRESH,) * (tree in some)]


def called(tree, dose, half):
    seed = SEEDS[half] + P.pool().index.get_loc(tree)
    return P.fresh(tree, seed) if dose == FRESH else P.noisy(tree, dose, seed) if dose else P.name_of(tree)


def tell(game):
    """The forecast of one job, from the run's first passes, or {T0, error, failed: why}"""
    e, out = [], dict(T0=EARLY, error=math.inf)
    try:
        state = G.run(game, HALF, EARLY, lambda t, state: e.append(game.nash_conv(game.plans(state.current())) / game.range) or e[-1] <= START, exact=True)
        out = dict(T0=state.t, error=e[-1])
        if e[-1] > START:
            return out
        c = S.Course(game, *S.start(state), PASSES, 0.1 * LINES[-1] * game.range, seconds=MOST)
        if not np.isfinite(c.error).all():
            raise FloatingPointError("the forecast's error isn't a number")
        lines = np.array(LINES) * game.range
        return out | dict(slide=(state.t + c.reaches(lines)).tolist(), told=(state.t + c.reaches(lines, HALF.theta)).tolist(), high=c.high,
                          settled=state.t + c.settled, last=c.h[-1].tolist(), clock=[float(v) for v in c.clock],
                          way=[float(v) / game.range for v in c.error], highs=[float(h.max(initial=0.0)) for h in c.h])
    except Exception as problem:
        return out | dict(failed=f"{type(problem).__name__}: {problem}")


def go_on(name, game, dose):
    """What the rules do from the start to PASSES: {rule: [passes, error of the average, of the current play]}"""
    rules = {"half prediction": P.RULES["half prediction"]} | ({r: P.RULES[r] for r in ("RSHALF", "UC")} if dose in (0.0, 1e-3, FRESH) else {})
    out = {}
    for rule, lab in rules.items():                              # it stops once the average is 1,000 times below the last line
        text = G.lab("run", "--games", name, "--algos", lab, "--est", "full", "--steps", PASSES, "--points", 25, "--jobs", 1,
                     "--stop", repr((1e-3 if rule == "half prediction" else 0.5) * LINES[-1] * game.range))
        got = pd.read_csv(io.StringIO(text), comment="#")
        out[rule] = [got.steps.tolist()] + [(got[c] / game.range).tolist() for c in ("nash_conv", "nash_conv_last")]
    return out


def main(half, seconds, only=None):
    start, told, came = time.time(), P.Lines(HOME / f"told-{half}.jsonl"), P.Lines(HOME / f"came-{half}.jsonl")
    todo = [(t, d) for t, d in jobs(half) if (only is None or t in only) and not (f"{t} {d:g}" in told and f"{t} {d:g}" in came)]
    P.check_open({t for t, _ in todo})
    for n, (tree, dose) in enumerate(todo):
        if time.time() - start > seconds:
            print(f"{len(todo) - n} jobs left")
            return
        key, name = f"{tree} {dose:g}", called(tree, dose, half)
        game, t = G.Game.lab(name), time.perf_counter()
        if key not in told:
            told.add(key, tell(game) | dict(seconds=time.perf_counter() - t))
            if "failed" in told[key]:
                print(f"{key}: the forecast failed, {told[key]['failed']}", flush=True)
        t = time.perf_counter()
        if key not in came:
            came.add(key, dict(rules=go_on(name, game, dose), seconds=time.perf_counter() - t))
    print("all done")


if __name__ == "__main__":
    warnings.simplefilter("ignore")                              # runs that go on for ever divide by tiny sums now and then
    if len(sys.argv) < 3 or sys.argv[1] not in SEEDS:
        sys.exit(__doc__)
    HOME.mkdir(parents=True, exist_ok=True)
    with open(HOME / f"{sys.argv[1]}.lock", "a") as f:
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            sys.exit("running already")
        main(sys.argv[1], float(sys.argv[2]), set(sys.argv[4].split(",")) if sys.argv[3:4] == ["--only"] else None)
