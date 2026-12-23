"""Topic 36, P10: the other end of the coupling, fixed (amendments 18 and 23)

    python experiments/t36_end.py check      is each changed game what it should be (t36_fix.test), and its traits -> results/t36-end-check.csv, t36-end-traits.csv
    python experiments/t36_end.py runs       every run, up to 200,000 iterations                                   -> results/t36-end.csv.gz
    python experiments/t36_end.py table      the table from the stored files

The infosets of SETS, player 1's, become chance moves with the shares of the centre of the largest supports, as in version (f) of t36_fix; nothing else changes.
On `leduc:cap=1+mistake:15:1:1876`, UCF and pdcfr+, copies 1 to 5, with t36_fix's checkpoints, stop and columns. `cpu`: the binary's processor time in seconds.
Parts are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t36/end, one a run. JOBS (6 at most) at a time, idle priority, t34_runs' guard, HOURS core-hours of processor time.
"""
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import t36_fix as F
import t36_games as G
import t36_kick as K
import t36_runs as R
from t34_runs import room, training

SETS = {"e4": (2, 6, 82, 104), "e5": (2, 6, 82, 104, 110)}
RULES, HOME, JOBS, HOURS = ("UCF", "pdcfr+"), G.HOME / "end", min(6, int(os.environ.get("JOBS", 6))), 0.06


def jobs():
    return [(F.LOSING, r, v, k) for r in RULES for v in SETS for k in range(1, 6)]


def part(j):
    return HOME / f"{j[1].replace('+', '')}-{j[2]}-{j[3]}.json"


def run(j):
    p = part(j)
    if p.exists():
        return True
    if not R.clear(HOURS):
        return False
    game, rule, version, copy = j
    raw, d = G.nudge(F.built(game, SETS[version], ()), copy), HOME / f"{p.stem}-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    a = [R.LAB, "run", "--jobs", 1, "--games", f"file:{raw.save(d / 'game.tree')}", "--algos", R.RULES.get(rule, rule), "--est", "full", "--steps", F.MOST, "--at", ",".join(map(str, F.AT)), "--stop", repr(1e-12 * raw.range),
         "--out", d / "curve.csv", "--events", d / "events.csv"]
    start = time.time()
    q = subprocess.Popen(list(map(str, a)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=G.IDLE)
    said = q.communicate()[1]
    if q.returncode:
        raise RuntimeError(f"{j}: {said[-400:]}")
    c, cpu = pd.read_csv(d / "curve.csv", comment="#").sort_values("steps"), K.processor(q)
    F.empty(d)
    F.keep(p, dict(steps=c.steps.tolist(), answer=(c.nash_conv / raw.range).tolist(), last=(c.nash_conv_last / raw.range).tolist(), seconds=time.time() - start, cpu=cpu))
    with R.LOCK:
        R.SEEN["spent"] += cpu
    return True


def runs():
    if (now := training() or 0.0) > 24.7:
        print(f"training at {now:.1f} s an iteration: not started")
        return 1
    HOME.mkdir(parents=True, exist_ok=True)
    R.SEEN["spent"], start = sum(json.loads(p.read_text())["cpu"] for p in HOME.glob("*.json")), time.time()
    F.built(F.LOSING, SETS["e4"], ()), F.built(F.LOSING, SETS["e5"], ())     # once, before the threads
    with ThreadPoolExecutor(many := min(JOBS, room())) as pool:
        ok = list(pool.map(run, jobs()))
    print(f"{sum(ok)} of {len(ok)} runs, {R.SEEN['spent'] / 3600:.4f} core-hours of processor time in all, {many} processes for {time.time() - start:.0f} s; training at {training() or 0:.1f} s")
    rows = []
    for j in jobs():
        if part(j).exists():
            c = json.loads(part(j).read_text())
            steps, both = np.array(c["steps"]), np.log10(np.maximum(np.minimum(c["answer"], c["last"]), 1e-16))
            r = dict(zip(("game", "rule", "version", "copy"), j)) | {f"at{n // 1000}": both[steps <= n + F.LATE][-1] for n in (10_000, 50_000, 200_000)}
            r |= {f"to{k}": steps[both <= -k][0] if (both <= -k).any() else np.nan for k in (6, 9, 11)}
            rows.append(r | dict(steps=steps[-1], last=math.log10(max(c["last"][-1], 1e-16)), answer=math.log10(max(c["answer"][-1], 1e-16)), cpu=c["cpu"]))
    pd.DataFrame(rows).to_csv(R.RESULTS / "t36-end.csv.gz", index=False)
    return table() or (0 if all(ok) else 1)


def table():
    d = pd.read_csv(R.RESULTS / "t36-end.csv.gz")
    old = pd.read_csv(R.RESULTS / "t36-fix.csv.gz")
    d = pd.concat([d, old[(old.game == F.LOSING) & old.rule.isin(RULES) & old.version.isin(["nothing", "f"])]])
    print("solved: copies at or below 1e-11 by 200,000; the levels are medians of log10; `nothing` and `f` from t36-fix.csv.gz")
    print(d.groupby(["rule", "version"]).agg(copies=("copy", "size"), solved=("to11", "count"), at10=("at10", "median"), at50=("at50", "median"), at200=("at200", "median"), last=("last", "median"), to11=("to11", "median")).round(2).to_string())
    print(d[d.version.isin(list(SETS))].drop(columns="game").round(2).to_string(index=False))
    return 0


def check():
    todo = [(F.LOSING, fix, (), v) for v, fix in SETS.items()]
    d, t = pd.DataFrame(map(F.test, todo)), pd.DataFrame(map(F.measure, todo))
    d.to_csv(R.RESULTS / "t36-end-check.csv", index=False)
    t.to_csv(R.RESULTS / "t36-end-traits.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.drop(columns="game").T.to_string(float_format=lambda v: f"{v:.3g}"))
    print(t.drop(columns="game").T.to_string(float_format=lambda v: f"{v:.4g}"))
    for v, fix in SETS.items():
        print(v, {i: F.played(F.LOSING, i) for i in fix})
    return 0


if __name__ == "__main__":
    G.idle()
    stages = dict(check=check, runs=runs, table=table)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    sys.exit(stages[sys.argv[1]]())
