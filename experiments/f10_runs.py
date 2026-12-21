"""Topic 10 follow-up 1: the `lab run` batches for the response test for growth

    python experiments/f10_runs.py PART [PART ...]

Binary: the pinned copy of this round's lab (BIN), built from 8f277c3 plus /pacegrowtest and
`lab cycle --kick` (src/lab/solver.rs, cli.rs; diff next to it, f10-src.diff). Existing rules run
exactly as on 8f277c3 (results/f10-defaults.txt). Every run is one full-pass `lab run --jobs 1`
process, scored with the default (precise) NashConv, checkpoints 4 a decade, 50,000 iterations.

Rounding copies are the game scaled by K (`+scale:K`, exact in real arithmetic for every rule here,
experiments/rep_shift.py), K = 1, 1 +- 1e-10, 1 +- 2e-10 (topic 14's SCALES5).

Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse):
  UCF     pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  GROW    UCF + /pacegrow:8:10:1.5 (topic 14's)
  GTMEAN  UCF + /pacegrow:8:10:3/pacegrowtest:10:1.5:10: follow-up 1's test as written (W = 10,
          Q = 1.5, block 10 W, k afresh as the mean of clipped per-pass fits), growth by 3 so that
          Q / F = 0.5 leaves room between a self-caused gain (ratio 1/3) and the floor (ratio 1)
  GTPOOL  UCF + /pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double: the variant the model
          (experiments/f10_models.py grow) kept to at most 2 lifts on noise: pooled fits over 20
          moving passes, growth by 4, the block doubled after each undo

Games: GAMES10, follow-up 1's five (the rounding re-check's) and topic 14's other GROW losses; and
FROZEN12, the 12 stalled games PMU froze in E18 (10x behind UNDO at 50,000 and moving less than
an order between 5,623 and 50,000, ending between 4e-9 and 4e-5: derived from results/e17-long and
e18-pmu-long in analysis/f10_grow.py); 6 games are in both, so 16 in all.

Parts:
  ucf        UCF on the 16 games, 5 copies
  growcheck  GROW on duel:seed=24 (K = 1) and signal:seed=9 (K = 1.0000000001): rows of
             results/f14-growref.csv to reproduce
  grow       GROW on the (game, copy) pairs of the 16 x 5 that f14-growref lacks
  gtmean     GTMEAN on the 16 games, 5 copies
  gtpool     GTPOOL on the 16 games, 5 copies

Processes: at most JOBS (8), fewer when the machine is busy (rep_shift.allowed()), all at
below-normal priority. Parts on F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/parts/<part>/; merged into
results/f10-<part>.csv.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

BIN = os.environ.get("F10_LAB", "F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/bin/lab-8f277c3+f10.exe")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/parts")
BELOW_NORMAL = 0x00004000
SCALES5 = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
GROW = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5{T}"
GTMEAN = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:3/pacegrowtest:10:1.5:10{T}"
GTPOOL = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double{T}"
FIVE = ["signal:seed=9", "leduc+noise:0.1:953+skew:2:122", "duel:seed=53", "duel:seed=64", "duel:seed=24"]
OTHER = ["duel:seed=35", "duel:seed=56", "duel:seed=68", "goofspiel:4:order=random:info=winners:payoff=points", "signal:seed=34"]
GAMES10 = FIVE + OTHER
FROZEN12 = ["duel:seed=10", "duel:seed=24", "duel:seed=27", "duel:seed=35", "duel:seed=55", "duel:seed=56", "duel:seed=64",
            "duel:seed=68", "duel:seed=9", "goofspiel:4:order=random:info=winners:payoff=points",
            "signal:seed=280+mistake:30:0.5:335+noise:0.03:555", "signal:seed=554+mistake:30:1:257"]
GAMES16 = list(dict.fromkeys(GAMES10 + FROZEN12))
STEPS = 50_000


def scaled(game, k):
    return game if k == "1" else f"{game}+scale:{k}"


def growref_have():
    d = pd.read_csv(RESULTS / "f14-growref.csv.gz", usecols=["game", "rule", "steps"])
    d = d[(d.rule == GROW) & (d.steps >= STEPS)]
    return set(d.game)


def tasks_of(part):
    if part == "ucf":
        return [(scaled(g, k), UCF, STEPS) for g in GAMES16 for k in SCALES5]
    if part == "growcheck":
        return [("duel:seed=24", GROW, STEPS), ("signal:seed=9+scale:1.0000000001", GROW, STEPS)]
    if part == "grow":
        have = growref_have()
        return [(scaled(g, k), GROW, STEPS) for g in GAMES16 for k in SCALES5 if scaled(g, k) not in have]
    if part == "gtmean":
        return [(scaled(g, k), GTMEAN, STEPS) for g in GAMES16 for k in SCALES5]
    if part == "gtpool":
        return [(scaled(g, k), GTPOOL, STEPS) for g in GAMES16 for k in SCALES5]
    raise SystemExit(f"unknown part {part}\n{__doc__}")


def run_parts(parts_given):
    """every part's runs in one pool, longest first (nodes x steps); each part merged at the end"""
    size = rep_shift.sizes()
    jobs = []
    for part in parts_given:
        for i, t in enumerate(tasks_of(part)):
            jobs.append((part, i, t))
    jobs.sort(key=lambda j: -size.get(j[2][0].split("+scale")[0], 1e7) * j[2][2])
    lock = threading.Lock()
    state = {"running": 0, "done": 0}
    limit = [rep_shift.allowed(0)]
    stamp = [time.time()]
    start = time.time()

    def path(tag, i, ext):
        d = PARTS / tag
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{i}.{ext}"

    def done_already(tag, i, task):
        p = path(tag, i, "csv")
        if not p.exists():
            return False
        d = pd.read_csv(p)
        gs, rule, steps = task
        return len(d) > 0 and d.game.iloc[0] == gs and d.rule.iloc[0] == rule and d.steps.max() >= steps

    def worker(tag, i, task):
        gs, rule, steps = task
        tmp, out = path(tag, i, "tmp"), path(tag, i, "csv")
        if tmp.exists():
            tmp.unlink()
        t0 = time.time()
        subprocess.run([BIN, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps),
                        "--points", "4", "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                       creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        tmp.replace(out)
        with lock:
            state["running"] -= 1
            state["done"] += 1
            print(f"  {state['done']}/{len(jobs)} {tag}: {gs} {rule[:90]} {time.time() - t0:.1f}s", flush=True)

    threads = []
    for tag, i, task in jobs:
        if done_already(tag, i, task):
            with lock:
                state["done"] += 1
            continue
        while True:
            if time.time() - stamp[0] > 120:
                with lock:
                    running = state["running"]
                limit[0] = rep_shift.allowed(running)
                stamp[0] = time.time()
            with lock:
                if state["running"] < limit[0]:
                    state["running"] += 1
                    break
            time.sleep(0.5)
        th = threading.Thread(target=worker, args=(tag, i, task))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    for part in parts_given:
        n = len(tasks_of(part))
        frames = [pd.read_csv(path(part, i, "csv")) for i in range(n) if path(part, i, "csv").exists()]
        d = pd.concat(frames, ignore_index=True)
        out = RESULTS / f"f10-{part}.csv"
        d.to_csv(out, index=False)
        print(f"{part}: {len(frames)} of {n} runs, wrote {out} ({len(d)} rows), "
              f"{d.groupby('run_id').seconds.max().sum() / 3600:.2f} process-hours", flush=True)
    print(f"all: {time.time() - start:.0f}s", flush=True)


def main():
    rep_shift.lower_priority()
    run_parts(sys.argv[1:])


if __name__ == "__main__":
    main()
