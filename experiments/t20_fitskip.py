"""Topic 20, the wider test of /fitskip (UCF whose gain fit leaves out a restart's own move) against UCF

    python experiments/t20_fitskip.py run PART [PART ...]     big4 | long69 | halfb
    python experiments/t20_fitskip.py merge PART [PART ...]   -> results/t20-PART.csv and .csv.gz

  big4     the four large games on which E17's undo won 6 orders or more: UCF and FITSKIP, copies
           i = 11 to 15 (the game scaled by 1 + i 1e-10), a checkpoint every 250 iterations; a run ends
           once the better of the answer and the last iterate is below 1e-12
  long69   FITSKIP on the 69 stalled games, 50,000; copies as experiments/n10_runs.py takes them
  halfb    FITSKIP on half B of the 192, 5,000; five copies

UCF's copies on the 69 and half B are the stored ones (analysis/n10_tables.py). One process of one
thread a run, below-normal priority, at most JOBS (6) at a time and fewer when the machine is busy.
Finished runs are skipped; while F:/claude-hdd-scratch/rust_mc_cfr-lab/t20/STOP exists none starts.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("JOBS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import n10_runs as n10  # noqa: E402

import pandas as pd  # noqa: E402

nr, rep_shift = n10.nr, n10.rep_shift
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t20")
LAB = str(HOME / "bin" / "lab-814bb49+t20.exe")
PARTS, STOP = HOME / "parts", HOME / "STOP"
UCF = n10.UCF
FITSKIP = UCF.replace("/pace:", "/fitskip/pace:", 1)
BIG4 = {"leduc:ranks=6:suits=4": 30_000, "leduc:ranks=9+mistake:10:0.5": 100_000, "leduc:ranks=10:independent=1": 50_000, "leduc:ranks=10:table=7": 50_000}


def tasks_of(part):
    if part == "big4":
        return [(nr.scaled(g, k), r, s) for g, s in BIG4.items() for k in range(11, 16) for r in (UCF, FITSKIP)]
    if part == "long69":
        return [(nr.scaled(g, k), FITSKIP, 50_000) for g in nr.stalled() for k in n10.copies69(g)]
    if part == "halfb":
        return [(nr.scaled(g, k), FITSKIP, 5_000) for g in nr.halves()[1] for k in nr.ks(5)]
    raise SystemExit(f"unknown part {part}\n{__doc__}")


def file_of(part, i):
    return PARTS / part / f"{i}.csv"


def run(parts):
    size = nr.sizes()
    jobs = [(p, i, t) for p in parts for i, t in enumerate(tasks_of(p))]
    # part by part in the order given, the longest runs first within each
    jobs.sort(key=lambda j: (parts.index(j[0]), -size.get(j[2][0].split("+scale")[0], 1e7) * j[2][2]))
    lock, start = threading.Lock(), time.time()
    state = dict(running=0, done=0, failed=0)
    limit, stamp = rep_shift.allowed(0), time.time()

    def worker(part, i, task):
        game, rule, steps = task
        out = file_of(part, i)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        args = [LAB, "run", "--jobs", "1", "--games", game, "--algos", rule, "--est", "full", "--steps", str(steps), "--out", str(tmp)]
        args += ["--at", ",".join(map(str, range(250, steps + 1, 250))), "--stop", "1e-12"] if part == "big4" else ["--points", "4"]
        t0 = time.time()
        r = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=0x4000)
        with lock:
            state["running"] -= 1
            if r.returncode or not tmp.exists():
                state["failed"] += 1
                print(f"  FAILED {part} {i} {game}: {r.stderr.strip()[:300]}", flush=True)
                return
            tmp.replace(out)
            state["done"] += 1
            last = pd.read_csv(out).sort_values("steps").iloc[-1]
            print(f"  {state['done']}/{len(jobs)} {part}: {game} {'FITSKIP' if rule == FITSKIP else 'UCF'} {min(last.nash_conv, last.nash_conv_last):.1e} "
                  f"at {int(last.steps)}, {time.time() - t0:.0f}s", flush=True)

    threads = []
    for part, i, task in jobs:
        if file_of(part, i).exists():
            state["done"] += 1
            continue
        while not STOP.exists():
            if time.time() - stamp > 120:
                limit, stamp = rep_shift.allowed(state["running"]), time.time()
            with lock:
                if state["running"] < limit:
                    state["running"] += 1
                    break
            time.sleep(0.5)
        if STOP.exists():
            print("STOP: no new runs", flush=True)
            break
        threads.append(threading.Thread(target=worker, args=(part, i, task)))
        threads[-1].start()
    for t in threads:
        t.join()
    print(f"all: {time.time() - start:.0f}s, {state['failed']} failed", flush=True)
    merge(parts)


def merge(parts):
    for part in parts:
        tasks = tasks_of(part)
        have = [pd.read_csv(file_of(part, i)) for i in range(len(tasks)) if file_of(part, i).exists()]
        if not have:
            continue
        d = pd.concat(have, ignore_index=True)
        out = nr.RESULTS / f"t20-{part}.csv"
        d.to_csv(out, index=False)
        nr.gzip_copy(out)
        print(f"{part}: {len(have)} of {len(tasks)} runs, {d.groupby(['game', 'rule']).seconds.max().sum() / 3600:.2f} core-hours", flush=True)


if __name__ == "__main__":
    {"run": run, "merge": merge}[sys.argv[1]](sys.argv[2:])
