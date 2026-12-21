"""Topic 15 follow-ups: the `lab run` batches

    python experiments/f15_runs.py PART [PART ...]

Binaries (pinned on F:, so later builds can't change them under a run):
  lab-e680980.exe        target-alt2's lab built from e680980, unchanged: every part but d24diag
  lab-e680980+diag.exe   e680980 plus `lab run --diag FILE --diag-every N` (per-infoset state every
                         N iterations; src/lab/runner.rs, cli.rs; lab-f15.diff next to it): d24diag
Every run is one full-pass `lab run --jobs 1` process, scored with the default (precise) NashConv.

Rounding copies are the game scaled by K (`+scale:K`), exact in real arithmetic for every rule here
(experiments/rep_shift.py's docstring). K = 1 + k 1e-10 for k = 0, 1, -1, 2, -2, 3, -3, ...: the first
five are topic 09's copies (results/f09-sens-run-K.csv).

Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse), the ladder of the new follow-up, cumulative:
  1 PDCFR+   pdcfr+
  2 RS       pdcfr+ + T                                    (R/sparse)
  3 GAIN     pdcfr+/gainp:10:0.6 + T
  4 PACE     pdcfr+/gainp:10:0.6/pace:0.1 + T              (topic 09's "plain pace")
  5 UNDO     pdcfr+/gainp:10:0.6/pace:0.1:undo + T
  6 UC       pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100 + T
  7 UCF      pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  extra GAIN0  pdcfr+/gainp:10:0.6 (the gain's damping without restarts)
Steps 4-7 on the five games are topic 09's (results/f09-sens-run-K.csv, the same five copies, 50,000,
precise); `repro` checks that this binary reproduces them.

Parts:
  repro    four of topic 09's f09-sens runs again, all checkpoints (4 a decade) to 50,000
  plain    ladder steps 1-2 on the five spreading games, 5 copies, 50,000, 4 a decade
           (results/f15-ladder-plain.csv, for topic 16's follow-up 1 too)
  gain     ladder step 3 and GAIN0 on the same (results/f15-ladder-gain.csv)
  s554:N   (s554:24, then s554:40) UCF on signal:seed=554+mistake:30:1:257 to 500,000, --stop 1e-12:50000, the first N copies
  d24      UCF on duel:seed=24 to 1,000,000, --stop 1e-12:50000, 65 copies (k = -32..32)
  d24diag  UCF on duel:seed=24 to 150,000 with --diag (every 50 iterations) and --events, the same 65
  d24fine  UCF on duel:seed=24 to 1,000 with --diag every iteration and --events, the first 9 copies
  fu2leduc follow-up 2's lead on leduc:bets=2-2: topic 15's variants 3, 9, 12, 14 (its 4 plateau runs)
           and 6, 15, 1, 2 (floor runs; 6 and 15 share the plateau runs' spacing 11), 5 copies each, 50,000
  fu2lo27  follow-up 2's lead on duel:seed=27 (rho +0.45 with LO): UCF with LO = 0.09, 0.1 and 0.11, 10
           copies each, 50,000 (LO = 0.1 on the first five copies repeats topic 09's UCF runs)
The s554 and d24 runs take checkpoints 2^(1/24) apart (--points 79.726274 --first 1, as topic 15's ensemble), plus
--at 5000,49152,50000,150000,438000,500000.

Processes: at most JOBS (8), fewer when the machine is busy (experiments/rep_shift.py's allowed()),
all at below-normal priority. Parts on F:/claude-hdd-scratch/rust_mc_cfr-lab/f15/parts/<part>/;
merged into results/f15-<name>.csv (and -events / -diag files, the diag on F: with a slim copy in
results/).
"""

import os
import subprocess
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

PIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f15/bin")
BIN = str(PIN / "lab-e680980.exe")
BIN_DIAG = str(PIN / "lab-e680980+diag.exe")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f15/parts")
BELOW_NORMAL = 0x00004000
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
LADDER = {
    "PDCFR+": "pdcfr+",
    "RS": "pdcfr+" + T,
    "GAIN": "pdcfr+/gainp:10:0.6" + T,
    "PACE": "pdcfr+/gainp:10:0.6/pace:0.1" + T,
    "UNDO": "pdcfr+/gainp:10:0.6/pace:0.1:undo" + T,
    "UC": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100" + T,
    "UCF": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T,
    "GAIN0": "pdcfr+/gainp:10:0.6",
}
STEP = {"PDCFR+": 1, "RS": 2, "GAIN": 3, "PACE": 4, "UNDO": 5, "UC": 6, "UCF": 7, "GAIN0": 3.5}
UCF = LADDER["UCF"]
SPREADING = ["leduc:bets=2-2", "duel:seed=27", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "signal:seed=9"]
S554 = "signal:seed=554+mistake:30:1:257"
D24 = "duel:seed=24"
FINE = ["--points", "79.726274", "--first", "1", "--at", "5000,49152,50000,150000,438000,500000"]
STOP = ["--stop", "1e-12:50000"]
DIAG_EVERY = 50


def ks(n):
    """the first n of k = 0, 1, -1, 2, -2, ..."""
    out = [0]
    j = 1
    while len(out) < n:
        out += [j, -j]
        j += 1
    return out[:n]


def scale_of(k):
    return "1" if k == 0 else str(Decimal(1) + Decimal(k) * Decimal("1E-10"))


def scaled(game, k):
    s = scale_of(k)
    return game if s == "1" else f"{game}+scale:{s}"


def tasks_of(part):
    """(game string, rule, steps, extra args, binary, logs) per run; logs: names of side files"""
    name, _, arg = part.partition(":")
    t = []
    if name == "repro":
        f09 = [(scaled("leduc:bets=2-2", -1), "UCF"), (scaled("duel:seed=27", 1), "PACE"), (scaled("duel:seed=24", 2), "UC"),
               (scaled("leduc:bets=2-2", 0), "UNDO")]
        t = [(gs, LADDER[r], 50_000, ["--points", "4"], BIN, ()) for gs, r in f09]
    elif name in ("plain", "gain"):
        rules = ["PDCFR+", "RS"] if name == "plain" else ["GAIN", "GAIN0"]
        t = [(scaled(g, k), LADDER[r], 50_000, ["--points", "4"], BIN, ()) for g in SPREADING for k in ks(5) for r in rules]
    elif name == "s554":
        t = [(scaled(S554, k), UCF, 500_000, FINE + STOP, BIN, ()) for k in ks(int(arg or 16))]
    elif name == "d24":
        t = [(scaled(D24, k), UCF, 1_000_000, FINE + STOP, BIN, ()) for k in ks(65)]
    elif name == "d24diag":
        t = [(scaled(D24, k), UCF, 150_000, FINE + ["--diag-every", str(DIAG_EVERY)], BIN_DIAG, ("events", "diag")) for k in ks(65)]
    elif name == "d24fine":
        t = [(scaled(D24, k), UCF, 1_000, ["--points", "4", "--diag-every", "1"], BIN_DIAG, ("events", "diag")) for k in ks(9)]
    elif name == "fu2leduc":
        v = {i: r for i, *_, r in t15_variants()}
        t = [(scaled("leduc:bets=2-2", k), v[i], 50_000, ["--points", "4"], BIN, ()) for i in (3, 9, 12, 14, 6, 15, 1, 2) for k in ks(5)]
    elif name == "fu2lo27":
        t = [(scaled("duel:seed=27", k), f"pdcfr+/gainp:10:0.6/pace:{lo}:undo/pacecap:100:0.001{T}", 50_000, ["--points", "4"], BIN, ())
             for lo in ("0.09", "0.1", "0.11") for k in ks(10)]
    else:
        raise SystemExit(f"unknown part {part}")
    return t


def t15_variants():
    """topic 15's 30 variants of UCF (experiments/t15_sensitive.py variants(), loaded by path)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("t15_driver", ROOT / "experiments" / "t15_sensitive.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.variants()


def tag_of(part):
    return part.split(":")[0]


def run_parts(parts_given):
    """every part's runs in one pool, longest first (nodes x steps); each part merged at the end"""
    size = rep_shift.sizes()
    jobs = []
    for part in parts_given:
        for i, task in enumerate(tasks_of(part)):
            jobs.append((tag_of(part), i, task))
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
        return len(d) > 0 and d.game.iloc[0] == task[0] and d.rule.iloc[0] == task[1]

    def worker(tag, i, task):
        gs, rule, steps, extra, binary, logs = task
        tmp, out = path(tag, i, "tmp"), path(tag, i, "csv")
        side = {what: path(tag, i, f"{what}.tmp") for what in logs}
        for p in [tmp, *side.values()]:
            if p.exists():
                p.unlink()
        args = [binary, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps),
                *extra, "--out", str(tmp)]
        for what, p in side.items():
            args += [f"--{what}", str(p)]
        t0 = time.time()
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        for what, p in side.items():
            p.replace(path(tag, i, f"{what}.csv"))
        tmp.replace(out)
        with lock:
            state["running"] -= 1
            state["done"] += 1
            print(f"  {state['done']}/{len(jobs)} {tag}: {gs} {rule[:60]} {time.time() - t0:.1f}s", flush=True)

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
        merge(part)
    print(f"all: {time.time() - start:.0f}s", flush=True)


def merge(part):
    tag = tag_of(part)
    tasks = tasks_of(part)
    n = len(tasks)
    d = PARTS / tag
    name = {"plain": "ladder-plain", "gain": "ladder-gain"}.get(tag, tag)
    frames = [pd.read_csv(d / f"{i}.csv") for i in range(n) if (d / f"{i}.csv").exists()]
    if not frames:
        return
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(RESULTS / f"f15-{name}.csv", index=False)
    gzip_copy(RESULTS / f"f15-{name}.csv")
    print(f"{tag}: {len(frames)} of {n} runs, wrote results/f15-{name}.csv ({len(runs)} rows), "
          f"{runs.groupby('run_id').seconds.max().sum() / 3600:.2f} process-hours of solving", flush=True)
    for what in tasks[0][5]:
        side = [pd.read_csv(d / f"{i}.{what}.csv") for i in range(n) if (d / f"{i}.{what}.csv").exists()]
        if side:
            x = pd.concat(side, ignore_index=True)
            # the full diag file is large: it stays on F:, and analysis/f15_d24.py writes the slim copy
            big = what == "diag" and tag != "d24fine"
            dest = (PARTS.parent / f"f15-{name}-{what}.csv") if big else (RESULTS / f"f15-{name}-{what}.csv")
            x.to_csv(dest, index=False)
            if not big:
                gzip_copy(dest)
            print(f"  wrote {dest} ({len(x)} rows)", flush=True)


def gzip_copy(path):
    """results/X.csv -> results/X.csv.gz, rewritten only when the contents changed"""
    import gzip
    import shutil
    packed = Path(str(path) + ".gz")
    if packed.exists():
        with gzip.open(packed, "rb") as old:
            if old.read() == Path(path).read_bytes():
                return
    with open(path, "rb") as src, gzip.open(packed, "wb") as dst:
        shutil.copyfileobj(src, dst)


def main():
    rep_shift.lower_priority()
    if sys.argv[1:2] == ["merge"]:
        for part in sys.argv[2:]:
            merge(part)
        return
    run_parts(sys.argv[1:])


if __name__ == "__main__":
    main()
