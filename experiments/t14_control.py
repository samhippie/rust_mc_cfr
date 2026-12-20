"""Topic 14: per-infoset step-size control as a classical adaptation problem

    LAB=path/to/lab python experiments/t14_control.py PART

The rules (all on UNDO's base, `pdcfr+/gainp:10:0.6/pace:0.1:undo` with the restarts):
  UCF       /pacecap:100:0.001 (E19's recommended rule)
  SYM_U     UNDO + /pacesym: symmetric control without a cap (P2: does a take-back at the
            next flip remove the ratchet on its own?)
  SYM_UC    UC + /pacesym ("both capped", as P2 is written)
  SYM_UCF   UCF + /pacesym
  GROW      UCF + /pacegrow:8:10:1.5 (P3: Kesten-style growth, M 8 of W 10, F 1.5, MAX 100)
  FREEH     UC + /pacefreeh:0.001:20 (P4 as written: the cap waived where k's running mean
            has been below 1e-3 for the last 20 passes, in place of FREE)
  FREEHG    UC + /pacefreeh:0.001:20:g (the same on g; a side run on r9m only)
  EXEMPT    UCF + /paceexempt:7000:0.1:0.2 (P5's hand experiment)
All parameters were fixed before any run.

single   the sensitive seven and duel:seed=53 at 50,000 (E19's lengths) under SYM_U, SYM_UC,
         SYM_UCF, GROW and FREEH, with the checks logged.
r9m      leduc:ranks=9+mistake:10:0.5 at 50,000 under all seven, one job each.
hard     the 14 hard games at 100,000 (duel:seed=53 is solved there only past 50,000)
         under SYM_U, SYM_UCF, GROW and FREEH.
stalled  E11's 69 stalled games at 50,000 under GROW (P3's freeze count), then SYM_UCF.
big      E11's six big games at E12's budgets under FREEH (P4), each run on its own.
grow2    exploratory, chosen after seeing GROW's losses: GROW2, a stricter growth
         (/pacegrow:10:10:1.25), on the 14 hard games (100,000), duel:seed=24 and
         signal:seed=554+mistake:30:1:257 (50,000), then the 69 stalled games (50,000).

Results go to results/t14-*.csv; runs already there are skipped by `lab` only where it does
so, so each part writes its own file. `lab` lowers its own priority; this script does too.
"""

import ctypes
import os
import subprocess
import sys
import threading
import queue
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e12  # noqa: E402
import e15  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BELOW_NORMAL = 0x4000
T = e15.T
BASE = "pdcfr+/gainp:10:0.6/pace:0.1:undo"
UNDO = f"{BASE}{T}"
UC = f"{BASE}/pacecap:100{T}"
UCF = f"{BASE}/pacecap:100:0.001{T}"
SYM_U = f"{BASE}/pacesym{T}"
SYM_UC = f"{BASE}/pacecap:100/pacesym{T}"
SYM_UCF = f"{BASE}/pacecap:100:0.001/pacesym{T}"
GROW = f"{BASE}/pacecap:100:0.001/pacegrow:8:10:1.5{T}"
FREEH = f"{BASE}/pacecap:100/pacefreeh:0.001:20{T}"
FREEHG = f"{BASE}/pacecap:100/pacefreeh:0.001:20:g{T}"
EXEMPT = f"{BASE}/pacecap:100:0.001/paceexempt:7000:0.1:0.2{T}"
GROW2 = f"{BASE}/pacecap:100:0.001/pacegrow:10:10:1.25{T}"
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
R9M = "leduc:ranks=9+mistake:10:0.5"


def lower_priority():
    """Below-normal priority for this process (the handle typed as a pointer: see
    experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def lab(games, rules, steps, out, jobs, events=None):
    args = [e5.LAB, "run", "--jobs", str(jobs), "--games", ",".join(games), "--algos", ",".join(rules),
            "--est", "full", "--steps", str(steps), "--points", "4", "--out", str(out)]
    if events:
        args += ["--events", str(events)]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL if os.name == "nt" else 0)


def queued(runs, name, jobs):
    """Each (game, rule, steps) on its own, JOBS at a time, in the order given; merged into
    results/NAME.csv and NAME-events.csv"""
    parts = RESULTS / f"{name}-parts"
    parts.mkdir(exist_ok=True)
    todo = queue.Queue()
    for i, run in enumerate(runs):
        todo.put((i, run))

    def worker():
        while True:
            try:
                i, (game, rule, steps) = todo.get_nowait()
            except queue.Empty:
                return
            if not (parts / f"{i}.csv").exists():
                lab([game], [rule], steps, parts / f"{i}.csv", 1, events=parts / f"{i}-events.csv")
            print(f"  {game} {rule}: done", flush=True)
    threads = [threading.Thread(target=worker) for _ in range(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for out, suffix in [(f"{name}.csv", ".csv"), (f"{name}-events.csv", "-events.csv")]:
        lines = []
        for i in range(len(runs)):
            path = parts / f"{i}{suffix}"
            if path.exists():
                text = path.read_text().splitlines()
                lines += text[1:] if lines else text
        (RESULTS / out).write_text("\n".join(lines) + "\n")


def main():
    e5.LAB = os.environ["LAB"]
    lower_priority()
    jobs = int(os.environ.get("JOBS", "8"))
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "single":
        lab(SENSITIVE + ["duel:seed=53"], [SYM_U, SYM_UC, SYM_UCF, GROW, FREEH], 50_000, RESULTS / "t14-single.csv", jobs,
            events=RESULTS / "t14-single-events.csv")
    elif part == "r9m":
        queued([(R9M, r, 50_000) for r in (SYM_U, SYM_UC, SYM_UCF, GROW, FREEH, FREEHG, EXEMPT)], "t14-r9m", jobs)
    elif part == "hard":
        lab(e12.HARD, [SYM_U, SYM_UCF, GROW, FREEH], 100_000, RESULTS / "t14-hard.csv", jobs)
    elif part == "stalled":
        import e11
        games = e11.stuck_games()
        for rule, name in [(GROW, "t14-stalled-grow.csv"), (SYM_UCF, "t14-stalled-sym.csv")]:
            for chunk, done in e12.chunks(games):
                lab(chunk, [rule], 50_000, RESULTS / name, jobs)
                print(f"  {name}: {done} of {len(games)}", flush=True)
    elif part == "big":
        budgets = {}
        for _, group in e12.BIG:
            budgets.update(group)
        nodes = {"liars-dice:sides=8": 8.4, "goofspiel:6:order=fixed": 2.7, "liars-dice:sides=7": 1.6, "leduc:ranks=13": 1.2,
                 "leduc:ranks=10": 0.52, "liars-dice:dice=2-1:sides=4": 0.33}
        runs = sorted(((g, FREEH, b) for g, b in budgets.items()), key=lambda r: -nodes[r[0]] * r[2])
        queued(runs, "t14-big", jobs)
    elif part == "grow2":
        import e11
        lab(e12.HARD, [GROW2], 100_000, RESULTS / "t14-grow2-hard.csv", jobs)
        lab(["duel:seed=24", "signal:seed=554+mistake:30:1:257"], [GROW2], 50_000, RESULTS / "t14-grow2-single.csv", jobs)
        games = e11.stuck_games()
        for chunk, done in e12.chunks(games):
            lab(chunk, [GROW2], 50_000, RESULTS / "t14-stalled-grow2.csv", jobs)
            print(f"  t14-stalled-grow2.csv: {done} of {len(games)}", flush=True)
    else:
        sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
