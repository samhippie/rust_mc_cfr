"""Topic 09 follow-ups: the `lab run` batches

    python experiments/f09_runs.py PART [PART ...]

Binary: the pinned copy of this round's lab (BIN below), built from 4af6d97 plus follow-up 2's
/stableshare and /stablelevel and follow-up 3's `--sums` log (src/lab/solver.rs, runner.rs,
cli.rs), so later builds can't change it under a run. Every run is a full-pass `lab run`,
scored with the default (precise) NashConv.

Rounding copies are the game scaled by K (`+scale:K`), exact in real arithmetic for every rule
here (experiments/rep_shift.py's docstring): K = 1 (the game itself), 1 + 1e-10, 1 - 1e-10,
1 + 2e-10 and 1 - 2e-10. UCF-family comparisons take all five, plain rules the first two.

Parts:
  p1rerun  R/sparse on the 58 stalled LP-solvable games (t09's p1) at 50,000, with --events,
           --support and --sums, on 2 copies (follow-ups 3 and 4)
  p1more   the same with --events and --support on the other 3 copies (follow-up 4)
  sens     UNDO, UC, the plain pace and UCF on E18's seven sensitive games and duel:seed=53 at
           50,000, with --events and --support, on 5 copies (follow-up 1: P5, UCF against UC)
  undo6    UNDO on leduc:ranks=9+mistake:10:0.5 at 50,000 with --events on 5 copies (P6's third game)
  unit     R/sparse and /unit:3, /unit:10, /unit:30 on signal:seed=5 and leduc:bets=2-2 at 50,000,
           with --events, on 5 copies (follow-up 5: are the small-sum gains real?)
  gateB    follow-up 2 on half B of the 192 plus E12's three early-restart losses, at 5,000:
           R/sparse, /warmup:100, /stable:30 and the share and coarse gates, on 2 copies
  gatebig  follow-up 2 on the seven big games of P3 at their budgets (one copy; GATEBIG_SCALE=K
           for another copy of the games in GATEBIG_GAMES)

Results: results/f09-<part>-<what>-<K>.csv (`lab run --out` skips runs a file already holds).
"""

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
BIN = os.environ.get("F09_LAB", "F:/claude-hdd-scratch/rust_mc_cfr-lab/f09/bin/lab-f09.exe")
BELOW_NORMAL = 0x00004000
SCALES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
R = "pdcfr+" + T
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UC = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}"
PACE = f"pdcfr+/gainp:10:0.6/pace:0.1{T}"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
UNIT = [f"{R}/unit:{k}" for k in (3, 10, 30)]
WARMUP = f"{R}/warmup:100"
STABLE = f"{R}/stable:30"
SHARE = f"{R}/stable:30/stableshare:0.01"
COARSE = f"{R}/stable:30/stablelevel:0.001"
SHARE_COARSE = f"{R}/stable:30/stableshare:0.01/stablelevel:0.001"
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
SPECIAL = ["liars-dice:sides=5:dice=1-1:wild=1", "signal:seed=4", "signal:seed=43"]
BIG7 = {"leduc:ranks=9:bets=3-3": 50_000, "leduc:ranks=12": 20_000, "liars-dice:sides=6:wild=0": 50_000,
        "goofspiel:6:info=winners": 5000, "leduc:ranks=6:suits=4": 20_000, "leduc:ranks=11+skew:1": 20_000,
        "goofspiel:6:order=fixed": 5000}


def lower_priority():
    """experiments/t05_hidden.py's version (the handle typed as a pointer)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def scaled(game, k):
    return game if k == "1" else f"{game}+scale:{k}"


def lab_run(games, rules, steps, tag, jobs=8, events=False, support=False, sums=False, points=4, extra=()):
    out = RESULTS / f"f09-{tag}.csv"
    args = [BIN, "run", "--jobs", str(jobs), "--games", ",".join(games), "--algos", ",".join(rules), "--est", "full",
            "--steps", str(steps), "--points", str(points), "--out", str(out), *extra]
    for flag, on, what in (("--events", events, "events"), ("--support", support, "support"), ("--sums", sums, "sums")):
        if on:
            args += [flag, str(RESULTS / f"f09-{tag.replace('-run-', f'-{what}-')}.csv")]
    t0 = time.time()
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)
    print(f"  {tag}: {len(games)} games x {len(rules)} rules in {time.time() - t0:.0f} s", flush=True)


def stalled_58():
    import pandas as pd
    path = RESULTS / "t03-runs.csv"
    d = pd.read_csv(path if path.exists() else str(path) + ".gz")
    return sorted(d[d.rule == "pdcfr+"].game.unique())


def half_b():
    import random
    import pandas as pd
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    games = sorted(t[~t.degenerate.astype(bool)].game.unique())
    random.Random(7).shuffle(games)
    return sorted(games[len(games) // 2:])


def main():
    lower_priority()
    for part in sys.argv[1:]:
        if part == "p1rerun":
            for k in SCALES[:2]:
                lab_run([scaled(g, k) for g in stalled_58()], [R], 50_000, f"p1rerun-run-{k}", events=True, support=True, sums=True)
        elif part == "p1more":
            # three more copies for follow-up 4, whose share came out within 10% of its 70% line
            for k in SCALES[2:]:
                lab_run([scaled(g, k) for g in stalled_58()], [R], 50_000, f"p1rerun-run-{k}", jobs=int(os.environ.get("JOBS", "8")), events=True,
                        support=True)
        elif part == "sens":
            for k in SCALES:
                lab_run([scaled(g, k) for g in SENSITIVE + ["duel:seed=53"]], [UNDO, UC, PACE, UCF], 50_000, f"sens-run-{k}",
                        events=True, support=True)
        elif part == "undo6":
            lab_run([scaled("leduc:ranks=9+mistake:10:0.5", k) for k in SCALES], [UNDO], 50_000, "undo6-run-all", jobs=5, events=True)
        elif part == "unit":
            for k in SCALES:
                lab_run([scaled(g, k) for g in ("signal:seed=5", "leduc:bets=2-2")], [R] + UNIT, 50_000, f"unit-run-{k}", events=True)
        elif part == "gateB":
            games = sorted(set(half_b()) | set(SPECIAL))
            for k in SCALES[:2]:
                # the share + coarse combination (not in the follow-up) was dropped for budget before the run
                lab_run([scaled(g, k) for g in games], [R, WARMUP, STABLE, SHARE, COARSE], 5000, f"gateB-run-{k}", jobs=int(os.environ.get("JOBS", "8")),
                        events=True)
        elif part == "gatebig":
            k = os.environ.get("GATEBIG_SCALE", "1")
            games = os.environ.get("GATEBIG_GAMES", ",".join(BIG7)).split(",")
            rules = os.environ.get("GATEBIG_RULES", f"{SHARE},{COARSE}").split(",")
            # one process per (game, rule), longest first, at most JOBS at once
            import threading
            cost = {"goofspiel:6:order=fixed": 9, "liars-dice:sides=6:wild=0": 3, "goofspiel:6:info=winners": 2}
            tasks = sorted([(g, r) for g in games for r in rules], key=lambda t: -cost.get(t[0], 1))
            lock = threading.Lock()

            def worker():
                while True:
                    with lock:
                        if not tasks:
                            return
                        g, r = tasks.pop(0)
                    name = g.replace(":", "_").replace("+", "_").replace("=", "-")
                    rk = "share" if r == SHARE else "coarse" if r == COARSE else "sharecoarse" if r == SHARE_COARSE else "other"
                    lab_run([scaled(g, k)], [r], BIG7[g], f"gatebig-run-{k}-{name}-{rk}", jobs=1, events=True)
            threads = [threading.Thread(target=worker) for _ in range(int(os.environ.get("JOBS", "6")))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        else:
            sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
