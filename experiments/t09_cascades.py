"""Topic 09: restart cascades as identification followed by a linear rate

    LAB=path/to/lab python experiments/t09_cascades.py PART

p1       R/sparse on topic 03's 58 LP-solvable stalled games (50,000 iterations), with every
         restart check logged (--events) and every change of the last iterate's support
         (realisation probability above 1e-6; --support): when cascades start against when
         the support stops changing (P1), and the restart spacing within them (P2, P8).
p1big    R/sparse with the support logged on the four fresh big games with the shortest R/sparse
         runs in E14 (276 to 384 s), at their budgets: P1's support traces on big games.
screen   The new modifiers on R/sparse, and the Applegate-style criterion, on the 192 mixed
         games (5,000): the support-stability trigger /stable:K[:once] (P3), the average's
         NashConv fallen to beta (0.2 or 1/e) of the last restart's without and with the
         extrapolation (P4: plain /restart-avg:BETA, with /sparse, and with the extrapolation),
         the unit mass /unit:K at restarts (P7) and the step trigger /trigger:step (P9).
hard     The rules the screen's half A chose, on the 14 hard games (50,000; R/sparse and
         /warmup:100 at 50,000 are in E11's and E14's stalled runs).
p7       /unit:K (K 3, 10, 30) and /rescale on the 58 LP-solvable stalled games (50,000).
fresh    P3 on a subset of the big games chosen in advance: the six fresh games with the
         shortest R/sparse runs in E14/E15 and goofspiel:6:order=fixed (from the big six,
         where the warm-up lost three orders), with the chosen /stable rule; /warmup:100 on
         the two of them E14 didn't run it on.
sens     P5: UNDO, UC and the plain (never undone) pace on E18's seven sensitive games and
         duel:seed=53 (50,000), with every check logged.
p6       lab cycle windows of 2 passes at the end of UNDO's runs (49,998) on duel:seed=51,
         leduc:bets=2-2, duel:seed=24 and leduc:ranks=9+mistake:10:0.5, for each infoset's
         final support (P6).

Results go to results/t09-*.csv; runs already there are skipped. `lab` lowers its own
priority; this script does too.
"""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e12  # noqa: E402
import e14  # noqa: E402
import e15  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BELOW_NORMAL = 0x4000
T = e15.T
R = e12.CHOSEN  # pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse
WARMUP = e14.WARMUP
STABLE = [f"{R}/stable:{k}" for k in (10, 30, 100)] + [f"{R}/stable:{k}:once" for k in (30, 100)]
BETAS = ("0.2", "0.368")
APPLEGATE = ([f"pdcfr+/restart-avg:{b}:1.5" for b in BETAS] + [f"pdcfr+/restart-avg:{b}:1.5/sparse" for b in BETAS]
             + [f"pdcfr+/restart-avg:{b}:1.5/extrapolate:10:10/sparse" for b in BETAS])
UNIT = [f"{R}/unit:{k}" for k in (3, 10, 30)]
RESCALE = f"{R}/rescale"
STEP = "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step"
SCREEN = STABLE + APPLEGATE + UNIT + [STEP]
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UC = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}"
PACE = f"pdcfr+/gainp:10:0.6/pace:0.1{T}"
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
# Chosen before the runs: the six fresh games with the shortest R/sparse runs in E14/E15
# (e14-fresh.csv, e15-fresh2.csv: 276 to 475 s), and goofspiel:6:order=fixed
FRESH_SUBSET = {"leduc:ranks=9:bets=3-3": (50_000, 0.37), "leduc:ranks=12": (20_000, 0.92),
                "liars-dice:sides=6:wild=0": (50_000, 0.29), "goofspiel:6:info=winners": (5000, 2.67),
                "leduc:ranks=6:suits=4": (20_000, 0.92), "leduc:ranks=11+skew:1": (20_000, 0.70),
                "goofspiel:6:order=fixed": (5000, 2.7)}
NO_WARMUP_YET = {g: FRESH_SUBSET[g] for g in ("leduc:ranks=6:suits=4", "leduc:ranks=11+skew:1")}


def lower_priority():
    """Below-normal priority for this process (the handle typed as a pointer: see
    experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def stalled_58():
    """Topic 03's LP-solvable stalled games (at most 2,100 sequences a player)"""
    import pandas as pd
    path = RESULTS / "t03-runs.csv"
    d = pd.read_csv(path if path.exists() else str(path) + ".gz")
    return sorted(d[d.rule == "pdcfr+"].game.unique())


def lab(games, rules, steps, out, jobs, events=None, support=None):
    args = [e5.LAB, "run", "--jobs", str(jobs), "--games", ",".join(games), "--algos", ",".join(rules),
            "--est", "full", "--steps", str(steps), "--points", "4", "--out", str(out)]
    if events:
        args += ["--events", str(events)]
    if support:
        args += ["--support", str(support)]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL if os.name == "nt" else 0)


def chosen(name):
    """A rule the screen's half A chose (analysis/t09_cascades.py screen writes them)"""
    path = RESULTS / "t09-chosen.txt"
    for line in path.read_text().splitlines():
        key, _, rule = line.partition(" ")
        if key == name:
            return rule
    raise SystemExit(f"no {name} in {path}: run the analysis's screen first")


def main():
    e5.LAB = os.environ["LAB"]
    lower_priority()
    jobs = int(os.environ.get("JOBS", "8"))
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "p1":
        lab(stalled_58(), [R], 50_000, RESULTS / "t09-p1.csv", jobs, events=RESULTS / "t09-p1-events.csv",
            support=RESULTS / "t09-p1-support.csv")
    elif part == "p1big":
        import threading
        games = ["leduc:ranks=9:bets=3-3", "leduc:ranks=12", "liars-dice:sides=6:wild=0", "goofspiel:6:info=winners"]
        parts = RESULTS / "t09-p1big-parts"
        parts.mkdir(exist_ok=True)

        def one(i, game):
            lab([game], [R], FRESH_SUBSET[game][0], parts / f"{i}.csv", 1, events=parts / f"{i}-events.csv", support=parts / f"{i}-support.csv")
        threads = [threading.Thread(target=one, args=(i, g)) for i, g in enumerate(games)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for out, suffix in [("t09-p1big.csv", ".csv"), ("t09-p1big-events.csv", "-events.csv"), ("t09-p1big-support.csv", "-support.csv")]:
            lines = []
            for i in range(len(games)):
                path = parts / f"{i}{suffix}"
                if path.exists():
                    text = path.read_text().splitlines()
                    lines += text[1:] if lines else text
            (RESULTS / out).write_text("\n".join(lines) + "\n")
    elif part == "screen":
        games = sorted(e5.mixed_games().index)
        for chunk, done in e12.chunks(games, 48):
            lab(chunk, SCREEN, 5000, RESULTS / "t09-mixed.csv", jobs)
            print(f"  {done} of {len(games)} mixed games", flush=True)
    elif part == "hard":
        rules = [chosen(k) for k in ("stable", "applegate", "applegate-x", "step")]
        lab(e12.HARD, sorted(set(rules)), 50_000, RESULTS / "t09-hard.csv", jobs)
    elif part == "p7":
        lab(stalled_58(), UNIT + [RESCALE], 50_000, RESULTS / "t09-p7.csv", jobs)
    elif part == "fresh":
        e15.JOBS = jobs
        import queue
        import threading
        runs = [(g, chosen("stable")) for g in FRESH_SUBSET] + [(g, WARMUP) for g in NO_WARMUP_YET]
        runs.sort(key=lambda gr: -FRESH_SUBSET[gr[0]][0] * FRESH_SUBSET[gr[0]][1])
        parts = RESULTS / "t09-fresh-parts"
        parts.mkdir(exist_ok=True)
        todo = queue.Queue()
        for i, run in enumerate(runs):
            todo.put((i, run))

        def worker():
            while True:
                try:
                    i, (game, rule) = todo.get_nowait()
                except queue.Empty:
                    return
                lab([game], [rule], FRESH_SUBSET[game][0], parts / f"{i}.csv", 1, events=parts / f"{i}-events.csv")
                print(f"  {game} {rule}: done", flush=True)
        threads = [threading.Thread(target=worker) for _ in range(min(jobs, len(runs)))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for out, suffix in [("t09-fresh.csv", ".csv"), ("t09-fresh-events.csv", "-events.csv")]:
            lines = []
            for i in range(len(runs)):
                path = parts / f"{i}{suffix}"
                if path.exists():
                    text = path.read_text().splitlines()
                    lines += text[1:] if lines else text
            (RESULTS / out).write_text("\n".join(lines) + "\n")
    elif part == "sens":
        lab(SENSITIVE + ["duel:seed=53"], [UNDO, UC, PACE], 50_000, RESULTS / "t09-sens.csv", jobs,
            events=RESULTS / "t09-sens-events.csv", support=RESULTS / "t09-sens-support.csv")
    elif part == "p6":
        out = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t09")
        out.mkdir(parents=True, exist_ok=True)
        for name, game in [("d51", "duel:seed=51"), ("bets", "leduc:bets=2-2"), ("d24", "duel:seed=24"), ("r9m", "leduc:ranks=9+mistake:10:0.5")]:
            path = out / f"end-{name}.csv"
            if path.exists():
                continue
            with open(out / f"end-{name}-log.txt", "w") as log:
                subprocess.run([e5.LAB, "cycle", "--games", game, "--algos", UNDO, "--steps", "49998", "--window", "2",
                                "--jobs", "1", "--out", str(path)], check=True, stdout=log, cwd=ROOT,
                               creationflags=BELOW_NORMAL if os.name == "nt" else 0)
            print(f"  {name} done", flush=True)
    else:
        sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
