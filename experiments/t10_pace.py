"""Topic 10, P3: a significance-gated shrink (`/pacesig:Z`) against E17's RATE sensitivity

    LAB=path/to/lab python experiments/t10_pace.py PART

Everything here was fixed before any run.

The base is E17's pace undone at restarts (UNDO; E17 found its RATE moves the three
sensitive games by orders): `pdcfr+/gainp:10:C/pace:LO:0:RATE:undo/restart-avg:0.5:1.5/
extrapolate:10:S/sparse`. The gated rule adds `/pacesig:2` (Z = 2, not tuned).

sens   E17's three sensitive games (`duel:seed=24`, `leduc:bets=2-2`,
       `signal:seed=554+mistake:30:1:257`, README, E17) at 50,000 iterations. RATE in
       {0.5, 0.7, 0.9, 0.98} (E17 ran 0.5, 0.9 and 0.98), gated and not. Each (rule, RATE)
       on 8 variants, topic 15's variants 0-7 without the cap (C, LO and the snapshot
       spacing S drawn within +-10% of UNDO's 0.6, 0.1 and 10; variant 0 is UNDO itself),
       because topic 15 found these games graded under such perturbations: a RATE effect
       has to stand out from that spread. 3 x 4 x 2 x 8 = 192 runs.
fresh  The six cheapest of the 18 fresh big games (topic 16's FRESH_SUBSET, chosen there
       before any run by UCF's time in E19) at their budgets: UNDO and UNDO + /pacesig:2,
       both run here with this binary.

Each run is its own `lab run --jobs 1` process (topic 16 found --jobs moves a few
sensitive games), at most JOBS (8) at a time, fewer if the machine is busy, all at below
normal priority. Results: results/t10-sens.csv, results/t10-fresh.csv (+ -events), merged
from per-run parts in results/t10-*-parts/.
"""

import ctypes
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import t15_sensitive  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BELOW_NORMAL = 0x4000
SENS = ["signal:seed=554+mistake:30:1:257", "leduc:bets=2-2", "duel:seed=24"]  # longest first
RATES = [0.5, 0.7, 0.9, 0.98]
Z = 2
VARIANTS = 8
FRESH_SUBSET = {
    "duel:seed=201:stages=4": 50_000,
    "leduc:ranks=11+skew:1": 20_000,
    "leduc:ranks=11": 20_000,
    "goofspiel:6:info=winners": 5000,
    "goofspiel:6:info=winners:payoff=points": 5000,
    "leduc:ranks=6:suits=4": 20_000,
}


def lower_priority():
    """Below-normal priority for this process (the handle typed as a pointer: see
    experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def fmt(x):
    return f"{x:g}"


def undo(c=0.6, lo=0.1, s=10, rate=0.5, sig=False):
    pace = f"pace:{fmt(lo)}" if rate == 0.5 else f"pace:{fmt(lo)}:0:{fmt(rate)}"
    gate = f"/pacesig:{Z}" if sig else ""
    return f"pdcfr+/gainp:10:{fmt(c)}/{pace}:undo{gate}/restart-avg:0.5:1.5/extrapolate:10:{s}/sparse"


def sens_runs():
    """[(game, rule, steps, tags)]"""
    out = []
    for game in SENS:
        for i, c, lo, cap, s, _ in t15_sensitive.variants()[:VARIANTS]:
            for rate in RATES:
                for sig in (False, True):
                    out.append((game, undo(c, lo, s, rate, sig), 50_000))
    return out


def fresh_runs():
    import e14
    import e15
    sizes = {**e14.FRESH, **e15.FRESH2}
    runs = [(g, undo(sig=sig), steps) for g, steps in FRESH_SUBSET.items() for sig in (False, True)]
    return sorted(runs, key=lambda r: -r[2] * sizes[r[0]][1])


def queued(runs, name):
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
            out = parts / f"{i}.csv"
            if not out.exists():
                tmp = parts / f"{i}.tmp.csv"
                tmp.unlink(missing_ok=True)
                args = [e5.LAB, "run", "--jobs", "1", "--games", game, "--algos", rule, "--est", "full", "--steps", str(steps),
                        "--points", "4", "--out", str(tmp), "--events", str(parts / f"{i}-events.csv")]
                subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)
                tmp.rename(out)
            print(f"  {i} {game} {rule}: done", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(t15_sensitive.jobs())]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for out, suffix in [(f"{name}.csv", ".csv"), (f"{name}-events.csv", "-events.csv")]:
        lines = []
        for i in range(len(runs)):
            path = parts / f"{i}{suffix}"
            if not path.exists():
                continue
            text = path.read_text().splitlines()
            lines += text if not lines else text[1:]
        (RESULTS / out).write_text("\n".join(lines) + "\n")


def main():
    e5.LAB = os.environ["LAB"]
    lower_priority()
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "sens":
        queued(sens_runs(), "t10-sens")
    elif part == "fresh":
        queued(fresh_runs(), "t10-fresh")
    elif part == "list":
        for r in sens_runs() + fresh_runs():
            print(*r, sep="\t")
    else:
        sys.exit(__doc__)
    print("done", flush=True)


if __name__ == "__main__":
    main()
