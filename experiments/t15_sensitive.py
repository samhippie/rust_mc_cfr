"""Topic 15: sensitive games, all-or-nothing outcomes and heavy-tailed solve times

    LAB=path/to/lab python experiments/t15_sensitive.py PART

The ensemble: 30 perturbed variants of UCF
(`pdcfr+/gainp:10:C/pace:LO:undo/pacecap:CAP:0.001/restart-avg:0.5:1.5/extrapolate:10:S/sparse`).
Variant 0 is UCF itself (C 0.6, LO 0.1, CAP 100, S 10). Variants 1-29 draw C, LO and CAP
each uniformly within +-10% of UCF's (seeded, rounded to 4 significant digits) and take the
snapshot spacing S (the extrapolation's horizon, M x S = 90, 100 or 110 iterations) in turn
from 9, 10 and 11. All fixed before any run (`variants()`).

Games: the sensitive seven (E18/E19's SENSITIVE) and seven controls chosen before any run
(CONTROLS: stalled games whose 50,000-iteration score moves by under 1 order across the 14
gainp-family rules of E16-T14, matched to a sensitive game in size), plus
leduc:ranks=9+mistake:10:0.5 (topic 14's case) on fewer variants.

Every run uses checkpoints at 2^(1/24) apart (--points 79.726, so powers of 2 are
checkpoints), plus 49,152 (Luby's total, 3 x 2^14) and 50,000; it runs to 150,000 iterations
but stops at the first checkpoint from 50,000 on where NashConv is below 1e-12 (the new
`--stop 1e-12:50000`). So each run gives its score at 50,000 (P1), the first checkpoint below
1e-12 up to 150,000 (P2; censored beyond) and its curve for simulating restart schedules
(P4). The timing run (variant 0) went to 200,000; the analysis censors it at 150,000 like the
rest. The cap was cut from 200,000 to 150,000 after the timing run, for the budget.

time     variant 0 on the 14 games and r9m, to 200,000 (the timing run, part of the ensemble)
ens      variants 1-29 on the 14 games, to 150,000
r9m      variants 1-5 on leduc:ranks=9+mistake:10:0.5, to 150,000 like the rest (a run
         there costs about 400 s per 50,000 iterations, so only five)
mixed    variants 0-7 on the 192 mixed games at 6,144 iterations (3 x 2^11), same grid,
         no stop (P4's cost on the 192)
cycle    `lab cycle` under UCF at 5,000 iterations (window 10) on E11's 69 stalled games;
         each game's records are reduced to per-infoset medians of g and theta at once
         (results/t15-cycle.csv) and the raw records deleted (P5)

Results go to results/t15-*.csv; `lab` skips runs its file already holds. `lab` lowers its
own priority; this script does too.
"""

import ctypes
import math
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BELOW_NORMAL = 0x4000
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
# chosen before any run: spread across the 14 rules under 1 order, matched in nodes to
# (in order) duel:24, leduc:bets=2-2, leduc+noise, duel:27, duel:51, signal:9, signal:554
CONTROLS = ["duel:seed=11", "signal:seed=48", "signal:seed=49", "duel:seed=32", "duel:seed=49", "leduc:ranks=5",
            "signal:seed=29"]
R9M = "leduc:ranks=9+mistake:10:0.5"
R9M_VARIANTS = 6
GRID = ["--points", "79.726274", "--first", "1"]
STEPS, STOP, LUBY_TOTAL = 150_000, "1e-12:50000", 49_152
TIME_STEPS = 200_000
MIXED_STEPS, MIXED_VARIANTS = 6_144, 8


def lower_priority():
    """Below-normal priority for this process (the handle typed as a pointer: see
    experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def sig4(x):
    return float(f"{x:.4g}")


def variants():
    """[(index, C, LO, CAP, S, rule)]: variant 0 is UCF"""
    rng = random.Random(15)
    out = [(0, 0.6, 0.1, 100.0, 10)]
    for i in range(1, 30):
        c, lo, cap = (sig4(base * rng.uniform(0.9, 1.1)) for base in (0.6, 0.1, 100.0))
        out.append((i, c, lo, cap, (9, 10, 11)[(i - 1) % 3]))
    return [(i, c, lo, cap, s, rule(c, lo, cap, s)) for i, c, lo, cap, s in out]


def fmt(x):
    return f"{x:g}"


def rule(c, lo, cap, s):
    return (f"pdcfr+/gainp:10:{fmt(c)}/pace:{fmt(lo)}:undo/pacecap:{fmt(cap)}:0.001"
            f"/restart-avg:0.5:1.5/extrapolate:10:{s}/sparse")


def cpu_load():
    cmd = "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples | % { $_.CookedValue }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.split()
    return sum(float(v) for v in out) / max(len(out), 1)


def jobs():
    """at most 8, fewer if the machine is busy (75% cap on 32 threads, 3% a job)"""
    load = cpu_load()
    n = max(1, min(int(os.environ.get("JOBS", "8")), int((70 - load) / 3.2)))
    print(f"  load {load:.0f}%: {n} jobs", flush=True)
    return n


def lab_run(games, rules, steps, out, extra):
    args = [e5.LAB, "run", "--jobs", str(jobs()), "--games", ",".join(games), "--algos", ",".join(rules),
            "--est", "full", "--steps", str(steps), *GRID, "--out", str(out), *extra]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)


def ensemble(games, rules, out, steps=STEPS):
    lab_run(games, rules, steps, out, ["--at", str(LUBY_TOTAL), "--stop", STOP])


def cycle_one(game, rule_text, steps, window, out_csv):
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory(dir=os.environ.get("T15_TMP")) as tmp:
        raw = Path(tmp) / "cycle.csv"
        subprocess.run([e5.LAB, "cycle", "--games", game, "--algos", rule_text, "--steps", str(steps), "--window", str(window),
                        "--jobs", "1", "--out", str(raw)], check=True, stdout=subprocess.DEVNULL, creationflags=BELOW_NORMAL)
        a = pd.read_csv(raw, usecols=["step", "infoset", "regret"])
        i = pd.read_csv(raw.with_suffix(".infosets.csv"))
    a["pos"] = a.regret.clip(lower=0)
    S = a.groupby(["infoset", "step"]).pos.sum().rename("S").reset_index()
    x = i.merge(S, on=["infoset", "step"])
    x["g"] = np.where(x.S > 0, x.k / x.S.where(x.S > 0, 1), np.nan)
    x["thr"] = 2 / (1 + 2 * x.scale)
    x["near"] = (x.g > 0) & ((x.g - x.thr).abs() <= 0.2 * x.thr)
    y = x.groupby("infoset").agg(player=("player", "first"), cf_reach=("cf_reach", "median"), own_reach=("own_reach", "median"),
                                 k=("k", "median"), S=("S", "median"), g=("g", "median"), theta=("scale", "median"),
                                 thr=("thr", "median"), near_share=("near", "mean"), pace=("pace", "last")).reset_index()
    y.insert(0, "game", game)
    return y


def cycles(games, out):
    import pandas as pd
    done = set(pd.read_csv(out).game) if out.exists() else set()
    todo = [g for g in games if g not in done]
    ucf = variants()[0][5]
    n = jobs()
    with ThreadPoolExecutor(n) as pool:
        for y in pool.map(lambda g: cycle_one(g, ucf, 5000, 10, out), todo):
            y.to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"  {y.game.iloc[0]}", flush=True)


def main():
    e5.LAB = os.environ["LAB"]
    lower_priority()
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    v = variants()
    # longest first, for the job queue
    order = ["signal:seed=554+mistake:30:1:257", "signal:seed=9", "leduc:ranks=5", "signal:seed=29", "duel:seed=51",
             "duel:seed=27", "duel:seed=49", "duel:seed=32", "signal:seed=49", "leduc+noise:0.1:953+skew:2:122",
             "leduc:bets=2-2", "signal:seed=48", "duel:seed=24", "duel:seed=11"]
    assert sorted(order) == sorted(SENSITIVE + CONTROLS)
    if part == "variants":
        for row in v:
            print(*row, sep="\t")
    elif part == "time":
        ensemble([R9M] + order, [v[0][5]], RESULTS / "t15-ens.csv", TIME_STEPS)
    elif part == "ens":
        for start in range(1, 30, 10):
            ensemble(order, [r[5] for r in v[start:start + 10]], RESULTS / "t15-ens.csv")
            print(f"  variants {start}-{start + 9} done", flush=True)
    elif part == "r9m":
        ensemble([R9M], [r[5] for r in v[1:R9M_VARIANTS]], RESULTS / "t15-ens.csv")
    elif part == "mixed":
        lab_run(sorted(e5.mixed_games().index), [r[5] for r in v[:MIXED_VARIANTS]], MIXED_STEPS, RESULTS / "t15-mixed.csv", [])
    elif part == "cycle":
        import e11
        cycles(e11.stuck_games(), RESULTS / "t15-cycle.csv")
    else:
        sys.exit(__doc__)
    print("done", flush=True)


if __name__ == "__main__":
    main()
