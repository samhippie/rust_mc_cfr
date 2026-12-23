"""Topic 31, P1: the share of the bound 2 N alpha ln 2 that a fixed temperature uses, on the same duels at one to four stages

    python experiments/t31_length.py run [JOBS]     -> results/t31-p1.csv (.csv.gz), results/t31-p1-copy.csv (.csv.gz)
    python experiments/t31_length.py settle [JOBS]  -> results/t31-p1-settled.csv (.csv.gz)
    python experiments/t31_length.py saddle         -> results/t31-saddle.csv (.csv.gz)

Seeds 9101 to 9150 at N = 1 to 4 stages, everything else equal: two actions, two types, 2N + 1 levels (so the level never hits
the end of the track), choices seen, win, loss or tie. `mmd-fixed:0.5:ALPHA`, full passes, NashConv of the last iterate. Readings
at 1,000, 2,000 and 4,000 iterations, and at 8,000 for alpha 0.0125. The copy is seeds 9101 to 9105 with payoffs times 1 + 1e-10.
`settle` repeats, with step 0.1 instead of 0.5, the seeds whose last iterate still circles at step 0.5: the step does not move the
fixed point. `saddle` says whether the seed's 2 x 2 table has a saddle point, read from the one-stage tree, and gives the NashConv of playing it
at every infoset at one to three stages (0 up to rounding: a pure equilibrium at every length).
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t30/bin/lab-e1bc91c+t30.exe"
RESULTS = HERE.parent / "results"
SEEDS, STAGES = range(9101, 9151), (1, 2, 3, 4)
READ = {"0.05": (1000, 2000, 4000), "0.0125": (1000, 2000, 4000, 8000)}
CIRCLING = {"0.05": (9116,), "0.0125": (9116, 9117, 9125, 9137, 9149)}
SETTLE = {"0.05": (8000, 16000), "0.0125": (16000, 32000)}


def name(seed, n, copy=False):
    return f"duel:seed={seed}:stages={n}:actions=2:types=2:levels={2 * n + 1}:see=1:draw=0:stay=0.2:spread=1:edge=0.5+scale:1000+clip:1" + ("+scale:1.0000000001" if copy else "")


def write(rows, stem):
    rows.to_csv(RESULTS / f"{stem}.csv", index=False)
    rows.to_csv(RESULTS / f"{stem}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def curves(seeds, copy, jobs, stem, read=READ, eta="0.5"):
    """`seeds`: the seeds, or per alpha the seeds"""
    out, every = [], seeds
    for alpha, at in read.items():
        seeds = every[alpha] if isinstance(every, dict) else every
        f = RESULTS / f"{stem}-{alpha}.part"
        f.unlink(missing_ok=True)
        games = [(s, n) for n in reversed(STAGES) for s in seeds]
        subprocess.run([LAB, "run", "--games", ",".join(name(s, n, copy) for s, n in games), "--algos", f"mmd-fixed:{eta}:{alpha}", "--est", "full", "--steps", str(at[-1]),
                        "--at", ",".join(map(str, at)), "--jobs", str(jobs), "--out", str(f)], check=True, capture_output=True, creationflags=0x4000)
        c = pd.read_csv(f)
        c = c[c.steps.isin(at)].drop_duplicates(["game", "steps"])
        key = {name(s, n, copy): (s, n) for s, n in games}
        out += [{"seed": key[g][0], "stages": key[g][1], "alpha": alpha, "iterations": k, "nash_conv_last": a, "nash_conv": b, "value": v, "seconds": s}
                for g, k, a, b, v, s in zip(c.game, c.steps, c.nash_conv_last, c.nash_conv, c.value, c.seconds)]
        f.unlink()
    write(pd.DataFrame(out).sort_values(["alpha", "stages", "seed", "iterations"]), stem)


def saddle():
    rows = []
    for s in SEEDS:
        T, pure = None, {}
        for n in (1, 2, 3):
            eng = M.engine(name(s, n))
            plans = lambda acts: [eng.px[p].plan(np.where(np.arange(eng.px[p].n) == 0, 1.0, np.isin(np.arange(eng.px[p].n), eng.px[p].starts + acts[p]).astype(float))) for p in (0, 1)]
            if T is None:                                            # P1's expected result when every type plays (a, b)
                T = np.array([[(x := plans((a, b)))[0] @ eng.gradient(0, x[1]) for b in (0, 1)] for a in (0, 1)])
                spots = [(a, b) for a in (0, 1) for b in (0, 1) if T[a, b] >= T[1 - a, b] and T[a, b] <= T[a, 1 - b]]
            if spots:
                pure[n] = eng.nash_conv(plans(spots[0]))
        rows.append({"seed": s, "saddle": bool(spots), "row": spots[0][0] if spots else -1, "column": spots[0][1] if spots else -1, **{f"t{a}{b}": T[a, b] for a in (0, 1) for b in (0, 1)},
                     **{f"pure_nc_{n}": pure.get(n, np.nan) for n in (1, 2, 3)}})
    write(pd.DataFrame(rows), "t31-saddle")


if __name__ == "__main__":
    M.t03.lower_priority()
    if sys.argv[1:2] == ["run"]:
        jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        curves(range(9101, 9106), True, jobs, "t31-p1-copy")
        curves(SEEDS, False, jobs, "t31-p1")
    elif sys.argv[1:2] == ["settle"]:
        curves(CIRCLING, False, int(sys.argv[2]) if len(sys.argv) > 2 else 6, "t31-p1-settled", SETTLE, "0.1")
    elif sys.argv[1:] == ["saddle"]:
        saddle()
    else:
        raise SystemExit(__doc__)
