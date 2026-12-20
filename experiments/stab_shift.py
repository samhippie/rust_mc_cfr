"""Robustness work (results/stab-report.md): rounding copies and NashConv noise with
examples/stab_shift.rs.

    python experiments/stab_shift.py noise STEPS SET      the precise evaluator's noise
    python experiments/stab_shift.py copies STEPS SET VARIANT[,VARIANT...]

SET: det (the 48 games of the det/audit sample, audit_common.GAMES), halfb (half B of the
192 mixed games, experiments/rep_shift.py's half_b()), mixed (all 192).
VARIANT: a short name from VARIANTS below, optionally VARIANT@SET2 to run it on another
(smaller) set's games only; parts go to the folder of SET either way.

`copies` runs each (game, variant) as its own process of `stab_shift copies STEPS 1 RULE
GAME`: the rule on five rounding copies of the game (payoffs shifted by 0, 1e-13, 0.0371,
-0.2917 and 0.618 x range), each scored with the plain evaluator (as `lab run` records)
and the precise one, with its decision counts. `noise` runs each game as its own process of
`stab_shift noise STEPS 1 UCF GAME`.

At most 3 processes, started only while the machine's load less ours is below 55% (read
every 30 s, about 3.1% a process), all at below-normal priority. The binary is a copy
(target-alt3/stab_shift-run.exe) so a rebuild can't replace it mid-run. Parts go to
F:/claude-hdd-scratch/rust_mc_cfr-lab/stab/<name>/, merged into results/stab-<name>.csv."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import GAMES, RESULTS, ROOT, lower_priority  # noqa: E402

EXE = ROOT / "target-alt3" / "stab_shift-run.exe"
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/stab")
BELOW_NORMAL = 0x4000
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
VARIANTS = {
    "ucf": UCF,
    "m12": UCF + "/margin:0.000000000001",
    "m9": UCF + "/margin:0.000000001",
    "m6": UCF + "/margin:0.000001",
    "m3": UCF + "/margin:0.001",
    "prec": UCF + "/precise",
    "pdcfr": "pdcfr+",
}
MAX_PROCS = 3
LOAD_CAP = 55.0
PER_PROC = 100 / 32


def cpu_load():
    cmd = "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples | % { $_.CookedValue }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.split()
    return sum(float(v) for v in out) / max(len(out), 1)


def allowed(running):
    load = cpu_load()
    other = max(0.0, load - running * PER_PROC)
    n = max(0, min(MAX_PROCS, int((LOAD_CAP - other) / PER_PROC)))
    print(f"  load {load:.0f}% (others {other:.0f}%): {n} processes", flush=True)
    return n


def mixed():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    return sorted(t[~t.degenerate.astype(bool)].game.unique())


def half_b():
    """rep_shift.py's half B (the same shuffle as e10's split)"""
    import random
    shuffled = mixed()
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[len(shuffled) // 2:])


SETS = {"det": lambda: list(GAMES), "halfb": half_b, "mixed": mixed}


def safe(text):
    return "".join(c if c.isalnum() or c in "-_.=" else "_" for c in text)


def drive(name, jobs):
    """jobs: (key, args); runs each not already done as a process, part files in PARTS/name"""
    folder = PARTS / name
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(k, a) for k, a in jobs if not (folder / f"{safe(k)}.csv").exists()]
    print(f"{name}: {len(todo)} of {len(jobs)} processes to run", flush=True)
    running = []
    n, checked = 0, 0.0
    start = time.time()
    done = 0
    while todo or running:
        for p in running[:]:
            proc, key, t0 = p
            if proc.poll() is not None:
                running.remove(p)
                out, err = proc.communicate()
                if proc.returncode != 0:
                    print(f"  FAILED {key}: {err[-500:]}", flush=True)
                    continue
                (folder / f"{safe(key)}.csv").write_text(out)
                done += 1
                if time.time() - t0 > 30 or done % 50 == 0:
                    print(f"  {done}/{len(jobs)}: {key} {time.time() - t0:.0f}s", flush=True)
        if time.time() - checked > 30:
            n, checked = allowed(len(running)), time.time()
        while todo and len(running) < n:
            key, args = todo.pop(0)
            proc = subprocess.Popen([str(EXE), *map(str, args)], cwd=ROOT, creationflags=BELOW_NORMAL if os.name == "nt" else 0,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            running.append((proc, key, time.time()))
        time.sleep(0.2)
    parts = [pd.read_csv(f) for f in sorted(folder.glob("*.csv"))]
    merged = pd.concat(parts, ignore_index=True)
    out = RESULTS / f"stab-{name}.csv"
    merged.to_csv(out, index=False)
    print(f"wrote {out}: {len(merged)} rows in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    lower_priority()
    mode, steps, set_name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    games = SETS[set_name]()
    if mode == "noise":
        drive(f"noise-{set_name}-{steps}", [(g, ["noise", steps, 1, UCF, g]) for g in games])
    elif mode == "copies":
        jobs = []
        for v in sys.argv[4].split(","):
            # VARIANT@SET runs the variant on a subset of SET's games (e.g. m6@halfb)
            v, _, subset = v.partition("@")
            for g in (SETS[subset]() if subset else games):
                jobs.append((f"{v}__{g}", ["copies", steps, 1, VARIANTS[v], g]))
        drive(f"copies-{set_name}-{steps}", jobs)
    else:
        raise SystemExit(__doc__)
