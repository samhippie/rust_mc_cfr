"""Runs of follow-up F6: three rules of the lab's program on lists of games. All in one program, so ties fall alike."""
import csv
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np
import f6_games as F

LAB = "F:/claude-hdd-scratch/theory/bin/lab-0ab477f.exe"
ARMS = {"half": "pdcfr+/guess:cur:1:0.5", "pull": "pdcfr+/pull:23",
        "uc": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"}
MARKS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


def looks(most, step=1.05):
    a = [1]
    while a[-1] < most:
        a.append(min(most, max(a[-1] + 1, int(a[-1] * step))))
    return a


def runs(games, most, stop=1e-10, arms=ARMS):
    """[{arm: (at, last, average)}], errors as shares of each game's range. The program ends a run once an error is under `stop`"""
    here = F.HOME / f"{os.getpid()}"
    here.mkdir(parents=True, exist_ok=True)
    paths = [here / f"{i}.tree" for i in range(len(games))]
    for g, p in zip(games, paths):
        g.name = p.stem
        g.save(p)
    call = [LAB, "run", "--games", ",".join(f"file:{p}" for p in paths), "--algos", ",".join(arms.values()), "--est", "full", "--steps", str(most),
            "--at", ",".join(map(str, looks(most))), "--nc", "plain", "--stop", repr(stop), "--jobs", "1"]
    r = subprocess.run(call, capture_output=True, text=True, creationflags=0x40)
    for p in paths:
        p.unlink()
    here.rmdir()
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    name, out = {v: k for k, v in arms.items()}, [{k: [] for k in arms} for _ in games]
    for x in csv.DictReader(r.stdout.splitlines()):
        i = int(x["game"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1].removeprefix("file:").removesuffix(".tree"))
        out[i][name[x["rule"]]].append((int(x["steps"]), float(x["nash_conv_last"]) / games[i].range, float(x["nash_conv"]) / games[i].range))
    return [{k: list(zip(*sorted(v))) for k, v in o.items()} for o in out]


def passes(curve, marks=MARKS, read="best"):
    """First look from which on the error stays at or below each mark. None: never"""
    at, last, average = map(np.asarray, curve)
    e = {"best": np.minimum(last, average), "last": last, "average": average}[read]
    e = np.maximum.accumulate(e[::-1])[::-1]
    return [int(at[np.argmax(e <= m)]) if (e <= m).any() else None for m in marks]
