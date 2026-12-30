"""T56: checks of th56_run.rs against things with a known answer. Seeds: trial block.
    th56_tests.py lab      the same runs by the lab's program (three games, three calls), and half prediction
    th56_tests.py luck     without luck the reading is the exact error, at every look and under both kinds of averages; a full-pass run reads average and last strategy exactly
    th56_tests.py fixed    fresh samples of a held pair of strategies: read as told on average not below the truth, crosswise not above it"""
import csv
import io
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

LAB, HOME = "F:/claude-hdd-scratch/theory/bin/lab-0ab477f.exe", Path("F:/claude-hdd-scratch/theory/T56")
RUN = HOME / "bin/run.exe"
GAMES = ["leduc:cap=1", "liars-dice:sides=3:dice=1-1", "goofspiel:4:info=winners+mistake:30:0.5:254"]          # published and used ones


def call(*a):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, creationflags=0x4000)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout


def tree(name):
    path = HOME / "trees" / (name.replace(":", "_").replace("+", "~") + ".tree")
    if not path.exists():
        call(LAB, "export", name, path)
    return path


def lab(name, algo, est, batch, steps, at, seed):
    text = call(LAB, "run", "--games", name, "--algos", algo, "--est", est, *(["--batch", batch] if batch else []), "--steps", steps, "--at", at, "--seeds", seed, "--jobs", 1)
    return {int(r["steps"]): r for r in csv.DictReader(io.StringIO(text))}


def compare():
    worst = 0
    for g in GAMES:
        for arm, algo, est, batch in (("today", "dcfr:2:0.5:1", "es+even:opp/predict", "1000/hold:10"), ("ci", "dcfr:2:0.5:1", "es/predict", "1000/hold:10"), ("es", "cfr", "es", "1")):
            looks = [400, 4000, 40000]
            rows = lab(g, algo, est, batch, 40000, ",".join(map(str, looks)), 1119000)
            for x in (x.split() for x in call(RUN, tree(g), arm, "t" + ",".join(map(str, looks)), 1119000, 1, "quick").splitlines()):
                r = rows[int(x[3])]
                e = float(x[5]) + float(x[6])
                off = abs(e / float(r["nash_conv"]) - 1)
                worst = max(worst, off)
                print(f"{g[:44]:44} {arm:6} {x[3]:>6} traversals, nodes {x[4]} (lab {r['touches']}), error {e:.10e} (lab {float(r['nash_conv']):.10e}), off by {off:.0e}")
    print(f"worst relative difference {worst:.1e}")
    for g in GAMES:
        rows = lab(g, "pdcfr+/guess:cur:1:0.5", "full", None, 200, "10,50,200", 1)
        for x in (x.split() for x in call(RUN, tree(g), "full", "10,50,200").splitlines()):
            print(f"{g[:44]:44} half prediction, pass {x[1]:>3}: average {float(x[2]):.9e} (lab {float(rows[int(x[1])]['nash_conv']):.9e})")


def luck():
    for g in GAMES:
        for arm in ("none", "none+pl"):
            x = [x.split() for x in call(RUN, tree(g), arm, "t40,400,4000,20000", 1, 1, "quick").splitlines()]
            print(f"{g[:44]:44} {arm:8}", " | ".join(f"{float(r[5]) + float(r[6]):.10e} read {float(r[7]) + float(r[8]):.10e}" for r in x))
        for x in (x.split() for x in call(RUN, tree(g), "full", "1,10,100,1000").splitlines()):
            print(f"{g[:44]:44} full, pass {x[1]:>4}: lab's average {float(x[2]):.6e}, average as met {float(x[3]):.12e} read {float(x[4]):.12e} | last play {float(x[5]):.12e} read {float(x[6]):.12e}")


def fixed():
    """the strategies of a short run, scored by 40 fresh samples each"""
    for g in GAMES:
        r = [x.split() for x in call(RUN, tree(g), "today", "t800", 1119010, 40).splitlines()]
        told = [(float(x[19]) + float(x[20])) / (float(x[5]) + float(x[6])) for x in r]
        cross = [(float(x[21]) + float(x[22])) / (float(x[5]) + float(x[6])) for x in r]
        f = lambda v: f"{mean(v):.3f} +- {2 * stdev(v) / math.sqrt(len(v)):.3f}"
        print(f"{g[:44]:44} fresh samples over the truth: as told {f(told)}, crosswise {f(cross)}")


if __name__ == "__main__":
    {"lab": compare, "luck": luck, "fixed": fixed}[sys.argv[1]]()
