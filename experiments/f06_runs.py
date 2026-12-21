"""Topic 06's follow-ups: rounding copies of the full-pass grid and a short `pdcfr+` trace

    python experiments/f06_runs.py plan             the calls in order, with estimated cost
    python experiments/f06_runs.py PART [PART ...]  run them (resumable: `lab run --out` skips
                                                    runs the file already holds)

Parts (on the 192 mixed games of E4's corpus unless said, full passes, written to
results/f06-runs.csv unless said):
  fu1     follow-up 1: `dcfr`'s gamma cell dcfr:1.5:0:G, G in {0, 1, 2, 4}, at 5,000 iterations
          (checkpoints 2 a decade, as topic 06's grid), and `pdcfr+` at 5,000 with 16 checkpoints a
          decade (so its first 1,000 iterations are follow-up 3's trace), on three rounding copies:
          the game as it is and scaled by K = 1 +- 1e-10 (`+scale:K`, exact for these rules: every
          threshold in them is a ratio of payoff-sized quantities, see experiments/rep_shift.py)
  gridB   follow-up 2: the other 36 rules of topic 06's grid (dcfr:A:B:G for A in {1, 1.5, 3},
          B in {0, 0.5, 1}, G in {0, 1, 2, 4} less the fu1 cell; dcfr:2.3:-:G+/predict, G in
          {0, 1, 2, 4}) on half B (E9's split), copies K = 1 + 1e-10 and K = 1 - 1e-10
  gridA   the same 36 on half A, copy K = 1 + 1e-10 (the best fixed rule is chosen on half A;
          not run: topic 06's own run picks `pdcfr+` on half A by 0.70 orders over the next rule)
  cfr     follow-up 4's check of E4's degenerate test (plain CFR's last iterate below 1e-12 x range
          at 5,000): plain `cfr` on all 276 games, five copies (the three above and K = 1 +- 3e-10),
          to results/f06-cfr.csv

Binary: a pinned copy of target-alt2's lab (built from 96252da, the last commit that touched src/)
at F:/claude-hdd-scratch/rust_mc_cfr-lab/f06/lab-96252da.exe. NashConv is scored precisely (the
default since 1442c82); topic 06's own grid (results/t06-full.csv) was scored plain, with the
pre-fix binary under `--jobs N`.

Each call is one `lab run` process at below-normal priority with --jobs set from the machine's
load before the call (at most 8, 75% cap; experiments/rep_shift.py `allowed`).
"""

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e10 = _load("e10_analysis", ROOT / "analysis" / "e10.py")  # E9's half split (experiments/ has an e10 too)

LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f06/lab-96252da.exe"
OUT = RESULTS / "f06-runs.csv"
BELOW_NORMAL = 0x00004000
UP, DOWN = "1.0000000001", "0.9999999999"
COPIES = ("1", UP, DOWN)
CFR_COPIES = COPIES + ("1.0000000003", "0.9999999997")
GAMMAS = ["0", "1", "2", "4"]
FU1 = [f"dcfr:1.5:0:{g}" for g in GAMMAS]
GRID = ([f"dcfr:{a}:{b}:{g}" for a in ["1", "1.5", "3"] for b in ["0", "0.5", "1"] for g in GAMMAS]
        + [f"dcfr:2.3:-:{g}+/predict" for g in GAMMAS])
GRID = [r for r in GRID if r not in FU1]
FACTOR = 1.2  # these runs' seconds over topic 06's recorded ones (timed on goofspiel:5 bids)


def mixed():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    d = t.groupby("game").degenerate.first().astype(bool)
    return sorted(d[~d].index)


def halves():
    return e10.halves(mixed())


def gs(games, k):
    return games if k == "1" else [f"{g}+scale:{k}" for g in games]


def calls():
    """(part, games, rules, points, copy) in order"""
    a, b = halves()
    m = mixed()
    out = []
    for k in COPIES:
        out.append(("fu1", gs(m, k), FU1, 2, k))
        out.append(("fu1", gs(m, k), ["pdcfr+"], 16, k))
    for k in (UP, DOWN):
        out.append(("gridB", gs(b, k), GRID, 2, k))
    out.append(("gridA", gs(a, UP), GRID, 2, UP))
    allg = sorted(pd.read_csv(RESULTS / "e4-corpus.csv").game)
    for k in CFR_COPIES:
        out.append(("cfr", gs(allg, k), ["cfr"], 2, k))
    return out


def estimate(games, rules):
    d = pd.read_csv(RESULTS / "t06-full.csv.gz" if not (RESULTS / "t06-full.csv").exists() else RESULTS / "t06-full.csv")
    d = d[d.steps == 5000]
    d["rule"] = d.rule.replace({"dcfr": "dcfr:1.5:0:2", "pdcfr+": "dcfr:2.3:-:5+/predict"})
    base = [g.split("+scale:")[0] for g in games]
    rr = [r.replace("pdcfr+", "dcfr:2.3:-:5+/predict") for r in rules]
    if rules == ["cfr"]:
        rr = ["cfr"]
    return float(d[d.game.isin(base) & d.rule.isin(rr)].seconds.sum()) * FACTOR


def plan():
    total = 0.0
    for part, games, rules, points, k in calls():
        s = estimate(games, rules) / 3600
        total += s
        print(f"{part} copy {k}: {len(games)} games x {len(rules)} rules, points {points}: about {s:.2f} core-hours "
              f"(running total {total:.2f})")


def run(parts):
    rep_shift.lower_priority()
    t_all = time.time()
    for part, games, rules, points, k in calls():
        if part not in parts:
            continue
        jobs = rep_shift.allowed(0)
        t0 = time.time()
        print(f"{part} copy {k}: {len(games)} games x {len(rules)} rules, --jobs {jobs}", flush=True)
        out = RESULTS / "f06-cfr.csv" if part == "cfr" else OUT
        subprocess.run([LAB, "run", "--games", ",".join(games), "--algos", ",".join(rules), "--est", "full",
                        "--steps", "5000", "--points", str(points), "--jobs", str(jobs), "--out", str(out)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)
        print(f"  done in {time.time() - t0:.0f}s wall", flush=True)
    print(f"all done in {time.time() - t_all:.0f}s wall", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "plan":
        plan()
    else:
        run(set(sys.argv[1:]))
