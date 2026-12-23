"""Topic 32, first step: the dial and the square

    python experiments/t32_runs.py dial | square      -> results/t32-dial.csv, results/t32-square.csv.gz
    python experiments/t32_runs.py dial2              -> results/t32-dial2.csv: the dial with the other share at 0.55 and 0.7

  dial    x* = d (player 1, who updates first, near the edge) and y* = d with the other share at 0.4, 0.5, 0.6,
          and Cai et al.'s game; d from 0.1 to 0.0003; the seven rules of t32_common.RULES; copies 1 to 5
          (1 to 11 where the other share is 1/2 and for Cai et al.'s); 5,000,000 iterations, 20,000,000 for the plain rules
  square  all mixed 2 x 2 games by equilibrium on the pilot's 21 x 21 values, copies 1 to 5, 50,000 iterations

One row a run: the first checkpoint at or below 1e-12 for the better of the answer and the last iterate (`best`) and
for the last iterate (`last`), empty without one, and where the run stood at its end. Curves are not kept.
At most JOBS (6) processes of one thread at below-normal priority.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("JOBS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import rep_shift  # noqa: E402
import t32_common as C  # noqa: E402

D = [0.1, 0.03, 0.01, 0.003, 0.001, 0.0003]
V = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
V = np.sort(np.r_[V, 1 - V[1:]]).round(6)
PLAIN, SMART = ["full", "half"], ["UCF", "noundo", "fitskip", "nopace", "R/sparse"]


def summary(d):
    d = d.assign(best=d[["nash_conv", "nash_conv_last"]].min(axis=1))
    key = ["game", "rule"]
    end = d.sort_values("steps").groupby(key).tail(1).set_index(key)
    out = pd.DataFrame({"best": d[d.best <= C.TOL].groupby(key).steps.min(), "last": d[d.nash_conv_last <= C.TOL].groupby(key).steps.min()}).reindex(end.index)
    out["steps"], out["end_best"], out["end_last"] = end.steps, end.best, end.nash_conv_last
    return out.astype({"best": "Int64", "last": "Int64"}).reset_index()


def one(tag, games, rules, most):
    """Runs one group and returns its summary; the curves are deleted"""
    keep = C.HOME / "parts" / f"{tag}.csv"
    if not keep.exists():
        raw = C.HOME / "raw" / f"{tag}.csv"
        s = summary(C.solve(games, rules, most, raw))
        keep.parent.mkdir(exist_ok=True)
        s.to_csv(keep, index=False)
        raw.unlink()
    return pd.read_csv(keep, dtype={"best": "Int64", "last": "Int64"})


def dial2():
    return (t for t in dial((0.55, 0.7)) if "_cai_" not in t[0])


def dial(others=(0.4, 0.5, 0.6)):
    for d in D:
        for fam in ("x", "y"):
            for o in others:
                x, y = (d, o) if fam == "x" else (o, d)
                p = f"trees/dial_{fam}_{o}_{d}.tree"
                C.save(C.HOME / p, f"{fam}{o}:{d}", [[1]], [[C.square(x, y)]])
                for tag, rules, most in (("plain", PLAIN, 20_000_000), ("smart", SMART, 5_000_000)):
                    yield f"dial_{fam}_{o}_{d}_{tag}", [(p, k) for k in range(1, 12 if o == 0.5 else 6)], rules, most
        p = f"trees/dial_cai_0.5_{d}.tree"
        C.save(C.HOME / p, f"cai:{d}", [[1]], [[C.cai(d)]])
        for tag, rules, most in (("plain", PLAIN, 20_000_000), ("smart", SMART, 5_000_000)):
            yield f"dial_cai_0.5_{d}_{tag}", [(p, k) for k in range(1, 12)], rules, most


def square():
    for x in V:
        games = []
        for y in V:
            p = f"trees/sq_{x}_{y}.tree"
            C.save(C.HOME / p, f"{x},{y}", [[1]], [[C.square(x, y)]])
            games += [(p, k) for k in range(1, 6)]
        for r in C.RULES:
            yield f"sq_{x}_{r.replace('/', '')}", games, [r], 50_000


def main():
    part = sys.argv[1]
    tasks = list({"dial": dial, "dial2": dial2, "square": square}[part]())
    (C.HOME / "raw").mkdir(exist_ok=True)
    start = time.time()
    # the smallest shares take longest
    tasks.sort(key=lambda t: -t[3])
    with ThreadPoolExecutor(rep_shift.allowed(0)) as pool:
        parts = list(pool.map(lambda t: one(*t), tasks))
    d = pd.concat(parts, ignore_index=True)
    name = d.game.str.extract(r"file:trees/(?:dial|sq)_(.*?)\.tree(?:\+scale:(.*))?$")
    d["copy"] = ((name[1].astype(float) - 1) * 1e10).round().astype(int)
    if part != "square":
        d[["family", "other", "d"]] = name[0].str.split("_", expand=True)
        cols = ["family", "other", "d"]
    else:
        d[["x", "y"]] = name[0].str.split("_", expand=True)
        cols = ["x", "y"]
    d = d.sort_values(cols + ["rule", "copy"])[cols + ["rule", "copy", "best", "last", "steps", "end_best", "end_last"]]
    d.to_csv(C.ROOT / "results" / (f"t32-{part}.csv" + (".gz" if part == "square" else "")), index=False)
    print(f"{part}: {len(d)} runs, {time.time() - start:.0f} s, {d.steps.sum() / 1e6:.0f} million iterations")


if __name__ == "__main__":
    main()
