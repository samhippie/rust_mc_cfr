"""Topic 21, P2: UCF's regret sums multiplied once by 10, after 10,000 iterations, at chosen infosets

    python experiments/t21_kick.py kicks    (after t21_map.py) -> results/t21-kicks.csv, t21-tracks.csv, t21-kicked.csv
    python experiments/t21_kick.py more     the arms below added after the first ones were seen -> results/t21-more.csv, t21-more-tracks.csv

Arms, per copy (sets chosen from UCF's state at the same iteration of the same copy):
  none      no kick
  target    among the worst 10% (nearest equilibrium, single swaps) and alternating
  moving    as many, at random, among the infosets whose strategy moves (mean step above 1e-12) and that are not in target
  fault     as many, the worst ones that don't alternate (all of them if fewer)
  joint     the joint set of 80% (t21_map.joint, backward); added after P1's first trial
  all       every infoset
  shuffled  as many as joint, at random among the infosets whose strategy moves
  rest      every moving infoset that is not in joint
  still     every infoset whose strategy doesn't move
  all x3, all x30, all x0.3    every infoset, by another factor
Tracked: every infoset's positive regret sum and pace product 0, 100, 1,000 and 10,000 iterations after the kick, against the same
iterations of the run without it. A copy with fewer than 3 infosets in target has no target, moving or fault arm.
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from t21_map import JOBS, RUN, STATES
from t21_runs import GAMES, HOME, LOW, ROOT, SEEDS, UCF, tree

KICKS = HOME / "kicks"
OFFSETS = [0, 100, 1000, 10000]
FACTOR = 10


def sets(game, seed, tab, rng):
    t = tab[(tab.game == game) & (tab.seed == seed)]
    k = int(np.ceil(0.1 * len(t)))
    worst, turns = (t["rank"] <= k) & (t.fault > 0), t.turn >= 0.8
    out = {"none": [], "all": t.infoset.tolist(), "joint": t.infoset[t.backward].tolist()}
    target = t.infoset[worst & turns].tolist()
    if len(target) >= 3:
        out["target"] = target
        out["moving"] = rng.choice(t.infoset[(t.step > 1e-12) & ~(worst & turns)], len(target), replace=False).tolist()
        out["fault"] = t[~turns & (t.fault > 0)].sort_values("rank").infoset.head(len(target)).tolist()
    return out, {"game": game, "seed": seed, "worst": int(worst.sum()), "alternating": int(turns.sum()), "target": len(target), "alternating_moving": int((turns & (t.step > 1e-12)).sum()), "moving": int((t.step > 1e-12).sum())}


def more_sets(game, seed, tab, rng):
    t = tab[(tab.game == game) & (tab.seed == seed)]
    moves = t.step > 1e-12
    return {"none": [], "shuffled": rng.choice(t.infoset[moves], int(t.backward.sum()), replace=False).tolist(), "rest": t.infoset[moves & ~t.backward].tolist(), "still": t.infoset[~moves].tolist(),
            "all x3": t.infoset.tolist(), "all x30": t.infoset.tolist(), "all x0.3": t.infoset.tolist()}, None


def kicks(sets=sets, out=("kicks", "tracks", "kicked")):
    KICKS.mkdir(exist_ok=True)
    tab = pd.read_csv(ROOT / "results" / "t21-infosets.csv.gz")
    tab = tab[(tab.rule == "UCF") & (tab.budget == 10000) & (tab.reference == "nearest")]
    jobs, counts = [], []
    for g in GAMES:
        for s in SEEDS:
            at = int(pd.read_csv(STATES / f"{g}-{s}-UCF.csv").query("budget == 10000").steps.iloc[0])
            chosen, c = sets(g, s, tab, np.random.default_rng([21, s]))
            counts.append(c)
            for arm, ids in chosen.items():
                f = KICKS / f"{g}-{s}-{arm}.txt".replace(" ", "_")
                f.write_text(" ".join(map(str, ids)))
                jobs.append((g, s, arm, at, f))

    def one(job):
        g, s, arm, at, f = job
        stem = KICKS / f.name[:-4]
        if not Path(f"{stem}.csv").exists():
            subprocess.run([RUN, f"file:{tree(g, s)}", UCF, "20000,50000", "1", str(stem), "--kick", str(f), str(at), arm.split(" x")[1] if " x" in arm else str(FACTOR), "--track", str(at), ",".join(map(str, OFFSETS))],
                           check=True, capture_output=True, creationflags=LOW)
        c = pd.read_csv(f"{stem}.csv")
        n = int(c.infosets.iloc[0])
        track = np.fromfile(f"{stem}.track.bin", "<f8").reshape(len(OFFSETS), 2, n)
        return [{"game": g, "seed": s, "arm": arm, "kicked": len(f.read_text().split()), "at": at, "budget": int(r.budget), "nash_conv": r.nash_conv / r["range"], "nash_conv_last": r.nash_conv_last / r["range"],
                 "restarts": r.restarts, "answer": r.answer, "down": r.paced_down} for _, r in c.iterrows()], track

    t = time.time()
    with ThreadPoolExecutor(JOBS) as pool:
        got = list(pool.map(one, jobs))
    print(f"kicks: {len(jobs)} runs, {time.time() - t:.0f} s here")
    d = pd.DataFrame([r for x, _ in got for r in x])
    base, rows = {(j[0], j[1]): x[1] for j, x in zip(jobs, got) if j[2] == "none"}, []
    for (g, s, arm, at, f), (_, track) in zip(jobs, got):
        ids = np.array(f.read_text().split(), int)
        if len(ids):
            for k, o in enumerate(OFFSETS):
                a, b = track[k, 0, ids], base[g, s][k, 0, ids]
                ok = (a > 0) & (b > 0)
                q = np.quantile(a[ok] / b[ok], [.1, .5, .9]) if ok.any() else [np.nan] * 3
                rows.append({"game": g, "seed": s, "arm": arm, "offset": o, "infosets": int(ok.sum()), "low": q[0], "median": q[1], "high": q[2], "at_least_2": float((a[ok] / b[ok] >= 2).mean()) if ok.any() else np.nan})
    d.to_csv(ROOT / "results" / f"t21-{out[0]}.csv", index=False)
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"t21-{out[1]}.csv", index=False)
    if len(out) > 2:
        pd.DataFrame(counts).to_csv(ROOT / "results" / f"t21-{out[2]}.csv", index=False)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"kicks": kicks, "more": lambda: kicks(more_sets, ("more", "more-tracks"))}[s]()
