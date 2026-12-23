"""Topic 30: the end states of topic 18's settled runs (its P4 parts on F: hold curves and rows, not states)

    python experiments/t30_states.py [JOBS]      -> F:/claude-hdd-scratch/rust_mc_cfr-lab/t30/states/*.pkl

Plain pdcfr+ in topic 18's Python engine, which is deterministic: each run is repeated to the pass T_end that
results/t18-p4.csv.gz records, without its NashConv readings, so the end state is that run's own (t30_kappa.py checks
h_max and h_min against the recorded ones). Kept: (t, R, m) at T_end and at 20 passes a decade from pass 100 on, and how
often each action's support status changed over the last 40 passes. The seven duels of P1 are read from
t18/parts/p1 instead (their state after 1,000,000 or 1,100,000 passes).
"""

import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t30")
COPIES = ["1", "1.0000000001"]
TAU = 1e-9


def recorded():
    p = pd.read_csv(M.RESULTS / "t18-p4.csv.gz", dtype={"copy": str})
    p["copy"] = np.where(p["copy"].str.startswith("1.0000000001"), COPIES[1], COPIES[0])
    return p.set_index(["game", "copy"])


def state_file(game, k):
    d = SCRATCH / "states"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{t03.safe(game)}__{k}.pkl"


def run_one(args):
    game, k, end = args
    out = state_file(game, k)
    if out.exists():
        return args
    t0 = time.process_time()
    eng = M.engine(game, k)
    grid = {int(round(x)) for x in 10 ** (np.arange(40, 121) / 20)} | {end}
    r, kept = M.Run(eng), {}
    seen, flips = None, [np.zeros(px.n, int) for px in eng.px]
    while r.t < end:
        r.step()
        if r.t in grid:
            kept[r.t] = ([a.copy() for a in r.R], [a.copy() for a in r.m])
        if r.t >= end - 40:
            now = [s > TAU for s in r.sigma()]
            if seen is not None:
                for p in (0, 1):
                    flips[p] += now[p] != seen[p]
            seen = now
    Q.save(out, {"game": game, "copy": k, "T": end, "states": kept, "flips": flips, "nc": r.nash_conv(), "seconds": time.process_time() - t0})
    print(f"{game} x{k}: {end:,} passes, NashConv {r.nash_conv():.1e} [{time.process_time() - t0:.0f}s]", flush=True)
    return args


def end_state(game, k):
    """(T, R, m, flips or None) of the settled run's end"""
    if game in M.SEVEN:
        return (*pickle.load(open(Q.part("p1", game, k), "rb"))["stateT"], None)
    x = pickle.load(open(state_file(game, k), "rb"))
    return (x["T"], *x["states"][x["T"]], x["flips"])


if __name__ == "__main__":
    t03.lower_priority()
    rec = recorded()
    todo = [(g, k, int(rec.T_end[(g, k)])) for g, k in rec.sort_values("seconds", ascending=False).index if g not in M.SEVEN]
    Q.pooled(run_one, todo, int(sys.argv[1]) if len(sys.argv) > 1 else 6)
