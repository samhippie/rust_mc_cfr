"""Topic 09 follow-up 5: what R/sparse's restarts keep, on the two small-sum winners and three controls

    python experiments/f09_cosine.py records    `lab cycle` windows around every restart
    python experiments/f09_cosine.py match      the first and last window of each game against `lab run`

Games: the winners `signal:seed=5` and `leduc:bets=2-2` (small regret sums at restarts gained there:
/unit:K in t09's hard table, the pace rules against UNDO in the rounding re-check), and as controls
the three stalled games where /unit:3 lost most against R/sparse at 50,000 in t09 (results/t09-p7.csv
against t09-p1.csv; all three non-duel, where the recorded runs are the fixed binary's to the bit):
`signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (10.7 orders), `leduc:ranks=4` (10.3),
`signal:seed=44` (9.9). Chosen by that rule before any record was read.

Restarts: R/sparse's (kinds average and extrapolated) in the fixed binary's run of the game itself
(results/f09-p1rerun-events-1.csv: all five games are among the 58), at iterations 2 to 49,800.

records: `lab cycle --algos R/sparse --steps s-2 --window 102` for every restart s, so the record
holds pass s-1 (before the restart), pass s (the restart has set each infoset's regrets to its kept
mass spread as the target strategy says) and the 100 passes after. Pinned binary of
experiments/f09_runs.py. F:/claude-hdd-scratch/rust_mc_cfr-lab/f09/cos/.

match: `lab cycle` counts iterations, `lab run` iterations plus restart checks, so the run's state
after T iterations is its checkpoint at T + c(T), c(T) the checks made by then (the first event
after T: work - step). The last iterate's NashConv over the range the cycle prints at T and T + W
(4 significant digits, both precise) against the run's at that checkpoint and one budget unit either
side (results/f09-cos-match.csv).
"""

import importlib.util
import os
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("f09_runs", ROOT / "experiments" / "f09_runs.py")
f09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f09)
BIN = f09.BIN
OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f09/cos")
WINNERS = ["signal:seed=5", "leduc:bets=2-2"]
CONTROLS = ["signal:seed=280+mistake:30:0.5:335+noise:0.03:555", "leduc:ranks=4", "signal:seed=44"]
WINDOW = 102
BELOW_NORMAL = 0x00004000


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def restarts():
    e = pd.read_csv(RESULTS / "f09-p1rerun-events-1.csv")
    out = {}
    for g in WINNERS + CONTROLS:
        x = e[(e.game == g) & e.kind.isin(["average", "extrapolated"])]
        out[g] = [int(s) for s in x.step if 2 <= s <= 49_800]
    return out, e


def path_of(game, s):
    return OUT / f"{safe(game)}-{s}.csv"


def record(job):
    game, s = job
    p = path_of(game, s)
    if not p.exists():
        with open(p.with_name(p.stem + "-log.txt"), "w", encoding="utf-8") as f:
            subprocess.run([BIN, "cycle", "--games", game, "--algos", f09.R, "--steps", str(s - 2), "--window", str(WINDOW), "--jobs", "1",
                            "--out", str(p)], check=True, stdout=f, cwd=ROOT, creationflags=BELOW_NORMAL)
    return game, s


def ranges(games):
    out = {}
    for g in games:
        text = subprocess.run([BIN, "info", g], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
        cells = [c.strip() for c in text[1].split(",")]
        out[g] = float(cells[-2]) - float(cells[-3])
    return out


def checks_by(ev, T):
    """checks made after T iterations: the first event after T's work - step (an event's work leaves out
    its own checks); past the last event (a run at its floor stops checking) that undercounts by the last
    event's own checks (1 to 3), so the caller also looks up to 3 units further"""
    later = ev[ev.step > T]
    return int(later.iloc[0].work - later.iloc[0].step) if len(later) else int(ev.iloc[-1].work - ev.iloc[-1].step)


def past_last(ev, T):
    return not (ev.step > T).any()


def match():
    rs, e = restarts()
    rng = ranges(WINNERS + CONTROLS)
    rows = []
    tmp = OUT / "match-run.csv"
    for g, steps in rs.items():
        ev = e[e.game == g].sort_values("step")
        picks = sorted({steps[0], steps[-1]})
        targets, past = {}, {}
        for s in picks:
            for t in (s - 2, s - 2 + WINDOW):
                targets[(s, t)] = t + checks_by(ev, t)
                past[(s, t)] = past_last(ev, t)
        at = sorted({b + k for b in targets.values() for k in (-1, 0, 1, 2, 3, 4) if b + k >= 1})
        if tmp.exists():
            tmp.unlink()
        subprocess.run([BIN, "run", "--games", g, "--algos", f09.R, "--est", "full", "--steps", str(max(at) + 1), "--points", "1",
                        "--at", ",".join(map(str, at)), "--jobs", "1", "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                       creationflags=BELOW_NORMAL)
        r = pd.read_csv(tmp).set_index("steps")
        r = r[~r.index.duplicated()]
        for (s, t), b in targets.items():
            text = path_of(g, s).with_name(path_of(g, s).stem + "-log.txt").read_text(encoding="utf-8")
            m = re.search(r"NashConv ([-0-9.e]+) at (\d+) and ([-0-9.e]+) at (\d+)", text)
            cyc = float(m.group(1)) if t == s - 2 else float(m.group(3))
            row = {"game": g, "restart": s, "T": t, "budget": b, "past_last_check": past[(s, t)], "cycle_nc_last": cyc}
            for k, name in ((-1, "before"), (0, "run"), (1, "after")):
                v = float(r.at[b + k, "nash_conv_last"]) / rng[g] if b + k in r.index else np.nan
                row[f"{name}_nc_last"] = v
                row[f"{name}_match"] = bool(float(f"{v:.3e}") == cyc) if np.isfinite(v) else False
            # past the last check the count is short by the last event's own checks: which of b+1..b+4 match
            row["past_match_offsets"] = ",".join(str(k) for k in (1, 2, 3, 4) if b + k in r.index
                                                 and float(f"{float(r.at[b + k, 'nash_conv_last']) / rng[g]:.3e}") == cyc) if past[(s, t)] else ""
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f09-cos-match.csv", index=False)
    print(d.to_string())


def main():
    f09.lower_priority()
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "records":
        OUT.mkdir(parents=True, exist_ok=True)
        rs, _ = restarts()
        jobs = [(g, s) for g, steps in rs.items() for s in steps]
        jobs.sort(key=lambda j: -j[1])
        t0 = time.time()
        with Pool(int(os.environ.get("JOBS", "6"))) as pool:
            for g, s in pool.imap_unordered(record, jobs):
                pass
        print(f"{len(jobs)} records in {time.time() - t0:.0f} s")
    elif part == "match":
        match()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
