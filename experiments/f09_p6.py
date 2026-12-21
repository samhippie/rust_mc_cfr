"""Topic 09 follow-up 1, P6: which infosets UNDO's pace shrinks in stretches without restarts, on five
rounding copies, with every `lab cycle` window checked against its run

    python experiments/f09_p6.py plan      the stretches and windows (results/f09-p6-windows.csv)
    python experiments/f09_p6.py records   the windows and each copy's end-of-run record
    python experiments/f09_p6.py match     each window against `lab run` (results/f09-p6-match.csv)

UNDO is E19's `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse`, on
t09's four P6 games (duel:seed=51, leduc:ranks=9+mistake:10:0.5, leduc:bets=2-2, duel:seed=24) and
five copies each (the game scaled by 1, 1 +- 1e-10, 1 +- 2e-10). Restarts come from the same copy's
`lab run --events` (experiments/f09_runs.py sens and undo6).

Labels, fixed before any window was read (t09 took them from E19's runs by eye):
- a stretch runs from one restart to the next, or from the last restart to the run's end (50,000
  less the checks made); long stretches are 2,000 iterations or more;
- revives: a long stretch that ends in a restart followed by at least 2 more within 1,000
  iterations, where the restarts' NashConv falls at least 100 times from the stretch's first restart
  to the last restart within those 1,000 iterations;
- stalls: the final stretch, long, of a run that ends above 1e-10 of the range;
- slows: any other long stretch.
Windows: 100 passes starting at 10%, 30% and 60% of each long stretch (rounded down to a multiple of
100), as `lab cycle --steps T --window 100`; each copy's final support from
`lab cycle --steps 49998 --window 2` (as t09's p6). Records: F:/claude-hdd-scratch/rust_mc_cfr-lab/f09/p6.

Matching: as experiments/f07_windows.py (cycle counts iterations, run counts iterations plus checks).

Scaled down for cost after `plan` (before any record was made): leduc:ranks=9+mistake:10:0.5 costs
about 9 ms an iteration, so its 30 windows (450,000 iterations of lead-in), five end records and
five match runs would take about 2.3 core-hours. Only its "revives" windows are recorded (P6
contrasts revives with stalls; its other windows are "slows"), and end records are made only for
copies with a recorded window (`kept`).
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
OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f09/p6")
GAMES = {"d51": "duel:seed=51", "r9m": "leduc:ranks=9+mistake:10:0.5", "bets": "leduc:bets=2-2", "d24": "duel:seed=24"}
WINDOW = 100
BELOW_NORMAL = 0x00004000


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def events():
    frames = []
    for k in f09.SCALES:
        p = RESULTS / f"f09-sens-events-{k}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    p = RESULTS / "f09-undo6-events-all.csv"
    if p.exists():
        frames.append(pd.read_csv(p))
    e = pd.concat(frames, ignore_index=True)
    return e[e.rule == f09.UNDO]


def runs():
    frames = [pd.read_csv(RESULTS / f"f09-sens-run-{k}.csv") for k in f09.SCALES if (RESULTS / f"f09-sens-run-{k}.csv").exists()]
    if (RESULTS / "f09-undo6-run-all.csv").exists():
        frames.append(pd.read_csv(RESULTS / "f09-undo6-run-all.csv"))
    r = pd.concat(frames, ignore_index=True)
    return r[r.rule == f09.UNDO]


def ranges(games):
    out = {}
    for g in games:
        text = subprocess.run([BIN, "info", g], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
        cells = [c.strip() for c in text[1].split(",")]
        out[g] = float(cells[-2]) - float(cells[-3])
    return out


def plan():
    e, r = events(), runs()
    names = [f09.scaled(g, k) for g in GAMES.values() for k in f09.SCALES]
    rng = ranges(names)
    rows = []
    for tag, game in GAMES.items():
        for k in f09.SCALES:
            name = f09.scaled(game, k)
            x = e[e.game == name].sort_values("step")
            if not len(x):
                continue
            rr = x[x.kind.isin(["average", "extrapolated"])]
            steps = rr.step.values.astype(int)
            nc = np.where(rr.kind == "average", rr.average, rr.extrapolated)
            end = 50_000 - int(x.iloc[-1].work - x.iloc[-1].step)
            y = r[r.game == name]
            last = y.loc[y.steps.idxmax()]
            final = min(last.nash_conv, last.nash_conv_last) / rng[name]
            bounds = list(zip(steps, list(steps[1:]) + [end]))
            for j, (a, b) in enumerate(bounds):
                if b - a < 2000:
                    continue
                if j == len(bounds) - 1:
                    label = "stalls" if final > 1e-10 else "slows"
                else:
                    after = [i for i in range(j + 1, len(steps)) if steps[i] <= b + 1000]
                    fall = nc[j] / nc[after[-1]] if len(after) >= 3 else 0.0
                    label = "revives" if len(after) >= 3 and fall >= 100 else "slows"
                for frac in (0.1, 0.3, 0.6):
                    T = int((a + frac * (b - a)) // 100 * 100)
                    rows.append(dict(tag=tag, game=game, copy=k, name=name, stretch_start=int(a), stretch_end=int(b), label=label, frac=frac, T=T,
                                     final_nc=final))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f09-p6-windows.csv", index=False)
    print(d.groupby(["tag", "copy", "label", "stretch_start", "stretch_end"]).size().to_string())
    return d


def kept(w):
    """the windows recorded: all but leduc:ranks=9+mistake's slows windows (cost)"""
    return w[(w.tag != "r9m") | (w.label == "revives")]


def window_path(tag, k, T):
    return OUT / f"{tag}-{k}-{T}.csv"


def end_path(tag, k):
    return OUT / f"end-{tag}-{k}.csv"


def cycle(job):
    name, steps, window, path = job
    if not path.exists():
        with open(path.with_name(path.stem + "-log.txt"), "w", encoding="utf-8") as f:
            subprocess.run([BIN, "cycle", "--games", name, "--algos", f09.UNDO, "--steps", str(steps), "--window", str(window), "--jobs", "1",
                            "--out", str(path)], check=True, stdout=f, cwd=ROOT, creationflags=BELOW_NORMAL)
    return name, steps


def records():
    OUT.mkdir(parents=True, exist_ok=True)
    w = kept(pd.read_csv(RESULTS / "f09-p6-windows.csv", dtype={"copy": str}))
    jobs = [(x["name"], int(x["T"]), WINDOW, window_path(x["tag"], x["copy"], int(x["T"]))) for _, x in w.iterrows()]
    for tag, game in GAMES.items():
        for k in f09.SCALES:
            if ((w.tag == tag) & (w["copy"] == k)).any():
                jobs.append((f09.scaled(game, k), 49_998, 2, end_path(tag, k)))
    jobs.sort(key=lambda j: -(j[1] * (20 if "ranks=9" in j[0] else 1)))
    t0 = time.time()
    with Pool(int(os.environ.get("JOBS", "6"))) as pool:
        for name, s in pool.imap_unordered(cycle, jobs):
            print(f"  {name} {s}: {time.time() - t0:.0f} s", flush=True)


def checks_by(ev, T):
    """checks made after T iterations: the first event after T's work - step (an event's work leaves out
    its own checks); past the last event (a run at its floor stops checking) that undercounts by the last
    event's own checks (1 to 3), so the caller also looks up to 3 units further"""
    later = ev[ev.step > T]
    return int(later.iloc[0].work - later.iloc[0].step) if len(later) else int(ev.iloc[-1].work - ev.iloc[-1].step)


def past_last(ev, T):
    return not (ev.step > T).any()


def match():
    w = kept(pd.read_csv(RESULTS / "f09-p6-windows.csv", dtype={"copy": str}))
    e = events()
    rng = ranges(sorted(w["name"].unique()))
    tmp = OUT / "match-run.csv"
    rows = []
    for name, ws in w.groupby("name"):
        ev = e[e.game == name].sort_values("step")
        targets, past = {}, {}
        for T in ws["T"]:
            for t in (T, T + WINDOW):
                targets[t] = t + checks_by(ev, t)
                past[t] = past_last(ev, t)
        at = sorted({b + k for b in targets.values() for k in (-1, 0, 1, 2, 3, 4)})
        if tmp.exists():
            tmp.unlink()
        subprocess.run([BIN, "run", "--games", name, "--algos", f09.UNDO, "--est", "full", "--steps", str(max(at) + 1), "--points", "1",
                        "--at", ",".join(map(str, at)), "--jobs", "1", "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                       creationflags=BELOW_NORMAL)
        r = pd.read_csv(tmp).set_index("steps")
        r = r[~r.index.duplicated()]
        for _, x in ws.iterrows():
            text = window_path(x["tag"], x["copy"], int(x["T"])).with_name(window_path(x["tag"], x["copy"], int(x["T"])).stem + "-log.txt").read_text(encoding="utf-8")
            m = re.search(r"NashConv ([-0-9.e]+) at (\d+) and ([-0-9.e]+) at (\d+)", text)
            for t, cyc in ((int(x["T"]), float(m.group(1))), (int(x["T"]) + WINDOW, float(m.group(3)))):
                b = targets[t]
                row = {"name": name, "tag": x["tag"], "copy": x["copy"], "T": int(x["T"]), "at": t, "budget": b, "past_last_check": past[t],
                       "cycle_nc_last": cyc}
                for k, lab_k in ((-1, "before"), (0, "run"), (1, "after")):
                    v = float(r.at[b + k, "nash_conv_last"]) / rng[name] if b + k in r.index else np.nan
                    row[f"{lab_k}_nc_last"] = v
                    row[f"{lab_k}_match"] = bool(np.isfinite(v) and float(f"{v:.3e}") == cyc)
                row["past_match_offsets"] = ",".join(str(k) for k in (1, 2, 3, 4) if b + k in r.index
                                                     and float(f"{float(r.at[b + k, 'nash_conv_last']) / rng[name]:.3e}") == cyc) if past[t] else ""
                rows.append(row)
        print(f"  {name}: matched", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f09-p6-match.csv", index=False)
    print(d.groupby(["tag", "copy"])[["run_match", "before_match", "after_match"]].sum().to_string())


def main():
    f09.lower_priority()
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    {"plan": plan, "records": records, "match": match}.get(part, lambda: sys.exit(__doc__))()


if __name__ == "__main__":
    main()
