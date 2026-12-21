"""Topic 03 follow-up 2: settling under UCF against pdcfr+, with rounding copies

    python experiments/f03_ucf.py run            the lab runs (background; parts on F:)
    python experiments/f03_ucf.py py [JOBS]      pdcfr+ in topic 03's Python engine on the lab's support definition
    python experiments/f03_ucf.py collect        merge the parts into results/f03-ucf-*.csv

Every run is `lab run --est full --jobs 1 --support FILE` (per-iteration support log: the
iterations after which the last iterate's support, sequences with realisation probability
above 1e-6, changed). Two rules:

- `pdcfr+` as `pdcfr+/restart-avg:0.5:1.5/cap:0`: a restart cap of 0 makes no checks and no
  restarts, so the run is pdcfr+'s bit for bit (the same NashConv at every checkpoint, checked
  on leduc+skew:2:883+drop:0.25:838 to 100,000), and it turns the support log on;
- UCF, `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`.

Rounding copies: the game scaled by K (exact in real arithmetic for both rules, as
experiments/rep_shift.py explains), K = 1 (the game itself), 1.0000000001, 0.9999999999,
1.0000000002, 0.9999999998 for UCF, the first two for pdcfr+.

The games: topic 03's 58 LP-solvable stalled games (experiments/t03_neartie.py stalled_lp()) for
UCF; the lab's pdcfr+ only on topic 03's six dose games (t03.DOSE_GAMES: the four cycle games
and the two drift duels), because the lab's full passes cost 2 to 5 times topic 03's Python
engine on these games (signal:seed=9 over 600 s for 1,000,000 against 178 s). Runs of the
lab's pdcfr+ started before that cut (duel:seed=932+reveal:0.7, signal:seed=9,
signal:seed=554+mistake:30:1:257, duel:seed=68, two copies each) are kept.

`py`: pdcfr+ on all 58 in topic 03's Python engine (the same rule, step for step), on the
game itself, tracking each iteration both topic 03's support (behaviour above 1e-9) and the
lab's (realisation probability above 1e-6, every sequence), to topic 03's run lengths. Its
trajectory is another rounding copy of the lab's (the two implementations part within a few
hundred iterations on cycling games).

Settling, as topic 03 defined it but on the lab's support definition:
- T_conv: the first checkpoint (16 a decade) where the last iterate's NashConv is at most
  1e-13 of the payoff range; a converged run counts to end = max(1.5 T_conv, T_conv + 2000)
  (iterations), an unconverged one to its budget. The trajectory doesn't depend on the
  budget, so a longer run truncated at `end` is the same run.
- T_settle: the last iteration (at most `end`) after which the support changed; settled if
  T_settle <= 2/3 end.
- UCF's restart checks count as iterations in `--steps` (the checkpoints' `steps` column is
  iterations + checks); the support log counts iterations only. The events log gives each
  check's (iteration, work), from which T_conv is converted to iterations.

Budgets: a first run to BUDGETS[0] (UCF 30,000; pdcfr+ 1.5 times topic 03's Python run length,
at least 30,000), extended to the next rung while the run hasn't reached `end`: UCF 300,000
and then 1,000,000 only on games of at most 100 sequences; pdcfr+ 1,000,000.

Processes: at most JOBS (default 6), fewer when the machine is busy, below-normal priority.
Parts: F:/claude-hdd-scratch/rust_mc_cfr-lab/f03/ucf/.
"""

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LAB = str(ROOT / "target-alt2" / "release" / "lab")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f03/ucf")
BELOW_NORMAL = 0x4000
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
PDCFR = "pdcfr+/restart-avg:0.5:1.5/cap:0"
RULES = {"ucf": UCF, "pdcfr+": PDCFR}
COPIES = {"ucf": ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"],
          "pdcfr+": ["1", "1.0000000001"]}
FLOOR = 1e-13


def lower_priority():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def cpu_load():
    cmd = "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples | % { $_.CookedValue }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.split()
    return sum(float(v) for v in out) / max(len(out), 1)


def allowed(running):
    load = cpu_load()
    other = max(0.0, load - running * 100 / 32)
    cap = int(os.environ.get("JOBS", "6"))
    f = PARTS / "jobs.txt"          # a cap that can be changed while the driver runs
    if f.exists():
        cap = int(f.read_text().strip() or cap)
    n = max(1, min(cap, int((70 - other) / 3.2)))
    print(f"  load {load:.0f}% (others {other:.0f}%): {n} processes", flush=True)
    return n


def games():
    """topic 03's 58 games with their size, payoff range and Python run length"""
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "experiments"))
    import t03_neartie as t03
    r = pd.read_csv(RESULTS / "t03-runs.csv.gz")
    r = r[r.rule == "pdcfr+"].set_index("game")
    out = {}
    for g in t03.stalled_lp().index:
        raw = t03.export(g)
        values = [n[4] for n in raw[0] if n[0] == 0]
        out[g] = {"sequences": int(r.loc[g, "sequences"]), "range": max(values) - min(values),
                  "py_iterations": int(r.loc[g, "iterations"])}
    return out


def safe(name):
    return name.replace(":", "_").replace("+", "_").replace("=", "-")


def ladder(rule, info):
    if rule == "ucf":
        return [30_000, 300_000] + ([1_000_000] if info["sequences"] <= 100 else [])
    first = min(1_000_000, max(30_000, int(1.5 * info["py_iterations"])))
    return sorted({first, 1_000_000})


def tag(game, rule, k):
    return f"{safe(game)}__{rule.replace('+', 'p')}__{k}"


def launch(game, rule, k, budget):
    d = PARTS / tag(game, rule, k)
    d.mkdir(parents=True, exist_ok=True)
    for f in ("curve.csv", "support.csv", "events.csv"):
        (d / f).unlink(missing_ok=True)
    name = game if k == "1" else f"{game}+scale:{k}"
    args = [LAB, "run", "--jobs", "1", "--games", name, "--algos", RULES[rule], "--est", "full", "--steps", str(budget),
            "--points", "16", "--out", str(d / "curve.csv"), "--support", str(d / "support.csv")]
    if rule == "ucf":
        args += ["--events", str(d / "events.csv")]
    (d / "budget.txt").write_text(f"{budget}\n")
    log = open(d / "log.txt", "w")
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=log, cwd=ROOT, creationflags=BELOW_NORMAL), log


def summarise(game, rule, k, info):
    """The run's settling statistics, or None if the run didn't reach its `end`"""
    d = PARTS / tag(game, rule, k)
    budget = int((d / "budget.txt").read_text())
    c = pd.read_csv(d / "curve.csv")
    s = pd.read_csv(d / "support.csv")
    ev = pd.read_csv(d / "events.csv") if (d / "events.csv").exists() and rule == "ucf" else None
    rng = info["range"] * float(k)

    def to_steps(work):
        """iterations at a work count (iterations + checks)"""
        if ev is None or len(ev) == 0:
            return int(work)
        e = ev[ev.work <= work]
        return int(work - (e.work.iloc[-1] - e.step.iloc[-1])) if len(e) else int(work)

    total_steps = to_steps(int(c.steps.max()))
    hit = c[c.nash_conv_last <= FLOOR * rng]
    if len(hit):
        conv_work = int(hit.steps.iloc[0])
        conv = to_steps(conv_work)
        end = max(int(1.5 * conv), conv + 2000)
    else:
        conv_work = conv = None
        end = total_steps
    if budget < max(ladder(rule, info)) and (conv is None or end > total_steps):
        # not converged, or converged too late to reach its end: the next rung
        return None, budget
    end = min(end, total_steps)
    s = s[s["first"] <= end]
    t_settle = int(np.minimum(s["last"], end).max()) if len(s) else 0
    late = s[s["last"] > 2 * end / 3]
    upto = c[c.steps <= end]
    row = {"game": game, "rule": rule, "copy": k, "sequences": info["sequences"], "range": rng, "budget": budget,
           "iterations": total_steps, "converged": conv, "converged_work": conv_work, "end": end,
           "t_settle": t_settle, "settled": t_settle <= 2 * end / 3, "change_runs": len(s),
           "changes": int(s.flips.sum()) if len(s) else 0, "late_changes": int(late.flips.sum()) if len(late) else 0,
           "final_nc_last": float(c.nash_conv_last.iloc[-1]) / rng, "final_nc": float(c.nash_conv.iloc[-1]) / rng,
           "nc_last_at_end": float(upto.nash_conv_last.iloc[-1]) / rng if len(upto) else np.nan,
           "checks": int(c.steps.max()) - total_steps, "seconds": float(c.seconds.max()),
           "restarts": int(ev.kind.isin(["average", "extrapolated", "trend"]).sum()) if ev is not None and len(ev) else 0,
           "last_restart": int(ev[ev.kind.isin(["average", "extrapolated", "trend"])].step.max()) if ev is not None and
           ev.kind.isin(["average", "extrapolated", "trend"]).any() else 0}
    return row, budget


DOSE = ["duel:seed=53", "leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=34", "signal:seed=5", "duel:seed=51"]
STARTED = ["duel:seed=932+reveal:0.7", "signal:seed=9", "signal:seed=554+mistake:30:1:257", "duel:seed=68"]


def wanted(g, rule):
    return rule == "ucf" or g in DOSE or g in STARTED


def finished_part(g, rule, k, info):
    """a part whose run ended (data rows in its curve) but wasn't marked: done, or the next rung"""
    d = PARTS / tag(g, rule, k)
    c = d / "curve.csv"
    if not c.exists() or sum(1 for _ in open(c)) < 2:
        return None
    row, budget = summarise(g, rule, k, info)
    if row is None:
        return [x for x in ladder(rule, info) if x > budget][0]
    (d / "done.txt").write_text("done\n")
    return 0


def run():
    lower_priority()
    info = games()
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(info).T.rename_axis("game").to_csv(PARTS / "games.csv")
    queue = []
    for g, i in info.items():
        for rule in ("ucf", "pdcfr+"):
            if not wanted(g, rule):
                continue
            for k in COPIES[rule]:
                d = PARTS / tag(g, rule, k)
                if (d / "done.txt").exists():
                    # re-checked: a first pass of the driver stopped unconverged runs at their first rung
                    row, budget = summarise(g, rule, k, i)
                    if row is not None:
                        continue
                    (d / "done.txt").unlink()
                    queue.append((g, rule, k, [x for x in ladder(rule, i) if x > budget][0]))
                    print(f"{g} {rule} {k}: unconverged at {budget:,}; again", flush=True)
                    continue
                c = d / "curve.csv"
                if c.exists() and sum(1 for _ in open(c)) < 2 and time.time() - c.stat().st_mtime < 7200:
                    print(f"skipping {g} {rule} {k}: a run may still be writing it", flush=True)
                    continue
                nxt = finished_part(g, rule, k, i)
                if nxt == 0:
                    continue
                queue.append((g, rule, k, nxt or ladder(rule, i)[0]))
    # the slow ones first: large games, long budgets
    queue.sort(key=lambda t: -(info[t[0]]["sequences"] * t[3]))
    print(f"{len(queue)} runs to start", flush=True)
    running = []
    n = allowed(0)
    checked = time.time()
    while queue or running:
        if time.time() - checked > 120:
            n = allowed(len(running))
            checked = time.time()
        while queue and len(running) < n:
            g, rule, k, b = queue.pop(0)
            p, log = launch(g, rule, k, b)
            running.append((p, log, g, rule, k, b))
        time.sleep(2)
        still = []
        for item in running:
            p, log, g, rule, k, b = item
            if p.poll() is None:
                still.append(item)
                continue
            log.close()
            if p.returncode != 0:
                print(f"FAILED {g} {rule} {k} {b}: {(PARTS / tag(g, rule, k) / 'log.txt').read_text()[:300]}", flush=True)
                continue
            row, budget = summarise(g, rule, k, info[g])
            if row is None:
                nxt = [x for x in ladder(rule, info[g]) if x > budget][0]
                print(f"{g} {rule} {k}: end beyond {budget:,}; again to {nxt:,}", flush=True)
                queue.insert(0, (g, rule, k, nxt))
            else:
                (PARTS / tag(g, rule, k) / "done.txt").write_text("done\n")
                print(f"{g} {rule} {k}: conv {row['converged']} end {row['end']} settle {row['t_settle']} "
                      f"settled {row['settled']} [{row['seconds']:.0f}s]", flush=True)
        running = still
    collect(info)


PY_PARTS = PARTS.parent / "py"


def py_one(game):
    """topic 03's pdcfr+ run (t03.run's stopping rule) tracking the lab's support too"""
    out = PY_PARTS / f"{safe(game)}.pkl"
    if out.exists():
        return game
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "experiments"))
    import t03_neartie as t03
    lower_priority()
    t0 = time.time()
    eng = t03.Engine(t03.build(game, t03.export(game)))
    r = t03.Run(eng, "pdcfr+")
    sup = [np.zeros(px.n, bool) for px in eng.px]
    lab_last = 0
    lab_changes = []
    mk = t03.marks(1_000_000)
    conv, end = None, 1_000_000
    while r.t < end:
        r.step()
        flips = 0
        for p in (0, 1):
            now = eng.px[p].plan(r.sigma[p]) > 1e-6
            now[0] = False
            flips += int((now != sup[p]).sum())
            sup[p] = now
        if flips:
            lab_last = r.t
            if lab_changes and lab_changes[-1][1] == r.t - 1:
                lab_changes[-1][1] = r.t
                lab_changes[-1][2] += flips
            else:
                lab_changes.append([r.t, r.t, flips])
        if r.t in mk or r.t == end:
            nc = eng.nash_conv(r.plans()) / eng.range
            if conv is None and nc <= t03.FLOOR:
                conv = r.t
                end = min(1_000_000, max(int(1.5 * conv), conv + 2000))
                mk.add(end)
    z = r.plans()
    tr = t03.tracked(eng, z)
    ts, _ = t03.settle_stats(r, tr)
    row = {"game": game, "rule": "pdcfr+", "copy": "py", "iterations": r.t, "converged": conv, "end": r.t,
           "t_settle": lab_last, "settled": lab_last <= 2 * r.t / 3, "t_settle_t03def": ts,
           "change_runs": len(lab_changes), "changes": int(sum(c[2] for c in lab_changes)), "seconds": time.time() - t0}
    PY_PARTS.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        import pickle
        pickle.dump((row, lab_changes), f)
    print(f"{game} py: conv {conv} settle (lab) {lab_last} (t03) {ts} [{time.time() - t0:.0f}s]", flush=True)
    return game


def py(jobs):
    from multiprocessing import Pool
    info = games()
    order = sorted(info, key=lambda g: -info[g]["sequences"] * info[g]["py_iterations"])
    with Pool(jobs, initializer=lower_priority) as pool:
        list(pool.imap_unordered(py_one, order))


def collect(info=None):
    info = info or games()
    rows, logs = [], []
    for g, i in info.items():
        for rule in ("ucf", "pdcfr+"):
            for k in COPIES[rule]:
                d = PARTS / tag(g, rule, k)
                if not (d / "done.txt").exists():
                    continue
                row, _ = summarise(g, rule, k, i)
                rows.append(row)
                s = pd.read_csv(d / "support.csv")
                s = s[s["first"] <= row["end"]]
                s = s.assign(game=g, rule=rule, copy=k)[["game", "rule", "copy", "first", "last", "flips"]]
                logs.append(s)
    import pickle
    for f in sorted(PY_PARTS.glob("*.pkl")) if PY_PARTS.exists() else []:
        row, ch = pickle.load(open(f, "rb"))
        rows.append(row)
        logs.append(pd.DataFrame(ch, columns=["first", "last", "flips"]).assign(game=row["game"], rule="pdcfr+", copy="py")[
            ["game", "rule", "copy", "first", "last", "flips"]])
    pd.DataFrame(rows).to_csv(RESULTS / "f03-ucf-runs.csv", index=False)
    pd.concat(logs).to_csv(RESULTS / "f03-ucf-support.csv", index=False)
    print(f"f03-ucf-runs.csv: {len(rows)} runs")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        run()
    elif what == "py":
        py(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
