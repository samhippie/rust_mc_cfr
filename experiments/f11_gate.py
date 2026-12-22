"""Topic 11 follow-up 2: punishability as a gate on UCF's pace, not as its signal

    python experiments/f11_gate.py sets      the gate files and the infosets' classes
    python experiments/f11_gate.py repro     UCF's recorded copies reproduce with this binary?
    python experiments/f11_gate.py runs      the gated rules on five (and five more) copies
    python experiments/f11_gate.py diag      where UCF's pace acts, per infoset (--diag every pass)

Everything here was fixed before any gated run.

Rules. UCF is the recommended rule, `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/
restart-avg:0.5:1.5/extrapolate:10:10/sparse`. The gated rule adds `/pacegate` (this round's
opt-in modifier, file-driven like P3's /pacepun): the pace leaves alone every infoset the
--pace-signal file gives a value of 0 or below, and paces every other infoset by the fitted
gain exactly as UCF does. Its signal is UCF's own (the fitted gain); only where it may act
changes.

Classes. Per game, the infosets topic 02 measured at the LP's interior equilibrium
(results/t02-infosets.csv.gz, profile star_int) with two actions or more and own reach at
least 1e-6 (the topic's amendment: lower reach is noise) are classified by their exact
punishability. An all-free infoset (punishability undefined, every direction free) is the
flattest kind and counts as below every finite value. With m the game's median over its
classified infosets: "above" is punishability > m, "below" is < m, "tie" is = m. Unclassified
infosets (not reached by their own player at that equilibrium, own reach below 1e-6, or one
action) and ties are open in both variants: the gate exempts them.
  (a) the pace may act only above the median: the "below" infosets are closed
  (b) the pace may act only below the median: the "above" infosets are closed
Files: results/f11-gate-a.tsv and f11-gate-b.tsv (value 0 for each closed infoset, for the
game and for its copy +scale:1.0000000001); results/f11-gate-sets.csv (every classified
infoset with its class).

Games and runs. Half B's 67 LP games (e10.halves of E4's 192 mixed games; LP = the 136 of
results/sharpness.csv), 5,000 iterations. Copies: audit_shift chaos (five trees shifted by 0,
1e-13, 0.0371, -0.2917 and 0.618 x the payoff range; its shift-0 copy is `lab run --jobs 1`
bit for bit, plain scoring as the recorded copies use). UCF's five copies are reused from the
rounding re-check (results/rep-mixed.csv.gz, rule ucf), after checking that two games' copies
reproduce bit for bit with this round's audit_shift (part repro). Five more copies of every
arm (UCF, a, b) on the game scaled by 1.0000000001 make ten, for verdicts near a threshold.

Prediction (topic 11's follow-up 2): (a) is level with UCF (geometric mean <= 1.1) and (b) is
worse (>= 1.3). Against: (b) is level with or better than (a). Decided on the five shifted
copies, floor 2e-15 x range (1e-15 beside it), score the better of the answer and the last
iterate at 5,000: confirmed if gm(a / UCF) <= 1.1, gm(b / UCF) >= 1.3 and the 5-95% band of
b / a lies above 1; refuted if the band of b / a contains 1 or lies below it; otherwise
inconclusive. A deciding number within 10% of its threshold is read on the ten copies.

Where UCF's pace acts (part diag): UCF on each game (unshifted, `lab run --jobs 1 --diag
--diag-every 1`), per infoset the passes where the product of its pace factors fell (a shrink;
a shrink undone by a restart in the same iteration is missed) and the sum of log factors.
Written to results/f11-gate-paced.csv; the raw diag files are deleted after reading.

Processes: at most JOBS (8) at a time, fewer when the machine is busy, below-normal priority.
Parts go to F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/gate/.
"""

import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402

LAB = str(ROOT / "target-alt2" / "release" / "lab.exe")
SHIFT = str(ROOT / "target-alt2" / "release" / "examples" / "audit_shift.exe")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/gate")
DIAGTMP = Path(os.environ.get("F11_DIAGTMP", "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/f11/diag"))
BELOW_NORMAL = 0x4000
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
GATE = UCF.replace("/restart-avg", "/pacegate/restart-avg")
STEPS = 5000
REACH = 1e-6
SCALE = "1.0000000001"
REPRO = ["duel:seed=65", "signal:seed=34"]


def lower_priority():
    """experiments/t05_hidden.py's fixed version (the handle typed as a pointer)"""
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
    n = max(1, min(int(os.environ.get("JOBS", "8")), int((70 - other) / 3.2)))
    print(f"  load {load:.0f}% (others {other:.0f}%): {n} processes", flush=True)
    return n


def games():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    mixed = sorted(t[~t.degenerate.astype(bool)].game.unique())
    _, b = e10.halves(mixed)
    lp = set(pd.read_csv(RESULTS / "sharpness.csv").game)
    return [g for g in b if g in lp]


def sizes():
    return pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game").nodes.to_dict()


# ---------------------------------------------------------------- the gate


def classes():
    s = pd.read_csv(RESULTS / "t02-infosets.csv.gz")
    s = s[(s.profile == "star_int") & s.game.isin(games()) & (s.actions >= 2)].copy()
    s["v"] = s.punish.fillna(-np.inf)
    s["class"] = "lowreach"
    out = []
    for g, d in s.groupby("game"):
        d = d.copy()
        k = d.own_reach >= REACH
        m = float(np.median(d.loc[k, "v"]))
        d.loc[k & (d.v > m), "class"] = "above"
        d.loc[k & (d.v < m), "class"] = "below"
        d.loc[k & (d.v == m), "class"] = "tie"
        d["median"] = m
        out.append(d)
    d = pd.concat(out)
    return d[["game", "player", "infoset", "actions", "own_reach", "punish", "free", "median", "class"]]


def write_sets():
    d = classes()
    d.to_csv(RESULTS / "f11-gate-sets.csv", index=False)
    for variant, closed in (("a", "below"), ("b", "above")):
        path = RESULTS / f"f11-gate-{variant}.tsv"
        rows = d[d["class"] == closed]
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("game\tinfoset\tvalue\n")
            for name in ("", f"+scale:{SCALE}"):
                # every classified infoset: 0 closed, 1 open (an open value paces as no value
                # does; listing them gives every game an entry, also where nothing is closed)
                for r in d.itertuples():
                    f.write(f"{r.game}{name}\t{int(r.infoset)}\t{0 if r[-1] == closed else 1}\n")
        print(f"wrote {path}: {len(rows)} closed infosets in {rows.game.nunique()} games (x2 names)")
    print(d.groupby("class").size())


# ---------------------------------------------------------------- processes


def queue_run(name, tasks, work):
    """tasks: [(key, args...)], work(i, task) -> None; at most allowed() at a time"""
    lock = threading.Lock()
    state = {"next": 0, "running": 0, "done": 0}
    limit = [allowed(0)]
    stamp = [time.time()]
    start = time.time()

    def worker(i, task):
        t0 = time.time()
        try:
            work(i, task)
        finally:
            with lock:
                state["running"] -= 1
                state["done"] += 1
                print(f"  {name} {state['done']}/{len(tasks)}: {task[0]} {time.time() - t0:.1f}s", flush=True)

    threads = []
    while True:
        with lock:
            if state["next"] >= len(tasks):
                break
            running = state["running"]
        if time.time() - stamp[0] > 120:
            limit[0] = allowed(running)
            stamp[0] = time.time()
        if running >= limit[0]:
            time.sleep(0.3)
            continue
        with lock:
            i = state["next"]
            state["next"] += 1
            state["running"] += 1
        th = threading.Thread(target=worker, args=(i, tasks[i]))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    print(f"{name}: {len(tasks)} tasks in {time.time() - start:.0f}s", flush=True)


def chaos(out, rule, game, signal=None):
    args = [SHIFT, "chaos", str(STEPS), "1", rule, game] + ([str(signal)] if signal else [])
    tmp = out.with_suffix(".tmp")
    t0 = time.time()
    with open(tmp, "w", encoding="utf-8") as f:
        subprocess.run(args, check=True, stdout=f, cwd=ROOT, creationflags=BELOW_NORMAL)
    with open(tmp, "a", encoding="utf-8") as f:
        f.write(f"#wall,{time.time() - t0:.3f}\n")
    tmp.replace(out)


ARMS = {"ucf": (UCF, None), "a": (GATE, RESULTS / "f11-gate-a.tsv"), "b": (GATE, RESULTS / "f11-gate-b.tsv")}


def runs():
    parts = PARTS / "runs"
    parts.mkdir(parents=True, exist_ok=True)
    size = sizes()
    tasks = []
    for g in sorted(games(), key=lambda g: -size.get(g, 1e9)):
        for arm in ("a", "b"):
            tasks.append((f"{g} {arm}", g, arm, "1"))
        for arm in ("ucf", "a", "b"):
            tasks.append((f"{g}+scale:{SCALE} {arm}", f"{g}+scale:{SCALE}", arm, SCALE))

    def work(i, task):
        _, gs, arm, sc = task
        out = parts / f"{i}.csv"
        if out.exists():
            return
        rule, signal = ARMS[arm]
        chaos(out, rule, gs, signal)

    queue_run("runs", tasks, work)
    rows = []
    for i, (_, gs, arm, sc) in enumerate(tasks):
        path = parts / f"{i}.csv"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").splitlines()
        wall = float(text[-1].split(",")[1])
        body = [t for t in text[1:] if not t.startswith("#")]
        for line in body:
            game, rule, shift, rng, nc, ncl, _ = line.split(",")
            assert rule == ARMS[arm][0], (rule, arm)
            base = game.partition("+scale:")[0]
            rows.append({"game": base, "scale": sc, "rule": arm, "shift": int(shift), "steps": STEPS, "range": float(rng),
                         "nash_conv": float(nc), "nash_conv_last": float(ncl), "wall": wall / len(body)})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f11-gate.csv", index=False, float_format="%.17g")
    print(f"wrote results/f11-gate.csv: {len(d)} rows")


def repro():
    """two games' recorded UCF copies (rep-mixed) against this round's audit_shift, bit for bit"""
    parts = PARTS / "repro"
    parts.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(RESULTS / "rep-mixed.csv.gz", dtype={"scale": str})
    rec = rec[(rec.rule == "ucf") & rec.game.isin(REPRO) & (rec.scale == "1")]
    rows = []
    for g in REPRO:
        out = parts / f"{g.replace(':', '_').replace('=', '-')}.csv"
        chaos(out, UCF, g)
        new = pd.read_csv(out, comment="#")
        for r in new.itertuples():
            o = rec[(rec.game == g) & (rec["shift"] == r.shift)].iloc[0]
            rows.append({"game": g, "shift": r.shift, "nash_conv_recorded": o.nash_conv, "nash_conv_now": r.nash_conv,
                         "nash_conv_last_recorded": o.nash_conv_last, "nash_conv_last_now": r.nash_conv_last,
                         "identical": bool(o.nash_conv == r.nash_conv and o.nash_conv_last == r.nash_conv_last)})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f11-ucf-repro.csv", index=False, float_format="%.17g")
    print(d.to_string())
    print("all identical:", bool(d.identical.all()))


# ---------------------------------------------------------------- where UCF's pace acts


def diag():
    DIAGTMP.mkdir(parents=True, exist_ok=True)
    parts = PARTS / "paced"
    parts.mkdir(parents=True, exist_ok=True)
    size = sizes()
    gs = sorted(games(), key=lambda g: -size.get(g, 1e9))
    tasks = [(g,) for g in gs]

    def work(i, task):
        g = task[0]
        out = parts / f"{i}.csv"
        if out.exists():
            return
        raw = DIAGTMP / f"{i}.diag.csv"
        run = DIAGTMP / f"{i}.run.csv"
        for p in (raw, run):
            p.unlink(missing_ok=True)
        subprocess.run([LAB, "run", "--jobs", "1", "--games", g, "--algos", UCF, "--est", "full", "--steps", str(STEPS),
                        "--points", "4", "--nc", "plain", "--out", str(run), "--diag", str(raw), "--diag-every", "1"],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)
        d = pd.read_csv(raw, usecols=["step", "restarts", "infoset", "pace"])
        d = d.sort_values(["infoset", "step"])
        p = d.pace.to_numpy()
        inf = d.infoset.to_numpy()
        rs = d.restarts.to_numpy()
        prev = np.r_[1.0, p[:-1]]
        prev_rs = np.r_[0, rs[:-1]]
        first = np.r_[True, inf[1:] != inf[:-1]]
        prev[first] = 1.0
        prev_rs[first] = rs[first]
        shrink = (p < prev) & (rs == prev_rs)
        logf = np.where(shrink, np.log10(prev / np.where(shrink, p, 1.0)), 0.0)
        res = pd.DataFrame({"infoset": inf, "shrink": shrink, "logf": logf, "pace": p}).groupby("infoset").agg(
            shrinks=("shrink", "sum"), log_shrink=("logf", "sum"), min_pace=("pace", "min"))
        res.insert(0, "game", g)
        last = pd.read_csv(run)
        last = last.loc[last.steps.idxmax()]
        res["nash_conv"] = last.nash_conv
        res["nash_conv_last"] = last.nash_conv_last
        res["passes"] = int(d.step.max())
        res.to_csv(out, float_format="%.10g")
        raw.unlink()
        run.unlink()

    queue_run("diag", tasks, work)
    frames = [pd.read_csv(parts / f"{i}.csv") for i in range(len(tasks)) if (parts / f"{i}.csv").exists()]
    d = pd.concat(frames)
    d.to_csv(RESULTS / "f11-gate-paced.csv", index=False)
    print(f"wrote results/f11-gate-paced.csv: {len(d)} infosets in {d.game.nunique()} games")


def main():
    lower_priority()
    for part in sys.argv[1:]:
        if part == "sets":
            write_sets()
        elif part == "repro":
            repro()
        elif part == "runs":
            runs()
        elif part == "diag":
            diag()
        else:
            raise SystemExit(f"unknown part {part}")


if __name__ == "__main__":
    main()
