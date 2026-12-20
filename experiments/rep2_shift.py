"""Second rounding-copy pass (results/rep2-tables.md): topic 09 P9, E11's big six and the 8
heaviest stalled games

    python experiments/rep2_shift.py plan          tasks in priority order, with estimated cost
    python experiments/rep2_shift.py run [HOURS]   run them until the next task would take the
                                                   process-hours past HOURS (default 16.8)

Binaries: the pinned copies in target-pinned-d1e4dd0/ (lab.exe and audit_shift.exe, built from
d1e4dd0), so parallel code work in src/ can't change them under a run.

Two kinds of copy (experiments/rep_shift.py explains why both are exact for every rule here):
  chaos  `audit_shift chaos STEPS 1 RULE GAME`: five payoff shifts (0, 1e-13, 0.0371, -0.2917,
         0.618 x range) in one process, as the first pass did
  run    one `lab run --jobs 1` on the game scaled by K (`+scale:K`), K = 1 +- 1e-10
The big games are too slow for chaos (a liars-dice:sides=8 copy takes about 45 minutes), so they
get scaled copies, and their unscaled copy is the recorded run itself: on non-duel games the
recorded runs are the fixed binary's to the last bit (all 50 non-duel stalled games under all five
rules, results/rep-stalled61-*.csv against e11-long, e17-long, e18-uc-long and e19-free-long;
goofspiel:6:order=fixed under UCF checked again against e19-free-bigsix with the pinned lab). So
three copies cost two runs.

Stages, in the priority order the task gave (1, then 3 and 4; 2, the 18 fresh games, doesn't fit
the budget even at three copies: about 19 process-hours for UCF, UC and UNDO alone):
  t09p9      topic 09 P9's baseline (exact checks without extrapolation) and E12's bound trigger,
             half B at 5,000, chaos (the step trigger's five copies are results/rep-t09.csv,
             reproduced bit for bit by the pinned binary on signal:seed=29)
  bigsix     UCF, UC and UNDO on E11's six big games at E19's budgets, scales 1 +- 1e-10
  stalled8   UCF, UC and UNDO on the 8 heaviest stalled games at 50,000, scales 1 +- 1e-10
  s8plain    PDCFR+ and R/sparse on those 8, scale 1.0000000001
  bigplain   PDCFR+ and R/sparse on the big six, scale 1.0000000001

Processes: at most 8, fewer when the machine is busy (75% cap on 32 threads, other load read
every two minutes), each at below-normal priority with --jobs 1.
Parts: F:/claude-hdd-scratch/rust_mc_cfr-lab/rep2/<stage>/; merged into results/rep2-<stage>.csv.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

PIN = ROOT / "target-pinned-d1e4dd0"
SHIFT = str(PIN / "audit_shift.exe")
LAB = str(PIN / "lab.exe")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/rep2")
BELOW_NORMAL = 0x4000
RULES = dict(rep_shift.RULES)
RULES["exact"] = "pdcfr+/restart-avg:0.5:1.5/sparse"
RULES["bound"] = "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound"
SCALES = ("1.0000000001", "0.9999999999")
FACTOR = 1.25  # process wall over a recorded run's seconds (first pass, stalled set under UCF and UC)
# where each rule's recorded run on the big sets is (the unscaled copy)
RECORDED = {
    "bigsix": {"ucf": "e19-free-bigsix", "uc": "e18-uc-big", "undo": "e18-big", "rs": "e12-big", "pdcfr": "e12-big"},
    "stalled": {"ucf": "e19-free-long", "uc": "e18-uc-long", "undo": "e17-long", "rs": "e11-long", "pdcfr": "e11-long"},
}


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def recorded_seconds(kind):
    """(game, rule key) -> seconds of the recorded run at the budget"""
    out = {}
    budgets = budgets_of(kind)
    for rule, file in RECORDED[kind].items():
        d = pd.read_csv(source(file + ".csv"))
        d = d[d.rule == RULES[rule]]
        for g, b in budgets.items():
            x = d[(d.game == g) & (d.steps <= b + 5)]
            if len(x):
                out[(g, rule)] = float(x.loc[x.steps.idxmax(), "seconds"])
    return out


def budgets_of(kind):
    s = rep_shift.sets()
    return s["bigsix"] if kind == "bigsix" else s["stalled8"]


def tasks():
    """(stage, game string, rule key, steps, mode, estimated process-seconds), priority order"""
    out = []
    # 1: topic 09 P9, half B at 5,000: per-game cost from the step trigger's first-pass walls
    t9 = pd.read_csv(source("rep-t09.csv"))
    wall = t9[t9.rule == "step"].groupby("game").wall.sum().to_dict()
    for g in rep_shift.half_b():
        for r in ("exact", "bound"):
            out.append(("t09p9", g, r, 5000, "chaos", wall.get(g, 30.0)))
    for stage, kind, rules, scales in (("bigsix", "bigsix", ("ucf", "uc", "undo"), SCALES),
                                       ("stalled8", "stalled", ("ucf", "uc", "undo"), SCALES),
                                       ("s8plain", "stalled", ("rs", "pdcfr"), SCALES[:1]),
                                       ("bigplain", "bigsix", ("rs", "pdcfr"), SCALES[:1])):
        sec = recorded_seconds(kind)
        budgets = budgets_of(kind)
        block = []
        for g, b in budgets.items():
            for r in rules:
                for k in scales:
                    block.append((stage, f"{g}+scale:{k}", r, b, "run", sec.get((g, r), 1000.0) * FACTOR))
        # whole games together (so a budget stop leaves complete games), the costliest game first
        per_game = {}
        for t in block:
            per_game[t[1].split("+scale")[0]] = per_game.get(t[1].split("+scale")[0], 0) + t[5]
        block.sort(key=lambda t: (-per_game[t[1].split("+scale")[0]], t[1].split("+scale")[0], -t[5]))
        out += block
    return out


def plan():
    t = tasks()
    total = 0.0
    for stage in dict.fromkeys(x[0] for x in t):
        s = sum(x[5] for x in t if x[0] == stage) / 3600
        total += s
        print(f"{stage}: {sum(1 for x in t if x[0] == stage)} processes, about {s:.2f} process-hours (running total {total:.2f})")


def part_path(stage, i):
    return PARTS / stage / f"{i}.csv"


def done(path, gs, r):
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8").splitlines()
    return len(lines) > 1 and lines[1].startswith(gs + "," + RULES[r] + ",") and lines[-1].startswith("#wall")


def run_one(stage, i, gs, r, steps, mode):
    out = part_path(stage, i)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    t0 = time.time()
    flags = BELOW_NORMAL if os.name == "nt" else 0
    if mode == "chaos":
        with open(tmp, "w", encoding="utf-8") as f:
            subprocess.run([SHIFT, "chaos", str(steps), "1", RULES[r], gs], check=True, stdout=f, cwd=ROOT, creationflags=flags)
    else:
        raw = out.with_suffix(".raw.csv")
        subprocess.run([LAB, "run", "--jobs", "1", "--games", gs, "--algos", RULES[r], "--est", "full", "--steps", str(steps),
                        "--points", "4", "--out", str(raw)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=flags)
        d = pd.read_csv(raw)
        d = d[d.steps <= steps + 5]
        last = d.loc[d.steps.idxmax()]
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("game,rule,shift,range,nash_conv,nash_conv_last,score\n")
            f.write(f"{gs},{RULES[r]},0,nan,{last.nash_conv:.17g},{last.nash_conv_last:.17g},nan\n")
        raw.unlink()
    with open(tmp, "a", encoding="utf-8") as f:
        f.write(f"#wall,{time.time() - t0:.3f}\n")
    tmp.replace(out)
    return time.time() - t0


def wall_of(path):
    last = path.read_text(encoding="utf-8").splitlines()[-1]
    return float(last.split(",")[1])


def run(budget_h):
    rep_shift.lower_priority()
    todo = tasks()
    index = {}
    for stage in dict.fromkeys(x[0] for x in todo):
        for i, t in enumerate(x for x in todo if x[0] == stage):
            index[t[:4]] = i
    lock = threading.Lock()
    state = {"running": {}, "used": 0.0, "done": 0}
    # already finished parts count toward the budget
    for t in todo:
        p = part_path(t[0], index[t[:4]])
        if done(p, t[1], t[2]):
            state["used"] += wall_of(p)
    print(f"budget {budget_h:.2f} process-hours; {state['used'] / 3600:.2f} already used by finished parts", flush=True)
    limit = [rep_shift.allowed(0)]
    stamp = [time.time()]

    def worker(key, t):
        stage, gs, r, steps, mode, est = t
        try:
            w = run_one(stage, index[t[:4]], gs, r, steps, mode)
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED {stage} {gs} {r}: {e!r}", flush=True)
            w = time.time() - state["running"][key][0]
        with lock:
            state["running"].pop(key)
            state["used"] += w
            state["done"] += 1
            print(f"  {stage} {state['done']}: {gs} {r} {w:.0f}s (est {est:.0f}s); used {state['used'] / 3600:.2f} h", flush=True)

    threads = []
    stopped = None
    for t in todo:
        stage, gs, r, steps, mode, est = t
        if done(part_path(stage, index[t[:4]]), gs, r):
            continue
        while True:
            if time.time() - stamp[0] > 120:
                with lock:
                    n = len(state["running"])
                limit[0] = rep_shift.allowed(n)
                stamp[0] = time.time()
            with lock:
                n = len(state["running"])
                now = time.time()
                committed = state["used"] + sum(max(now - s0, e) for s0, e in state["running"].values())
            if n < limit[0]:
                break
            time.sleep(1)
        if committed + est > budget_h * 3600:
            stopped = t
            print(f"stopping before {stage} {gs} {r}: committed {committed / 3600:.2f} h + {est / 3600:.2f} h would pass "
                  f"{budget_h:.2f} h", flush=True)
            break
        key = (stage, gs, r)
        with lock:
            state["running"][key] = (time.time(), est)
        th = threading.Thread(target=worker, args=(key, t))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    for stage in dict.fromkeys(x[0] for x in todo):
        merge(stage, [x for x in todo if x[0] == stage], index)
    print(f"used {state['used'] / 3600:.2f} process-hours" + (f"; not started from {stopped[0]} {stopped[1]} {stopped[2]} on" if stopped else ""),
          flush=True)


def merge(stage, ts, index):
    rows = []
    for t in ts:
        _, gs, r, steps, mode, _ = t
        p = part_path(stage, index[t[:4]])
        if not done(p, gs, r):
            continue
        text = p.read_text(encoding="utf-8").splitlines()
        wall = float(text[-1].split(",")[1])
        body = [x for x in text[1:] if not x.startswith("#")]
        for line in body:
            game, rest = line.split(",", 1)
            _rule, shift, rng, nc, ncl, _score = rest.split(",")
            base, _, sc = game.partition("+scale:")
            rows.append({"game": base, "scale": sc or "1", "rule": r, "shift": int(shift), "steps": steps, "range": float(rng),
                         "nash_conv": float(nc), "nash_conv_last": float(ncl), "wall": wall / len(body), "mode": mode})
    if not rows:
        return
    out = RESULTS / f"rep2-{stage}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.17g")
    print(f"wrote {out}: {len(rows)} rows, {sum(r['wall'] for r in rows) / 3600:.2f} process-hours", flush=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("plan", "run"):
        sys.exit(__doc__)
    if sys.argv[1] == "plan":
        plan()
    else:
        run(float(sys.argv[2]) if len(sys.argv) > 2 else 16.8)


if __name__ == "__main__":
    main()
