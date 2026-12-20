"""Replica runs for the determinism and rounding re-check (results/rep-tables.md)

    python experiments/rep_shift.py SET [SET ...]

Each (game, rule) runs as its own process of `audit_shift chaos STEPS 1 RULE GAME`
(examples/audit_shift.rs, built into target-alt2), which solves the game on five trees
that are the same game in exact arithmetic: payoffs shifted by 0, 1e-13, 0.0371, -0.2917
and 0.618 times the payoff range. The shift is exact for every rule here: every regret is a
difference of counterfactual values, so adding c to every terminal payoff adds the same
c x (counterfactual reach) to every action's value and to the infoset's value, and leaves
every regret, strategy, gain fit (k = -cross / square: regrets over strategy moves),
pace signal g = k / S, cap test and extrapolation unchanged; the restart checks' floor is
1e-15 x range, and the range doesn't move; NashConv = BR_1 + BR_2, where c cancels.
A game string may carry `+scale:K` with K = 1 +- 1e-10, which multiplies every payoff by
K: exact for these rules too (every threshold in them is a ratio of payoff-sized
quantities or a probability; gainp's `square > 1e-18` is on strategy moves), so a scaled
game gives five more copies.

audit_shift solves through `runner::parallel` with `fp_mode::solving` and builds with
`games::build` (`fp_mode::building`), so its shift-0 copy equals `lab run --jobs 1` bit for
bit (checked on duel:seed=56 and leduc under UCF at 5,000).

Sets (name: games, budget):
  mixed     the 192 mixed games (e4-targets.csv, not degenerate), 5,000
  hard      e12.HARD, the 14 hard games, 100,000
  stalled   e11.stuck_games(), the 69 stalled games, 50,000
  fresh     e14.FRESH + e15.FRESH2, the 18 fresh big games, at their budgets
  bigsix    e12.BIG, E11's six big games, at their budgets
A set name may carry rules and scales: SET:RULES:SCALES, RULES a +-separated list of the
short names below (default all five), SCALES a +-separated list of scale factors as
strings (default "1"; "1" means no +scale). Example: mixed:ucf+uc+undo+rs:1+1.0000000001

Processes: at most 8 (JOBS), fewer when the machine is busy (other load is read every two
minutes; 75% cap on 32 threads, about 3.1% a process), all at below-normal priority.
Parts: F:/claude-hdd-scratch/rust_mc_cfr-lab/rep/<set>/; merged into results/rep-<set>.csv.
"""

import ctypes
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

SHIFT = str(ROOT / "target-alt2" / "release" / "examples" / "audit_shift")
LAB = str(ROOT / "target-alt2" / "release" / "lab")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/rep")
BELOW_NORMAL = 0x4000
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UNDO = "pdcfr+/gainp:10:0.6/pace:0.1:undo" + T
RULES = {
    "ucf": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T,
    "uc": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100" + T,
    "undo": UNDO,
    "rs": "pdcfr+" + T,
    "pdcfr": "pdcfr+",
    # Part B (topic drivers' rule strings: experiments/t14_control.py, t09_cascades.py, t16_literature.py)
    "grow": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5" + T,
    "grow2": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:10:10:1.25" + T,
    "symucf": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacesym" + T,
    "exempt": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/paceexempt:7000:0.1:0.2" + T,
    "freehg": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/pacefreeh:0.001:20:g" + T,
    "step": "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step",
    "beta02": "pdcfr+/restart-avg:0.2:1.5",
    "irpcfr": "pcfr+/ir",
    "rpcfr": "pcfr+/restart-avg:0.5",
    "sapcfr": "pcfr+/guess:cur:1:0.3333333333",
}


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
    """at most JOBS (8); the others' load is the measured load less ours (3.1% a process)"""
    load = cpu_load()
    other = max(0.0, load - running * 100 / 32)
    n = max(1, min(int(os.environ.get("JOBS", "8")), int((70 - other) / 3.2)))
    print(f"  load {load:.0f}% (others {other:.0f}%): {n} processes", flush=True)
    return n


def mixed():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    return sorted(t[~t.degenerate.astype(bool)].game.unique())


def sets():
    import e11
    import e12
    import e14
    import e15
    big = {}
    for _, group in e12.BIG:
        big.update(group)
    return {
        "mixed": {g: 5000 for g in mixed()},
        "hard": {g: 100_000 for g in e12.HARD},
        "stalled": {g: 50_000 for g in e11.stuck_games()},
        "stalled61": {g: 50_000 for g in stalled_split()[0]},
        "stalled8": {g: 50_000 for g in stalled_split()[1]},
        "fresh": {g: b for g, (b, _) in {**e14.FRESH, **e15.FRESH2}.items()},
        "bigsix": big,
    }


def stalled_split():
    """the 8 stalled games that take 70% of UCF's time at 50,000 (e19-free-long seconds),
    and the other 61"""
    import e11
    d = pd.read_csv(RESULTS / "e19-free-long.csv.gz")
    d = d[d.rule == RULES["ucf"]]
    sec = d.loc[d.groupby("game").steps.idxmax()].set_index("game").seconds
    games = e11.stuck_games()
    heavy = sorted(sec.reindex(games).sort_values(ascending=False).index[:8])
    return [g for g in games if g not in heavy], heavy


def half_b():
    import random
    shuffled = mixed()
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[len(shuffled) // 2:])


def panel_t14():
    """topic 14's single-game claims and its leduc:ranks=9+mistake verdicts (P3, P4, P5); UCF on
    the 50,000-iteration games comes from the stalled set (all of them are in its 61)"""
    t = [("leduc+noise:0.1:953+skew:2:122", "grow", b) for b in (50_000, 100_000)]
    t += [(g, "grow", 50_000) for g in ("duel:seed=24", "duel:seed=64", "signal:seed=9")]
    t += [("duel:seed=53", "grow2", 100_000)]
    t += [("signal:seed=554+mistake:30:1:257", "symucf", 50_000)]
    t += [("leduc:ranks=9+mistake:10:0.5", r, 50_000) for r in ("ucf", "undo", "exempt", "freehg")]
    return t


SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]


def panel_t15():
    """topic 15's sensitive seven at 50,000: five more UCF copies on the game scaled by
    1.0000000001 (the unscaled five come from the stalled set)"""
    return [(f"{g}+scale:1.0000000001", "ucf", 50_000) for g in SENSITIVE]


def panel_t09():
    """topic 09's P9 (the step trigger) and P4 (beta 0.2 without extrapolation) on half B;
    R/sparse comes from the mixed set"""
    return [(g, r, 5000) for g in half_b() for r in ("step", "beta02")]


def panel_t16():
    """topic 16: published rules against UCF on signal:seed=9 at 100,000 (UCF from the hard set)"""
    return [("signal:seed=9", r, 100_000) for r in ("irpcfr", "rpcfr", "sapcfr")]


def panel_goof():
    """goofspiel:6:order=fixed at 5,000 (E19's big six): UCF and UC on two scaled copies each
    (the unscaled run is recorded: a non-duel game, unchanged by the fix)"""
    return [(f"goofspiel:6:order=fixed+scale:{k}", f"{r}@run", 5000) for k in ("1.0000000001", "0.9999999999") for r in ("ucf", "uc")]


def panel_t02():
    """topic 02's P2: the restart rule on the 136 LP games to 20,000 with 200 checkpoints a decade,
    on the unscaled game (--jobs 1) and two scaled copies"""
    games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
    return [(g if k == "1" else f"{g}+scale:{k}", "rs@curve", 20_000) for k in ("1", "1.0000000001", "0.9999999999") for g in games]


def panel_t14b():
    """topic 14's GROW2 claim on duel:seed=53 is at 50,000 (topic 14's stalled table), where UCF stalls"""
    return [("duel:seed=53", "grow2", 50_000)]


PANELS = {"t14b": panel_t14b, "t02": panel_t02, "t14": panel_t14, "t15": panel_t15, "t09": panel_t09, "t16": panel_t16, "goof": panel_goof}


def sizes():
    s = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game").nodes.to_dict()
    return s


def run(name, games, rules, scales):
    size = sizes()
    tasks = []
    for g, steps in games.items():
        for sc in scales:
            gs = g if sc == "1" else f"{g}+scale:{sc}"
            for r in rules:
                tasks.append((gs, r, steps))
    run_tasks(name, tasks)


def run_tasks(name, tasks):
    """tasks: (game string, rule key, steps); a rule key ending in @run is one `lab run --jobs 1`
    (one copy, the game as given), any other is audit_shift's five shifted copies"""
    size = sizes()
    # longest first: nodes x steps (unknown sizes first), UCF-type before the plain rule
    tasks.sort(key=lambda t: (-size.get(t[0].split("+scale")[0], 1e7) * t[2], t[1] == "pdcfr"))
    parts = PARTS / name
    parts.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    state = {"next": 0, "running": 0, "done": 0}
    limit = [allowed(0)]
    stamp = [time.time()]
    start = time.time()

    def part_path(i):
        return parts / f"{i}.csv"

    def worker(i, gs, r, steps):
        out = part_path(i)
        tmp = parts / f"{i}.tmp"
        t0 = time.time()
        rule = RULES[r.split("@")[0]]
        if r.endswith("@curve"):
            subprocess.run([LAB, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps),
                            "--points", "200", "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                           creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        elif r.endswith("@run"):
            raw = parts / f"{i}.raw.csv"
            subprocess.run([LAB, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps),
                            "--points", "4", "--out", str(raw)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                           creationflags=BELOW_NORMAL if os.name == "nt" else 0)
            d = pd.read_csv(raw)
            d = d[d.steps <= steps + 5]
            last = d.loc[d.steps.idxmax()]
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("game,rule,shift,range,nash_conv,nash_conv_last,score\n")
                f.write(f"{gs},{rule},0,nan,{last.nash_conv:.17g},{last.nash_conv_last:.17g},nan\n")
            raw.unlink()
        else:
            with open(tmp, "w", encoding="utf-8") as f:
                subprocess.run([SHIFT, "chaos", str(steps), "1", rule, gs], check=True, stdout=f, cwd=ROOT,
                               creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        with open(tmp, "a", encoding="utf-8") as f:
            f.write(f"#wall,{time.time() - t0:.3f}\n")
        tmp.replace(out)
        with lock:
            state["running"] -= 1
            state["done"] += 1
            print(f"  {name} {state['done']}/{len(tasks)}: {gs} {r} {time.time() - t0:.1f}s", flush=True)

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
            time.sleep(0.5)
            continue
        with lock:
            i = state["next"]
            state["next"] += 1
        gs, r, steps = tasks[i]
        if part_path(i).exists() and tag_matches(part_path(i), gs, r):
            with lock:
                state["done"] += 1
            continue
        with lock:
            state["running"] += 1
        th = threading.Thread(target=worker, args=(i, gs, r, steps))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    merge(name, tasks)
    print(f"{name}: {len(tasks)} processes in {time.time() - start:.0f}s", flush=True)


def tag_matches(path, gs, r):
    lines = path.read_text(encoding="utf-8").splitlines()
    if r.endswith("@curve"):
        return len(lines) > 1 and lines[1].split(",")[1] == gs
    return len(lines) > 1 and lines[1].startswith(gs + "," + RULES[r.split("@")[0]] + ",")


def merge(name, tasks):
    rows = []
    walls = []
    curves = []
    for i, (gs, r, steps) in enumerate(tasks):
        path = PARTS / name / f"{i}.csv"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").splitlines()
        if r.endswith("@curve"):
            wall = float(text[-1].split(",")[1])
            walls.append(wall)
            c = pd.read_csv(path, comment="#")
            base, _, sc = gs.partition("+scale:")
            curves.append(c.assign(game=base, scale=sc or "1", rule_key=r.split("@")[0]))
            continue
        wall = float(text[-1].split(",")[1]) if text[-1].startswith("#wall") else float("nan")
        walls.append(wall)
        body = [t for t in text[1:] if not t.startswith("#")]
        for line in body:
            game, rest = line.split(",", 1)
            # rule strings contain no commas; the game may carry +scale
            _rule, shift, rng, nc, ncl, _score = rest.split(",")
            base, _, sc = game.partition("+scale:")
            rows.append({"game": base, "scale": sc or "1", "rule": r.removesuffix("@run"), "shift": int(shift), "steps": steps,
                         "range": float(rng), "nash_conv": float(nc), "nash_conv_last": float(ncl),
                         "wall": wall / len(body)})
    if curves:
        out = RESULTS / f"rep-{name}-curves.csv"
        pd.concat(curves, ignore_index=True).to_csv(out, index=False, float_format="%.17g")
        print(f"wrote {out}: {sum(walls) / 3600:.2f} process-hours", flush=True)
        return
    out = RESULTS / f"rep-{name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.17g")
    print(f"wrote {out}: {len(rows)} rows, {sum(walls) / 3600:.2f} process-hours", flush=True)


def main():
    lower_priority()
    all_sets = sets()
    for arg in sys.argv[1:]:
        bits = arg.split(":")
        name = bits[0]
        if name in PANELS:
            run_tasks(name, PANELS[name]())
            continue
        rules = bits[1].split("+") if len(bits) > 1 and bits[1] else ["ucf", "uc", "undo", "rs", "pdcfr"]
        scales = bits[2].split("+") if len(bits) > 2 else ["1"]
        tag = name if len(bits) == 1 else f"{name}-{'+'.join(rules)}-{'+'.join(scales)}"
        run(tag, all_sets[name], rules, scales)


if __name__ == "__main__":
    main()
