"""Topic 14 follow-ups: the `lab run` batches

    python experiments/f14_runs.py PART [PART ...]

Binary: the pinned copy of this round's lab (BIN), built from f0e3a1a plus /pacefreeflip,
/pacegrowoff, the gain's :noguess flag (with /apc's dR taken before a pace) and /mi:...:rel
(src/lab/solver.rs, cli.rs; diff next to it). Every run is one full-pass `lab run --jobs 1`
process, scored with the default (precise) NashConv, checkpoints 4 a decade.

Rounding copies are the game scaled by K (`+scale:K`), exact in real arithmetic for every rule
here (experiments/rep_shift.py's docstring): K = 1, 1 +- 1e-10, 1 +- 2e-10 (five copies), and for
signal:seed=9 also 1 +- 3e-10 and 1 + 4e-10 (eight).

Rules (UCF's parts as E19; T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse):
  UCF      pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  UC       the same without :0.001
  FLIP     UC + /pacefreeflip:0.2:20 (follow-up 3: the cap lifted where the increment flipped on
           more than 4 of the last 20 passes, in place of g < 0.001)
  GROWOFF  UCF + /pacegrow:8:10:1.5/pacegrowoff (follow-up 4: topic 14's GROW, growing only
           where the infoset's guess is off)
  APC:A    UCF with the gain's hold on the guess replaced by APCFR+'s 1/(1 + alpha), AMAX A
           (follow-up 2: /gainp:10:0.6:noguess ... /apc:A); A from {5, 9} on half A
  MIREL    UCF + /mi:local:rel (follow-up 6: MI-SPRM+'s growing floor per infoset, in units of
           the infoset's last pass)

Parts (set, budget, copies):
  free13    UCF and UC on leduc:ranks=13 at 20,000, scales 1 +- 2e-10 (two more copies than the
            recorded run and rep2's 1 +- 1e-10)
  flipsens  FLIP on E18's seven sensitive games and duel:seed=53 at 50,000, 5 copies
  flip61    FLIP on the 61 cheaper stalled games at 50,000, 2 copies (1 and 1 + 1e-10)
  flipbig   FLIP on liars-dice:sides=8 at 10,000 and leduc:ranks=13 at 20,000, 1 copy
  flipld8:K FLIP on liars-dice:sides=8+scale:K at 10,000 (K = 1.0000000001 and 0.9999999999, added
            after the first copy ended at -6.34)
  growhard  GROWOFF on the 14 hard games at 100,000, 5 copies
  grow61    GROWOFF on the 61 at 50,000, 2 copies; 3 more on GROW's wins and losses there
  grow8     GROWOFF on the 8 heavy stalled games at 50,000, 1 copy
  apcA      APC:5 and APC:9 on half A at 5,000, 2 copies
  apcB:A    APC:A on half B at 5,000, 5 copies
  apcsens:A APC:A on the sensitive seven at 50,000, 5 copies
  apc61:A   APC:A on the 61 at 50,000, 1 copy (scaled down after the half-A screen)
  apcdiag:A diagnostics on half A at 5,000, 1 copy: UCF with the gain's guess hold off and no
            damping (NOGUESS), and pdcfr+/apc:A + T (APC's alpha without UCF's pace)
  growref   GROW on the games GROWOFF ended 10x behind UCF on by medians and on GROW's wins,
            at 50,000, on the same copies as GROWOFF
  sig9:A    UCF and APC:A on signal:seed=9 at 100,000, 8 copies (results/f14-sig9-A.csv, for
            topic 16's follow-up 6 too)
  mirelA    MIREL on half A at 5,000, 2 copies
  mirelgrow MIREL on leduc+noise:0.1:953+skew:2:122 and signal:seed=9 at 50,000, 5 copies
  mirel61   MIREL on the 61 at 50,000, 1 copy
  t05:A     UCF, FLIP, GROWOFF, APC:A and MIREL on signal:seed=48 and its two t = 0 hint versions
            (topic 05's follow-up 5: an irrelevant split cost UCF 3 orders) at 5,000, 5 copies

Processes: at most JOBS (8), fewer when the machine is busy (experiments/rep_shift.py's
allowed(): 70% less the others' load, 3.2% a process), all at below-normal priority. Parts on
F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/parts/<part>/; merged into results/f14-<part>.csv (a
part's ':' becomes '-'). This round ran these calls:
  f14_runs.py flipbig free13 apcA flipsens flip61 growhard grow61 grow8
  f14_runs.py apcB:9 apcsens:9 apc61:9 sig9:9 apcdiag:9 growref mirelA mirelgrow mirel61 t05:9
  f14_runs.py flipld8:1.0000000001   and   f14_runs.py flipld8:0.9999999999 (JOBS=1 each)
"""

import os
import random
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

BIN = os.environ.get("F14_LAB", "F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/bin/lab-f14.exe")
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/parts")
BELOW_NORMAL = 0x00004000
SCALES5 = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
SCALES8 = SCALES5 + ["1.0000000003", "0.9999999997", "1.0000000004"]
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
UC = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}"
FLIP = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/pacefreeflip:0.2:20{T}"
GROW = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5{T}"
GROWOFF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:1.5/pacegrowoff{T}"
MIREL = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/mi:local:rel{T}"
SENSITIVE = rep_shift.SENSITIVE
# topic 14's GROW (single runs, t14-stalled-grow / t14-tables): its wins and its 13 losses of an order or more
GROW_WINS = ["leduc+noise:0.1:953+skew:2:122", "signal:seed=9", "duel:seed=53", "signal:seed=554+mistake:30:1:257"]
GROW_LOSSES = ["signal:seed=19", "leduc+reveal:0.1+dup:2:0.5:930", "signal:seed=30", "leduc:suits=3", "leduc+reveal:0.3+reveal:0.1", "leduc",
               "signal:seed=6", "signal:seed=34", "goofspiel:4:order=random:info=winners:payoff=points", "duel:seed=9", "duel:seed=64",
               "duel:seed=68", "duel:seed=24"]


# UCF with the gain's hold on the guess off and no other damping (APC's diagnostic)
NOGUESS = f"pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001{T}"
# the games GROWOFF ended 10x behind UCF on by medians (results/f14-grow.md), and GROW's wins
GROWREF = ["duel:seed=24", "duel:seed=35", "duel:seed=56", "duel:seed=64", "duel:seed=68", "duel:seed=9",
           "goofspiel:4:order=random:info=winners:payoff=points", "leduc+reveal:0.1", "signal:seed=30", "signal:seed=34", "signal:seed=5",
           "leduc+noise:0.1:953+skew:2:122", "signal:seed=9", "duel:seed=53", "signal:seed=554+mistake:30:1:257"]
# topic 05's follow-up 5: signal:seed=48 and its two uninformative-hint (t = 0) versions
T05 = ["signal:seed=48", "signal:seed=48:hint2=0.3333333333", "signal:seed=48:hint1=0.3333333333:hint2=0.3333333333"]


def apc(a):
    return f"pdcfr+/gainp:10:0.6:noguess/pace:0.1:undo/pacecap:100:0.001/apc:{a}{T}"


def scaled(game, k):
    return game if k == "1" else f"{game}+scale:{k}"


def halves():
    """E9's split (analysis/e10.py halves): half A chooses, half B reports"""
    shuffled = sorted(rep_shift.mixed())
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def stalled61():
    return rep_shift.stalled_split()[0]


def heavy8():
    return rep_shift.stalled_split()[1]


def hard():
    import e12
    return list(e12.HARD)


def tasks_of(part):
    """(game string, rule, steps) for one part"""
    name, _, arg = part.partition(":")
    t = []
    if name == "free13":
        t = [(scaled("leduc:ranks=13", k), r, 20_000) for k in ("1.0000000002", "0.9999999998") for r in (UCF, UC)]
    elif name == "flipsens":
        t = [(scaled(g, k), FLIP, 50_000) for g in SENSITIVE + ["duel:seed=53"] for k in SCALES5]
    elif name == "flip61":
        t = [(scaled(g, k), FLIP, 50_000) for g in stalled61() for k in SCALES5[:2]]
    elif name == "flipbig":
        t = [("liars-dice:sides=8", FLIP, 10_000), ("leduc:ranks=13", FLIP, 20_000)]
    elif name == "flipld8":
        # two more copies of FLIP on liars-dice:sides=8, on rep2's scales for UCF and UC
        t = [(scaled("liars-dice:sides=8", arg), FLIP, 10_000)]
    elif name == "growhard":
        t = [(scaled(g, k), GROWOFF, 100_000) for g in hard() for k in SCALES5]
    elif name == "grow61":
        s61 = stalled61()
        t = [(scaled(g, k), GROWOFF, 50_000) for g in s61 for k in SCALES5[:2]]
        t += [(scaled(g, k), GROWOFF, 50_000) for g in GROW_WINS + GROW_LOSSES if g in s61 for k in SCALES5[2:]]
    elif name == "grow8":
        t = [(g, GROWOFF, 50_000) for g in heavy8()]
    elif name == "apcA":
        t = [(scaled(g, k), apc(a), 5000) for g in halves()[0] for k in SCALES5[:2] for a in (5, 9)]
    elif name == "apcB":
        t = [(scaled(g, k), apc(arg), 5000) for g in halves()[1] for k in SCALES5]
    elif name == "apcsens":
        t = [(scaled(g, k), apc(arg), 50_000) for g in SENSITIVE for k in SCALES5]
    elif name == "apc61":
        # one copy: APC lost to UCF by 24x on half A's screen (results/f14-apc.md)
        t = [(g, apc(arg), 50_000) for g in stalled61()]
    elif name == "apcdiag":
        t = [(g, r, 5000) for g in halves()[0] for r in (NOGUESS, f"pdcfr+/apc:{arg}{T}")]
    elif name == "growref":
        # GROW like with like: the games GROWOFF ended 10x behind UCF on by medians, and GROW's
        # wins, on the copies GROWOFF ran
        s61 = stalled61()
        for g in GROWREF:
            if g in s61:
                ks = SCALES5 if g in GROW_WINS + GROW_LOSSES else SCALES5[:2]
            else:
                ks = SCALES5[:1]
            t += [(scaled(g, k), GROW, 50_000) for k in ks]
    elif name == "sig9":
        t = [(scaled("signal:seed=9", k), r, 100_000) for k in SCALES8 for r in (UCF, apc(arg))]
    elif name == "mirelA":
        t = [(scaled(g, k), MIREL, 5000) for g in halves()[0] for k in SCALES5[:2]]
    elif name == "mirelgrow":
        t = [(scaled(g, k), MIREL, 50_000) for g in ("leduc+noise:0.1:953+skew:2:122", "signal:seed=9") for k in SCALES5]
    elif name == "mirel61":
        t = [(g, MIREL, 50_000) for g in stalled61()]
    elif name == "t05":
        t = [(scaled(g, k), r, 5000) for g in T05 for k in SCALES5 for r in (UCF, FLIP, GROWOFF, apc(arg), MIREL)]
    else:
        raise SystemExit(f"unknown part {part}")
    return t


def run_parts(parts_given):
    """every part's runs in one pool, longest first (nodes x steps), so no part waits on another's
    tail; each part is merged once all of its runs are in"""
    size = rep_shift.sizes()
    jobs = []
    for part in parts_given:
        tag = part.replace(":", "-")
        for i, t in enumerate(tasks_of(part)):
            jobs.append((tag, i, t))
    jobs.sort(key=lambda j: -size.get(j[2][0].split("+scale")[0], 1e7) * j[2][2])
    lock = threading.Lock()
    state = {"running": 0, "done": 0}
    limit = [rep_shift.allowed(0)]
    stamp = [time.time()]
    start = time.time()

    def path(tag, i, ext):
        d = PARTS / tag
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{i}.{ext}"

    def done_already(tag, i, task):
        p = path(tag, i, "csv")
        if not p.exists():
            return False
        d = pd.read_csv(p)
        gs, rule, steps = task
        return len(d) > 0 and d.game.iloc[0] == gs and d.rule.iloc[0] == rule and d.steps.max() >= steps

    def worker(tag, i, task):
        gs, rule, steps = task
        tmp, out = path(tag, i, "tmp"), path(tag, i, "csv")
        if tmp.exists():
            tmp.unlink()
        t0 = time.time()
        subprocess.run([BIN, "run", "--jobs", "1", "--games", gs, "--algos", rule, "--est", "full", "--steps", str(steps),
                        "--points", "4", "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                       creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        tmp.replace(out)
        with lock:
            state["running"] -= 1
            state["done"] += 1
            print(f"  {state['done']}/{len(jobs)} {tag}: {gs} {rule[:70]} {time.time() - t0:.1f}s", flush=True)

    threads = []
    for tag, i, task in jobs:
        if done_already(tag, i, task):
            with lock:
                state["done"] += 1
            continue
        while True:
            if time.time() - stamp[0] > 120:
                with lock:
                    running = state["running"]
                limit[0] = rep_shift.allowed(running)
                stamp[0] = time.time()
            with lock:
                if state["running"] < limit[0]:
                    state["running"] += 1
                    break
            time.sleep(0.5)
        th = threading.Thread(target=worker, args=(tag, i, task))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    for part in parts_given:
        tag = part.replace(":", "-")
        n = len(tasks_of(part))
        frames = [pd.read_csv(path(tag, i, "csv")) for i in range(n) if path(tag, i, "csv").exists()]
        d = pd.concat(frames, ignore_index=True)
        out = RESULTS / f"f14-{tag}.csv"
        d.to_csv(out, index=False)
        print(f"{tag}: {len(frames)} of {n} runs, wrote {out} ({len(d)} rows), "
              f"{d.groupby('run_id').seconds.max().sum() / 3600:.2f} process-hours", flush=True)
    print(f"all: {time.time() - start:.0f}s", flush=True)


def main():
    rep_shift.lower_priority()
    run_parts(sys.argv[1:])


if __name__ == "__main__":
    main()
