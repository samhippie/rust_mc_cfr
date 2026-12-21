"""Topic 10 follow-ups: the `lab cycle` windows

    python experiments/f10_cycle.py PART [PART ...]

Every window is one `lab cycle --jobs 1` process (precise scoring, the default), at below-normal
priority, at most JOBS (6) at a time. Raw windows go to F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/
(SCRATCH; game strings sanitised in file names), with the summary lines `lab cycle` prints in a
`-log.txt` next to each. The binary is the pinned 8f277c3 build (BIN) unless F10_LAB names another
(follow-up 5's hook needs the changed build, F10_LAB_NEW).

Rounding copies: the game itself and the game scaled by 1.0000000001 ("-s"; exact in real
arithmetic for every rule here).

floor   Follow-up 3. leduc:bets=2-2, duel:seed=24, duel:seed=56, both copies, 3,000 + 100 passes,
        under topic 10's two adaptive rules and four with the guess's scale fixed:
          A0   pdcfr+/gainp:10:0.6                                  (gainp, theta = C/g - 1/2)
          AL   pdcfr+/gainp:10:0.6/pace:0.4:2                       (E17's lift, topic 10's check)
          F1   pdcfr+/gainp:10:0.6:noguess/pace:1e-300              (theta 1; the gain only read)
          F5   pdcfr+/guess:cur:1:0.5/gainp:10:0.6:noguess/pace:1e-300  (theta 0.5)
          F1L  pdcfr+/gainp:10:0.6:noguess/pace:0.4:2               (theta 1, E17's lift)
          F5L  pdcfr+/guess:cur:1:0.5/gainp:10:0.6:noguess/pace:0.4:2   (theta 0.5, E17's lift)
        plus pdcfr+ and pdcfr+/guess:cur:1:0.5, to show F1 and F5 play exactly those (a pace
        with LO 1e-300 never shrinks while g stays above it; the logs show 0 shrinks).
e18     Follow-up 2's first step: E18's cycle-pace windows of signal:seed=9 (20,000 + 100 under
        gainp and UNDO, with T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse) recorded again,
        to compare with E18's file pass for pass.
pmu     Follow-up 2: PMU (pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo + T) on signal:seed=9,
        both copies, windows at 2,000, 10,000 and 20,000 (+ 100 passes).
gcount  Follow-up 1: how many growths the two tested rules (experiments/f10_runs.py's GTMEAN and
        GTPOOL) start, keep and undo by 10,000 (+ 20) on signal:seed=9, leduc+noise:0.1:953+skew:2:122,
        duel:seed=24, duel:seed=64 and duel:seed=68 (unscaled; this round's binary, lab-8f277c3+f10.exe,
        whose `lab cycle` prints the counts).
bets    Follow-up 4: E19's cycle-bets-10000 (leduc:bets=2-2 at 10,000 + 100 under UNDO and gainp)
        recorded again to compare with E19's file, and 400-pass UNDO windows at 10,000 on both
        copies for the dip's period and partner.
"""

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f10")
BIN = os.environ.get("F10_LAB", "F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/bin/lab-8f277c3.exe")
BIN2 = os.environ.get("F10_LAB2", "F:/claude-hdd-scratch/rust_mc_cfr-lab/f10/bin/lab-8f277c3+f10.exe")
BELOW_NORMAL = 0x00004000
JOBS = int(os.environ.get("JOBS", "6"))
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
COPIES = {"": "", "-s": "+scale:1.0000000001"}
FLOOR_RULES = {
    "A0": "pdcfr+/gainp:10:0.6",
    "AL": "pdcfr+/gainp:10:0.6/pace:0.4:2",
    "F1": "pdcfr+/gainp:10:0.6:noguess/pace:1e-300",
    "F5": "pdcfr+/guess:cur:1:0.5/gainp:10:0.6:noguess/pace:1e-300",
    "F1L": "pdcfr+/gainp:10:0.6:noguess/pace:0.4:2",
    "F5L": "pdcfr+/guess:cur:1:0.5/gainp:10:0.6:noguess/pace:0.4:2",
    "P1": "pdcfr+",
    "P5": "pdcfr+/guess:cur:1:0.5",
}
FLOOR_GAMES = {"bets": "leduc:bets=2-2", "d24": "duel:seed=24", "d56": "duel:seed=56"}
GAINP = f"pdcfr+/gainp:10:0.6{T}"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
PMU = f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo{T}"


def safe(name):
    return re.sub(r"[^A-Za-z0-9.=-]+", "_", name)


def tasks_of(part):
    """(output stem, game, rules, steps, window)"""
    t = []
    if part == "floor":
        for tag, g in FLOOR_GAMES.items():
            for c, suffix in COPIES.items():
                t.append((f"floor-{tag}{c}", g + suffix, list(FLOOR_RULES.values()), 3000, 100))
    elif part == "e18":
        t.append(("e18-sig9-20000", "signal:seed=9", [GAINP, UNDO], 20000, 100))
    elif part == "pmu":
        for c, suffix in COPIES.items():
            for s in (2000, 10000, 20000):
                t.append((f"pmu-sig9{c}-{s}", "signal:seed=9" + suffix, [PMU], s, 100))
    elif part == "gcount":
        gt = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:3/pacegrowtest:10:1.5:10{T}",
              f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double{T}"]
        for tag, g in (("sig9", "signal:seed=9"), ("noise", "leduc+noise:0.1:953+skew:2:122"), ("d24", "duel:seed=24"),
                       ("d64", "duel:seed=64"), ("d68", "duel:seed=68")):
            t.append((f"gcount-{tag}", g, gt, 10000, 20))
    elif part == "bets":
        t.append(("e19-bets-10000", "leduc:bets=2-2", [UNDO, GAINP], 10000, 100))
        for c, suffix in COPIES.items():
            t.append((f"bets{c}-10000-w400", "leduc:bets=2-2" + suffix, [UNDO], 10000, 400))
    else:
        raise SystemExit(f"unknown part {part}")
    return t


def run(tasks):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    sem = threading.Semaphore(JOBS)
    start = time.time()

    def worker(stem, game, rules, steps, window):
        b = BIN2 if stem.startswith("gcount") else BIN
        out = SCRATCH / f"{stem}.csv"
        log = SCRATCH / f"{stem}-log.txt"
        if out.exists() and log.exists():
            return
        with sem:
            t0 = time.time()
            r = subprocess.run([b, "cycle", "--jobs", "1", "--games", game, "--algos", ",".join(rules), "--steps", str(steps),
                                "--window", str(window), "--out", str(out)], check=True, cwd=ROOT, capture_output=True, text=True,
                               creationflags=BELOW_NORMAL if os.name == "nt" else 0)
            log.write_text(f"{b} cycle --jobs 1 --games {game} --algos {','.join(rules)} --steps {steps} --window {window}\n" + r.stdout,
                           encoding="utf-8")
            with lock:
                print(f"  {stem}: {time.time() - t0:.1f}s", flush=True)

    threads = [threading.Thread(target=worker, args=t) for t in tasks]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print(f"all: {time.time() - start:.0f}s", flush=True)


def main():
    sys.path.insert(0, str(ROOT / "experiments"))
    import rep_shift
    rep_shift.lower_priority()
    tasks = [t for part in sys.argv[1:] for t in tasks_of(part)]
    run(tasks)


if __name__ == "__main__":
    main()
