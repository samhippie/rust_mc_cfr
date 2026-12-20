"""Topic 16: the literature's newest rules as benchmarks against UCF

    LAB=path/to/lab python experiments/t16_literature.py PART [ARGS]

The published rules, as the lab spells them (src/lab/solver.rs, topic 16's modifiers):

  SAPCFR+     pcfr+/guess:cur:1:0.3333333333 (theta = 1/3 at every infoset)
  SAPDCFR+    pdcfr+/guess:cur:1:0.3333333333 (P1: SAPCFR+ with PDCFR+'s discounting)
  APCFR+      pcfr+/apc:5 (alpha_max 5, the paper's main setting)
  APDCFR+     wpcfr+/apc:9 (their appendix's weights t^1.5/(500+t^1.5), average t^2.5,
              alpha_max 9; the weight read as multiplying the regrets in both steps)
  IR-PCFR+    pcfr+/ir (optimistic: the guess is the last pass's regrets)
  MI-SPCFR+   pcfr+/mi (one floor for the game, eta 1); pcfr+/mi:local per infoset
  Smooth      pcfr+/chop:L:abs (Smooth PCFR+, floor L = 1/eta); L from half A's screen
  Stable      pcfr+/restart:L:abs (Stable PCFR+, level L = R0/eta); L from half A's screen
  RS-SPRM+    Smooth's floor + /restart-avg:0.5:1/trigger:step/unit:L:abs/restart-cur
              (Cai et al.'s restart: keep the iterate, sums back to the floor, when the
              regrets' step halves; the lab's relative step trigger, checked every
              iteration)
  RPCFR+      pcfr+/restart-avg:0.5 and pcfr+/restart-avg:0.3679 (Chakrabarti et al.'s
              exact-gap trigger at 1/2 and 1/e; the lab's restart keeps each infoset's sum)

References: pcfr+, pdcfr+, pdcfr+/guess:cur:1:0.5 (the half scale) and UCF.

Parts (all full passes, checkpoints 4 per decade, results/t16-*.csv; `lab` skips runs its
file already holds):

screen    half A of the 192 at 5,000: Smooth and Stable at L in 0.001, 0.01, 0.1, 1, 10;
          MI-SPCFR+ at eta 1, 10, 100, 1000, 10000; RS-SPRM+ at L in 0.001, 0.01, 0.1, 1
mixed     half B at 5,000: every rule above and the references (Smooth, Stable and RS-SPRM+
          at the levels results/t16-chosen.txt names, written by analysis/t16_literature.py
          screen); half A at 5,000 for pcfr+, IR-PCFR+ and both RPCFR+ (P3 and P5 report on
          both halves)
long      the 69 stalled at 50,000 for the rules named on the command line (with --events,
          for MI's floor log)
hard      the 14 hard at 100,000, likewise; plus pcfr+ and pdcfr+ as references
diag      half B again for dcfr:1.5:-:2.5+/predict and dcfr:-:-:2.5+/predict (into t16-mixed.csv),
          to set APDCFR+'s weights beside the lab's discounting
mievents  MI-SPCFR+ on half B again with the floor's log (results/t16-mievents*.csv)
fresh     the fresh big games of FRESH_SUBSET at their budgets, for the rules named, each run
          on its own, longest first

jobs      UCF on four duel games at --jobs 1, 4, 8 with this binary and HEAD's (HEAD_LAB)

UCF's runs on the 69, the 14 and the 18 are E19's (results/e19-free-{long,hard,fresh}.csv),
and pcfr+'s and pdcfr+'s on the 69 E11's (results/e11-long.csv); `check` reruns a few of
them with this binary to confirm they repeat to the bit.
"""

import ctypes
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BELOW_NORMAL = 0x4000

UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
THIRD = "0.3333333333"
SAPCFR = f"pcfr+/guess:cur:1:{THIRD}"
SAPDCFR = f"pdcfr+/guess:cur:1:{THIRD}"
APCFR = "pcfr+/apc:5"
APDCFR = "wpcfr+/apc:9"
IR = "pcfr+/ir"
MI = "pcfr+/mi"
MI_LOCAL = "pcfr+/mi:local"
RPCFR_HALF = "pcfr+/restart-avg:0.5"
RPCFR_E = "pcfr+/restart-avg:0.3679"
HALF = "pdcfr+/guess:cur:1:0.5"
REFS = ["pcfr+", "pdcfr+", HALF, UCF]
LEVELS = ["0.001", "0.01", "0.1", "1", "10"]  # 0.001 added after 0.01 won at the edge
# added after MI-SPCFR+ as published (eta 1) and RS-SPRM+ at Smooth's level lost badly on half
# B: MI's eta (floor and step 1/eta) and RS-SPRM+'s own level, chosen on half A
ETAS = ["1", "10", "100", "1000", "10000"]
RS_LEVELS = ["0.001", "0.01", "0.1", "1"]


def smooth(level):
    return f"pcfr+/chop:{level}:abs"


def stable(level):
    return f"pcfr+/restart:{level}:abs"


def rs_sprm(level):
    return f"pcfr+/chop:{level}:abs/restart-avg:0.5:1/trigger:step/unit:{level}:abs/restart-cur"


def mi(eta, local=False):
    return f"pcfr+/mi:{eta}" + (":local" if local else "") if eta != "1" else (MI_LOCAL if local else MI)


def chosen():
    """{smooth, stable, mi, rs: the chosen level or eta} from results/t16-chosen.txt"""
    return dict(line.split("=") for line in (RESULTS / "t16-chosen.txt").read_text().split())


def published():
    c = chosen()
    rules = [SAPCFR, SAPDCFR, APCFR, APDCFR, IR, MI, MI_LOCAL, smooth(c["smooth"]), stable(c["stable"])]
    if "mi" in c:
        rules += [r for r in [mi(c["mi"]), mi(c["mi"], True)] if r not in rules]
    rules += [rs_sprm(c["rs"]) if "rs" in c else rs_sprm(c["smooth"])]
    if "rs" in c and c["rs"] != c["smooth"]:
        rules.append(rs_sprm(c["smooth"]))
    return rules + [RPCFR_HALF, RPCFR_E]


# chosen before any run, by UCF's time on each in E19 (results/e19-free-fresh.csv): the six
# cheapest of the 18, about a fifth of the set's cost (1,960 of 9,690 s)
FRESH_SUBSET = {
    "duel:seed=201:stages=4": 50_000,
    "leduc:ranks=11+skew:1": 20_000,
    "leduc:ranks=11": 20_000,
    "goofspiel:6:info=winners": 5000,
    "goofspiel:6:info=winners:payoff=points": 5000,
    "leduc:ranks=6:suits=4": 20_000,
}


def lower_priority():
    """Below-normal priority for this process (the handle typed as a pointer: see
    experiments/t05_hidden.py)"""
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


def jobs():
    """at most 8 (JOBS), fewer if the machine is busy (75% cap on 32 threads, about 3% a job)"""
    load = cpu_load()
    n = max(1, min(int(os.environ.get("JOBS", "8")), int((70 - load) / 3.2)))
    print(f"  load {load:.0f}%: {n} jobs", flush=True)
    return n


def lab(games, rules, steps, out, n=None, events=None):
    args = [e5.LAB, "run", "--jobs", str(n or jobs()), "--games", ",".join(games), "--algos", ",".join(rules),
            "--est", "full", "--steps", str(steps), "--points", "4", "--out", str(out)]
    if events:
        args += ["--events", str(events)]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)


def halves():
    import random
    games = sorted(e5.mixed_games().index)
    shuffled = sorted(games)
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def chunks(games, size=24):
    for start in range(0, len(games), size):
        yield games[start:start + size], min(start + size, len(games))


def screen():
    a, _ = halves()
    rules = [smooth(x) for x in LEVELS] + [stable(x) for x in LEVELS] + [mi(x) for x in ETAS] + [rs_sprm(x) for x in RS_LEVELS]
    for chunk, done in chunks(a):
        lab(chunk, rules, 5000, RESULTS / "t16-screen.csv")
        print(f"  {done} of {len(a)} half-A games", flush=True)


def mixed():
    a, b = halves()
    # wpcfr+ alone: APDCFR+'s weights without its asymmetric step (a diagnostic)
    rules = published() + REFS + ["wpcfr+"]
    for chunk, done in chunks(b):
        lab(chunk, rules, 5000, RESULTS / "t16-mixed.csv")
        print(f"  {done} of {len(b)} half-B games", flush=True)
    for chunk, done in chunks(a):
        lab(chunk, ["pcfr+", IR, RPCFR_HALF, RPCFR_E], 5000, RESULTS / "t16-mixed.csv")
        print(f"  {done} of {len(a)} half-A games", flush=True)


def mi_events():
    """MI-SPCFR+ (eta 1 and the screened eta, one floor) on half B again, with the floor's log"""
    _, b = halves()
    rules = [MI, mi(chosen()["mi"])]
    for chunk, done in chunks(b):
        lab(chunk, rules, 5000, RESULTS / "t16-mievents.csv", events=RESULTS / "t16-mievents-events.csv")
        print(f"  {done} of {len(b)} half-B games", flush=True)


DCFR15 = "dcfr:1.5:-:2.5+/predict"  # DCFR's alpha 1.5 on positive regrets, floored, predictive, average t^2.5


def diag():
    """APDCFR+'s weights against the lab's own discounting: DCFR's alpha 1.5 with prediction
    and PCFR+ with APDCFR+'s average, on half B"""
    _, b = halves()
    for chunk, done in chunks(b):
        lab(chunk, [DCFR15, "dcfr:-:-:2.5+/predict"], 5000, RESULTS / "t16-mixed.csv")
        print(f"  {done} of {len(b)} half-B games", flush=True)


def stalled():
    import e11
    return e11.stuck_games()


def hard():
    import e12
    return e12.HARD


def queued(games, rules, name):
    """Each (game, rule) on its own, JOBS at a time, longest first; merged into
    results/NAME.csv and NAME-events.csv"""
    import e14
    import e15
    sizes = {**e14.FRESH, **e15.FRESH2}
    runs = sorted(((g, r) for g in games for r in rules), key=lambda gr: -games[gr[0]] * sizes[gr[0]][1])
    parts = RESULTS / f"{name}-parts"
    parts.mkdir(exist_ok=True)
    todo = queue.Queue()
    for i, run in enumerate(runs):
        todo.put((i, run))

    def worker():
        while True:
            try:
                i, (game, rule) = todo.get_nowait()
            except queue.Empty:
                return
            if not (parts / f"{i}.csv").exists():
                lab([game], [rule], games[game], parts / f"{i}.csv", 1, events=parts / f"{i}-events.csv")
            print(f"  {game} {rule}: done", flush=True)
    threads = [threading.Thread(target=worker) for _ in range(jobs())]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for out, suffix in [(f"{name}.csv", ".csv"), (f"{name}-events.csv", "-events.csv")]:
        lines = []
        for i in range(len(runs)):
            path = parts / f"{i}{suffix}"
            if path.exists():
                text = path.read_text().splitlines()
                lines += text[1:] if lines else text
        (RESULTS / out).write_text("\n".join(lines) + "\n")


def jobs_dependence():
    """UCF on the four half-B games that don't repeat E19, at --jobs 1, 4 and 8, with this
    binary (LAB) and with one built from the last commit (HEAD_LAB: git archive HEAD, cargo
    build --release): results/t16-jobs-{lab,head}-J.csv"""
    games = ["duel:seed=35", "duel:seed=42", "duel:seed=56", "duel:seed=64"]
    for name, binary in [("lab", e5.LAB), ("head", os.environ["HEAD_LAB"])]:
        for n in [1, 4, 8]:
            args = [binary, "run", "--jobs", str(n), "--games", ",".join(games), "--algos", UCF, "--est", "full",
                    "--steps", "5000", "--points", "4", "--out", str(RESULTS / f"t16-jobs-{name}-{n}.csv")]
            subprocess.run(args, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)


def check():
    """A few of the reused runs again, with this binary"""
    games = ["signal:seed=9", "duel:seed=27"]
    lab(games, [UCF], 50_000, RESULTS / "t16-check.csv")
    lab(games, ["pcfr+", "pdcfr+"], 50_000, RESULTS / "t16-check.csv")


def main():
    e5.LAB = os.environ["LAB"]
    lower_priority()
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    names = sys.argv[2:]
    if part == "screen":
        screen()
    elif part == "mixed":
        mixed()
    elif part == "diag":
        diag()
    elif part == "mievents":
        mi_events()
    elif part == "long":
        lab(stalled(), names, 50_000, RESULTS / "t16-long.csv", events=RESULTS / "t16-long-events.csv")
    elif part == "hard":
        lab(hard(), names, 100_000, RESULTS / "t16-hard.csv", events=RESULTS / "t16-hard-events.csv")
    elif part == "fresh":
        queued(FRESH_SUBSET, names, "t16-fresh")
    elif part == "jobs":
        jobs_dependence()
    elif part == "check":
        check()
    elif part == "rules":
        print("\n".join(published() + REFS))
    else:
        sys.exit(__doc__)
    print("done", flush=True)


if __name__ == "__main__":
    main()
