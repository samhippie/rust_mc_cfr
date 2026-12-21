"""Topic 12's follow-ups: hidden information in pokesim's endgames at several near-equilibria

    python experiments/f12_endgames.py check [JOBS]    default results of the new binary = the old one's
    python experiments/f12_endgames.py solve [JOBS]    new near-equilibria of e8 and e10, saved
    python experiments/f12_endgames.py reveal [JOBS]   topic 12's reveal report at every strategy and mixture
    python experiments/f12_endgames.py keys            infoset ids and keys (the P3 join on keys)
    python experiments/f12_endgames.py export          e10's tree and each strategy over its slots (follow-up 2)

pokesim-mccfr is repos/pokesim-tabular's full-width driver (crates/mccfr/src/fullwidth.rs), built
against this worktree into pokesim-tabular's target-f12 (pinned copy: F:/claude-hdd-scratch/
rust_mc_cfr-lab/f12/bin). f12 added two things there, neither on the default path: `--mix F1,F2,...
[--mix-weights W0,W1,...]` mixes saved strategies with `--load-strategy`'s in sequence form (as
realisation plans: a mixture of equilibria of a zero-sum game is an equilibrium, and G is convex
along the equilibrium set), and `POKESIM_KEYS=path` writes every infoset's dense id and key after
the build (results/f12-pokesim-tabular.diff has the change). `check` shows the default paths
unchanged against target-f05's binary (built from the same sources before the change).

Strategies (follow-up 1: G at several near-equilibria; topic 05 found pokesim's full-width runs
identical at 2, 3 and 4 threads, so thread counts give no new ones; pokesim has no payoff
perturbation, so there are no rounding copies here either):
- t12: topic 12's (E17's rule, 3,000 work, 2 threads), D:/claud-ssd-scratch/pokesim-strategy/t12;
- R, R25: pokesim's own full-width study (2026-12-17; plain pdcfr+ with restarts, and with the
  prediction scaled by 0.25, 900 s on 4 threads), D:/claud-ssd-scratch/pokesim-strategy/fullwidth/runs;
- w6000: E17's rule at 6,000 work; ucf: E19's UCF (E17's rule with --pace-cap 100:0.001) at 3,000
  (on e10 byte-identical to t12, so skipped there); plain: pdcfr+ without restarts at 3,000 (the
  best of the average and the last iterate); e16 (e10 only): E16's drift run's solve redone (pdcfr+
  at a quarter of the prediction, 1,000 iterations); all on 2 threads, saved to
  F:/claude-hdd-scratch/rust_mc_cfr-lab/f12/strategies;
- mixtures (sequence form) of those: `mean`, the equal-weight mean of each game's distinct base
  strategies, and any others MIXES lists.
Every strategy is a 32-bit strategy file, so the reveal report is redone from the file for t12
too (`--load-strategy FILE --iterations 0 --reveal`), and compared with topic 12's 64-bit numbers.

Runs at most JOBS (default 4) pokesim processes at once, 2 threads each, at below-normal priority.
Logs: results/f12-endgames/; reveal CSVs: results/f12-endgames/GAME-LABEL-reveal.csv; per-infoset
CSVs (e8's are 250 MB) on F:/claude-hdd-scratch/rust_mc_cfr-lab/f12/reveal.
"""

import ctypes
import os
import shutil
import subprocess
import sys
import threading
import queue
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "f12-endgames"
DATA = Path(os.environ.get("F12_DATA", r"F:\claude-hdd-scratch\rust_mc_cfr-lab\f12"))
TABULAR = Path(r"C:\Users\Sam\repos\pokesim-tabular")
EXE = Path(os.environ.get("F12_POKESIM", str(TABULAR / "target-f12" / "x86_64-pc-windows-msvc" / "release" / "pokesim-mccfr.exe")))
EXPORT = Path(os.environ.get("F12_EXPORT", str(TABULAR / "target-f12" / "x86_64-pc-windows-msvc" / "release" / "f08_export.exe")))
OLD_EXE = TABULAR / "target-f05" / "x86_64-pc-windows-msvc" / "release" / "pokesim-mccfr.exe"
BELOW_NORMAL = 0x00004000
E17 = ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6", "--pace", "0.1:undo"]
SOLVES = {
    "w6000": (6000, E17),
    "ucf": (3000, E17 + ["--pace-cap", "100:0.001"]),
    "plain": (3000, ["--algorithm", "pdcfr+"]),
    # E16's drift run's settings (experiments/e16_e10.py: pdcfr+ at a quarter of the prediction,
    # no restarts, 1,000 iterations); E16 saved no strategy, so this redoes its solve (the same
    # binary output as E16's: see `keys`) and saves the best of the average and the last iterate
    "e16": (1000, ["--algorithm", "pdcfr+", "--predict-scale", "0.25"]),
}
SOLVE_GAMES = {"e16": ["e10"]}
GAMES = ["e8", "e10"]
BASE = ["t12", "R", "R25", "w6000", "ucf", "plain", "e16"]
# e10's UCF solve came out byte-identical to topic 12's strategy (the cap never binds there by
# 3,000 work), so it is not reported on again
SKIP = {("e10", "ucf")}


def base_labels(game):
    return [b for b in BASE if (game, b) not in SKIP and (b not in SOLVE_GAMES or game in SOLVE_GAMES[b])]


def strategy_path(game, label):
    if label == "t12":
        return Path(rf"D:\claud-ssd-scratch\pokesim-strategy\t12\{game}.strategy")
    if label in ("R", "R25"):
        return Path(rf"D:\claud-ssd-scratch\pokesim-strategy\fullwidth\runs\{game}-{label}.strategy")
    return DATA / "strategies" / f"{game}-{label}.strategy"


# mixtures: label -> game -> [(base label, weight)]
MIXES = {
    "mean": {g: [(b, 1.0) for b in base_labels(g)] for g in GAMES},
}


def lower_priority():
    """experiments/t05_hidden.py's version (the handle typed as a pointer)"""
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


def jobs_allowed(asked, threads=2):
    """at most `asked` processes, fewer if the machine is busy: 70% of 32 threads less the others' load"""
    load = cpu_load()
    n = max(1, min(asked, int((70 - load) / (3.2 * threads))))
    print(f"  load {load:.0f}%: {n} processes", flush=True)
    return n


def done(log):
    return log.exists() and "peak memory" in log.read_text(errors="replace")


def run_one(args, log, env=None):
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        f.write("args: " + " ".join(str(a) for a in args[1:]) + "\n")
        f.flush()
        subprocess.run([str(a) for a in args], stdout=f, stderr=subprocess.STDOUT, creationflags=BELOW_NORMAL, env=env)
    return time.time() - t0


def pool(tasks, jobs):
    """tasks: (name, fn) pairs, run on at most `jobs` threads (each starts one 2-thread process)"""
    todo = queue.Queue()
    for t in tasks:
        todo.put(t)
    n = jobs_allowed(jobs)

    def worker():
        while True:
            try:
                name, fn = todo.get_nowait()
            except queue.Empty:
                return
            wall = fn()
            print(f"  {name}: {wall:.0f}s", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


# ---------------------------------------------------------------- check: default paths unchanged


def check(jobs):
    """the old (target-f05) and new (target-f12) binaries on the default paths: a solve of e2 at
    E17's rule with --reveal and --save-strategy, and topic 12's e10 strategy reloaded with --reveal"""
    d = OUT / "check"
    d.mkdir(parents=True, exist_ok=True)
    (DATA / "check").mkdir(parents=True, exist_ok=True)
    tasks = []
    for tag, exe in (("old", OLD_EXE), ("new", EXE)):
        def solve(tag=tag, exe=exe):
            log = d / f"e2-solve-{tag}.txt"
            if done(log):
                return 0.0
            args = [exe, "e2", "--full-width", "--iterations", "3000", "--eval-every", "10", "--eval-growth", "1.4", "--threads", "2"] + E17
            args += ["--reveal", d / f"e2-solve-{tag}-reveal.csv", "--save-strategy", DATA / "check" / f"e2-{tag}.strategy"]
            return run_one(args, log)

        def reload(tag=tag, exe=exe):
            log = d / f"e10-reload-{tag}.txt"
            if done(log):
                return 0.0
            args = [exe, "e10", "--full-width", "--iterations", "0", "--threads", "2", "--load-strategy", strategy_path("e10", "t12"),
                    "--reveal", DATA / "check" / f"e10-reload-{tag}-reveal.csv"]
            return run_one(args, log)

        tasks += [(f"e2 solve {tag}", solve), (f"e10 reload {tag}", reload)]
    pool(tasks, jobs)
    for name in ("e10-reload-{}-reveal.csv", "e10-reload-{}-reveal.infosets.csv"):
        a, b = (DATA / "check" / name.format(t) for t in ("old", "new"))
        same = strip_seconds(a) == strip_seconds(b)
        print(f"{name.format('*')}: {'identical' if same else 'DIFFERENT'} (seconds column aside)", flush=True)
    for name in ("e2-solve-{}-reveal.csv", "e2-solve-{}-reveal.infosets.csv"):
        a, b = (d / name.format(t) for t in ("old", "new"))
        same = strip_seconds(a) == strip_seconds(b)
        print(f"{name.format('*')}: {'identical' if same else 'DIFFERENT'} (seconds column aside)", flush=True)
    a, b = ((DATA / "check" / f"e2-{t}.strategy").read_bytes() for t in ("old", "new"))
    print(f"e2 saved strategies: {'identical' if a == b else 'DIFFERENT'}", flush=True)
    a, b = (solve_lines(d / f"e2-solve-{t}.txt") for t in ("old", "new"))
    print(f"e2 report lines (timings aside): {'identical' if a == b else 'DIFFERENT'} ({len(a)} lines)", flush=True)


def strip_seconds(path):
    lines = Path(path).read_text().splitlines()
    head = lines[0].split(",")
    if "seconds" not in head:
        return lines
    k = head.index("seconds")
    return [",".join(c for j, c in enumerate(ln.split(",")) if j != k) for ln in lines]


def solve_lines(log):
    """the report lines without their timing and memory columns"""
    out = []
    for ln in Path(log).read_text(errors="replace").splitlines():
        cols = [c.strip() for c in ln.split(",")]
        if len(cols) == 13 and cols[0].isdigit():
            out.append([cols[0], cols[1], cols[2], cols[5], cols[6], cols[7], cols[8], cols[12]])
    return out


# ---------------------------------------------------------------- solve: new near-equilibria


def solve(jobs, only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    (DATA / "strategies").mkdir(parents=True, exist_ok=True)
    tasks = []
    # the longest first
    order = sorted(((g, k) for g in GAMES for k in SOLVES if game_ok(g, k) and (only is None or k in only)), key=lambda gk: -(SOLVES[gk[1]][0] * (2 if gk[0] == "e8" else 1)))
    for game, label in order:
        work, rule = SOLVES[label]

        def fn(game=game, label=label, work=work, rule=rule):
            log = OUT / f"{game}-{label}-solve.txt"
            if done(log):
                return 0.0
            args = [EXE, game, "--full-width", "--iterations", str(work), "--eval-every", "10", "--eval-growth", "1.4", "--threads", "2"] + rule
            args += ["--save-strategy", strategy_path(game, label)]
            return run_one(args, log)

        tasks.append((f"{game} {label}", fn))
    pool(tasks, jobs)


# ---------------------------------------------------------------- reveal: the report at each strategy


def game_ok(game, label):
    return label not in SOLVE_GAMES or game in SOLVE_GAMES[label]


def reveal_task(game, label):
    def fn():
        log = OUT / f"{game}-{label}.txt"
        if done(log):
            return 0.0
        (DATA / "reveal").mkdir(parents=True, exist_ok=True)
        target = DATA / "reveal" / f"{game}-{label}-reveal.csv"
        args = [EXE, game, "--full-width", "--iterations", "0", "--threads", "2"]
        if label in MIXES:
            parts = MIXES[label][game]
            args += ["--load-strategy", strategy_path(game, parts[0][0])]
            args += ["--mix", ",".join(str(strategy_path(game, b)) for b, _ in parts[1:])]
            args += ["--mix-weights", ",".join(f"{w:g}" for _, w in parts)]
        else:
            args += ["--load-strategy", strategy_path(game, label)]
        args += ["--reveal", target]
        wall = run_one(args, log)
        if target.exists():
            shutil.copyfile(target, OUT / target.name)
        return wall
    return fn


def reveal(jobs, labels=None):
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for game in GAMES:  # e8 (the slower) first
        for label in labels or (base_labels(game) + list(MIXES)):
            if (game, label) in SKIP or not game_ok(game, label):
                continue
            if label not in MIXES and not strategy_path(game, label).exists():
                print(f"  {game} {label}: no strategy file yet", flush=True)
                continue
            tasks.append((f"{game} {label} reveal", reveal_task(game, label)))
    pool(tasks, jobs)


# ---------------------------------------------------------------- keys


def keys():
    """e10's dense ids and keys from a 2-thread build (E16's and topic 12's numbering), the
    unlabelled build (as E16's drift run) and the labelled one (as the reveal report)"""
    (DATA / "keys").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for kind in ("plain", "labelled"):
        path = DATA / "keys" / f"e10-{kind}.csv"
        log = OUT / f"e10-keys-{kind}.txt"
        if path.exists() and done(log):
            continue
        env["POKESIM_KEYS"] = str(path)
        args = [EXE, "e10", "--full-width", "--iterations", "0", "--threads", "2"]
        if kind == "labelled":
            # --reveal builds the labelled tree; a reload of topic 12's strategy gives it something to report on
            args += ["--load-strategy", strategy_path("e10", "t12"), "--reveal", DATA / "keys" / "e10-labelled-reveal.csv"]
        print(f"  keys {kind}: {run_one(args, log, env=env):.0f}s", flush=True)
    # E16's binary (target-e16, which made the drift records) against this one: a short run at
    # E16's settings with its drift check; the same infosets, ids and reaches mean the same numbering
    e16 = TABULAR / "target-e16" / "x86_64-pc-windows-msvc" / "release" / "pokesim-mccfr.exe"
    for tag, exe in (("e16", e16), ("f12", EXE)):
        out = DATA / "keys" / f"drift-{tag}.csv"
        log = OUT / f"e10-numbering-{tag}.txt"
        if done(log):
            continue
        env = dict(os.environ, POKESIM_DRIFT="20", POKESIM_DRIFT_OUT=str(out))
        env.pop("POKESIM_KEYS", None)
        args = [exe, "e10", "--full-width", "--iterations", "30", "--eval-every", "30", "--threads", "2", "--algorithm", "pdcfr+", "--predict-scale", "0.25"]
        print(f"  numbering {tag}: {run_one(args, log, env=env):.0f}s", flush=True)
    a, b = ((DATA / "keys" / f"drift-{t}.infosets.csv").read_text() for t in ("e16", "f12"))
    print(f"drift records of E16's binary and this one: {'identical' if a == b else 'DIFFERENT'} ({a.count(chr(10)) - 1} infosets)", flush=True)


# ---------------------------------------------------------------- export (follow-up 2)


def export(labels=None):
    """e10's tree in the lab's format once, and each strategy (and mixture, saved by pokesim-mccfr
    with --save-strategy) over its action slots, for analysis/f12_endgames.py's root decomposition"""
    d = DATA / "export"
    d.mkdir(parents=True, exist_ok=True)
    labels = labels or base_labels("e10")
    tree = d / "e10.tree"
    for label in labels:
        sigma = d / f"e10-{label}.sigma"
        if sigma.exists():
            continue
        src = strategy_path("e10", label)
        if label in MIXES:
            src = DATA / "strategies" / f"e10-{label}.strategy"
            if not src.exists():
                parts = MIXES[label]["e10"]
                args = [EXE, "e10", "--full-width", "--iterations", "0", "--threads", "2", "--load-strategy", strategy_path("e10", parts[0][0]),
                        "--mix", ",".join(str(strategy_path("e10", b)) for b, _ in parts[1:]),
                        "--mix-weights", ",".join(f"{w:g}" for _, w in parts), "--save-strategy", src]
                run_one(args, OUT / f"e10-{label}-save.txt")
        args = [EXPORT, "e10", tree, "--threads", "2", "--strategy", src, sigma]
        r = subprocess.run([str(a) for a in args], capture_output=True, text=True, creationflags=BELOW_NORMAL)
        print(r.stdout.strip(), r.stderr.strip()[-500:], flush=True)


def main():
    what = sys.argv[1]
    rest = sys.argv[2:]
    if what == "check":
        check(int(rest[0]) if rest else 4)
    elif what == "solve":
        solve(int(rest[0]) if rest else 4, rest[1].split(",") if len(rest) > 1 else None)
    elif what == "reveal":
        jobs = int(rest[0]) if rest else 4
        reveal(jobs, rest[1].split(",") if len(rest) > 1 else None)
    elif what == "keys":
        keys()
    elif what == "export":
        export(rest[0].split(",") if rest else None)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    lower_priority()
    main()
