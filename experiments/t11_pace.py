"""Topic 11, P3: per-infoset punishability as the pace's signal (`/pacepun:C`) against UCF

    python experiments/t11_pace.py PART [PART ...]

Everything here was fixed before any run.

UCF is the recommended rule, `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/
restart-avg:0.5:1.5/extrapolate:10:10/sparse`. The swapped rule adds `/pacepun:C`: the pace
reads g = C v / S in place of the fitted gain k / S, where v is the infoset's punishability
(topic 02: the least loss rate of its player's guarantee per unit L-infinity sequence move
toward an action, over the payoff range) times the payoff range. Everything else (LO 0.1,
RATE 0.5, the cap 100 with FREE 0.001, undo, the gain's guess scale) stays as in UCF.

C. Topic 02 measured gainp's running k at the same infosets (results/t02-crawl.csv, rule
`pdcfr+/gainp:10:0.6`, iterations 999-1,400) next to the exact punishability at the interior
equilibrium (results/t02-infosets.csv, star_int). On half A's 69 LP games the median of
k / (punishability x range) is 0.885 (3,061 infosets with both above 0): the static signal
and the fitted one have the same level at C near 1, as the units say they should. The
screen runs C = 0.0885, 0.885 and 8.85 on half A and keeps the best by geometric mean.

The signal's values (results/t11-signals-*.tsv, `lab run --pace-signal`):
- exact: the 136 LP games, topic 02's exact punishability at star_int. An infoset all of
  whose directions are free (punishability undefined, the flattest kind) gets 1e-9 (the
  free threshold) x range. Infosets the equilibrium's own play doesn't reach, and
  one-action infosets, get no value, and the swapped pace leaves them alone.
- cheap: from `lab punish` (topic 02's one-pass version, eps 1e-4, in Rust): UCF run to
  4 x 5,000 = 20,000 iterations on half B's 96 games, and to each fresh game's budget, then
  one best-response pass per direction at the better of UCF's answer and its last iterate.
  This is the stand-in for sigma* where there is no LP. All-free infosets as above.
  The goofspiel fresh games (2.7 million nodes, 166,000 infosets) are measured only at
  infosets whose own reach is above 1e-3; the others have no value.

Parts:
  calib     the C calibration above (prints it)
  signals   writes results/t11-signals-exact.tsv
  ucf       UCF at 5,000 on half A's LP games and on half B (scores to compare with)
  screen    the swapped rule at 5,000, C in CS, exact signals, half A's 69 LP games
  punish    `lab punish` on half B (20,000) and the fresh six (their budgets): the cheap
            signals, and UCF's score on the fresh six (the same run)
  cheap     writes results/t11-signals-cheap.tsv from the punish output
  halfb     the swapped rule with the chosen C at 5,000 on half B: exact signals on its 67 LP
            games, cheap signals on all 96
  fresh     the swapped rule with the chosen C on the fresh six, cheap signals
  fresh-ucf UCF on the fresh six with the same `lab run --jobs 1` settings (the reference)

Added after half A's screen (which showed the all-free infosets, set to the flattest value,
behind the swapped rule's worst runs): a second variant, "nofree", whose signal files leave
all-free infosets without a value (the pace leaves them alone). screen2 runs C = 88.5 with
the original signals and C in CS + [88.5] with nofree, on half A's LP games. The later parts
take the variant and C explicitly: halfb:VARIANT:C and fresh:VARIANT:C, VARIANT one of
free (the predeclared signals) or nofree.

Each `lab run` / `lab punish` is its own process with --jobs 1 (topic 16 found --jobs moves a
few sensitive games), at most JOBS (8) at a time, fewer when the machine is busy, at below
normal priority. Outputs: results/t11-*.csv, per-run parts in results/t11-*-parts/.
"""

import ctypes
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402  (analysis/e10.py: E9's half split)

LAB = str(ROOT / "target-alt2" / "release" / "lab")
BELOW_NORMAL = 0x4000
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
CS = [0.0885, 0.885, 8.85]
FREE = 1e-9
STEPS = 5000
PUNISH_STEPS = 20_000
# topic 16's FRESH_SUBSET (chosen there before any run, by UCF's time in E19), at its budgets
FRESH = {
    "duel:seed=201:stages=4": 50_000,
    "leduc:ranks=11+skew:1": 20_000,
    "leduc:ranks=11": 20_000,
    "goofspiel:6:info=winners": 5000,
    "goofspiel:6:info=winners:payoff=points": 5000,
    "leduc:ranks=6:suits=4": 20_000,
}
FRESH_REACH = {"goofspiel:6:info=winners": 1e-3, "goofspiel:6:info=winners:payoff=points": 1e-3}


def swapped(c):
    return UCF.replace("/restart-avg", f"/pacepun:{c:g}/restart-avg")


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


def jobs():
    """at most 8, fewer if the machine is busy (75% cap on 32 threads, about 3% a job)"""
    load = cpu_load()
    n = max(1, min(int(os.environ.get("JOBS", "8")), int((70 - load) / 3.2)))
    print(f"  load {load:.0f}%: {n} jobs", flush=True)
    return n


def mixed():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    return sorted(t[~t.degenerate.astype(bool)].game.unique())


def halves():
    return e10.halves(mixed())


def lp_games():
    return set(pd.read_csv(RESULTS / "sharpness.csv").game)


def sizes():
    return pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game").nodes.to_dict()


# ---------------------------------------------------------------- calibration and signals


def calib():
    crawl = pd.read_csv(RESULTS / "t02-crawl.csv.gz")
    k = crawl[crawl.rule == "pdcfr+/gainp:10:0.6"][["game", "player", "infoset", "k"]]
    inf = pd.read_csv(RESULTS / "t02-infosets.csv.gz")
    inf = inf[inf.profile == "star_int"][["game", "player", "infoset", "punish"]]
    rng = pd.read_csv(RESULTS / "t02-games.csv.gz")[["game", "range"]]
    m = k.merge(inf, on=["game", "player", "infoset"]).merge(rng, on="game")
    m = m[(m.k > 0) & (m.punish > 0)]
    m["ratio"] = m.k / (m.punish * m.range)
    a, b = halves()
    for name, s in (("A", a), ("B", b)):
        d = m[m.game.isin(s)]
        print(f"half {name}: {len(d)} infosets in {d.game.nunique()} games, median k / (punish x range) {d.ratio.median():.4f}")


def write_signals(rows, name):
    """rows: (game, infoset, punishability or NaN for all-free, range); writes the
    predeclared file (all-free at FREE) and the nofree one (all-free left out)"""
    for suffix, keep_free in (("", True), ("-nofree", False)):
        out = RESULTS / f"{name}{suffix}.tsv"
        n = 0
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write("game\tinfoset\tvalue\n")
            for g, i, p, r in rows:
                if not np.isfinite(p):
                    if not keep_free:
                        continue
                    p = FREE
                f.write(f"{g}\t{i}\t{p * r:.17g}\n")
                n += 1
        print(f"wrote {out}: {n} infosets")


def signals_exact():
    inf = pd.read_csv(RESULTS / "t02-infosets.csv.gz")
    inf = inf[inf.profile == "star_int"]
    rng = pd.read_csv(RESULTS / "t02-games.csv.gz").set_index("game")["range"]
    rows = [(r.game, int(r.infoset), r.punish, rng[r.game]) for r in inf.itertuples() if r.actions >= 2]
    write_signals(rows, "t11-signals-exact")


def signals_cheap():
    p = pd.read_csv(RESULTS / "t11-punish.csv")
    rows = [(r.game, int(r.infoset), r.punish, r.range) for r in p[p.actions >= 2].itertuples()]
    write_signals(rows, "t11-signals-cheap")


# ---------------------------------------------------------------- runs


def queued(tasks, name):
    """tasks: [(args after the lab binary, tag)]; each its own process; merged into
    results/{name}.csv"""
    parts = RESULTS / f"{name}-parts"
    parts.mkdir(exist_ok=True)
    todo = queue.Queue()
    for i, t in enumerate(tasks):
        todo.put((i, t))

    def worker():
        while True:
            try:
                i, (args, tag) = todo.get_nowait()
            except queue.Empty:
                return
            out = parts / f"{i}.csv"
            if not out.exists():
                tmp = parts / f"{i}.tmp.csv"
                tmp.unlink(missing_ok=True)
                subprocess.run([LAB, *args, "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                               creationflags=BELOW_NORMAL)
                tmp.rename(out)
            print(f"  {name} {i}: {tag} done", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(jobs())]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # each row gets the signal file its run read (empty without one)
    lines = []
    for i, (args, _) in enumerate(tasks):
        path = parts / f"{i}.csv"
        if path.exists():
            text = path.read_text().splitlines()
            signal = Path(args[args.index("--pace-signal") + 1]).stem if "--pace-signal" in args else ""
            if not lines:
                lines.append(text[0] + ",signal")
            lines += [t + "," + signal for t in text[1:]]
    (RESULTS / f"{name}.csv").write_text("\n".join(lines) + "\n")
    print(f"wrote results/{name}.csv", flush=True)


def run_args(game, rule, steps, signal=None):
    args = ["run", "--jobs", "1", "--games", game, "--algos", rule, "--est", "full", "--steps", str(steps), "--points", "4"]
    if signal:
        args += ["--pace-signal", str(RESULTS / signal)]
    return args


def by_size(games):
    s = sizes()
    return sorted(games, key=lambda g: -s.get(g, 1e9))


def variant_file(kind, variant):
    return f"t11-signals-{kind}" + ("" if variant == "free" else "-nofree") + ".tsv"


def main():
    lower_priority()
    a, b = halves()
    lp = lp_games()
    for part in sys.argv[1:]:
        if part == "calib":
            calib()
        elif part == "signals":
            signals_exact()
        elif part == "ucf":
            games = by_size([g for g in a if g in lp] + list(b))
            queued([(run_args(g, UCF, STEPS), g) for g in games], "t11-ucf")
        elif part == "screen":
            games = by_size([g for g in a if g in lp])
            queued([(run_args(g, swapped(c), STEPS, "t11-signals-exact.tsv"), f"{g} C {c}") for c in CS for g in games],
                   "t11-screen")
        elif part == "screen2":
            games = by_size([g for g in a if g in lp])
            tasks = [(run_args(g, swapped(88.5), STEPS, "t11-signals-exact.tsv"), f"{g} C 88.5") for g in games]
            tasks += [(run_args(g, swapped(c), STEPS, "t11-signals-exact-nofree.tsv"), f"{g} nofree C {c}")
                      for c in CS + [88.5] for g in games]
            queued(tasks, "t11-screen2")
        elif part == "punish":
            tasks = []
            for g, steps in sorted(FRESH.items(), key=lambda x: -x[1] * sizes().get(x[0], 1e6)):
                tasks.append((["punish", "--games", g, "--algos", UCF, "--steps", str(steps), "--jobs", "4",
                               "--reach", str(FRESH_REACH.get(g, 1e-9))], g))
            for g in by_size(b):
                tasks.append((["punish", "--games", g, "--algos", UCF, "--steps", str(PUNISH_STEPS), "--jobs", "1"], g))
            queued(tasks, "t11-punish")
        elif part == "cheap":
            signals_cheap()
        elif part.startswith("halfb:"):
            _, variant, c = part.split(":")
            c = float(c)
            tasks = [(run_args(g, swapped(c), STEPS, variant_file("exact", variant)), f"{g} exact")
                     for g in by_size([g for g in b if g in lp])]
            tasks += [(run_args(g, swapped(c), STEPS, variant_file("cheap", variant)), f"{g} cheap") for g in by_size(b)]
            queued(tasks, f"t11-halfb-{variant}-{c:g}")
        elif part.startswith("fresh:"):
            _, variant, c = part.split(":")
            c = float(c)
            tasks = [(run_args(g, swapped(c), steps, variant_file("cheap", variant)), g)
                     for g, steps in sorted(FRESH.items(), key=lambda x: -x[1] * sizes().get(x[0], 1e6))]
            queued(tasks, f"t11-fresh-{variant}-{c:g}")
        elif part == "fresh-ucf":
            # UCF itself on the fresh six with the same `lab run --jobs 1` settings
            tasks = [(run_args(g, UCF, steps), g) for g, steps in sorted(FRESH.items(), key=lambda x: -x[1] * sizes().get(x[0], 1e6))]
            queued(tasks, "t11-fresh-ucf")
        else:
            raise SystemExit(f"unknown part {part}")


if __name__ == "__main__":
    main()
