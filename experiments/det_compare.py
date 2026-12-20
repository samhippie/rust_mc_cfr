"""Determinism fix: what the x87-precision fix (src/fp_mode.rs) changes, old binary against new

    OLD=path/to/lab-before NEW=path/to/lab-after python experiments/det_compare.py PART

The old binary is HEAD 8e0a1c6's lab (kept as target-alt2/lab-head-8e0a1c6.exe); the new one
is this working tree's. Small games and modest budgets only; below-normal priority.

Parts (results/det-*):

runs      UCF, full passes, 1,000 iterations (4 checkpoints per decade), on the mixed set's 39
          duels and 9 controls (no exp/powf in the tree walk), with each binary at --jobs 1,
          4 and 8: results/det-runs-{old,new}-J.csv
trees     each game's exported tree (`lab export` builds it as --jobs 4 does) from each
          binary, compared byte for byte: results/det-trees.csv
punish    `lab punish` (UCF, 1,000 iterations) on eight games from each binary, against the
          new binary's `lab run` at 1,000: results/det-punish-{old,new}.csv, det-punish-run.csv
features  `lab features` (--solve 500 --probe 200) on six games from each binary:
          results/det-features-{old,new}.csv
report    the tables for results/det-report.md
"""

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OLD = os.environ.get("OLD", str(ROOT / "target-alt2" / "lab-head-8e0a1c6.exe"))
NEW = os.environ.get("NEW", str(ROOT / "target-alt2" / "lab-new.exe"))
BELOW_NORMAL = 0x4000
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
STEPS = 1000

DUELS = [f"duel:seed={s}" for s in (2, 4, 9, 10, 11, 12, 14, 16, 19, 22, 24, 27, 31, 32, 34, 35, 38, 41, 42, 44,
                                       46, 49, 51, 53, 55, 56, 57, 62, 63, 64, 65, 67, 68, 69, 70)] + [
    "duel:seed=183+noise:0.3:63", "duel:seed=383+depth:5", "duel:seed=903+drop:0.5:854", "duel:seed=932+reveal:0.7"]
CONTROLS = ["kuhn", "leduc", "kuhn:6+skew:2:422", "kuhn+skew:0.5:662", "leduc+skew:2:883+drop:0.25:838",
            "leduc+noise:0.1:953+skew:2:122", "liars-dice:sides=3:dice=1-2:wild=1", "signal:seed=5", "matrix:seed=5"]
GAMES = DUELS + CONTROLS
PUNISH_GAMES = ["duel:seed=56", "duel:seed=64", "duel:seed=35", "duel:seed=12", "leduc", "kuhn:6+skew:2:422",
                "leduc+skew:2:883+drop:0.25:838", "signal:seed=5"]
FEATURE_GAMES = ["duel:seed=56", "duel:seed=64", "duel:seed=12", "kuhn:6+skew:2:422", "leduc", "signal:seed=5"]


def lower_priority():
    """Below-normal priority for this process (copied from experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def lab(binary, *args, out=None):
    flags = BELOW_NORMAL if os.name == "nt" else 0
    r = subprocess.run([binary, *args], cwd=ROOT, creationflags=flags, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{binary} {' '.join(args)}: {r.stderr[:500]}")
    return r.stdout


def runs():
    for name, binary in (("old", OLD), ("new", NEW)):
        for jobs in (1, 4, 8):
            out = RESULTS / f"det-runs-{name}-{jobs}.csv"
            print(f"runs {name} --jobs {jobs}", flush=True)
            lab(binary, "run", "--jobs", str(jobs), "--games", ",".join(GAMES), "--algos", UCF, "--est", "full",
                "--steps", str(STEPS), "--points", "4", "--out", str(out))


def trees():
    scratch = RESULTS / "det-trees-scratch"
    scratch.mkdir(exist_ok=True)
    rows = ["game,nodes,same_tree_old_export_vs_new"]
    for g in GAMES:
        files = {}
        for name, binary in (("old", OLD), ("new", NEW)):
            path = scratch / f"{name}.tree"
            text = lab(binary, "export", g, str(path))
            files[name] = path.read_bytes()
        nodes = text.split(":")[-1].split("nodes")[0].strip() if "nodes" in text else ""
        rows.append(f"{g},{nodes},{files['old'] == files['new']}")
    for p in scratch.iterdir():
        p.unlink()
    scratch.rmdir()
    (RESULTS / "det-trees.csv").write_text("\n".join(rows) + "\n")


def punish():
    for name, binary in (("old", OLD), ("new", NEW)):
        out = RESULTS / f"det-punish-{name}.csv"
        if out.exists():
            out.unlink()
        for g in PUNISH_GAMES:
            print(f"punish {name} {g}", flush=True)
            lab(binary, "punish", "--games", g, "--algos", UCF, "--steps", str(STEPS), "--jobs", "4", "--out", str(out))
    out = RESULTS / "det-punish-run.csv"
    if out.exists():
        out.unlink()
    lab(NEW, "run", "--jobs", "4", "--games", ",".join(PUNISH_GAMES), "--algos", UCF, "--est", "full",
        "--steps", str(STEPS), "--first", str(STEPS), "--out", str(out))


def features():
    for name, binary in (("old", OLD), ("new", NEW)):
        out = RESULTS / f"det-features-{name}.csv"
        if out.exists():
            out.unlink()
        print(f"features {name}", flush=True)
        lab(binary, "features", *FEATURE_GAMES, "--solve", "500", "--probe", "200", "--jobs", "3", "--out", str(out))


def csv(name):
    """results/NAME, or its gzipped copy (the big ones are kept gzipped)"""
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def report():
    import pandas as pd

    def final(name, jobs):
        d = pd.read_csv(csv(f"det-runs-{name}-{jobs}.csv"))
        d = d.groupby("game").last()
        return d.nash_conv.clip(lower=1e-15).map(math.log10)

    t = pd.DataFrame({f"{n}{j}": final(n, j) for n in ("old", "new") for j in (1, 4, 8)}).loc[GAMES]
    # every checkpoint, bit for bit
    def curves(name, jobs):
        d = pd.read_csv(csv(f"det-runs-{name}-{jobs}.csv"), dtype={"nash_conv": str, "nash_conv_last": str})
        return {g: list(zip(x.steps, x.nash_conv, x.nash_conv_last)) for g, x in d.groupby("game")}
    c = {(n, j): curves(n, j) for n in ("old", "new") for j in (1, 4, 8)}
    same = lambda a, b, g: c[a][g] == c[b][g]
    print("new binary: --jobs 1, 4, 8 give the same curves on every game:",
          all(same(("new", 1), ("new", j), g) for j in (4, 8) for g in GAMES))
    print("new binary = old --jobs 1 on every game:", all(same(("new", 1), ("old", 1), g) for g in GAMES))
    for j in (4, 8):
        changed = [g for g in GAMES if not same(("old", j), ("new", j), g)]
        print(f"old --jobs {j} curves that change: {len(changed)} of {len(GAMES)}"
              f" (duels {sum(g in DUELS for g in changed)} of {len(DUELS)}, controls {sum(g in CONTROLS for g in changed)})")
        d = (t[f"new{j}"] - t[f"old{j}"]).loc[changed].abs()
        if len(d):
            print(f"  |change| in log10 NashConv at {STEPS}: median {d.median():.3g}, mean {d.mean():.3g}, max {d.max():.3g}"
                  f" ({d.idxmax()}); above 0.01: {(d > 0.01).sum()}, above 0.1: {(d > 0.1).sum()}")
    print()
    print("| game | old 1 | old 4 | old 8 | new (any --jobs) |")
    print("|---|---|---|---|---|")
    for g in GAMES:
        r = t.loc[g]
        mark = lambda j: f"{r[f'old{j}']:.4f}" + ("" if same(("old", j), ("new", 1), g) else " *")
        print(f"| {g} | {mark(1)} | {mark(4)} | {mark(8)} | {r['new1']:.4f} |")
    print("(* = curve differs from the new binary's somewhere)")
    if (RESULTS / "det-trees.csv").exists():
        tr = pd.read_csv(RESULTS / "det-trees.csv")
        diff = tr[~tr.same_tree_old_export_vs_new]
        print(f"\nexported trees (old export = an old --jobs 4 build) that change: {len(diff)} of {len(tr)}: "
              f"{', '.join(diff.game)}")
    if csv("det-punish-old.csv").exists():
        print("\n| game | run (new) answer, last | punish old | punish new | rows' punish, old vs new: max rel. diff |")
        print("|---|---|---|---|---|")
        run = pd.read_csv(RESULTS / "det-punish-run.csv", dtype={"nash_conv": str, "nash_conv_last": str})
        run = run.groupby("game").last()
        po = pd.read_csv(csv("det-punish-old.csv"), dtype={"nash_conv_answer": str, "nash_conv_last": str})
        pn = pd.read_csv(csv("det-punish-new.csv"), dtype={"nash_conv_answer": str, "nash_conv_last": str})
        for g in PUNISH_GAMES:
            o, n = po[po.game == g], pn[pn.game == g]
            rel = ((o.punish.values - n.punish.values) / n.punish.abs().clip(lower=1e-300).values) if len(o) == len(n) else None
            relt = "rows differ in number" if rel is None else f"{pd.Series(rel).abs().max():.3g}"
            ok = (n.nash_conv_answer.iloc[0], n.nash_conv_last.iloc[0]) == (run.loc[g].nash_conv, run.loc[g].nash_conv_last)
            print(f"| {g} | {float(run.loc[g].nash_conv):.6e}, {float(run.loc[g].nash_conv_last):.6e} | "
                  f"{float(o.nash_conv_answer.iloc[0]):.6e}, {float(o.nash_conv_last.iloc[0]):.6e} | "
                  f"{float(n.nash_conv_answer.iloc[0]):.6e}, {float(n.nash_conv_last.iloc[0]):.6e}{' (= run)' if ok else ' (!= run)'} | {relt} |")
    if (RESULTS / "det-features-old.csv").exists():
        fo = pd.read_csv(RESULTS / "det-features-old.csv").set_index("game")
        fn = pd.read_csv(RESULTS / "det-features-new.csv").set_index("game")
        print("\nfeatures that change (old vs new), per game:")
        for g in FEATURE_GAMES:
            cols = [k for k in fo.columns if str(fo.loc[g, k]) != str(fn.loc[g, k])]
            print(f"  {g}: {len(cols)} of {len(fo.columns)}" + (f" ({', '.join(cols[:8])}{'...' if len(cols) > 8 else ''})" if cols else ""))


if __name__ == "__main__":
    lower_priority()
    for part in sys.argv[1:] or ["runs", "trees", "punish", "features", "report"]:
        {"runs": runs, "trees": trees, "punish": punish, "features": features, "report": report}[part]()
