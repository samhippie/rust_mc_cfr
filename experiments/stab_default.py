"""Precise NashConv scoring as the default (results/stab-report.md, "Default switched"): the
working tree's lab (copied to target-alt3/lab-new.exe) against af0b492's, the last commit
whose default was plain (target-alt3/lab-af0b492.exe, built from the unchanged tree first).

    python experiments/stab_default.py compare
        On stab_compare's set (12 games x UCF, PDCFR+ and CFR+, 1,000 full iterations, 4
        checkpoints a decade):
        1. the new lab with --nc plain against af0b492's: every column but seconds and nc_mode
           identical, run_id included?
        2. the new lab's default (precise) against its --nc plain: steps, touches and value
           identical, and only nash_conv and nash_conv_last differing? The largest difference
           over the game's payoff range.
    python experiments/stab_default.py stop
        Where --stop X would end each of those runs under either scoring, predicted from
        compare's full curves (a stopped curve is a prefix of the full one) for X from 1e-15
        to 1e-11, then checked by running --stop at 1e-12 (topic 15's threshold) and at the
        X where the most runs' stops move.
    python experiments/stab_default.py overhead [REPS]
        Wall time of the precise default against --nc plain, UCF with full passes at the
        default checkpoint density, on leduc, goofspiel:5:order=fixed and
        goofspiel:6:order=fixed; the two scorings side by side, REPS (2) times.
    python experiments/stab_default.py summary
        overhead's table again, from its file.

One process per game, --jobs 1, below-normal priority, at most 2 at a time. Writes
results/stab-default-{old,plain,precise,stop,overhead}.csv."""
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import BELOW_NORMAL, RESULTS, ROOT, UCF, lower_priority  # noqa: E402
from stab_compare import GAMES12  # noqa: E402

OLD = ROOT / "target-alt3" / "lab-af0b492.exe"
NEW = ROOT / "target-alt3" / "lab-new.exe"
PARTS = Path(tempfile.mkdtemp(prefix="stab-default-"))  # part files, removed at the end
ALGOS = f"{UCF},pdcfr+,plus"
FULL = ["--est", "full", "--steps", "1000", "--points", "4"]
OVERHEAD = [("leduc", 100_000), ("goofspiel:5:order=fixed", 10_000), ("goofspiel:6:order=fixed", 1_000)]


def lab(exe, *args):
    start = time.perf_counter()
    r = subprocess.run([str(exe), *map(str, args)], cwd=ROOT, creationflags=BELOW_NORMAL, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} {args}: {r.stderr[-800:]}")
    return r.stdout, time.perf_counter() - start


def one(task):
    name, exe, game, extra = task
    out = PARTS / f"{name}-{GAMES12.index(game)}.csv"
    out.unlink(missing_ok=True)
    lab(exe, "run", "--jobs", 1, "--games", game, "--algos", ALGOS, *FULL, *extra, "--out", out)
    return name, pd.read_csv(out)


def compare():
    tasks = [(name, exe, g, extra) for g in GAMES12
             for name, exe, extra in [("old", OLD, []), ("plain", NEW, ["--nc", "plain"]), ("precise", NEW, [])]]
    frames = {"old": [], "plain": [], "precise": []}
    with ThreadPoolExecutor(2) as pool:
        for name, d in pool.map(one, tasks):
            frames[name].append(d)
    d = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    for k, v in d.items():
        v.to_csv(RESULTS / f"stab-default-{k}.csv", index=False)
    old, plain, precise = d["old"], d["plain"], d["precise"]
    key = ["run_id", "steps"]
    print(f"columns: old {list(old.columns)}\n         new {list(plain.columns)}")
    print(f"nc_mode: plain {sorted(plain.nc_mode.unique())}, default {sorted(precise.nc_mode.unique())}")
    a = old.drop(columns="seconds").sort_values(key).reset_index(drop=True)
    b = plain.drop(columns=["seconds", "nc_mode"]).sort_values(key).reset_index(drop=True)
    print(f"1. new --nc plain vs af0b492: {len(a)} and {len(b)} rows; identical (all but seconds and nc_mode, run_id included): "
          f"{list(a.columns) == list(b.columns) and a.equals(b)}")
    # 2: the default against plain, matched by game, rule and checkpoint order (run_ids differ)
    info, _ = lab(NEW, "info", *GAMES12)
    rng = pd.read_csv(StringIO(info), skipinitialspace=True).set_index("game")
    rng = (rng.payoff_max - rng.payoff_min).rename("range")
    for x in (plain, precise):
        x["seq"] = x.groupby(["game", "rule"]).cumcount()
    j = plain.merge(precise, on=["game", "rule", "seq"], suffixes=("", "_p")).join(rng, on="game")
    assert len(j) == len(plain) == len(precise)
    ids = bool((j.run_id != j.run_id_p).all())
    same = {c: bool((j[c] == j[c + "_p"]).all()) for c in ("steps", "touches", "value", "engine", "estimator", "batch", "seed")}
    print(f"2. default (precise) vs --nc plain: {len(j)} rows; run_ids all differ: {ids}; identical: {same}")
    for col in ("nash_conv", "nash_conv_last"):
        diff = (j[col] - j[col + "_p"]).abs()
        rel = diff / j.range
        worst = j.loc[rel.idxmax()]
        print(f"   {col}: {int((diff > 0).sum())} of {len(j)} differ; largest |diff| {diff.max():.3g}; largest |diff| / range "
              f"{rel.max():.3g} ({worst.game} {worst.rule[:20]} at {worst.steps}); plain negative {int((j[col] < 0).sum())}, "
              f"precise negative {int((j[col + '_p'] < 0).sum())}")
    # where the answer (average or restart point) or a --stop could have gone the other way
    s, sp = np.minimum(j.nash_conv, j.nash_conv_last), np.minimum(j.nash_conv_p, j.nash_conv_last_p)
    moved = (np.log10(s.clip(lower=1e-15)) - np.log10(sp.clip(lower=1e-15))).abs()
    print(f"   nc < nc_last flips between the scorings: {int(((j.nash_conv < j.nash_conv_last) != (j.nash_conv_p < j.nash_conv_last_p)).sum())}; "
          f"score log10(max(min(nc, nc_last), 1e-15)) changes at all: {int((moved > 0).sum())}, by more than 0.01: "
          f"{int((moved > 0.01).sum())}, by more than 0.1: {int((moved > 0.1).sum())} (largest {moved.max():.3g})")


def first_below(d, x):
    """Per run (game, rule): the first checkpoint where min(nc, nc_last) < x, else the last"""
    m = np.minimum(d.nash_conv, d.nash_conv_last)
    out = {}
    for (g, r), y in d.assign(m=m).groupby(["game", "rule"]):
        below = y[y.m < x]
        out[(g, r)] = int(below.steps.iloc[0]) if len(below) else int(y.steps.max())
    return pd.Series(out)


def stop():
    plain, precise = (pd.read_csv(RESULTS / f"stab-default-{k}.csv") for k in ("plain", "precise"))
    grid = sorted(set(np.round(np.logspace(-15, -11, 41), 20)) | {1e-12})
    moved = {x: int((first_below(plain, x) != first_below(precise, x)).sum()) for x in grid}
    print(f"predicted runs (of 36) whose --stop X checkpoint moves, plain vs precise, X on a grid of {len(grid)} from 1e-15 to 1e-11: "
          + (", ".join(f"{x:.3g}: {n}" for x, n in moved.items() if n) or "none"))
    # thresholds placed on purpose between a checkpoint's plain and precise min(nc, nc_last)
    m, mp = (np.minimum(d.nash_conv, d.nash_conv_last) for d in (plain, precise))
    between = sorted(set(((m + mp) / 2)[m != mp]))
    hits = {x: int((first_below(plain, x) != first_below(precise, x)).sum()) for x in between}
    moving = [x for x in between if hits[x]]
    print(f"thresholds between a checkpoint's two scores: {len(between)}; ones that move some run's stop: {len(moving)}"
          + (f" (from {min(moving):.3g} to {max(moving):.3g})" if moving else ""))
    worst = max(grid, key=lambda x: (moved[x], x == 1e-12))
    low = [x for x in moving if x < 1e-11]  # the band where scores are near the floor
    checks = [1e-12] + ([worst] if worst != 1e-12 else []) + ([max(low, key=lambda x: (hits[x], x))] if low else [])
    rows = []

    def one_stop(task):
        x, mode, game = task
        out = PARTS / f"stop-{x:g}-{mode}-{GAMES12.index(game)}.csv"
        out.unlink(missing_ok=True)
        lab(NEW, "run", "--jobs", 1, "--games", game, "--algos", ALGOS, *FULL, "--stop", f"{x:.17g}", "--nc", mode, "--out", out)
        d = pd.read_csv(out)
        return [dict(stop=x, mode=mode, game=g, rule=r, last=int(y.steps.max())) for (g, r), y in d.groupby(["game", "rule"])]

    with ThreadPoolExecutor(2) as pool:
        for r in pool.map(one_stop, [(x, m, g) for x in checks for m in ("plain", "precise") for g in GAMES12]):
            rows += r
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "stab-default-stop.csv", index=False)
    for x in checks:
        y = d[d.stop == x].pivot_table(index=["game", "rule"], columns="mode", values="last")
        diff = y[y.plain != y.precise]
        agree = all(y.plain == first_below(plain, x).reindex(y.index)) and all(y.precise == first_below(precise, x).reindex(y.index))
        print(f"--stop {x:.3g}: {len(diff)} of {len(y)} runs stop elsewhere under precise scoring; matches the prediction: {agree}")
        for (g, r), z in diff.iterrows():
            print(f"    {g} {r[:24]}: plain stops at {int(z.plain)}, precise at {int(z.precise)}")


def overhead(reps):
    rows = []

    def timed(task):
        game, steps, mode, rep = task
        out = PARTS / f"overhead-{mode}-{rep}-{game.replace(':', '_')}.csv"
        out.unlink(missing_ok=True)
        extra = ["--nc", "plain"] if mode == "plain" else []
        stdout, wall = lab(NEW, "run", "--jobs", 1, "--games", game, "--algos", UCF, "--est", "full", "--steps", steps, *extra, "--out", out)
        runs = float(stdout.strip().splitlines()[-1].split(" runs in ")[1].split()[0])
        d = pd.read_csv(out)
        return dict(game=game, steps=steps, mode=mode, rep=rep, wall=wall, runs_seconds=runs, solving=d.seconds.max(),
                    checkpoints=len(d), nc_mode=d.nc_mode.iloc[0])

    for game, steps in OVERHEAD:
        for rep in range(reps):
            # the two scorings side by side, so they share the machine's load
            order = ["plain", "precise"] if rep % 2 == 0 else ["precise", "plain"]
            with ThreadPoolExecutor(2) as pool:
                for r in pool.map(timed, [(game, steps, m, rep) for m in order]):
                    rows.append(r)
                    print(f"  {r['game']} {r['mode']} rep {rep}: wall {r['wall']:.1f} s, runs {r['runs_seconds']:.1f} s, "
                          f"solving {r['solving']:.1f} s, {r['checkpoints']} checkpoints", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "stab-default-overhead.csv", index=False)
    summary(d)


def summary(d):
    m = d.groupby(["game", "mode"])[["wall", "runs_seconds", "solving"]].mean().unstack("mode")
    for game in dict.fromkeys(d.game):
        w, r, s = (m.loc[game, (c, "plain")] for c in ("wall", "runs_seconds", "solving"))
        wp, rp, sp = (m.loc[game, (c, "precise")] for c in ("wall", "runs_seconds", "solving"))
        # wall less solving: the tree's build, which both share, and the evaluations; their
        # difference is precise scoring's cost without the solving time's noise
        e, ep = w - s, wp - sp
        print(f"{game}: wall {w:.1f} -> {wp:.1f} s ({100 * (wp / w - 1):+.1f}%); runs {r:.1f} -> {rp:.1f} s ({100 * (rp / r - 1):+.1f}%); "
              f"wall less solving {e:.2f} -> {ep:.2f} s: precise scoring costs {ep - e:+.2f} s = {100 * (ep - e) / w:+.2f}% of the plain wall time")


if __name__ == "__main__":
    lower_priority()
    try:
        if sys.argv[1:2] == ["compare"]:
            compare()
        elif sys.argv[1:2] == ["stop"]:
            stop()
        elif sys.argv[1:2] == ["overhead"]:
            overhead(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
        elif sys.argv[1:2] == ["summary"]:
            summary(pd.read_csv(RESULTS / "stab-default-overhead.csv"))
        else:
            print(__doc__)
    finally:
        shutil.rmtree(PARTS, ignore_errors=True)
