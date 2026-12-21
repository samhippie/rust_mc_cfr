"""Topic 09 follow-up 3: sharpness of the game restricted to the run's settled support

    python experiments/f09_restricted.py ends     R/sparse's last iterate at the end of t09's p1 runs
    python experiments/f09_restricted.py duels    pdcfr+'s settled iterate on topic 03's 7 drift duels
    python experiments/f09_restricted.py lp       restricted sharpness on those supports

ends: `lab cycle --algos R/sparse --steps 49999 --window 1` (the pinned binary of
experiments/f09_runs.py) on the stalled LP-solvable games that are also among the 136 LP games
(analysis/sharpness.py's, at most 400 sequences a player): the iterate after 50,000 iterations, the
same trajectory as `lab run`'s (cycle counts iterations, run counts iterations plus checks, so the
cycle's end is a little past the run's; the support at 1e-6 has settled long before on these runs,
see t_last in results/f09-restricted.csv). Records go to F:/claude-hdd-scratch/rust_mc_cfr-lab/f09/end.

duels: topic 03's 7 duels whose `pdcfr+` support settled without converging in 1M iterations
(results/f03-drift-lp.csv): `lab cycle --algos pdcfr+ --steps T --window 1` with T = max(50,000,
3 x T_settle), past each one's T_settle (results/t03-runs.csv, the 1e-6 support).

lp: the settled support is every sequence whose realisation probability (own reach x sigma) is
above 1e-6 in that iterate, for both players. Restricted sharpness is topic 02's face sharpness
(experiments/t02_sharpness.py face_sharpness: the player's own sequences outside the support held
at 0, the opponent's constraints for sequences outside it dropped, then analysis/sharpness.py's
measurement unchanged) on this support in place of the interior equilibrium's. The restricted
value's gap to the game's value says whether the support holds an equilibrium. "Fully mixed":
the support is every sequence of both players. Writes results/f09-restricted.csv.
"""

import importlib.util
import os
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
_spec = importlib.util.spec_from_file_location("f09_runs", ROOT / "experiments" / "f09_runs.py")
f09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f09)
BIN = f09.BIN
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f09")
BELOW_NORMAL = 0x00004000
LEVEL = 1e-6


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def t02():
    spec = importlib.util.spec_from_file_location("t02_experiment", ROOT / "experiments" / "t02_sharpness.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.LAB = BIN
    m.equilibria.LAB = BIN
    return m


def games():
    lp = set(pd.read_csv(RESULTS / "sharpness.csv").game)
    return [g for g in f09.stalled_58() if g in lp]


def cycle(game, rule, steps, out):
    if out.exists():
        return
    log = out.with_name(out.stem + "-log.txt")
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run([BIN, "cycle", "--games", game, "--algos", rule, "--steps", str(steps), "--window", "1", "--jobs", "1",
                        "--out", str(out)], check=True, stdout=f, cwd=ROOT, creationflags=BELOW_NORMAL)


def _cycle(args):
    t0 = time.time()
    cycle(*args)
    return args[0], time.time() - t0


def duel_steps():
    t3 = pd.read_csv(RESULTS / "t03-runs.csv.gz" if (RESULTS / "t03-runs.csv.gz").exists() else RESULTS / "t03-runs.csv")
    t3 = t3[t3.rule == "pdcfr+"].set_index("game")
    duels = list(pd.read_csv(RESULTS / "f03-drift-lp.csv").game)
    return {g: int(max(50_000, 3 * t3.at[g, "t_settle_1e6"])) for g in duels}


def support_of(path, game_obj, sf):
    a = pd.read_csv(path)
    i = pd.read_csv(str(path).replace(".csv", ".infosets.csv"))
    a = a[a.step == a.step.max()]
    i = i[i.step == i.step.max()].set_index("infoset")
    a = a.assign(own=a.infoset.map(i.own_reach), player=a.infoset.map(i.player))
    a["plan"] = a.own * a.sigma
    sup = [np.zeros(len(sf.seqs[p]) + 1, dtype=bool) for p in (0, 1)]
    nx = [game_obj.tp[p].n if hasattr(game_obj.tp[p], "n") else None for p in (0, 1)]
    out = []
    for p in (0, 1):
        n = sf.constraints(p)[0].shape[1]
        s = np.zeros(n, dtype=bool)
        s[0] = True
        out.append(s)
    for r in a.itertuples():
        p = int(r.player)
        seq = sf.seqs[p][(int(r.infoset), int(r.action))]
        out[p][seq] = r.plan > LEVEL
    del sup, nx
    return out, float(a.plan[a.plan > 0].min())


def measure(job):
    kind, game, path = job
    m = t02()
    t0 = time.time()
    raw, tree, g = m.load(game)
    sf = g.sf
    values = [sf.solve(p)[0] for p in (0, 1)]
    support, min_plan = support_of(path, g, sf)
    row = {"kind": kind, "game": game, "range": g.range, "sequences_p1": len(support[0]), "sequences_p2": len(support[1]),
           "support_p1": int(support[0].sum()), "support_p2": int(support[1].sum()),
           "fully_mixed": bool(support[0].all() and support[1].all()), "min_positive_plan": min_plan}
    try:
        row.update({k.replace("face_", "restricted_"): v for k, v in m.face_sharpness(g, values, support).items()})
    except AssertionError as e:
        row["error"] = str(e)
    row["seconds_lp"] = time.time() - t0
    return row


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    f09.lower_priority()
    jobs = int(os.environ.get("JOBS", "6"))
    if part == "ends":
        (SCRATCH / "end").mkdir(parents=True, exist_ok=True)
        todo = [(g, f09.R, 49_999, SCRATCH / "end" / f"{safe(g)}.csv") for g in games()]
        with Pool(jobs) as pool:
            for g, s in pool.imap_unordered(_cycle, todo):
                print(f"  {g}: {s:.0f} s", flush=True)
    elif part == "duels":
        (SCRATCH / "duels").mkdir(parents=True, exist_ok=True)
        todo = [(g, "pdcfr+", t, SCRATCH / "duels" / f"{safe(g)}.csv") for g, t in duel_steps().items()]
        with Pool(min(jobs, len(todo))) as pool:
            for g, s in pool.imap_unordered(_cycle, todo):
                print(f"  {g}: {s:.0f} s", flush=True)
    elif part == "lp":
        todo = [("stalled", g, SCRATCH / "end" / f"{safe(g)}.csv") for g in games()]
        todo += [("duel", g, SCRATCH / "duels" / f"{safe(g)}.csv") for g in duel_steps()]
        todo = [t for t in todo if t[2].exists()]
        only = os.environ.get("ONLY")
        if only:
            todo = [t for t in todo if t[0] == only]
        rows = []
        with Pool(jobs) as pool:
            for row in pool.imap_unordered(measure, todo):
                print(f"  {row['kind']} {row['game']}: {row.get('restricted_sharpness', np.nan):.3g} ({row['seconds_lp']:.0f} s)", flush=True)
                rows.append(row)
        out = RESULTS / "f09-restricted.csv"
        d = pd.DataFrame(rows)
        if only and out.exists():
            old = pd.read_csv(out)
            d = pd.concat([old[old.kind != only], d], ignore_index=True)
        d.sort_values(["kind", "game"]).to_csv(out, index=False)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
