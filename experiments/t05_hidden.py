"""Topic 05: is relevant hidden information the source of difficulty?

    python experiments/t05_hidden.py lp [JOBS]        P1's ladders: the LP measures at every level
    python experiments/t05_hidden.py runs [JOBS]      P1's ladders: the lab's standard runs at every level
    python experiments/t05_hidden.py p4 [JOBS]        P4: games with private state and simultaneity, revealed
    python experiments/t05_hidden.py p5 [JOBS]        P5: E3's reveal:P against refine under outcome sampling
    python experiments/t05_hidden.py margins [JOBS]   E12's near-tie margin on all 136 LP games (P2's question)
    python experiments/t05_hidden.py gcheck           P5: G_min at the root of leduc+reveal:0.5 against Leduc (should be half)

P1's ladders (LADDERS) are fixed chains of information levels: each level's information
partition refines the one before for both players (same tree, finer infosets), built with
topic 04's transform `refine:PLAYER:WHEN:WHAT` (src/lab/transform.rs), and for the duels
with the generator's `see` key (see=0 -> see=1 shows both players each other's past
choices). Most ladders end at perfect information. Liar's dice uses the new option
`deal=separate` (a die per chance node, P1's first) so that `cJ` shows one die.

lp: at each level, on the exported tree (topic 01's loaders, analysis/equilibria.py's LP):
- sharpness, analysis/sharpness.py's definition and code, unchanged;
- the near-tie margin, E12's definition and code (analysis/e12_resist.py `margins`: at the
  LP's vertex equilibrium, the smallest shortfall above 1e-11 of an unplayed action at an
  infoset its player reaches, over the range; and how many tie within 1e-11);
- the G profile with topic 04's code (experiments/t04_reveal.py `Original.refine`): for each
  player, dv and G_min for WHAT = all at WHEN = 0 and e1 (G_min: the least clairvoyant gain
  over the opponent's equilibrium set), and the reach-weighted mean local EVPI at the
  interior equilibrium (star_int), with its share of mixed reached infosets.
Writes results/t05-lp.csv (one row per level; cached).

runs: `pdcfr+`, the restart rule R/sparse and plain `cfr` with full passes for 5,000
iterations (`cfr`'s last iterate below 1e-12 of the range is E4's test for a pure
equilibrium), and the sampled default with /predict, `dcfr:2:0.5:1/predict` with outcome
sampling (os:0.6/predict) batched 1,000, seeds 1-8, 10^8 nodes. Appends to
results/t05-full.csv and results/t05-sampled.csv (`lab run --out` skips runs it holds).

p4: the 136 LP games that have both private state and simultaneous moves (the duels, and
Goofspiel with info=winners), plus goofspiel:4:info=winners. Every decision in these games
is a simultaneous one (in a duel or Goofspiel round P1 chooses first, unseen by P2), so all
mixing is at simultaneous decisions. The revealed version is GAME+refine:1:0:all+refine:2:0:past:
P1, who moves first in each round, is shown every chance outcome and P2's moves so far (all of
them were made in earlier rounds), and P2 is shown every chance outcome and P1's moves before
P2's previous decision, i.e. P1's moves of earlier rounds but not this round's. That is all
private state (types, past choices or bids) to both players, simultaneity kept. Checks: for
goofspiel:4:info=winners it gives info=bids's partition; for a see=1 duel it gives
see=1+refine:1:0:chance+refine:2:0:chance's. Measures sharpness, the LP's support, and `cfr`
and `pdcfr+` at 5,000 iterations for both versions. Writes results/t05-p4.csv and appends runs
to results/t05-p4-runs.csv.

p5: E3's sampled setting (plain MCCFR = `cfr` batched 1, and `dcfr:2:0.5:1` batched 1,000,
os:0.6/predict, 10^8 nodes) at 8 seeds on Leduc, leduc+reveal:P for P = 0.1, 0.3, 0.5, 0.7,
0.9, 1, and the Leduc refine ladder of P1; the same on leduc:cap=1 as a replicate. Appends to
results/t05-p5.csv. G for the reveal games is (1 - P) times Leduc's (the revealed branch is a
separate perfect-information subgame); `gcheck` checks that on leduc+reveal:0.5.
"""

import ctypes
import importlib.util
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t04 = _load("t04_experiment", ROOT / "experiments" / "t04_reveal.py")
t01 = t04.t01
import equilibria  # noqa: E402
import sharpness  # noqa: E402
import e12_resist  # noqa: E402

LAB = t04.LAB
equilibria.LAB = LAB
RESULTS = ROOT / "results"
BELOW_NORMAL = 0x4000
STEPS = 5000
RSPARSE = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
SAMPLED = "dcfr:2:0.5:1/predict"
TOUCHES = 100_000_000
SEEDS = "1-8"

POKER = ["", "+refine:2:e1:chance", "+refine:2:0:chance", "+refine:2:0:chance+refine:1:e1:chance",
         "+refine:2:0:chance+refine:1:0:chance"]
# Goofspiel: P2 is shown P1's past bids, then P1 P2's (P1 bids first in each round, so `all`
# shows it P2's bids of earlier rounds only: all private state, simultaneity kept), then P2
# is shown P1's current bid at its last decisions, then at all (perfect information)
GOOF = ["", "+refine:2:0:past", "+refine:2:0:past+refine:1:0:all",
        "+refine:2:0:past+refine:1:0:all+refine:2:e1:all", "+refine:1:0:all+refine:2:0:all"]


def duel(seed):
    g = f"duel:seed={seed}"
    return [f"{g}:see=0", g, f"{g}+refine:2:0:chance", f"{g}+refine:2:0:chance+refine:1:0:chance",
            f"{g}+refine:1:0:chance+refine:2:0:all"]


def chain(base, steps):
    return [base + s for s in steps]


# family -> (instance -> levels), each level refining the one before for both players. The
# first instance of each family is the primary one (P1's verdict); the second a replicate.
LADDERS = {
    "poker": {"leduc": chain("leduc", POKER), "leduc:cap=1": chain("leduc:cap=1", POKER)},
    "signal": {"signal:seed=12": chain("signal:seed=12", POKER), "signal:seed=38": chain("signal:seed=38", POKER)},
    "dice": {
        # P1 is shown one of P2's two dice from its second decision, then from its first, then
        # both dice; last, P2 is shown P1's die (perfect information)
        "ld-1-2": chain("liars-dice:sides=2:dice=1-2:wild=0:deal=separate",
                        ["", "+refine:1:1:c2", "+refine:1:0:c2", "+refine:1:0:c2.3", "+refine:1:0:c2.3+refine:2:0:c1"]),
        # the mirror: P2 is shown one of P1's two dice, ...
        "ld-2-1": chain("liars-dice:sides=2:dice=2-1:wild=0:deal=separate",
                        ["", "+refine:2:1:c1", "+refine:2:0:c1", "+refine:2:0:c1.2", "+refine:2:0:c1.2+refine:1:0:c3"]),
    },
    "goofspiel": {"goofspiel:4:info=winners": chain("goofspiel:4:info=winners", GOOF),
                  "goofspiel:4:info=winners+drop:0.25:997": chain("goofspiel:4:info=winners+drop:0.25:997", GOOF)},
    "duel": {"duel:seed=57": duel(57), "duel:seed=4": duel(4)},
}

REVEAL = ["leduc"] + [f"leduc+reveal:{p}" for p in ("0.1", "0.3", "0.5", "0.7", "0.9", "1")]
P5_GAMES = REVEAL + LADDERS["poker"]["leduc"][1:] + LADDERS["poker"]["leduc:cap=1"] + \
    [f"leduc:cap=1+reveal:{p}" for p in ("0.1", "0.5", "0.9")]


def levels():
    rows = []
    for family, inst in LADDERS.items():
        for k, (name, games) in enumerate(inst.items()):
            for lv, g in enumerate(games):
                rows.append({"family": family, "instance": name, "primary": k == 0, "level": lv, "game": g})
    return pd.DataFrame(rows)


def lower_priority():
    """Below-normal priority for this process. The handle needs its pointer type: with ctypes'
    default int, GetCurrentProcess's -1 reaches SetPriorityClass truncated, and the call fails
    silently (as it does in the earlier drivers' copies of this function)."""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


# ---------------------------------------------------------------- LP measures


def g_profile(name):
    """dv, G_min at WHEN = 0 and e1 (WHAT = all) per player, and EVPI at star_int"""
    g = t04.Original(name, rough=False)
    row = {"range": g.span, "value": g.values[0] / g.span, "seqs_p1": len(g.game.sf.seqs[0]),
           "seqs_p2": len(g.game.sf.seqs[1]), "depth_p1": g.depths[0], "depth_p2": g.depths[1]}
    for p in (0, 1):
        for when in ("0", "e1"):
            if when == "e1" and g.depths[p] < 2:
                continue
            r = g.refine(p, when, "all")
            tag = f"p{p + 1}_{when}"
            row[f"dv_{tag}"] = r.get("dv")
            row[f"G_min_{tag}"] = r.get("G_min")
            row[f"G_star_int_{tag}"] = r.get("G_star_int")
    # local EVPI and mixing at the interior equilibrium
    sigma = t01.to_sigma(g.game, g.star_int)
    _, per = t01.traits(g.tree, sigma)
    w = ev = mixed = on = 0.0
    for inf, (r, gap, H, evpi, probs) in per.items():
        if r <= t01.ON_PATH or len(probs) < 2:
            continue
        w += r
        ev += r * evpi
        on += 1
        mixed += (probs > t01.SUPPORT).sum() >= 2
    row["evpi_rw"] = ev / w if w > 0 else np.nan
    row["mixed_share"] = mixed / on if on else np.nan
    row["reached"] = on
    # E12's margin at the LP vertex
    game = g.game
    game._solution = [g.star[0], g.star[1]]
    ties, smallest, p10 = e12_resist.margins(game)
    row.update({"margin_ties": ties, "margin": smallest, "margin_p10": p10})
    return row


def lp_level(game):
    t0 = time.time()
    row = {"game": game}
    try:
        row.update(g_profile(game))
    except Exception as e:  # noqa: BLE001
        row["g_error"] = repr(e)[:300]
    try:
        s = sharpness.measure(game)
        row.update({k: s[k] for k in ("sharpness", "growth_p1", "growth_p2", "width_p1", "width_p2")})
    except Exception as e:  # noqa: BLE001
        row["sharp_error"] = repr(e)[:300]
    row["seconds"] = time.time() - t0
    return row


def run_lp(games, out, jobs):
    done = set(pd.read_csv(out).game) if out.exists() else set()
    todo = [g for g in games if g not in done]
    # the biggest first, so the long ones start early
    size = {g: t04.export(g)[0].__len__() * (1 + g.count("refine")) for g in todo}
    todo.sort(key=lambda g: -size[g])
    print(f"{len(todo)} levels to measure, {jobs} processes", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, row in enumerate(pool.imap_unordered(lp_level, todo, chunksize=1)):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"{k + 1}/{len(todo)} {row['game']} {row['seconds']:.0f}s sharpness {row.get('sharpness', float('nan')):.2e}",
                  flush=True)


def lp(jobs):
    games = list(levels().game)
    run_lp(games, RESULTS / "t05-lp.csv", jobs)


# ---------------------------------------------------------------- lab runs


def lab(games, algos, est, out, jobs, batch="1", seeds="1", steps=None, touches=None, points="4"):
    command = [LAB, "run", "--jobs", str(jobs), "--games", ",".join(games), "--algos", algos, "--est", est,
               "--batch", batch, "--seeds", seeds, "--points", points, "--out", str(out)]
    command += ["--steps", str(steps)] if steps else ["--touches", str(touches)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                   creationflags=BELOW_NORMAL if os.name == "nt" else 0)


def runs(jobs):
    games = list(levels().game)
    lab(games, f"pdcfr+,{RSPARSE},cfr", "full", RESULTS / "t05-full.csv", jobs, steps=STEPS)
    print("full passes done", flush=True)
    lab(games, SAMPLED, "os/predict", RESULTS / "t05-sampled.csv", jobs, batch="1000", seeds=SEEDS, touches=TOUCHES)
    print("sampled done", flush=True)


# ---------------------------------------------------------------- P4


def p4_games():
    s = pd.read_csv(RESULTS / "sharpness.csv")
    games = sorted(g for g in s.game if g.startswith("duel") or ("goofspiel" in g and "info=winners" in g))
    return games + ["goofspiel:4:info=winners"]


def revealed(game):
    return f"{game}+refine:1:0:all+refine:2:0:past"


def partition(game):
    raw = t04.export(game)
    tree = t01.Tree(raw)
    return sorted(len(h) for h in tree.histories.values()), len(tree.histories)


def p4_level(pair):
    game, original = pair
    t0 = time.time()
    row = {"game": game, "original": original, "version": "original" if game == original else "revealed"}
    try:
        g = t04.Original(game, rough=False)
        sigma = t01.to_sigma(g.game, g.star_int)
        _, per = t01.traits(g.tree, sigma)
        on = mixed = 0
        for inf, (r, gap, H, evpi, probs) in per.items():
            if r <= t01.ON_PATH or len(probs) < 2:
                continue
            on += 1
            mixed += (probs > t01.SUPPORT).sum() >= 2
        row.update({"range": g.span, "value": g.values[0] / g.span, "reached": on, "mixed_infosets": mixed,
                    "infosets": len(g.tree.histories), "seqs_p1": len(g.game.sf.seqs[0]),
                    "seqs_p2": len(g.game.sf.seqs[1])})
        s = sharpness.measure(game)
        row["sharpness"] = s["sharpness"]
    except Exception as e:  # noqa: BLE001
        row["error"] = repr(e)[:300]
    row["seconds"] = time.time() - t0
    return row


def p4(jobs):
    games = p4_games()
    pairs = [(g, g) for g in games] + [(revealed(g), g) for g in games]
    out = RESULTS / "t05-p4.csv"
    done = set(pd.read_csv(out).game) if out.exists() else set()
    todo = [p for p in pairs if p[0] not in done]
    print(f"P4: {len(games)} games, {len(todo)} versions to measure", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, row in enumerate(pool.imap_unordered(p4_level, todo, chunksize=1)):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"{k + 1}/{len(todo)} {row['game']} {row['seconds']:.0f}s", flush=True)
    # the partition checks
    checks = [("goofspiel:4:info=winners", "goofspiel:4:info=bids")]
    for g in games:
        if g.startswith("duel:seed=") and "+" not in g:
            seed = g.split("=")[1]
            if partition(f"duel:seed={seed}:see=1")[1] == partition(g)[1]:  # a see=1 duel
                checks.append((g, f"{g}+refine:1:0:chance+refine:2:0:chance"))
    rows = []
    for g, other in checks:
        a, b = partition(revealed(g)), partition(other)
        rows.append({"game": g, "other": other, "same_partition": a == b, "infosets": a[1], "infosets_other": b[1]})
    pd.DataFrame(rows).to_csv(RESULTS / "t05-p4-checks.csv", index=False)
    print(pd.DataFrame(rows).to_string(), flush=True)
    allg = [p[0] for p in pairs]
    lab(allg, "pdcfr+,cfr", "full", RESULTS / "t05-p4-runs.csv", jobs, steps=STEPS)
    print("P4 runs done", flush=True)


# ---------------------------------------------------------------- P5


def p5(jobs):
    out = RESULTS / "t05-p5.csv"
    lab(P5_GAMES, "cfr", "os/predict", out, jobs, batch="1", seeds=SEEDS, touches=TOUCHES, points="6")
    lab(P5_GAMES, "dcfr:2:0.5:1", "os/predict", out, jobs, batch="1000", seeds=SEEDS, touches=TOUCHES, points="6")
    print("P5 done", flush=True)


# ---------------------------------------------------------------- margins on the 136 (P2's question)


def margin_game(game):
    import prototype
    prototype.equilibria.LAB = LAB
    g = prototype.Game(game)
    ties, smallest, p10 = e12_resist.margins(g)
    return {"game": game, "ties": ties, "smallest": smallest, "p10": p10,
            "lp_nash_conv": g.nash_conv(g.solution()) / g.range}


def margins(jobs):
    """E12's margin (analysis/e12_resist.py `margins`) on all 136 LP games: results/t05-margins.csv"""
    games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
    with Pool(jobs, initializer=lower_priority) as pool:
        rows = pool.map(margin_game, games, chunksize=1)
    pd.DataFrame(rows).to_csv(RESULTS / "t05-margins.csv", index=False)
    print(f"{len(rows)} games", flush=True)


def gcheck(jobs):
    """P5's matching: G_min at the root (WHAT = all) for leduc+reveal:0.5 against Leduc's, which
    should be half. Only G_min is needed, so the interior equilibrium is skipped (the vertex
    stands in; G_min doesn't use it). Writes results/t05-gcheck.csv."""
    t01.interior = lambda sf, p, value, x0, span: (x0, 0, 0)
    rows = []
    for game in ("leduc", "leduc+reveal:0.5"):
        g = t04.Original(game, rough=False)
        for p in (0, 1):
            r = g.refine(p, "0", "all")
            rows.append({"game": game, "player": p + 1, "G_min": r["G_min"], "dv": r["dv"]})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t05-gcheck.csv", index=False)
    print(d.to_string(), flush=True)


def main():
    what = sys.argv[1]
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    {"lp": lp, "runs": runs, "p4": p4, "p5": p5, "margins": margins, "gcheck": gcheck}[what](jobs)


if __name__ == "__main__":
    lower_priority()
    main()
