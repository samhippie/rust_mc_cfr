"""Topic 06: how much mixing decides how much to forget

    python experiments/t06_mixing.py traits [JOBS]     mixing traits of the 136 LP games
    python experiments/t06_mixing.py full [JOBS]       DCFR's exponents with full passes, 276 games
    python experiments/t06_mixing.py sampled [A|B] [JOBS]  gamma under outcome sampling

traits   For each of the 136 LP-solvable mixed games (results/sharpness.csv), exports the
         tree and computes four profiles with topic 01's code (experiments/t01_profiles.py):
         the LP's vertex equilibrium (star), the relative-interior equilibrium (star_int),
         plain CFR's 1,000-iteration average (cfr1000) and `pdcfr+`'s 100-iteration last
         iterate (pdcfr100). At each, over the infosets the profile reaches (total reach
         r(I) = sum of the histories' reach by everyone, above 1e-9):
           pure_w     reach-weighted share of infosets that play one action (played = behaviour
                      probability above 1e-6 at star and star_int, above 1e-3 at the rough
                      profiles, where every action keeps some probability)
           pure999_w  the same with pure = largest probability at least 0.999 (topic 01's and
                      `lab features`' test for mixing), for every profile
           entropy_w  reach-weighted entropy over ln(actions); support_w, played share
           mix_share  unweighted share of reached infosets that mix (as `lab features`)
           mixed_reach_max, mixed_reach_sum   the largest and the summed r(I) of the
                      infosets that mix (P2: mixing only where r(I) < 1%)
           min_mixed  the least probability a mixing infoset plays (behaviour)
           delta_b    topic 03's: the smallest sequence probability of a played action
         and at star and star_int the near-degeneracy: the relative NashConv of the best pure
         profile found inside the equilibrium's supports (start from each infoset's most
         likely action, then single-infoset switches to other supported actions while
         NashConv falls; an upper bound on the best pure profile's).
         Writes results/t06-traits.csv.
full     `lab run` with full passes, 5,000 iterations, on all 276 games of E4's corpus:
         dcfr:A:B:G for A in {1, 1.5, 3}, B in {0, 0.5, 1}, G in {0, 1, 2, 4} (36 rules, the
         fixed default `dcfr` = dcfr:1.5:0:2 among them); the predictive floored family of
         `pdcfr+` (dcfr:2.3:-:G+/predict, G in {0, 1, 2, 4, 5}; G 5 is `pdcfr+`); plain `cfr`.
         Appends to results/t06-full.csv.
sampled  Outcome sampling at E4/E5's sampled default (os:0.6/predict, a discount clock of
         1,000 traversals, 1e8 nodes): dcfr:2:0.5:G for G in {0, 1, 2, 4}, seeds 1-8, on the
         136 LP games of one half of the 192 (E9's split, analysis/e10.py `halves`).
         Appends to results/t06-sampled.csv.

`lab` runs at below-normal priority; the Python workers lower their own priority.
"""

import ctypes
import importlib.util
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402  (E9's half split)
import equilibria  # noqa: E402
import prototype  # noqa: E402

# topic 01's driver (analysis/ holds a module of the same name, so load it by path)
_spec = importlib.util.spec_from_file_location("t01_driver", ROOT / "experiments" / "t01_profiles.py")
t01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t01)

LAB = str(ROOT / "target-alt2" / "release" / "lab")
equilibria.LAB = LAB
t01.LAB = LAB
RESULTS = ROOT / "results"
BELOW_NORMAL = 0x00004000
ON_PATH = 1e-9
STRICT, ROUGH = 1e-6, 1e-3

ALPHAS = ["1", "1.5", "3"]
BETAS = ["0", "0.5", "1"]
GAMMAS = ["0", "1", "2", "4"]
FULL_RULES = ([f"dcfr:{a}:{b}:{g}" for a in ALPHAS for b in BETAS for g in GAMMAS]
              + [f"dcfr:2.3:-:{g}+/predict" for g in ["0", "1", "2", "4", "5"]] + ["cfr"])
SAMPLED_RULES = [f"dcfr:2:0.5:{g}" for g in GAMMAS]


def lower_priority():
    """Below-normal priority for this process (the handle needs its pointer type; see
    experiments/t05_hidden.py)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


# ---------------------------------------------------------------- traits


def mixing_traits(tree, game, plans, played_at):
    sigma = t01.to_sigma(game, plans)
    value, full, others = tree.passes(sigma)
    W = pure = pure999 = ent = sup = 0.0
    reached = mixed = 0
    mixed_max = mixed_sum = 0.0
    min_mixed = np.inf
    reach = {}
    for inf, hs in tree.histories.items():
        r = float(full[hs].sum())
        reach[inf] = r
        if r <= ON_PATH:
            continue
        probs = sigma[inf]
        na = len(probs)
        played = probs > played_at
        reached += 1
        W += r
        is_pure = played.sum() <= 1
        pure += r * is_pure
        pure999 += r * (probs.max() >= 0.999)
        if na > 1:
            pz = probs[probs > 0]
            ent += r * float(-(pz * np.log(pz)).sum()) / np.log(na)
        sup += r * played.sum() / na
        if not is_pure:
            mixed += 1
            mixed_max = max(mixed_max, r)
            mixed_sum += r
            min_mixed = min(min_mixed, float(probs[played].min()))
    delta_b = np.inf
    for p in (0, 1):
        x = plans[p]
        for inf, (parent, seqs) in zip(game.tp[p].ids, game.tp[p].infosets):
            if reach.get(inf, 0.0) <= ON_PATH:
                continue
            s = sigma[inf]
            pl = s > played_at
            if pl.any():
                delta_b = min(delta_b, float(x[seqs][pl].min()))
    W = max(W, 1e-300)
    return {"reached": reached, "mixed": mixed, "mix_share": mixed / max(reached, 1), "pure_w": pure / W,
            "pure999_w": pure999 / W, "entropy_w": ent / W, "support_w": sup / W, "mixed_reach_max": mixed_max,
            "mixed_reach_sum": mixed_sum, "min_mixed": min_mixed if np.isfinite(min_mixed) else np.nan,
            "delta_b": delta_b}


def best_pure(game, plans, span, budget=4000):
    """The relative NashConv of a pure profile inside the supports of `plans`, by local search"""
    beh = [game.tp[p].behaviour(plans[p]) for p in (0, 1)]
    supp = [[np.flatnonzero(b > STRICT) if (b > STRICT).any() else np.array([int(np.argmax(b))]) for b in beh[p]]
            for p in (0, 1)]
    choice = [[int(np.argmax(b)) for b in beh[p]] for p in (0, 1)]

    def onehot(p):
        return [np.eye(len(b))[c] for b, c in zip(beh[p], choice[p])]

    def nc():
        return game.nash_conv([game.tp[p].plan(onehot(p)) for p in (0, 1)]) / span

    best = start = nc()
    evals = 1
    for _ in range(4):
        improved = False
        for p in (0, 1):
            for i, s in enumerate(supp[p]):
                if len(s) < 2:
                    continue
                keep = choice[p][i]
                for a in s:
                    if a == keep or evals >= budget:
                        continue
                    choice[p][i] = int(a)
                    v = nc()
                    evals += 1
                    if v < best - 1e-15:
                        best, keep, improved = v, int(a), True
                choice[p][i] = keep
        if not improved or evals >= budget:
            break
    return start, best, evals


def measure(name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        subprocess.run([LAB, "export", name, str(path)], check=True, capture_output=True)
        raw = equilibria.load(path)
    tree = t01.Tree(raw)
    game = prototype.Game.__new__(prototype.Game)
    game.name = name
    game.sf = equilibria.SequenceForm(*raw)
    game.A = game.sf.matrix(0).toarray()
    game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
    span = tree.range
    game.range = span
    plans = {"cfr1000": t01.cfr_averages(game, {1000})[1000], "pdcfr100": t01.pdcfr_last(game, 100)}
    star, star_int = [], []
    for p in (0, 1):
        value, x = game.sf.solve(p)
        x = t01.clean(game.tp[p], np.maximum(x, 0.0), 1e-12)
        star.append(x)
        xi, _, _ = t01.interior(game.sf, p, value, x, span)
        star_int.append(t01.clean(game.tp[p], xi, 0.0))
    plans["star"], plans["star_int"] = star, star_int
    rows = []
    for prof, x in plans.items():
        strict = prof.startswith("star")
        row = {"game": name, "profile": prof, "nash_conv": game.nash_conv(x) / span}
        row.update(mixing_traits(tree, game, x, STRICT if strict else ROUGH))
        if strict:
            row["pure_nc_start"], row["pure_nc"], row["pure_evals"] = best_pure(game, x, span)
        rows.append(row)
    print(f"{name}: done", flush=True)
    return rows


def traits(jobs):
    games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
    print(f"traits: {len(games)} games", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        out = pool.map(measure, games, chunksize=1)
    pd.DataFrame([r for rows in out for r in rows]).to_csv(RESULTS / "t06-traits.csv", index=False)
    print("wrote results/t06-traits.csv", flush=True)


# ---------------------------------------------------------------- runs


def lab(*args):
    command = [LAB, "run", *map(str, args)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)


def corpus():
    return pd.read_csv(RESULTS / "e4-corpus.csv")


def full(jobs):
    c = corpus()
    print(f"full: {len(FULL_RULES)} rules x {len(c)} games, 5,000 iterations", flush=True)
    for family, g in c.groupby("family"):
        lab("--games", ",".join(g.game), "--algos", ",".join(FULL_RULES), "--est", "full", "--steps", 5000,
            "--points", 2, "--jobs", jobs, "--out", RESULTS / "t06-full.csv")
        print(f"  {family} done", flush=True)


def mixed_games():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    d = t.groupby("game").degenerate.first()
    return sorted(d[~d.astype(bool)].index)


def sampled(half, jobs):
    a, b = e10.halves(mixed_games())
    lp = set(pd.read_csv(RESULTS / "sharpness.csv").game)
    games = [g for g in (a if half == "A" else b) if g in lp]
    print(f"sampled: {len(SAMPLED_RULES)} rules x {len(games)} games (half {half}, LP), 8 seeds, 1e8 nodes", flush=True)
    for k in range(0, len(games), 10):
        chunk = games[k:k + 10]
        lab("--games", ",".join(chunk), "--algos", ",".join(SAMPLED_RULES), "--est", "os:0.6/predict",
            "--batch", 1000, "--seeds", "1-8", "--touches", 100_000_000, "--points", 2, "--jobs", jobs,
            "--out", RESULTS / "t06-sampled.csv")
        print(f"  {k + len(chunk)} of {len(games)} games done", flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "traits":
        traits(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif part == "full":
        full(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif part == "sampled":
        sampled(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    print("done", flush=True)
