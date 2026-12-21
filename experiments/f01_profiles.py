"""Topic 01 follow-ups 1, 2 and 5: rough supports without the average's uniform tail, the
gap_near threshold against iterations, and the prior behind the entropy rises

    python experiments/f01_profiles.py [JOBS]          (default 6 processes) copies 0 and 1
    python experiments/f01_profiles.py reach [JOBS]    per-infoset reach at the 100-iteration profiles
    python experiments/f01_profiles.py support [JOBS]  follow-up 1 only, on copies 2 and 3
    python experiments/f01_profiles.py check           the Python `plus` and `pdcfr+` against `lab run`

The same 136 LP-solvable mixed games and the same code as experiments/t01_profiles.py (its
Tree, traits, cfr_averages, pdcfr_last, interior and clean are imported, not copied), on two
rounding copies of each game: copy 0 is the game as exported, copy 1 has every terminal
payoff shifted by 0.0371 x the payoff range (exact in real arithmetic: every regret is a
difference of counterfactual values, so the shift cancels in every regret, gap, belief and
NashConv; experiments/rep_shift.py's third shift). Profiles:

- uniform; plain CFR's average after 10, 30, 100, 300, 1,000, 3,000 and 10,000 iterations
  (t01's cfr_averages: alternating, uniform weights);
- `plus` (the lab's CFR+: regret matching+, alternating, the average weighted by t, no delay)
  after 100 iterations: its average (plus100) and its last iterate (plus100_last);
- `pdcfr+` after 100 iterations: its last iterate (pdcfr100, t01's pdcfr_last, the lab's
  discount timing) and its average weighted by t^5 as the lab weights it (pdcfr100_avg);
- the LP's vertex (star) and the relative-interior equilibrium (star_int), as in t01.

The Python `plus` and `pdcfr+` match `lab run --algos plus,pdcfr+ --est full` (target-alt2 at
1442c82) on kuhn, duel:seed=11 and leduc at 10 and 100 iterations to rounding (last iterate
and average); experiments/f01_profiles.py check prints the comparison.

Writes
- results/f01-sweep.csv: per game, copy and profile, NashConv over the range and gap_near
  (t01's definition: every action but one best one, at infosets the profile reaches above
  1e-9, gap over the range) at thresholds 10^(-k/2), k = 2..12 (follow-up 2);
- results/f01-actions.csv: per action at the infosets star_int reaches, the probability and
  gap at every profile above, with star_int's reach and counterfactual reach (follow-up 1);
- results/f01-entropy.csv: per infoset with several histories that uniform play and
  star_int both reach, its information label (t01's info_label), belief entropy at uniform
  play, star and star_int, and the entropy of the prior (chance's reach alone), with each
  belief's KL divergence and total variation from uniform over the histories (follow-up 5);
- results/f01-reach.csv (`reach`): per infoset with counterfactual reach, at cfr100, plus100,
  plus100_last, pdcfr100 and pdcfr100_avg, the counterfactual reach, the total reach and
  whether the profile plays it exactly uniformly. A behaviour strategy taken from a
  realisation plan is uniform (a fill-in) where the player's own plan doesn't reach the
  infoset, so follow-up 1 counts a profile's support only where its total reach is above 1e-9;
- results/f01-actions-23.csv and f01-reach-23.csv (`support`): the same for two more copies,
  payoffs shifted by -0.2917 and 0.618 x range (experiments/rep_shift.py's other shifts).
"""

import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import t01_profiles as t01  # noqa: E402  (first: prototype puts analysis/ at the front of the path)
import equilibria  # noqa: E402
import prototype  # noqa: E402

LAB = t01.LAB
RESULTS = ROOT / "results"
COPIES = {0: 0.0, 1: 0.0371, 2: -0.2917, 3: 0.618}  # 2 and 3: `support` only
CFR_MARKS = (10, 30, 100, 300, 1000, 3000, 10000)
KS = range(2, 13)  # thresholds 10^(-k/2)
ON_PATH = t01.ON_PATH


def export(name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        subprocess.run([LAB, "export", name, str(path)], check=True, capture_output=True)
        return equilibria.load(path)


def shifted(raw, share):
    """The tree with every terminal payoff moved by share x the payoff range"""
    if share == 0.0:
        return raw
    nodes, children, chance, player = raw
    values = [n[4] for n in nodes if n[0] == 0]
    c = share * (max(values) - min(values))
    return [(k, f, e, i, v + c if k == 0 else v) for k, f, e, i, v in nodes], children, chance, player


def build(name, raw):
    tree = t01.Tree(raw)
    game = prototype.Game.__new__(prototype.Game)
    game.name = name
    game.sf = equilibria.SequenceForm(*raw)
    game.A = game.sf.matrix(0).toarray()
    game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
    game.range = tree.range
    game._solution = None
    return tree, game


def plus_run(game, iterations):
    """The lab's `plus`: regret matching+, alternating, the average weighted by t. Returns the
    average's plans and the last iterate's (the plans the next iteration plays)"""
    tp = game.tp
    R = [[np.zeros(len(s)) for _, s in t.infosets] for t in tp]
    sig = [[t01.rmplus(r) for r in R[p]] for p in (0, 1)]
    plans = [tp[p].plan(sig[p]) for p in (0, 1)]
    sums = [np.zeros(t.n) for t in tp]
    for t in range(1, iterations + 1):
        for p in (0, 1):
            r, _ = tp[p].regrets(sig[p], game.gradient(p, plans[1 - p]))
            sums[p] += t * plans[p]
            for i, ri in enumerate(r):
                R[p][i] = np.maximum(R[p][i] + ri, 0.0)
            sig[p] = [t01.rmplus(x) for x in R[p]]
            plans[p] = tp[p].plan(sig[p])
    return [s / s[0] for s in sums], [x.copy() for x in plans]


def pdcfr_average(game, iterations, alpha=2.3, gamma=5.0):
    """`pdcfr+`'s average as the lab keeps it: each pass's played plan weighted by t^gamma.
    The trajectory is t01.pdcfr_last's step for step."""
    tp = game.tp
    R = [[np.zeros(len(s)) for _, s in t.infosets] for t in tp]
    m = [[np.zeros(len(s)) for _, s in t.infosets] for t in tp]
    sums = [np.zeros(t.n) for t in tp]

    def d(t):
        return t ** alpha / (t ** alpha + 1)

    for t in range(1, iterations + 1):
        if t > 1:
            for p in (0, 1):
                R[p] = [r * d(t - 1) for r in R[p]]
        sig = [[t01.rmplus(r + mm) for r, mm in zip(R[p], m[p])] for p in (0, 1)]
        plans = [tp[p].plan(sig[p]) for p in (0, 1)]
        w = float(t) ** gamma
        for p in (0, 1):
            r, _ = tp[p].regrets(sig[p], game.gradient(p, plans[1 - p]))
            sums[p] += w * plans[p]
            for i, ri in enumerate(r):
                R[p][i] = np.maximum(R[p][i] + ri, 0.0)
                m[p][i] = ri
            sig[p] = [t01.rmplus(x + mm) for x, mm in zip(R[p], m[p])]
            plans[p] = tp[p].plan(sig[p])
    return [s / s[0] for s in sums]


def records(tree, sigma):
    """Per infoset of the acting player: total reach, counterfactual reach (chance and the
    opponent), belief over its histories, and the gaps over the range"""
    value, full, others = tree.passes(sigma)
    out = {}
    for inf, hs in tree.histories.items():
        p = int(tree.player[inf])
        sign = 1.0 if p == 0 else -1.0
        w = others[p][hs]
        W = w.sum()
        if W <= 0:
            continue
        b = w / W
        Q = b @ (sign * value[tree.child_matrix[inf]])
        out[inf] = (full[hs].sum(), W, b, (Q.max() - Q) / tree.range)
    return out


def gap_list(recs):
    gaps = []
    for r, W, b, g in recs.values():
        if r > ON_PATH and len(g) > 1:
            gaps.extend(np.sort(g)[1:])
    return np.array(gaps)


def entropy(b):
    bz = b[b > 0]
    return float(-(bz * np.log(bz)).sum())


def prior_beliefs(tree):
    """Chance's reach alone at every node (players' edges count 1)"""
    reach = np.zeros(tree.n)
    reach[0] = 1.0
    pk = tree.kind[tree.eparent]
    for lv in tree.levels:
        par, ch = tree.eparent[lv], tree.children[lv]
        reach[ch] = reach[par] * np.where(pk[lv] == 1, tree.chance[lv], 1.0)
    return reach


def measure(args):
    name, copy = args[:2]
    light = len(args) > 2 and args[2]  # follow-up 1 only: CFR's average at 100 and 1,000, no entropy rows
    raw = shifted(export(name), COPIES[copy])
    tree, game = build(name, raw)
    span = tree.range
    plans = {}
    plans["uniform"] = [game.tp[p].plan([np.full(len(s), 1.0 / len(s)) for _, s in game.tp[p].infosets]) for p in (0, 1)]
    for t, x in t01.cfr_averages(game, {100, 1000} if light else set(CFR_MARKS)).items():
        plans[f"cfr{t}"] = x
    plans["plus100"], plans["plus100_last"] = plus_run(game, 100)
    plans["pdcfr100"] = t01.pdcfr_last(game, 100)
    plans["pdcfr100_avg"] = pdcfr_average(game, 100)
    star, star_int = [], []
    for p in (0, 1):
        value, x = game.sf.solve(p)
        x = t01.clean(game.tp[p], np.maximum(x, 0.0), 1e-12)
        star.append(x)
        xi, _, _ = t01.interior(game.sf, p, value, x, span)
        star_int.append(t01.clean(game.tp[p], xi, 0.0))
    plans["star"], plans["star_int"] = star, star_int

    sweep, recs, sigmas = [], {}, {}
    for prof, x in plans.items():
        sigma = t01.to_sigma(game, x)
        sigmas[prof] = sigma
        recs[prof] = records(tree, sigma)
        gaps = gap_list(recs[prof])
        row = {"game": name, "copy": copy, "profile": prof, "nash_conv": game.nash_conv(x) / span, "gaps": len(gaps)}
        for k in KS:
            row[f"near_{k}"] = float((gaps < 10 ** (-k / 2)).mean()) if len(gaps) else np.nan
        sweep.append(row)

    # follow-up 1: every action at the infosets star_int reaches
    acts = []
    si = recs["star_int"]
    probs = {prof: sigmas[prof] for prof in plans}
    for inf, (r, W, b, g) in si.items():
        if r <= ON_PATH or any(inf not in recs[prof] for prof in plans):
            continue
        k = len(g)
        for a in range(k):
            row = {"game": name, "copy": copy, "infoset": inf, "action": a, "actions": k, "reach_star_int": r, "cf_reach_star_int": W}
            for prof in plans:
                s = probs[prof].get(inf, np.full(k, 1.0 / k))
                row[f"p_{prof}"] = s[a]
                row[f"gap_{prof}"] = recs[prof][inf][3][a]
            acts.append(row)

    if light:
        return sweep, acts, []
    # follow-up 5: beliefs at uniform play, star, star_int and chance's prior
    label, classes, _ = t01.info_label(tree)
    prior = prior_beliefs(tree)
    ent = []
    u, s, v = recs["uniform"], recs["star_int"], recs["star"]
    for inf, hs in tree.histories.items():
        if len(hs) < 2 or inf not in u or inf not in s or u[inf][0] <= ON_PATH or s[inf][0] <= ON_PATH:
            continue
        n = len(hs)
        bp = prior[hs] / prior[hs].sum()
        row = {"game": name, "copy": copy, "infoset": inf, "player": int(tree.player[inf]), "label": classes.get(inf, "single"),
               "histories": n, "reach_star_int": s[inf][0], "reach_uniform": u[inf][0]}
        for key, b in (("prior", bp), ("uniform", u[inf][2]), ("star_int", s[inf][2])) + ((("star", v[inf][2]),) if inf in v else ()):
            row[f"H_{key}"] = entropy(b)
            row[f"kl_{key}"] = float(np.log(n) - entropy(b))  # KL(b || uniform over the histories)
            row[f"tv_{key}"] = float(0.5 * np.abs(b - 1.0 / n).sum())
        row["uniform_vs_prior_tv"] = float(0.5 * np.abs(u[inf][2] - bp).sum())
        ent.append(row)
    return sweep, acts, ent


def reach_one(args):
    """Per infoset of the acting player, at the 100-iteration profiles: the counterfactual
    reach (chance's and the opponent's), the total reach, and whether the profile plays it
    exactly uniformly"""
    name, copy = args
    raw = shifted(export(name), COPIES[copy])
    tree, game = build(name, raw)
    plans = {"cfr100": t01.cfr_averages(game, {100})[100]}
    plans["plus100"], plans["plus100_last"] = plus_run(game, 100)
    plans["pdcfr100"] = t01.pdcfr_last(game, 100)
    plans["pdcfr100_avg"] = pdcfr_average(game, 100)
    rows = []
    for prof, x in plans.items():
        sigma = t01.to_sigma(game, x)
        for inf, (r, W, b, g) in records(tree, sigma).items():
            s = sigma[inf]
            rows.append({"game": name, "copy": copy, "infoset": inf, "profile": prof, "cf_reach": W, "reach": r,
                         "uniform": bool(np.abs(s - 1.0 / len(s)).max() < 1e-12)})
    # infosets no profile's counterfactual reach touches are left out by records(); list them
    return rows


def reach(jobs):
    games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
    with Pool(jobs, initializer=t01.lower_priority) as pool:
        out = pool.map(reach_one, [(g, c) for c in (0, 1) for g in games], chunksize=1)
    pd.DataFrame([r for rows in out for r in rows]).to_csv(RESULTS / "f01-reach.csv", index=False)
    print("wrote results/f01-reach.csv")


def support(jobs):
    """Follow-up 1 on copies 2 and 3 (payoffs shifted by -0.2917 and 0.618 x range)"""
    games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
    tasks = [(g, c) for c in (2, 3) for g in games]
    with Pool(jobs, initializer=t01.lower_priority) as pool:
        out = pool.map(measure, [t + (True,) for t in tasks], chunksize=1)
        reach_rows = pool.map(reach_one, tasks, chunksize=1)
    pd.DataFrame([r for _, a, _ in out for r in a]).to_csv(RESULTS / "f01-actions-23.csv", index=False)
    pd.DataFrame([r for rows in reach_rows for r in rows]).to_csv(RESULTS / "f01-reach-23.csv", index=False)
    print("wrote results/f01-actions-23.csv, f01-reach-23.csv")


def check():
    """The Python `plus` and `pdcfr+` against `lab run` on three small games"""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "runs.csv"
        subprocess.run([LAB, "run", "--games", "kuhn,duel:seed=11,leduc", "--algos", "plus,pdcfr+", "--est", "full",
                        "--steps", "100", "--jobs", "1", "--out", str(out)], check=True, capture_output=True)
        lab = pd.read_csv(out)
    for name in ["kuhn", "duel:seed=11", "leduc"]:
        tree, game = build(name, export(name))
        for T in (10, 100):
            pa, pl = plus_run(game, T)
            py = {("plus", "avg"): game.nash_conv(pa), ("plus", "last"): game.nash_conv(pl),
                  ("pdcfr+", "avg"): game.nash_conv(pdcfr_average(game, T)), ("pdcfr+", "last"): game.nash_conv(t01.pdcfr_last(game, T))}
            for (rule, kind), val in py.items():
                row = lab[(lab.game == name) & (lab.rule == rule) & (lab.steps == T)].iloc[0]
                ref = row.nash_conv if kind == "avg" else row.nash_conv_last
                print(f"{name:14s} {rule:7s} {kind:4s} at {T:3d}: python {val:.12e}  lab {ref:.12e}  ratio {val / ref:.9f}")


def main():
    if sys.argv[1:2] == ["check"]:
        check()
        return
    if sys.argv[1:2] == ["reach"]:
        reach(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
        return
    if sys.argv[1:2] == ["support"]:
        support(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
        return
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
    tasks = [(g, c) for c in (0, 1) for g in games]
    print(f"{len(games)} games x 2 copies", flush=True)
    with Pool(jobs, initializer=t01.lower_priority) as pool:
        out = pool.map(measure, tasks, chunksize=1)
    pd.DataFrame([r for s, _, _ in out for r in s]).to_csv(RESULTS / "f01-sweep.csv", index=False)
    pd.DataFrame([r for _, a, _ in out for r in a]).to_csv(RESULTS / "f01-actions.csv", index=False)
    pd.DataFrame([r for _, _, e in out for r in e]).to_csv(RESULTS / "f01-entropy.csv", index=False)
    print("wrote results/f01-sweep.csv, f01-actions.csv, f01-entropy.csv")


if __name__ == "__main__":
    main()
