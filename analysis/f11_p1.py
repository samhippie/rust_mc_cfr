"""Topic 11 follow-up 3: is P1's 69% robust to the trees' randomness, to choosing the features
inside each held-out family, and to dropping the redundant traits?

    python analysis/f11_p1.py           runs everything (about 10 minutes on 8 processes)
    python analysis/f11_p1.py tables    rebuilds results/f11-p1.md from results/f11-p1*.csv(.gz)

The setup is analysis/t11_predict.py's, imported unchanged (Phase 6's features, E4's targets,
one model per configuration, leave one family out, 'within 3x' over (game, configuration)
pairs on the 192 mixed games). Missing values are filled with the column's median over all
276 games, as there.

Fixed before computing:

Settings of the boosted trees (P1's own trees are deterministic: random_state 0, no
subsampling, so a second seed of them changes nothing):
  S0     Phase 6's HistGradientBoostingRegressor as in t11_predict.py (reproduces 0.6879).
  S1     row subsampling inside the boosting: sklearn's GradientBoostingRegressor with the same
         size settings (300 trees, learning rate 0.05, at most 15 leaves, at least 8 rows a
         leaf) and subsample 0.8, seeds 1-5 (random_state). S1-ref is the same with
         subsample 1.0 (no row sampling), so that the change of learner is seen apart from
         the seeds.
  S2     Phase 6's HGB unchanged, each (held-out family, configuration) model fitted on a
         random 80% of its training rows (without replacement), seeds 1-5
         (numpy default_rng([seed, fold, configuration])).
Feature sets:
  tree, tree+t1         t11_predict.py's (P1's set is tree+t1)
  reduced-db            tree + one flatness trait + the mixing and revelation traits:
                        flatness = log delta_b at the LP's interior equilibrium (t06-traits,
                        star_int; P2's highest flatness loading, -0.91); mixing = t1 mix_share,
                        belief_H, belief_Hn; revelation = t1 log evpi, evpi_max, G, G_p1, G_p2
                        (P2's mixing and revelation components, as measured at cfr100)
  reduced-sharp         the same with the sharpness rank (results/sharpness.csv, E10) as the
                        flatness trait
  reduced-none          the same with no flatness trait (what the flatness trait adds)
  delta_b and sharpness exist only on the 136 LP games (an LP solve, so not 'cheap'); the
  other 140 are median-filled, as Phase 6 fills missing values.
Nested feature selection (S0 trees), inside each held-out family F, using only the six other
families, scored by an inner leave-one-family-out over those six (within 3x on their mixed
games); the chosen set is then fitted on all six and predicts F:
  N1     choose one of the probe-free sets t11_predict.py tried: tree, tree+t1, tree+t1-noG,
         tree+t1+noise (the exact noise ratio is a full pass, not a sampled probe; the average's
         own NashConv is left out, since Phase 6 counts it as a probe feature)
  N2     backward elimination over the eight tier-1 groups of tree+t1 (gaps, belief entropy,
         EVPI, supports, mix share, luck, G, O; tree features always kept): drop the group whose
         removal raises the inner score most, while some removal raises it at all
Deciding numbers (the follow-up's prediction):
  - the median over S1's five seeds and over S2's five seeds of tree+t1's within 3x: P1 stands
    if it is at least 65%; against if it falls below 65% (reported for both settings);
  - reduced-db against tree+t1 under S0: within 2 points supports, a loss of more than 5
    points is against (reduced-sharp is the alternative reading, reported beside it);
  - N1 and N2 are reported against the same 65% line.

Writes results/f11-p1.csv (one row per setting, seed and feature set), f11-p1-nested.csv (per
held-out family: the chosen set or groups and its score) and f11-p1.md.
"""

import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
SEEDS = [1, 2, 3, 4, 5]
JOBS = int(os.environ.get("JOBS", "8"))


def base():
    spec = importlib.util.spec_from_file_location("t11_predict", HERE / "t11_predict.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = base()
X, Y, CONFIGS, FAMILIES, DEGEN = B.X, B.Y, B.configs, B.families, B.degenerate
MIXED = X.index[~DEGEN]
FAMS = sorted(FAMILIES.unique())

# ---------------------------------------------------------------- the extra columns
_t6 = pd.read_csv(RESULTS / "t06-traits.csv.gz")
_t6 = _t6[_t6.profile == "star_int"].set_index("game")
X["lp_log_delta_b"] = pd.Series(B.lg(_t6["delta_b"]), index=_t6.index).reindex(X.index)
_sh = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")["sharpness"]
X["lp_sharp_rank"] = _sh.rank(pct=True).reindex(X.index)
COVER = {c: int(X[c].notna().sum()) for c in ["lp_log_delta_b", "lp_sharp_rank"]}
for c in ["lp_log_delta_b", "lp_sharp_rank"]:
    X[c] = X[c].fillna(X[c].median())

MIX = ["t1_mix_share", "t1_belief_H", "t1_belief_Hn"]
REV = ["t1_log_evpi", "t1_log_evpi_max", "t1_log_G", "t1_log_G_p1", "t1_log_G_p2"]
TREE = B.TREE
SETS = {
    "tree": TREE,
    "tree+t1": B.TIERS["tree+t1"],
    "tree+t1-noG": B.TIERS["tree+t1-noG"],
    "tree+t1+noise": B.TIERS["tree+t1+noise"],
    "reduced-db": TREE + ["lp_log_delta_b"] + MIX + REV,
    "reduced-sharp": TREE + ["lp_sharp_rank"] + MIX + REV,
    "reduced-none": TREE + MIX + REV,
}
GROUPS = {
    "gaps": ["t1_gap_near_0.01", "t1_gap_near_0.001", "t1_log_gap_median", "t1_log_gap_mean"],
    "belief": ["t1_belief_H", "t1_belief_Hn"],
    "evpi": ["t1_log_evpi", "t1_log_evpi_max"],
    "supports": ["t1_support_played", "t1_support_wouldbe", "t1_support_wouldbe_1e-2"],
    "mix": ["t1_mix_share"],
    "luck": ["t1_luck"],
    "G": ["t1_log_G", "t1_log_G_p1", "t1_log_G_p2"],
    "O": ["t1_O", "t1_O_ratio"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(set(B.TIERS["tree+t1"]) - set(TREE))
N1_POOL = ["tree", "tree+t1", "tree+t1-noG", "tree+t1+noise"]
MAIN_SETS = ["tree", "tree+t1", "reduced-db", "reduced-sharp", "reduced-none"]


def model(setting, seed):
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
    if setting in ("S0", "S2"):
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=8,
                                             l2_regularization=1.0, random_state=0)
    sub = 1.0 if setting == "S1-ref" else 0.8
    return GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=8,
                                     subsample=sub, random_state=seed)


def predict(cols, train, test, setting="S0", seed=0, fold=0):
    out = pd.DataFrame(index=test, columns=CONFIGS, dtype=float)
    for j, c in enumerate(CONFIGS):
        y = Y.loc[train, c].dropna()
        rows = y.index
        if setting == "S2":
            rng = np.random.default_rng([seed, fold, j])
            rows = rows[np.sort(rng.choice(len(rows), size=int(round(0.8 * len(rows))), replace=False))]
        m = model(setting, seed).fit(X.loc[rows, cols], y.loc[rows])
        out[c] = m.predict(X.loc[test, cols])
    return out


def within3(p, rows):
    e = (p.loc[rows] - Y.loc[rows]).stack().abs()
    return float((e <= B.FACTOR3).mean())


def lofo(cols, games, setting="S0", seed=0):
    """leave one family out over `games`; predictions for all of them"""
    fam = FAMILIES.loc[games]
    parts = []
    for k, f in enumerate(sorted(fam.unique())):
        test = fam.index[fam == f]
        train = fam.index[fam != f]
        parts.append(predict(cols, train, test, setting, seed, k))
    return pd.concat(parts).reindex(games)


def one_eval(job):
    setting, seed, name = job
    p = lofo(SETS[name], X.index, setting, seed)
    row = {"setting": setting, "seed": seed, "features": name, "n features": len(SETS[name]),
           "within 3x, mixed": round(within3(p, MIXED), 4)}
    for f in FAMS:
        m = FAMILIES.index[(FAMILIES == f) & ~DEGEN]
        row[f] = round(within3(p, m), 4) if len(m) else np.nan
    return row


def inner_score(cols, train):
    p = lofo(cols, train)
    return within3(p, train.intersection(MIXED))


def one_nested(job):
    kind, k = job
    f = FAMS[k]
    test = FAMILIES.index[FAMILIES == f]
    train = FAMILIES.index[FAMILIES != f]
    trail = []
    if kind == "N1":
        scores = {name: inner_score(SETS[name], train) for name in N1_POOL}
        chosen = max(N1_POOL, key=lambda n: (scores[n], -N1_POOL.index(n)))
        cols = SETS[chosen]
        trail = [f"{n} {scores[n]:.4f}" for n in N1_POOL]
        label = chosen
    else:
        keep = list(GROUPS)
        cols_of = lambda gs: TREE + sum((GROUPS[g] for g in gs), [])  # noqa: E731
        best = inner_score(cols_of(keep), train)
        trail.append(f"all {best:.4f}")
        while keep:
            trial = {g: inner_score(cols_of([h for h in keep if h != g]), train) for g in keep}
            g = max(keep, key=lambda h: (trial[h], -keep.index(h)))
            if trial[g] <= best:
                break
            best = trial[g]
            keep.remove(g)
            trail.append(f"-{g} {best:.4f}")
        cols = cols_of(keep)
        label = "+".join(keep) if keep else "(tree only)"
    p = predict(cols, train, test, "S0", 0, k)
    return {"kind": kind, "held out": f, "chosen": label, "inner trail": "; ".join(trail), "pred": p}


def run():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [("S0", 0, n) for n in MAIN_SETS] + [("S1-ref", 0, n) for n in MAIN_SETS]
    jobs += [(s, seed, n) for s in ("S1", "S2") for seed in SEEDS for n in MAIN_SETS]
    nested = [(kind, k) for kind in ("N1", "N2") for k in range(len(FAMS))]
    with Pool(JOBS, initializer=lower_priority) as pool:
        nest = pool.map_async(one_nested, nested, chunksize=1)
        rows = pool.map(one_eval, jobs, chunksize=1)
        nest = nest.get()
    pd.DataFrame(rows).to_csv(RESULTS / "f11-p1.csv", index=False)
    nrows = []
    for kind in ("N1", "N2"):
        parts = [r for r in nest if r["kind"] == kind]
        p = pd.concat([r["pred"] for r in parts]).reindex(X.index)
        total = within3(p, MIXED)
        for r in parts:
            m = FAMILIES.index[(FAMILIES == r["held out"]) & ~DEGEN]
            nrows.append({"kind": kind, "held out": r["held out"], "chosen": r["chosen"], "inner trail": r["inner trail"],
                          "within 3x, mixed (family)": round(within3(p, m), 4) if len(m) else np.nan,
                          "within 3x, mixed (all)": round(total, 4)})
    pd.DataFrame(nrows).to_csv(RESULTS / "f11-p1-nested.csv", index=False)


def lower_priority():
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def pct(v):
    return f"{100 * v:.1f}%"


def tables():
    sys.path.insert(0, str(HERE))
    from curves import markdown
    d = pd.read_csv(source("f11-p1.csv"))
    n = pd.read_csv(source("f11-p1-nested.csv"))
    out = ["# Topic 11 follow-up 3: P1's robustness\n",
           "Written by analysis/f11_p1.py. Within 3x over (game, configuration) pairs on the 192 mixed games, trees, "
           "leave one family out (t11_predict.py's protocol). S0 = Phase 6's trees (deterministic); S1 = sklearn's "
           "GradientBoostingRegressor with row subsampling 0.8 inside the boosting, seeds 1-5 (S1-ref: subsample 1.0); "
           "S2 = Phase 6's trees, each model fitted on a random 80% of its training rows, seeds 1-5. "
           f"delta_b and the sharpness rank exist on {COVER['lp_log_delta_b']} and {COVER['lp_sharp_rank']} of the 276 "
           "games (the LP games) and are median-filled elsewhere.\n"]
    rows = []
    for name in MAIN_SETS:
        r = {"features": name, "n": int(d[d.features == name]["n features"].iloc[0])}
        for s in ("S0", "S1-ref"):
            r[s] = pct(d[(d.setting == s) & (d.features == name)]["within 3x, mixed"].iloc[0])
        for s in ("S1", "S2"):
            v = d[(d.setting == s) & (d.features == name)]["within 3x, mixed"]
            r[f"{s} median"] = pct(v.median())
            r[f"{s} range"] = f"{pct(v.min())}-{pct(v.max())}"
        rows.append(r)
    t = pd.DataFrame(rows)
    out.append("## Within 3x by setting\n\n" + markdown(t, list(t.columns)) + "\n")
    rows = []
    for s in ("S1", "S2"):
        for seed in SEEDS:
            x = d[(d.setting == s) & (d.seed == seed)].set_index("features")["within 3x, mixed"]
            rows.append({"setting": s, "seed": seed, **{k: pct(x[k]) for k in MAIN_SETS},
                         "reduced-db - tree+t1": f"{100 * (x['reduced-db'] - x['tree+t1']):+.1f}",
                         "reduced-sharp - tree+t1": f"{100 * (x['reduced-sharp'] - x['tree+t1']):+.1f}"})
    t = pd.DataFrame(rows)
    out.append("## Per seed\n\n" + markdown(t, list(t.columns)) + "\n")
    s0 = d[d.setting == "S0"].set_index("features")
    t = s0[FAMS].T.map(pct) if hasattr(s0, "map") else s0[FAMS].T.applymap(pct)
    t = t[MAIN_SETS].reset_index().rename(columns={"index": "family"})
    out.append("## Per held-out family, S0 (mixed games)\n\n" + markdown(t, list(t.columns)) + "\n")
    nn = n.copy()
    nn["within 3x, mixed (family)"] = [pct(v) if pd.notna(v) else "-" for v in nn["within 3x, mixed (family)"]]
    out.append("## Nested feature selection (S0 trees)\n\n"
               + "".join(f"- {k}: within 3x over all mixed games **{pct(n[n.kind == k]['within 3x, mixed (all)'].iloc[0])}**\n"
                         for k in ("N1", "N2"))
               + "\n" + markdown(nn[["kind", "held out", "chosen", "within 3x, mixed (family)", "inner trail"]],
                                 ["kind", "held out", "chosen", "within 3x, mixed (family)", "inner trail"]) + "\n")
    tried = len(MAIN_SETS) * (2 + 2 * len(SEEDS))
    out.append(f"Counted: {len(MAIN_SETS)} feature sets x 12 settings (S0, S1-ref, S1 x 5 seeds, S2 x 5 seeds) = {tried} "
               f"leave-one-family-out scores, plus N1 (a choice among {len(N1_POOL)} sets) and N2 (backward elimination over "
               f"{len(GROUPS)} groups), each nested in the 7 held-out families.\n")
    (RESULTS / "f11-p1.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1:] != ["tables"]:
        lower_priority()
        run()
    tables()
