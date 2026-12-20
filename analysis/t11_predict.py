"""Topic 11, P1: do tier-1 traits at a 100-iteration CFR average, added to the tree's
features, predict E4's results as well as Phase 6's probe runs?

    python analysis/t11_predict.py

Phase 6's protocol unchanged (analysis/predict.py, copied here because that script runs
everything at import): the target is log10 of NashConv over the range at 10^8 nodes per game
and E4 configuration; gradient-boosted trees, one per configuration, the same settings;
scored leave-one-family-out; 'within 3x' is the share of (game, configuration) predictions
within a factor of 3, on the 192 mixed games. Missing values are filled with the column's
median over all 276 games, as Phase 6 does.

Feature sets (fixed before scoring):
  tree               Phase 6's tree tier (its 43%)
  solved, probe      Phase 6's other tiers, as a check that the copy reproduces 63% and 79%
  tree+t1            P1's set: tree + the tier-1 traits at the CFR average after 100
                     iterations: results/t11-traits.csv (action gaps, belief entropy, EVPI,
                     supports, mix share, clairvoyant gain G), coupling O (results/t07-
                     coupling.csv for the mixed games, t11-coupling-degenerate.csv for the
                     rest) and luck share (results/t08-games.csv, profile cfr100)
  tree+t1-noG        the same without G and O (topic 01's traits and luck only)
  tree+t1+noise      + topic 08's exact noise ratio var_oracle / signal at cfr100 (not a
                     sampled probe, but a full pass with the oracle)
  tree+t1+nc100      + that average's own NashConv (Phase 6 counts it as a probe feature)
  probe+t1           Phase 6's probe tier + the tier-1 traits
P1's deciding number is tree+t1's within 3x on the mixed games, leave a family out.

Writes results/t11-predict.md (and the per-row CSV t11-predict.csv).
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from curves import at_budget, load, markdown  # noqa: E402

RESULTS = ROOT / "results"
FLOOR = 1e-15
KEY = "nc_1e+08"
FACTOR3 = np.log10(3)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def lg(x):
    return np.log10(np.maximum(np.asarray(x, float), FLOOR))


# ------------------------------------------------------------------ Phase 6's features (copied)
targets = pd.read_csv(RESULTS / "e4-targets.csv")
targets["y"] = lg(targets[KEY])
configs = list(dict.fromkeys(targets.sort_values("config")["config"]))
games = targets.drop_duplicates("game").set_index("game")[["family", "degenerate"]]

f = pd.read_csv(RESULTS / "features.csv").set_index("game")
X = pd.DataFrame(index=f.index)
TREE = []
for c in ["nodes", "infosets", "actions", "sequences_p1", "sequences_p2", "histories_per_infoset", "max_histories",
          "m_max", "es_nodes", "es_share", "uniform_std", "uniform_abs", "uniform_nash_conv"]:
    X["log_" + c] = lg(f[c])
    TREE.append("log_" + c)
for c in ["mean_actions", "max_actions", "depth", "chance_share", "chance_branching", "uniform_mean", "uniform_draw",
          "uniform_length"]:
    X[c] = f[c]
    TREE.append(c)
X["log_bound_es"] = lg(f["m_max"] * np.sqrt(f["max_actions"])) + 0.5 * lg(f["es_nodes"]) - 4
X["log_bound_os"] = lg(f["m_max"] * np.sqrt(f["max_actions"])) + 0.5 * lg(f["uniform_length"] + 1) - 4
TREE += ["log_bound_es", "log_bound_os"]
SOLVED = []
for c in ["value", "mix_share", "mix_share_all", "entropy", "support", "gap_near", "gap_max"]:
    X[c] = f[c]
    SOLVED.append(c)
for c in ["gap_median", "gap_mean", "reach_min"]:
    X["log_" + c] = lg(f[c])
    SOLVED.append("log_" + c)
PROBE = []
for c in ["cfr_nc_10", "cfr_nc_100", "cfr_nc_end", "cfr_last_end", "pdcfr_nc_100", "pdcfr_last_end"]:
    X["log_" + c] = lg(f[c])
    PROBE.append("log_" + c)
corpus = pd.read_csv(RESULTS / "e4-corpus.csv")
corpus["range"] = corpus["payoff_max"] - corpus["payoff_min"]
rng = corpus.set_index("game")["range"]
runs = load(source("probe-runs.csv"))
early = at_budget(runs, 1e6)
early["config"] = [f"{r} {e}" + ("" if str(b) == "1" else f" @{b}") for r, e, b in zip(early["rule"], early["estimator"], early["batch"])]
early = early.groupby(["game", "config"])["value"].median().unstack()
for c in early.columns:
    name = "log_probe_" + c.replace(" ", "_").replace(":", "-").replace("/", "-").replace("@", "")
    X[name] = lg(early[c] / rng.reindex(early.index))
    PROBE.append(name)
var = pd.read_csv(RESULTS / "probe-variance.csv")
for (est, warm), g in var.groupby(["estimator", "warm"]):
    g = g.set_index("game")
    tag = f"{est.split(':')[0].split('/')[0]}_{warm}"
    X[f"log_noise_{tag}"] = lg(g["variance"] / g["signal"].clip(lower=1e-300))
    X[f"log_root_var_{tag}"] = lg(g["root_variance"] / rng.reindex(g.index) ** 2)
    PROBE += [f"log_noise_{tag}", f"log_root_var_{tag}"]

# ------------------------------------------------------------------ tier-1 traits at cfr100
t = pd.read_csv(source("t11-traits.csv")).set_index("game").reindex(X.index)
T1 = []
for c in ["mix_share", "gap_near_0.01", "gap_near_0.001", "belief_H", "belief_Hn", "support_played", "support_wouldbe",
          "support_wouldbe_1e-2"]:
    X["t1_" + c] = t[c]
    T1.append("t1_" + c)
for c in ["gap_median", "gap_mean", "evpi", "evpi_max"]:
    X["t1_log_" + c] = lg(t[c])
    T1.append("t1_log_" + c)
GO = []
for c in ["G", "G_p1", "G_p2"]:
    X["t1_log_" + c] = lg(t[c])
    GO.append("t1_log_" + c)
coup = pd.concat([pd.read_csv(RESULTS / "t07-coupling.csv"), pd.read_csv(source("t11-coupling-degenerate.csv"))])
coup = coup.drop_duplicates("game").set_index("game").reindex(X.index)
X["t1_O"] = coup["cfr100_O"]
X["t1_O_ratio"] = coup["cfr100_ratio"]
GO += ["t1_O", "t1_O_ratio"]
t8 = pd.read_csv(RESULTS / "t08-games.csv.gz")
t8 = t8[t8.profile == "cfr100"].set_index("game").reindex(X.index)
X["t1_luck"] = t8["luck_chance"]
T1.append("t1_luck")
X["log_oracle_noise"] = lg(t8["var_oracle"] / t8["signal"].clip(lower=1e-300))
X["log_cfr100_nc"] = lg(t["nash_conv"] / t["range"])

TIERS = {
    "tree": TREE,
    "solved": TREE + SOLVED,
    "probe": TREE + SOLVED + PROBE,
    "tree+t1": TREE + T1 + GO,
    "tree+t1-noG": TREE + T1,
    "tree+t1+noise": TREE + T1 + GO + ["log_oracle_noise"],
    "tree+t1+nc100": TREE + T1 + GO + ["log_cfr100_nc"],
    "tree+t1+noise+nc100": TREE + T1 + GO + ["log_oracle_noise", "log_cfr100_nc"],
    "probe+t1": TREE + SOLVED + PROBE + T1 + GO,
}
missing = {c: int(X[c].isna().sum()) for c in T1 + GO + ["log_oracle_noise", "log_cfr100_nc"] if X[c].isna().any()}
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
Y = targets.pivot_table(index="game", columns="config", values="y").reindex(X.index)
families = games["family"].reindex(X.index)
degenerate = games["degenerate"].reindex(X.index).astype(bool)


def make(model):
    if model == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=8,
                                         l2_regularization=1.0, random_state=0)


def predict(model, tier, train, test):
    out = pd.DataFrame(index=test, columns=configs, dtype=float)
    for c in configs:
        y = Y.loc[train, c].dropna()
        m = make(model).fit(X.loc[y.index, TIERS[tier]], y)
        out[c] = m.predict(X.loc[test, TIERS[tier]])
    return out


def family_splits():
    for fam in sorted(families.unique()):
        yield fam, families.index[families != fam], families.index[families == fam]


def errors(p, rows):
    e = (p.loc[rows] - Y.loc[rows]).stack().abs()
    return e.median(), (e <= FACTOR3).mean()


def main():
    rows, per_family = [], []
    mixed = X.index[~degenerate]
    for model in ["trees", "ridge"]:
        for tier in TIERS:
            p = pd.concat([predict(model, tier, tr, te) for _, tr, te in family_splits()]).reindex(X.index)
            a, b = errors(p, X.index)
            c, d = errors(p, mixed)
            rows.append({"model": model, "features": tier, "n features": len(TIERS[tier]), "median error": round(a, 3),
                         "within 3x": round(b, 4), "median error, mixed": round(c, 3), "within 3x, mixed": round(d, 4)})
            if model == "trees":
                row = {"features": tier}
                for fam in sorted(families.unique()):
                    m = families.index[(families == fam) & ~degenerate]
                    row[fam] = f"{errors(p, m)[1]:.0%}" if len(m) else "-"
                per_family.append(row)
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "t11-predict.csv", index=False)
    show = table.copy()
    for col in ["within 3x", "within 3x, mixed"]:
        show[col] = [f"{v:.0%}" for v in show[col]]
    pf = pd.DataFrame(per_family)
    out = ["# Topic 11, P1: tier-1 traits as predictors of E4\n",
           "Written by analysis/t11_predict.py. Phase 6's protocol (analysis/predict.py): log10 relative NashConv at 10^8 "
           "nodes per game and E4 configuration, one model per configuration, leave a family out; 'within 3x' over every "
           f"(game, configuration) pair; mixed = the {len(mixed)} games that aren't degenerate. Tier-1 traits are measured "
           "at plain CFR's average after 100 full iterations (results/t11-traits.csv, t07/t11 coupling, t08 luck).\n",
           f"Missing tier-1 values before median fill: {missing or 'none'}.\n",
           "## Accuracy, leave a family out\n\n" + markdown(show, list(show.columns)) + "\n",
           "## Within 3x per held-out family (trees, mixed games)\n\n" + markdown(pf, list(pf.columns)) + "\n"]
    (RESULTS / "t11-predict.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote results/t11-predict.md")


if __name__ == "__main__":
    main()
