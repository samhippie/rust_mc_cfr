"""Phase 6: predicting E4's sampled results from a game's features, and picking a
configuration with the predictions.

    python analysis/predict.py      (the analysis venv: pandas, matplotlib, scikit-learn)

Reads results/e4-targets.csv (E4's results per game and configuration), e4-sampled.csv,
features.csv, probe-runs.csv and probe-variance.csv (experiments/features.py), or their .gz.
Writes
results/predict-tables.md and results/plots/predict-*.png.

The target is log10 of NashConv over the payoff range at 10^8 nodes (median over E4's
seeds), per game and configuration, floored at 1e-15. Feature tiers, by what they cost:

    tree     the tree alone
    solved   + a solved game's features
    probe    + plain CFR's first full-width iterations and short sampled runs (other seeds
             than E4's) and the sampled regrets' variance

Models, one per configuration: the per-configuration mean (knows nothing of the game), the
MCCFR bound's shape with one constant per configuration, ridge regression and gradient-
boosted trees. They are scored leave-one-family-out (fit on six families, predict the
seventh) and by 5-fold cross-validation over games.
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from curves import at_budget, load, markdown  # noqa: E402

RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
FLOOR = 1e-15
KEY = "nc_1e+08"
FACTOR3 = np.log10(3)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def lg(x):
    return np.log10(np.maximum(np.asarray(x, float), FLOOR))


# ------------------------------------------------------------------ data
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
# the bound's shape: M sqrt(A) over the square root of the traversals 1e8 nodes buy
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

TIERS = {"tree": TREE, "solved": TREE + SOLVED, "probe": TREE + SOLVED + PROBE}
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
Y = targets.pivot_table(index="game", columns="config", values="y").reindex(X.index)
families = games["family"].reindex(X.index)
degenerate = games["degenerate"].reindex(X.index).astype(bool)


# ------------------------------------------------------------------ models
def make(model):
    if model == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=8,
                                         l2_regularization=1.0, random_state=0)


def predict(model, tier, train, test, target=None):
    """Predictions for the test games, one column per configuration"""
    target = Y if target is None else target
    out = pd.DataFrame(index=test, columns=configs, dtype=float)
    for c in configs:
        y = target.loc[train, c].dropna()
        if model == "mean":
            out[c] = y.mean()
        elif model == "bound":
            col = "log_bound_os" if " os" in c else "log_bound_es"
            out[c] = (y - X.loc[y.index, col]).mean() + X.loc[test, col]
        else:
            m = make(model).fit(X.loc[y.index, TIERS[tier]], y)
            out[c] = m.predict(X.loc[test, TIERS[tier]])
    return out


def splits(kind):
    if kind == "family":
        for fam in sorted(families.unique()):
            yield fam, families.index[families != fam], families.index[families == fam]
    else:
        for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
            yield k, X.index[a], X.index[b]


MODELS = [("mean", None), ("bound", None)] + [(m, t) for m in ["ridge", "trees"] for t in TIERS]
preds = {}
for kind in ["family", "random"]:
    for model, tier in MODELS:
        parts = [predict(model, tier, train, test) for _, train, test in splits(kind)]
        preds[(kind, model, tier)] = pd.concat(parts).reindex(X.index)
    print("predicted", kind, flush=True)


def errors(p, rows):
    e = (p.loc[rows] - Y.loc[rows]).stack().abs()
    return e.median(), (e <= FACTOR3).mean()


def selection(p, rows, default):
    """The chosen configuration's NashConv over the best one's, per game"""
    truth = 10 ** Y.loc[rows]
    best = truth.min(axis=1)
    chosen = p.loc[rows].idxmin(axis=1)
    picked = np.array([truth.loc[g, c] for g, c in chosen.items()])
    fixed = truth[default] if isinstance(default, str) else pd.Series([truth.loc[g, default[g]] for g in rows], index=rows)
    return pd.Series(picked, index=rows) / best, fixed / best


out = ["# Predicting E4\n", "Written by analysis/predict.py. Error is |predicted − actual| in log10 of relative "
       "NashConv at 10^8 nodes, over every game and configuration; 'within 3×' is the share of predictions within a "
       f"factor of 3. Mixed games are the {int((~degenerate).sum())} of {len(degenerate)} that aren't degenerate.\n"]
rows = []
for kind in ["family", "random"]:
    for model, tier in MODELS:
        p = preds[(kind, model, tier)]
        a, b = errors(p, X.index)
        c, d = errors(p, X.index[~degenerate])
        rows.append({"test": "leave a family out" if kind == "family" else "5-fold", "model": model, "features": tier or "",
                     "median error": f"{a:.2f}", "within 3×": f"{b:.0%}", "median error, mixed": f"{c:.2f}", "within 3×, mixed": f"{d:.0%}"})
t = pd.DataFrame(rows)
out.append("## Accuracy\n\n" + markdown(t, list(t.columns)) + "\n")

# per family, leave-one-family-out, the best feature tier of each model
rows = []
for model, tier in [("mean", None), ("bound", None), ("ridge", "tree"), ("ridge", "probe"), ("trees", "tree"), ("trees", "probe")]:
    p = preds[("family", model, tier)]
    row = {"model": model + (f" ({tier})" if tier else "")}
    for fam in sorted(families.unique()):
        mixed = families.index[(families == fam) & ~degenerate]
        row[fam] = f"{errors(p, mixed)[0]:.2f}" if len(mixed) else "-"
    rows.append(row)
t = pd.DataFrame(rows)
out.append("Median error per held-out family, mixed games only:\n\n" + markdown(t, list(t.columns)) + "\n")

# ------------------------------------------------------------------ choosing a configuration
out.append("## Choosing a configuration\n\nFor each held-out game, the configuration with the lowest predicted NashConv, "
           "against the one configuration that does best on the training families (by median ratio to the best), "
           "per game: the chosen configuration's NashConv over the best one's.\n")
rows = []
for kind in ["family", "random"]:
    for model, tier in MODELS:
        if model == "mean":
            continue
        regret, fixed_regret = [], []
        for _, train, test in splits(kind):
            truth = 10 ** Y.loc[train]
            default = (truth.div(truth.min(axis=1), axis=0)).median().idxmin()
            r, fr = selection(preds[(kind, model, tier)], test, default)
            regret.append(r)
            fixed_regret.append(fr)
        r, fr = pd.concat(regret), pd.concat(fixed_regret)
        for label, mask in [("all", slice(None)), ("mixed", ~degenerate.reindex(r.index))]:
            rows.append({"test": "leave a family out" if kind == "family" else "5-fold", "model": model, "features": tier or "",
                         "games": label, "median": f"{r[mask].median():.2f}", "within 1.5×": f"{(r[mask] <= 1.5).mean():.0%}",
                         "worst": f"{r[mask].max():.3g}", "default's median": f"{fr[mask].median():.2f}",
                         "default within 1.5×": f"{(fr[mask] <= 1.5).mean():.0%}"})
t = pd.DataFrame(rows)
out.append(markdown(t, list(t.columns)) + "\n")

# with the game's overall difficulty taken out: each configuration's log NashConv less the
# mean over the twelve on the same game, so the models learn only how configurations differ
relative = Y.sub(Y.mean(axis=1), axis=0)
rows = []
for kind in ["family", "random"]:
    for model, tier in [(m, t) for m in ["ridge", "trees"] for t in TIERS]:
        regret, fixed_regret = [], []
        for _, train, test in splits(kind):
            truth = 10 ** Y.loc[train]
            default = (truth.div(truth.min(axis=1), axis=0)).median().idxmin()
            r, fr = selection(predict(model, tier, train, test, relative), test, default)
            regret.append(r)
            fixed_regret.append(fr)
        r, fr = pd.concat(regret), pd.concat(fixed_regret)
        for label, mask in [("all", slice(None)), ("mixed", ~degenerate.reindex(r.index))]:
            rows.append({"test": "leave a family out" if kind == "family" else "5-fold", "model": model, "features": tier,
                         "games": label, "median": f"{r[mask].median():.2f}", "within 1.5×": f"{(r[mask] <= 1.5).mean():.0%}",
                         "worst": f"{r[mask].max():.3g}", "default's median": f"{fr[mask].median():.2f}",
                         "default within 1.5×": f"{(fr[mask] <= 1.5).mean():.0%}"})
    print("chose", kind, flush=True)
t = pd.DataFrame(rows)
out.append("The same, with models fitted to each configuration's log NashConv less the mean over the twelve on "
           "the same game (how the configurations differ, without the game's overall difficulty):\n\n"
           + markdown(t, list(t.columns)) + "\n")

# ------------------------------------------------------------------ what the bound misses
p = preds[("random", "bound", None)]
resid = (Y - p).loc[~degenerate]
rows = []
for col in TREE + SOLVED + PROBE:
    rho = []
    for c in configs:
        r = resid[c].dropna()
        rho.append(spearmanr(X.loc[r.index, col], r).statistic)
    rows.append({"feature": col, "median ρ": np.nanmedian(rho), "min": np.nanmin(rho), "max": np.nanmax(rho)})
t = pd.DataFrame(rows)
t = t.reindex(t["median ρ"].abs().sort_values(ascending=False).index).head(15)
for c in ["median ρ", "min", "max"]:
    t[c] = t[c].map(lambda x: f"{x:+.2f}")
out.append("## What the bound's shape misses\n\nSpearman correlation of the bound model's residual (actual less "
           "predicted, mixed games) with each feature, over the twelve configurations; the 15 strongest:\n\n"
           + markdown(t, list(t.columns)) + "\n")

# the bound's fit itself: is the slope in M sqrt(A) right?
rows = []
for c in configs:
    col = "log_bound_os" if " os" in c else "log_bound_es"
    y = Y.loc[~degenerate, c].dropna()
    x = X.loc[y.index, col]
    slope, icpt = np.polyfit(x, y, 1)
    rows.append({"config": c, "slope": f"{slope:.2f}", "ρ": f"{spearmanr(x, y).statistic:.2f}"})
t = pd.DataFrame(rows)
out.append("The bound's term against the actual log NashConv on mixed games (the bound says slope 1):\n\n"
           + markdown(t, list(t.columns)) + "\n")

# ------------------------------------------------------------------ degenerate games
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

rows = []
for tier in ["tree", "solved"]:
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    hit = cross_val_predict(clf, X[TIERS[tier]], degenerate, cv=KFold(5, shuffle=True, random_state=0))
    rows.append({"features": tier, "accuracy": f"{(hit == degenerate).mean():.0%}"})
rows.append({"features": "plain CFR's last iterate below 1e-12 after 1,000 iterations",
             "accuracy": f"{((f['cfr_last_end'].reindex(X.index) < 1e-12) == degenerate).mean():.0%}"})
rows.append({"features": "the solved equilibrium mixes nowhere on its path",
             "accuracy": f"{((f['mix_share'].reindex(X.index) == 0) == degenerate).mean():.0%}"})
t = pd.DataFrame(rows)
out.append(f"## Spotting a degenerate game\n\n5-fold accuracy (always guessing 'mixed' scores {(~degenerate).mean():.0%}):\n\n"
           + markdown(t, list(t.columns)) + "\n")

(RESULTS / "predict-tables.md").write_text("\n".join(out), encoding="utf-8")

# ------------------------------------------------------------------ plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True, sharex=True, sharey=True)
mixed = X.index[~degenerate]
for ax, (model, tier) in zip(axes, [("bound", None), ("ridge", "tree"), ("trees", "probe")]):
    p = preds[("family", model, tier)]
    for fam in sorted(families.unique()):
        rows_ = mixed[families.loc[mixed] == fam]
        ax.scatter(Y.loc[rows_].stack(), p.loc[rows_].stack(), s=4, alpha=0.5, label=fam)
    lo, hi = -7, -1
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title(f"{model}" + (f" ({tier} features)" if tier else "") + ", family held out")
    ax.set_xlabel("actual log10 relative NashConv at 1e8 nodes")
axes[0].set_ylabel("predicted")
axes[0].legend(markerscale=3, fontsize=8)
fig.savefig(PLOTS / "predict-scatter.png", dpi=100)
plt.close(fig)
print("wrote", RESULTS / "predict-tables.md")

# ------------------------------------------------------------------ reference points for choosing
# How well can one choose at all? (1) The noise ceiling: pick the best configuration on E4's
# seeds 1-2 and score it on seeds 3-5. (2) The probe pick: the best of the three configurations
# probed at 10^6 nodes on seeds 101-103, scored at 10^8 on E4's seeds.
sampled = load(source("e4-sampled.csv"))
v = at_budget(sampled.drop_duplicates(subset=["game", "rule", "estimator", "batch", "seed", "touches"]), 1e8)
v["config"] = [f"{r} {e}" + ("" if str(b) == "1" else f" @{b}") for r, e, b in zip(v["rule"], v["estimator"], v["batch"])]
v["half"] = np.where(v["seed"] <= 2, "a", "b")
half = v.groupby(["game", "config", "half"])["value"].median().unstack(["half", "config"])
a, b = half["a"].reindex(X.index), half["b"].reindex(X.index)
ceiling = pd.Series([b.loc[g, a.loc[g].idxmin()] for g in X.index], index=X.index) / b.min(axis=1)
truth = 10 ** Y
probe_cols = [c for c in early.columns]
pick = early.reindex(X.index)[probe_cols].idxmin(axis=1)
probe_pick = pd.Series([truth.loc[g, pick[g]] for g in X.index], index=X.index) / truth.min(axis=1)
default_b = b["dcfr:2:0.5:1 os:0.6/predict @1000"] / b.min(axis=1)
rows = []
for label, r in [("noise ceiling: best on seeds 1-2, scored on 3-5", ceiling),
                 ("the default (dcfr:2:0.5:1 os/predict @1000), scored on 3-5", default_b),
                 ("probe pick: best of the 3 probed configurations at 10^6 nodes", probe_pick)]:
    for games_label, mask in [("all", slice(None)), ("mixed", ~degenerate)]:
        rows.append({"choice": label, "games": games_label, "median": f"{r[mask].median():.2f}",
                     "within 1.5×": f"{(r[mask] <= 1.5).mean():.0%}", "worst": f"{r[mask].max():.3g}"})
t = pd.DataFrame(rows)
out.append("## Reference points for choosing\n\nThe noise ceiling scores a choice made on two of E4's seeds against "
           "the other three, so it shows how much of the 'best' configuration is noise. The probe pick runs "
           "three configurations for 10^6 nodes each on other seeds and keeps the best:\n\n"
           + markdown(t, list(t.columns)) + "\n")
(RESULTS / "predict-tables.md").write_text("\n".join(out), encoding="utf-8")
print("reference points written")

# ------------------------------------------------------------------ which features the trees use
# Permutation importance on held-out folds (5-fold), for the probe-tier trees: how much the
# median error grows when a feature's values are shuffled, averaged over the configurations.
from sklearn.inspection import permutation_importance  # noqa: E402

cols = TIERS["probe"]
imp = pd.Series(0.0, index=cols)
for c in configs:
    y = Y[c].dropna()
    for train, test in KFold(5, shuffle=True, random_state=0).split(y):
        tr, te = y.index[train], y.index[test]
        m = make("trees").fit(X.loc[tr, cols], y.loc[tr])
        r = permutation_importance(m, X.loc[te, cols], y.loc[te], n_repeats=3, random_state=0,
                                   scoring="neg_median_absolute_error")
        imp += pd.Series(r.importances_mean, index=cols) / (5 * len(configs))
t = imp.sort_values(ascending=False).head(12).reset_index()
t.columns = ["feature", "error added"]
t["error added"] = t["error added"].map(lambda x: f"{x:.3f}")
out.append("## Which features the trees use\n\nPermutation importance for the trees with every feature, on held-out "
           "folds: how much shuffling a feature adds to the median error (log10), averaged over the twelve "
           "configurations; the 12 largest:\n\n" + markdown(t, list(t.columns)) + "\n")
(RESULTS / "predict-tables.md").write_text("\n".join(out), encoding="utf-8")
print("importance written")
