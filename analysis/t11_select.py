"""Topic 11, P4: a small decision tree on topic 08's traits (predicted variance-to-signal and
the rare-payoff measures) against E8's probe rule, for the sampled rules' two choices.

    python analysis/t11_select.py

Fixed before computing.

Features (topic 08, results/t08-games.csv, the CFR average after 100 full iterations, no
sampled probe): log10 of the oracle variance over the signal (r_oracle), log10 rare_lit,
log10 rare_max. The probe is E8's: os:0.6/predict's variance over signal after 10,000
traversals (analysis/e8.py noise()).

Trees: every tree of depth 1 or 2 over these features, thresholds halfway between the fitting
games' values, a leaf picking one of the two options; fitted by the lowest geometric mean
(mean log ratio to the default) on the fitting games, ties to the shallower tree and then to
the first found. The probe rule is a depth-1 tree on the probe alone, fitted the same way.

(a) The guess: `/predict` or `/guess:base:0.3` (E8's choice). Fitted on E7's selection games
    (seeds 1-5), scored on E5's held-out games (seeds 11-15), as E8 and topic 08's P5 did.
    Ratios to the default dcfr:2:0.5:1 rule.
(b) The estimator: E4's `dcfr:2:0.5:1 os:0.6/predict @1000` (the default) or `dcfr:2:0.5:1
    es/predict @1000`, NashConv at 10^8 nodes (median of E4's seeds), on E4's 192 mixed
    games; fitted on half A, scored on half B (E9's split, analysis/e10.py).

P4 holds if the depth <= 2 trait tree's held-out geometric mean is within 1.1x of the probe rule's
or better, and its worst no worse than 1.5x the probe's worst; fails if clearly worse.

Writes results/t11-select.md.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import e7  # noqa: E402
import e8  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis"))
from curves import markdown  # noqa: E402

RESULTS = ROOT / "results"
DEFAULT, ES = "dcfr:2:0.5:1 os:0.6/predict @1000", "dcfr:2:0.5:1 es/predict @1000"


def lg(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-15))


def halves(games):
    import random
    shuffled = sorted(games)
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def features():
    g = pd.read_csv(RESULTS / "t08-games.csv.gz")
    q = g[g.profile == "cfr100"].set_index("game")
    return pd.DataFrame({"oracle": lg(q.var_oracle / q.signal), "rare_lit": lg(q.rare_lit), "rare_max": lg(q.rare_max)},
                        index=q.index)


def cuts(x):
    v = np.unique(x.dropna().values)
    return list((v[1:] + v[:-1]) / 2)


class Tree:
    """depth 1: (f, t, left, right); depth 2: (f, t, subtree or leaf, subtree or leaf)"""

    def __init__(self, spec):
        self.spec = spec

    def pick(self, X):
        def go(node, row):
            if isinstance(node, int):
                return node
            f, t, lo, hi = node
            v = row[f]
            return go(lo if (not np.isnan(v) and v < t) else hi, row)
        return pd.Series([go(self.spec, X.loc[i]) for i in X.index], index=X.index)

    def text(self, names):
        def go(node):
            if isinstance(node, int):
                return names[node]
            f, t, lo, hi = node
            return f"({f} < {t:.2f} ? {go(lo)} : {go(hi)})"
        return go(self.spec)


def fit(X, scores, feats, depth):
    """scores: DataFrame, one column per option (log ratio to the default); the tree with the
    lowest mean, by exhaustive search"""
    opts = list(range(scores.shape[1]))
    S = scores.values
    best = (np.inf, None)

    def value(choice):
        return S[np.arange(len(S)), choice].mean()

    for o in opts:  # depth 0
        v = value(np.full(len(S), o))
        if v < best[0] - 1e-12:
            best = (v, o)
    for f in feats:
        x = X[f].values
        for t in cuts(X[f]):
            left = ~np.isnan(x) & (x < t)
            for a, b in itertools.product(opts, opts):
                v = value(np.where(left, a, b))
                if v < best[0] - 1e-12:
                    best = (v, (f, t, a, b))
    if depth >= 2:
        for f in feats:
            x = X[f].values
            for t in cuts(X[f]):
                left = ~np.isnan(x) & (x < t)
                parts = []
                for side in (left, ~left):
                    sub = (np.inf, None)
                    idx = np.where(side)[0]
                    if len(idx) == 0:
                        parts.append((0.0, 0))
                        continue
                    for o in opts:
                        v = S[idx, o].sum()
                        if v < sub[0] - 1e-12:
                            sub = (v, o)
                    for f2 in feats:
                        x2 = X[f2].values[idx]
                        for t2 in cuts(X[f2].iloc[idx]):
                            l2 = ~np.isnan(x2) & (x2 < t2)
                            for a, b in itertools.product(opts, opts):
                                v = S[idx, np.where(l2, a, b)].sum()
                                if v < sub[0] - 1e-12:
                                    sub = (v, (f2, t2, a, b))
                    parts.append(sub)
                v = (parts[0][0] + parts[1][0]) / len(S)
                if v < best[0] - 1e-12:
                    best = (v, (f, t, parts[0][1], parts[1][1]))
    return Tree(best[1]), best[0]


def summary(name, chosen, extra=""):
    lo, hi = e8.boot(chosen)
    return {"choice": name, "geo. mean": f"{10 ** chosen.mean():.2f}", "95% interval": f"{10 ** lo:.2f}-{10 ** hi:.2f}",
            "worst": f"{10 ** chosen.max():.2f}", "note": extra}


def part_a(X):
    sel = e8.table(e7.selection_scores())[e8.NAMES]
    _, held = e5.panel_and_held_out()
    held = [x for x in held if x not in e7.selection_games()]
    test = e8.table(e5.scores(e7.source("e5-confirm.csv"), e7.REFERENCES, held, seeds=range(11, 16)))[e8.NAMES]
    names = ["predict", "guess:base:0.3"]
    probe = e8.noise().rename("probe").to_frame()
    rows, fitted = [], []
    for label, feats, depth, data in [("probe (E8's rule)", ["probe"], 1, probe), ("trait tree, depth 1", list(X.columns), 1, X),
                                      ("trait tree, depth <= 2 (P4)", list(X.columns), 2, X),
                                      ("oracle ratio alone (topic 08 P5)", ["oracle"], 1, X)]:
        s = sel[sel.index.isin(data.dropna().index)]
        tree, v = fit(data.reindex(s.index), s[names], feats, depth)
        pick = tree.pick(data.reindex(test.index))
        chosen = pd.Series([test.loc[g, names[p]] for g, p in pick.items()], index=test.index)
        rows.append(summary(label, chosen, f"{tree.text(names)}; selection {10 ** v:.2f}; picks predict on {(pick == 0).sum()} of {len(test)}"))
        fitted.append((label, chosen))
    for label, x in [("always /predict", test.predict), ("always /guess:base:0.3", test["guess:base:0.3"]),
                     ("the better, afterwards", test[names].min(axis=1))]:
        rows.append(summary(label, x))
    agree = (fitted[0][1] == fitted[2][1]).mean()
    return pd.DataFrame(rows), len(sel), len(test), agree


def part_b(X):
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    mixed = sorted(t[~t.degenerate.astype(bool)].game.unique())
    p = t.pivot_table(index="game", columns="config", values="nc_1e+08").reindex(mixed)
    scores = pd.DataFrame({"os": 0.0, "es": lg(p[ES]) - lg(p[DEFAULT])}, index=p.index)
    A, B = halves(mixed)
    v = pd.read_csv(RESULTS / "probe-variance.csv")
    v = v[(v.estimator == "os:0.6/predict") & (v.warm == 10_000)].drop_duplicates("game", keep="last").set_index("game")
    probe = pd.DataFrame({"probe": lg(v.variance / v.signal)}, index=v.index)
    names = ["os (default)", "es"]
    rows, picks = [], {}
    for label, feats, depth, data in [("probe threshold", ["probe"], 1, probe), ("trait tree, depth 1", list(X.columns), 1, X),
                                      ("trait tree, depth <= 2 (P4)", list(X.columns), 2, X)]:
        tree, val = fit(data.reindex(A), scores.loc[A], feats, depth)
        pick = tree.pick(data.reindex(B))
        chosen = pd.Series([scores.loc[g].iloc[k] for g, k in pick.items()], index=B)
        rows.append(summary(label, chosen, f"{tree.text(names)}; half A {10 ** val:.2f}; picks es on {(pick == 1).sum()} of {len(B)}"))
        picks[label] = pick
    for label, x in [("always os (default)", scores.loc[B, "os"]), ("always es", scores.loc[B, "es"]),
                     ("the better, afterwards", scores.loc[B].min(axis=1))]:
        rows.append(summary(label, x))
    return pd.DataFrame(rows), len(A), len(B), (scores.loc[B, "es"] < -np.log10(1.5)).sum()


def main():
    X = features()
    a, n_sel, n_test, agree = part_a(X)
    b, n_a, n_b, es_wins = part_b(X)
    out = ["# Topic 11, P4: trait trees against E8's probe\n",
           "Written by analysis/t11_select.py. Ratios are to the default (geometric mean = 10^mean log ratio); intervals "
           "bootstrap the held-out games (analysis/e8.py boot). Trait features: topic 08's at the CFR average after 100 "
           "full iterations (log oracle variance / signal, log rare_lit, log rare_max). Trees: exhaustive search, depth 1 "
           "or 2, lowest geometric mean on the fitting games.\n",
           f"## (a) The guess: /predict or /guess:base:0.3\n\nFitted on E7's {n_sel} selection games (seeds 1-5), scored on "
           f"E5's {n_test} held-out games (seeds 11-15).\n\n" + markdown(a, list(a.columns)) + "\n",
           f"Held-out games where the depth-2 trait tree and the probe pick the same: {agree:.0%}.\n",
           f"## (b) The estimator: os:0.6/predict or es/predict (dcfr:2:0.5:1, batch 1000)\n\nE4's 192 mixed games, NashConv "
           f"at 10^8 nodes; fitted on half A ({n_a}), scored on half B ({n_b}). ES beats OS by 1.5x or more on {es_wins} "
           "of half B's games.\n\n" + markdown(b, list(b.columns)) + "\n"]
    (RESULTS / "t11-select.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
