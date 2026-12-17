"""E14: can a restart rule's checks predict a coming cascade of restarts?

Trains on R/sparse's every check on the 192 mixed games (E12's caps run) and tests on every
restart rule's checks on the six big games (E12, E13). y1: a restart within the next as many
iterations again; y3: three or more (a cascade). "Quiet" is a check 2 or more times the step
of the last restart.
"""

import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
R = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "results") + "/"
CH = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
def load(n, rules=None):
    d = pd.read_csv(R + n)
    return d if rules is None else d[d.rule.isin(rules)]
def features(d, budgets):
    rows = []
    for (run, game, rule), x in d.groupby(["run_id", "game", "rule"]):
        x = x.sort_values("step").reset_index(drop=True)
        budget = budgets(game)
        restarts = x[x.kind.isin(["average", "extrapolated"])].step.values
        marks = x[x.kind != "check"].step.values
        best = np.log10(np.fmin(x.average, x.extrapolated.fillna(np.inf)) / x.anchor)
        for i, r in x.iterrows():
            s = r.step
            if r.kind != "check" or s < 20 or 2 * s > budget:
                continue
            last = marks[marks < s].max() if (marks < s).any() else 1
            nxt = restarts[(restarts > s) & (restarts <= 2 * s)]
            prev = best.iloc[max(0, i - 3):i + 1]
            steps = np.log10(x.step.iloc[max(0, i - 3):i + 1])
            slope = np.polyfit(steps, prev, 1)[0] if len(prev) >= 3 and steps.nunique() >= 2 else 0.0
            rows.append(dict(run=run, game=game, rule=rule, step=s,
                lull=np.log10(s / last), best=best.iloc[i], slope=slope,
                it=np.log10(r.iterate / r.anchor), anchor=np.log10(max(r.anchor, 1e-16)),
                flips=np.log1p(r.flips), dist=np.log10(max(r.distance, 1e-16)),
                y1=int(len(nxt) >= 1), y3=int(len(nxt) >= 3)))
    return pd.DataFrame(rows)
small = features(load("e12-caps-events.csv", [CH]), lambda g: 5000)
budgets = {"goofspiel:6:order=fixed": 5000, "liars-dice:sides=8": 10000, "leduc:ranks=13": 20000, "liars-dice:sides=7": 20000, "leduc:ranks=10": 50000, "liars-dice:dice=2-1:sides=4": 50000}
big = features(pd.concat([load(n) for n in ["e12-big-events.csv", "e12-bigscale-events.csv", "e13-big-events.csv", "e13-bigmin-events.csv"]]), budgets.get)
small.to_csv(R + "e14-cascade-small.csv", index=False); big.to_csv(R + "e14-cascade-big.csv", index=False)
print(len(small), "small checks;", len(big), "big checks; base rates", small.y1.mean().round(3), small.y3.mean().round(3), big.y1.mean().round(3), big.y3.mean().round(3))
sets = {"lull only (the switch's)": ["lull"], "the candidate's gap": ["best", "slope"], "the gap and the lull": ["lull", "best", "slope"],
        "all": ["lull", "best", "slope", "it", "anchor", "flips", "dist"]}
for y in ["y1", "y3"]:
    print(f"target {y}: AUC on big games (train on the 192), and on the big games' quiet stretches (lull > 0.3)")
    for name, cols in sets.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(small[cols], small[y])
        p = m.predict_proba(big[cols])[:, 1]
        quiet = big.lull > 0.3
        a2 = roc_auc_score(big[y][quiet], p[quiet]) if big[y][quiet].nunique() > 1 else float("nan")
        print(f"   {name:28s} {roc_auc_score(big[y], p):.3f}   quiet {a2:.3f} (n {quiet.sum()}, positives {big[y][quiet].sum()})")
