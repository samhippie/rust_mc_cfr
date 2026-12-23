"""Topic 17's tables -> results/t17-tables.md, and the list of odd games -> results/t17-classes.csv

    python analysis/t17_tables.py

Reads results/t17-*.csv(.gz) (experiments/t17_games.py, t17_runs.py, t17_traits.py). Levels are log10 of NashConv over the range, the better of
the answer and the last iterate, not below -13; solved = at or below -11. Every rate is per unsettled game.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import t17_runs as R  # noqa: E402
from t17_runs import RESULTS, SOLVED, at  # noqa: E402

CLASSES = ["full-prediction stall", "UCF stuck", "pace fault", "copy-sensitive"]
FAMILIES = ["signal", "duel", "leduc"]
out = []


def say(*lines):
    out.extend(lines)


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), "")


def interval(k, n):
    """Clopper-Pearson, 95%"""
    return (0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1 if k == n else beta.ppf(0.975, k + 1, n - k))


def weights(d):
    """What each game stands for: a confirmed one for the chosen games of its family over the confirmed ones, a chosen one left out for none"""
    picked = d.apart | d.unsolved
    return d.family.map(picked.groupby(d.family).sum() / d.confirmed.groupby(d.family).sum()).where(d.confirmed, 0.0).where(picked, 1.0)


def share(d, name, times=4000):
    """A class's weighted share of a set of games, with a 95% band: which games the generator drew and which the cap took are both drawn again"""
    rng, point, draws = np.random.default_rng(0), 0.0, np.zeros(times)
    for _, x in d.groupby("family"):
        picked, y = (x.apart | x.unsolved).to_numpy(), x[name][x.confirmed].to_numpy(float)
        if len(y):
            point += picked.sum() * y.mean()
            draws += rng.binomial(len(x), picked.mean(), times) * rng.binomial(len(y), y.mean(), times) / len(y)
    a, b = np.percentile(draws, [2.5, 97.5]) / len(d)
    return point / len(d), a, b


def members():
    """Every game of the draw with its classes, and the levels behind them"""
    g = R.chosen()
    con, ext = (pd.read_csv(RESULTS / f"t17-{x}.csv.gz") for x in ("confirm", "extra"))
    c = at(con, 50_000).unstack("seed")
    e = at(ext, 50_000).unstack("seed")
    g["confirmed"] = g.index.isin(c.index)
    x = R.classes().reindex(g.index).fillna(False).astype(bool)
    ucf = pd.concat([c["UCF"], e["UCF"].dropna(axis=1, how="all")], axis=1)                      # copies 2 to 6
    free = e["no pace"].dropna(axis=1, how="all")
    solved = (ucf <= SOLVED).where(ucf.notna())
    x["pace fault"] = x["UCF stuck"] & (free <= SOLVED).all(axis=1).reindex(g.index, fill_value=False)
    x["copy-sensitive"] = (solved.eq(True).any(axis=1) & solved.eq(False).any(axis=1)).reindex(g.index, fill_value=False)
    levels = pd.concat([c[r].add_prefix(f"{r} ") for r in R.THREE] + [free.add_prefix("no pace "), ucf[[4, 5, 6]].add_prefix("UCF ")], axis=1)
    return g.join(x[CLASSES]).join(levels), ucf


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def spread(y, s, times=2000):
    rng, y, s = np.random.default_rng(0), np.asarray(y), np.asarray(s)
    yes, no = np.nonzero(y)[0], np.nonzero(~y)[0]
    v = [auc(y[i], s[i]) for i in (np.r_[rng.choice(yes, len(yes)), rng.choice(no, len(no))] for _ in range(times))]
    return np.percentile(v, [2.5, 97.5])


def predict(d, x, own, name, fit, test):
    """A class's AUCs on the test half: the tree model, the best single trait of the fitting half, UCF's own level at 1,000"""
    y = d[name]
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, class_weight="balanced", random_state=0).fit(x[fit], y[fit])
    p = model.predict_proba(x[test])[:, 1]
    single = {k: auc(y[fit], x[k][fit]) for k in x if x[k][fit].nunique() > 1}
    best = max(single, key=lambda k: abs(single[k] - 0.5))
    sign = 1 if single[best] >= 0.5 else -1
    return dict(model=(auc(y[test], p), *spread(y[test], p)), best=(best, auc(y[test], sign * x[best][test]), single[best]), own=(auc(y[test], own[test]), *spread(y[test], own[test])),
                text=export_text(model, feature_names=list(x), decimals=3), fit=auc(y[fit], model.predict_proba(x[fit])[:, 1]))


def main():
    d, ucf = members()
    drawn = pd.read_csv(RESULTS / "t17-drawn.csv").set_index("family")
    say("# Topic 17: which new games stop the recommended rule", "", __doc__.split("\n\n", 2)[2].strip(), "")

    say("## The games", "")
    table(["Family", "Drawn", "Didn't fit", "Settled", "Unsettled", "Nodes, median (most)"],
          [(f, drawn.drawn[f], drawn.unfit[f], drawn.settled[f], drawn.unsettled[f], f"{x.nodes.median():.0f} ({x.nodes.max()})") for f, x in ((f, d[d.family == f]) for f in FAMILIES)])

    say("## The screen: one copy, 5,000 iterations", "")
    s = at(pd.read_csv(RESULTS / "t17-screen.csv.gz"), 5000).droplevel("seed").join(d.family)
    table(["Family", "Unsolved: R/sparse", "RSHALF", "UCF", "Two rules three orders apart", "Chosen", "Confirmed"],
          [(f, *((x[r] > SOLVED).sum() for r in R.THREE), g.apart.sum(), (g.apart | g.unsolved).sum(), g.confirmed.sum()) for f, x, g in ((f, s[s.family == f], d[d.family == f]) for f in FAMILIES)])

    say("## The classes at 50,000 iterations", "")
    table(["Family", *CLASSES, "In any"], [(f, *(x[c].sum() for c in CLASSES), x[CLASSES].any(axis=1).sum()) for f, x in [*((f, d[d.family == f]) for f in FAMILIES), ("all", d)]])

    say("## P1: where full-prediction stalls come from", "")
    m = d[d["full-prediction stall"]].family.value_counts()
    n = m.sum()
    if n:
        most, duel = (n - m.get("duel", 0)) / n, m.get("duel", 0) / n
        a, b = interval(m.get("duel", 0), n)
        full = (weights(d) * d["full-prediction stall"]).groupby(d.family).sum()
        say(f"{n} members: {m.to_dict()}. Signal and Leduc {most:.0%}, duels {duel:.0%} ({a:.0%} to {b:.0%}). **{'Holds' if most >= 0.8 and duel < 0.05 else 'Against' if duel >= 0.15 else 'Neither way'}.** Weighted back to the full families, duels are {full['duel'] / full.sum():.0%}.", "")

    say("## P4: how often UCF is stuck", "")
    say("Weighted back to the full families; bands as in `share`.", "")
    point, low, high = share(d, "UCF stuck")
    pct = lambda v: "{:.1%} ({:.1%} to {:.1%})".format(*v)  # noqa: E731
    sets = [*((f, d[d.family == f]) for f in FAMILIES), ("all", d), ("at most 350 sequences a player (topic 33's limit)", d[d.seqs <= 350])]
    table(["Games", "Unsettled", "Confirmed", "UCF stuck among them", *(f"Rate: {c}" for c in CLASSES)], [(k, len(x), x.confirmed.sum(), x["UCF stuck"].sum(), *(pct(share(x, c)) for c in CLASSES)) for k, x in sets])
    say(f"UCF is stuck on {pct((point, low, high))}. **{'Holds' if 0.03 <= point <= 0.10 else 'Against' if point < 0.015 or point > 0.15 else 'Neither way'}.**", "")
    lost = RESULTS / "t17-missed.csv.gz"
    if lost.exists():
        x = at(pd.read_csv(lost), 50_000).UCF.unstack("seed")
        say(f"Games the screen didn't choose, {len(x)} at random: UCF is stuck on {(x > SOLVED).all(axis=1).sum()}, unsolved in one copy on {((x > SOLVED).sum(axis=1) == 1).sum()}.", "")

    say("## P3: do the classes overlap?", "", "Row's members that are also in the column's class.", "")
    table(["", "Members", *CLASSES], [(a, d[a].sum(), *("" if a == b else f"{(d[a] & d[b]).sum()} ({(d[a] & d[b]).sum() / max(d[a].sum(), 1):.0%})" for b in CLASSES)) for a in CLASSES])

    pairs = [(a, b, (d[a] & d[b]).sum() / max(d[a].sum(), 1)) for a in CLASSES for b in CLASSES if a != b and {a, b} != {"UCF stuck", "pace fault"}]
    worst = max((x for x in pairs if x[:2] != ("pace fault", "copy-sensitive")), key=lambda x: x[2])
    expected = (d["pace fault"] & d["copy-sensitive"]).sum() / max(d["pace fault"].sum(), 1)
    say(f"Largest overlap beside the expected exception: {worst[2]:.0%} of `{worst[0]}` are in `{worst[1]}`. Pace faults that are copy-sensitive: {expected:.0%}. "
        f"**{'Holds' if worst[2] < 0.25 and expected >= 0.5 else 'Against' if worst[2] > 0.5 else 'Neither way'}.**", "")
    k = ucf[d["UCF stuck"].reindex(ucf.index)]
    say(f"UCF stuck, five copies each: unsolved in all of them on {(k > SOLVED).all(axis=1).sum()} of {len(k)}; of the three copies that didn't choose them, {(k[[4, 5, 6]] <= SOLVED).to_numpy().sum()} of {3 * len(k)} runs are solved.", "")

    say("## Is it UCF or the game?", "", "The games UCF is stuck on, and which other rule solves both of its copies.", "")
    ok = lambda x, r: (x[[f"{r} 2", f"{r} 3"]] <= SOLVED).all(axis=1)  # noqa: E731
    one = lambda x: (x[[f"{r} {i}" for r in (*R.THREE, "no pace") for i in (2, 3)]] <= SOLVED).any(axis=1)  # noqa: E731
    stuck = d[d["UCF stuck"]]
    table(["Family", "UCF stuck", "R/sparse solves it", "RSHALF", "UCF without the pace", "No run of any rule solves it"],
          [(f, len(x), ok(x, "R/sparse").sum(), ok(x, "RSHALF").sum(), ok(x, "no pace").sum(), (~one(x)).sum()) for f, x in [*((f, stuck[stuck.family == f]) for f in FAMILIES), ("all", stuck)]])
    c = d[d.confirmed]
    say(f"Unsolved in both copies on the {len(c)} confirmed games: " + ", ".join(f"{r} {(c[[f'{r} 2', f'{r} 3']] > SOLVED).all(axis=1).sum()}" for r in R.THREE) + ".", "")

    say("## P2: can it be seen coming?", "")
    t = pd.read_csv(RESULTS / "t17-traits.csv").set_index("game").reindex(d.index)
    for f in FAMILIES:
        t[f"family_{f}"] = (d.family == f).astype(int)
    t[[c for c in t if c.startswith("with_")]] = t[[c for c in t if c.startswith("with_")]].fillna(0)
    t = t.fillna(t.min() - 1)                                              # a number the game's rules don't have counts as the lowest
    own = at(pd.read_csv(RESULTS / "t17-screen.csv.gz"), 1000).droplevel("seed").UCF.reindex(d.index)
    known = ~(d.apart | d.unsolved) | d.confirmed
    even = (d.place % 2 == 0) & known
    odd = (d.place % 2 == 1) & known
    rows, trees = [], []
    for c in CLASSES[:2]:
        for side, fit, test in (("fitted on even", even, odd), ("reversed", odd, even)):
            a, b = d[c][fit].sum(), d[c][test].sum()
            if min(a, b) < 2:
                rows.append((c, side, f"{a}, {b}", "", "", "", "too few"))
                continue
            r = predict(d, t, own, c, fit, test)
            v = r["model"][0]
            rows.append((c, side, f"{a}, {b}", "{:.2f} ({:.2f} to {:.2f})".format(*r["model"]), "{1:.2f} (`{0}`)".format(*r["best"]), "{:.2f} ({:.2f} to {:.2f})".format(*r["own"]),
                         "none: under 12" if min(a, b) < 12 else "holds" if v >= 0.75 else "against" if v < 0.6 else "neither way"))
            trees += [f"{c}, {side} (AUC on its own half {r['fit']:.2f}):", "", "```", r["text"].rstrip(), "```", ""]
    table(["Class", "Halves", "Members: fitted, judged", "Tree model's AUC", "Best single trait", "UCF's level at 1,000", "Verdict"], rows)
    say(*trees)

    say("### The early sign (after the fact)", "", "UCF's level in the screen. Games weighted back to the full families.", "")
    w, y = weights(d), d["UCF stuck"]
    late = at(pd.read_csv(RESULTS / "t17-screen.csv.gz"), 5000).droplevel("seed").UCF.reindex(d.index)
    rows = []
    for name, lev in (("1,000", own), ("5,000", late)):
        for cut in (-11, -8, -6):
            a = lev > cut
            rows.append((name, f"10^{cut}", f"{w[a].sum() / w.sum():.0%}", f"{(w * y)[a].sum() / (w * y).sum():.0%}", f"{(w * y)[a].sum() / w[a].sum():.0%}"))
    table(["Iterations", "Still above", "Games", "Of the stuck games", "Stuck among them"], rows)

    say("### What the stuck duels share (after the fact, the best of about 70 traits)", "")
    x = d[d.family == "duel"].join(pd.read_csv(RESULTS / "t17-traits.csv").set_index("game").rule_types)
    table(["Hidden types a player can be", "Duels", "Confirmed", "UCF stuck", "Rate, weighted", "Even places", "Odd places"],
          [(int(k), len(v), v.confirmed.sum(), v["UCF stuck"].sum(), *(f"{(w[u.index] * u['UCF stuck']).sum() / w[u.index].sum():.0%}" for u in (v, v[v.place % 2 == 0], v[v.place % 2 == 1]))) for k, v in x.groupby("rule_types")])

    say("## The odd games", "", "Levels at 50,000, by copy. `no pace` is UCF without the pace.", "")
    odd_ones = d[d[CLASSES].any(axis=1)].sort_values(["family", "place"])
    f1 = lambda x: "" if pd.isna(x) else f"{x:.1f}"  # noqa: E731
    table(["Game", "Nodes", "Classes", "R/sparse 2, 3", "RSHALF 2, 3", "UCF 2 to 6", "no pace 2, 3"],
          [(f"`{g}`", r.nodes, ", ".join(c for c in CLASSES if r[c]), *(", ".join(f1(r[f"{k} {i}"]) for i in s) for k, s in (("R/sparse", (2, 3)), ("RSHALF", (2, 3)), ("UCF", range(2, 7)), ("no pace", (2, 3)))))
           for g, r in odd_ones.iterrows()])
    old = RESULTS / "t17-old.csv.gz"
    if old.exists():
        x = at(pd.read_csv(old), 50_000).unstack("seed")
        say("## The old odd games, by the same definitions", "", "They enter none of the counts above.", "")
        rows = []
        for known, games in R.OLD.items():
            for g in games:
                r = x.loc[g]
                now = [c for c, yes in (("full-prediction stall", (r["R/sparse"] - r["RSHALF"] >= R.APART)[[2, 3]].all()), ("UCF stuck", (r["UCF"][[2, 3]] > SOLVED).all()),
                                        ("pace fault", (r["UCF"][[2, 3]] > SOLVED).all() and (r["no pace"][[2, 3]] <= SOLVED).all()), ("copy-sensitive", 0 < (r["UCF"] > SOLVED).sum() < 5)) if yes]
                rows.append((f"`{g}`", known, ", ".join(now) or "none", *(", ".join(f1(r[k][i]) for i in s) for k, s in (("R/sparse", (2, 3)), ("RSHALF", (2, 3)), ("UCF", range(2, 7)), ("no pace", (2, 3))))))
        table(["Game", "Known for", "Class now", "R/sparse 2, 3", "RSHALF 2, 3", "UCF 2 to 6", "no pace 2, 3"], rows)
    d.drop(columns=["tree"]).round(3).to_csv(RESULTS / "t17-classes.csv")
    (RESULTS / "t17-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
