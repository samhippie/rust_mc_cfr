"""Topic 65, step 1: checks of the table, and what was looked at AFTERWARDS (no line, decides nothing)

    python experiments/t65_after.py again      four runs once more, compared number by number; and four readings by scikit-learn instead of the topic's own code
    python experiments/t65_after.py after      the table counted from the draws by other code and with the critic's truth; then the looks afterwards -> results/t65-after.json
"""

import csv
import json
import sys

import t65_core as C                                                        # sets one thread before numpy comes

import numpy as np

import t65_cards as T
import t65_reading as R

SOME = (("t55", 0, "a", 1), ("t55", 7, "e", 2), ("t61", 3, "x", 1), ("t61", 9, "x20", 2))


def again():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures
    everything = {(top, k): path for top, path, k, _ in T.todo()}
    for top, k, arm, seed in SOME:
        with C.turn(C.T65, 20):
            path = everything[top, k]
            g = T.Cards(path)
            q = T.policies(top, path, arm, g)[seed]
            row, draws = T.one_run(top, k, arm, seed, g, q)
            old = json.loads((C.T65 / f"parts/{top}-{k}.json").read_text())
            mine = lambda rows: [{a: b for a, b in r.items() if a not in ("family", "game")} for r in rows if (r["arm"], r["seed"]) == (arm, seed)]                 # noqa: E731
            same = mine(old["runs"]) == [json.loads(json.dumps(row, default=float))] and mine(old["draws"]) == json.loads(json.dumps(draws, default=float))
            c, (fill, x) = g.cases(q), T.filled(g)
            X, y, second = T.draw(np.random.default_rng([65, int(top[1:]), k, T.SETS[top].index(arm), seed, 0, 0]), c, x, fill, g.A, "place")
            each = []
            for on, off in ((~second, second), (second, ~second)):
                Z = np.clip((X - X[on].mean(0)) / (X[on].std(0, ddof=1) + 1e-9), -4, 4)
                F = PolynomialFeatures(2, include_bias=False).fit_transform(Z)
                p = Ridge(alpha=300).fit(F[on], y[on]).predict(F[off])
                each.append(-y[off][np.argsort(-p)[:int(off.sum() / 10)]].mean())
            print(f"  {top} {path.stem.split('_')[2]} {arm} seed {seed}: {'the same bit for bit' if same else 'NOT THE SAME'} ({len(draws)} readings); first reading {draws[0]['loss']:.5f}, by scikit-learn {np.mean(each):.5f}", flush=True)


def rate(rows):
    """{fault: [share under 0.01, between, 0.13 or more]}, every run counting once. rows: (run, fault, loss)"""
    by = {}
    for run, fault, x in rows:
        by.setdefault((fault, run), []).append((x < 0.01, 0.01 <= x < 0.13, x >= 0.13))
    out = {f: [np.mean(v, 0) for (g, _), v in by.items() if g == f] for f in (True, False)}
    return {f: np.mean(v, 0) if v else np.full(3, np.nan) for f, v in out.items()}, {f: len(v) for f, v in out.items()}


def ratio(rows):
    s, _ = rate(rows)
    with np.errstate(all="ignore"):
        return s[True] / s[False]


def picks(rows):
    """How often the smaller loss belongs to the network with the fault, one with and one without, single readings"""
    a, b = (np.array([x for _, f, x in rows if f == g]) for g in (True, False))
    return float(((a[:, None] < b) + 0.5 * (a[:, None] == b)).mean())


def after():
    truth = {}
    for r in csv.DictReader(open(T.CRITIC + "k1_both.csv")):
        if r["which"] == "avg":
            truth[r["top"], r["game"][3:], r["arm"], int(float(r["seed"]))] = float(r["hidden"]) > 0.02
    draws = [r for r in csv.DictReader(open(T.DRAWS)) if r["top"] != "t53"]
    key = lambda r: (r["top"], r["game"].split("_")[2], r["arm"], int(r["seed"]))                                      # noqa: E731
    table = {(r["split"], r["range"]): r for r in csv.DictReader(open(T.TABLE)) if r["family"] == "55 and 61"}
    out, rng = {}, np.random.default_rng(65)
    for split in ("place", "pair"):
        rows = [(key(r), truth[key(r)], float(r["loss"])) for r in draws if r["split"] == split]
        s, n = rate(rows)
        worst = max(abs(s[True][i] - float(table[split, x]["share_with"])) + abs(s[False][i] - float(table[split, x]["share_without"])) for i, x in enumerate(R.RANGES))
        print(f"\nsplit by {split}: {n[True]} runs with the fault and {n[False]} without; shares by this code and the critic's truth differ from the table by at most {worst:.1e}")
        games = sorted({k[:2] for k, _, _ in rows})
        of = {g: [r for r in rows if r[0][:2] == g] for g in games}
        many = []
        for _ in range(2000):
            take = []
            for top in ("t55", "t61"):
                mine = [g for g in games if g[0] == top]
                take += [((j, *k), f, x) for j, i in enumerate(rng.integers(len(mine), size=len(mine))) for k, f, x in ((top + str(k), f, x) for k, f, x in of[mine[i]])]
            many.append(ratio(take))
        many = np.array(many)
        low, high = np.nanquantile(many, (0.05, 0.95), axis=0, method="nearest")
        looks = dict(all=ratio(rows).tolist(), low=low.tolist(), high=high.tolist(), over_2=[float(np.nanmean(m >= 2)) for m in many.T], under_half=[float(np.nanmean(m <= 0.5)) for m in many.T], picks=picks(rows))
        print("  AFTERWARDS. odds, 5% to 95% by redrawing the 20 games, share of redrawings at 2 or more, at one half or less")
        for i, x in enumerate(R.RANGES):
            print(f"    {x:13s} {looks['all'][i]:6.2f} ({low[i]:.2f} to {high[i]:.2f}), {looks['over_2'][i]:.0%}, {looks['under_half'][i]:.0%}")
        print(f"  a single reading tells a network with the fault from one without in {looks['picks']:.2f} of the pairs")
        for name, keep in (("without the two arms in which no run has the fault (55 d, 61 x20)", lambda k: k[2] not in ("d", "x20")), ("arm a only", lambda k: k[2] == "a"), ("topic 55", lambda k: k[0] == "t55"), ("topic 61", lambda k: k[0] == "t61")):
            some = [r for r in rows if keep(r[0])]
            looks[name] = dict(odds=ratio(some).tolist(), runs={str(a): b for a, b in rate(some)[1].items()})
            print(f"  {name}: {looks[name]['runs']['True']} and {looks[name]['runs']['False']} runs, odds " + ", ".join(f"{o:.2f}" for o in looks[name]["odds"]))
        by = {}
        for k, f, x in rows:
            by.setdefault((k, f), []).append(x)
        if split == "place":
            mean = [(k, f, float(np.mean(v))) for (k, f), v in by.items()]
            s, _ = rate(mean)
            looks["averaged"] = ratio(mean).tolist()
            spread = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in by.values()])))
            mixed = float(np.mean([len({R.range_of(x) for x in v}) > 1 for v in by.values()]))
            looks |= dict(spread=spread, mixed=mixed)
            print(f"  the critic's way, four draws averaged before sorting: with {np.round(s[True], 2)}, without {np.round(s[False], 2)}, odds " + ", ".join(f"{o:.2f}" for o in looks["averaged"]))
            print(f"  one run's draws spread by {spread:.3f}; in {mixed:.0%} of the runs they fall into different ranges")
        out[split] = looks
    (C.RESULTS / "t65-after.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("again", "after"):
        sys.exit(__doc__)
    with C.job(C.T65, f"after: {what}"):
        if what == "again":
            again()
        else:
            with C.turn(C.T65, 60):
                after()
