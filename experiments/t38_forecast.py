"""Topic 38: do a game's number of infosets and G, or EVPI, predict the error of a sampled run on unused games?

    python experiments/t38_forecast.py fit      the formulas once more from the 192 unsettled corpus games, at 10^7 and 10^8 nodes (printed only)
    python experiments/t38_forecast.py traits   one corpus game a family against t11-traits.csv.gz, then infosets, G and EVPI of topic 35's 180 new
                                                games -> results/t38-traits.csv
    python experiments/t38_forecast.py test     the formulas with their slopes fixed on those games -> results/t38-test.csv, results/t38-games.csv

The formula: log10(NashConv / range) = constant + a log10(infosets) + b log10(G or EVPI). G is what the players would gain by seeing everything
hidden, summed over both; EVPI what seeing the hidden state is worth at one decision, averaged over play. Both are topic 11's (t11_traits.measure),
at plain CFR's average after 100 passes and over the payoff range. Infosets are counted over both players, as in features.csv. A game's NashConv is
the geometric mean over its seeds: of the ways tried (median, mean, one seed) the only one that gives the printed formulas back to two digits.

`test` takes the slopes as printed in the plan (SLOPES). The constant, one a rule and predictor, is the mean of what is left over on the 120 unsettled
games; the settled games get the same constant. A G or EVPI below the smallest of the 192 fitted games is set to that one (`low_G`, `low_evpi`); the
file of the games keeps the measured one.
  within3   share of games whose predicted and measured NashConv differ by at most a factor of 3
  r2        1 - squared errors / squared distances from the mean of the same games; with fixed slopes it can be negative
  typical   10^(root mean square of the error in log10), a factor
  bias      10^(mean error), measured over predicted: 1 on the unsettled games by construction
  within3_other   the share with each family's constant taken from the other families
  over_X_*  the gain over predictor X on the same games
  free_*    all coefficients fitted on the 120 games
_lo and _hi: 5% and 95% over DRAWS resamples of the games (SEED), the same ones for every rule and predictor. On the unsettled games the constant is
fitted anew in each; on the settled ones it stays.
"""

import sys
import tempfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

import t27_noise
import t34_runs
from t34_runs import RESULTS, room, training
from t35_runs import A, CHOSEN, NOISY, NOW, growing

import t11_traits as t11  # noqa: E402  (last: it puts analysis/ on the path)

HOME = t34_runs.HOME.parent / "t38"
t11.t08.LAB = str(t34_runs.LAB)                                            # the binary of topic 35's runs
t11.lower_priority = t27_noise.idle                                        # `measure` calls it
SLOPES = {"constant": {}, "infosets": {"infosets": 0.52}, "infosets+G": {"infosets": 0.46, "G": 0.63}, "infosets+EVPI": {"infosets": 0.60, "evpi": 0.59}}
RULES = {"old": NOW, "new": A, "growing hold": growing(CHOSEN), "noisy": NOISY}
FITTED = ("dcfr:2:0.5:1", "os:0.6/predict")
DRAWS, SEED = 10_000, 38


def corpus():
    """The 192 unsettled games: family (a transformed game counts with its base game's), infosets, G, evpi, and log10 of the error at 10^7 and 10^8 nodes"""
    t = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").degenerate.first().astype(bool)
    d = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game")[["base_family"]].set_axis(["family"], axis=1)
    d = d[~t[d.index]].join(pd.read_csv(RESULTS / "features.csv").set_index("game")[["infosets", "range"]])
    d = d.join(pd.read_csv(RESULTS / "t11-traits.csv.gz").set_index("game")[["G", "evpi"]])
    s = pd.read_csv(RESULTS / "e4-sampled.csv.gz")
    s = s[(s.rule == FITTED[0]) & (s.estimator == FITTED[1]) & s.game.isin(d.index)]
    for name, nodes in (("e7", 1e7), ("e8", 1e8)):
        x = s[s.touches.between(nodes, nodes * 1.001)]
        assert len(x) == 5 * len(d) and not x.duplicated(["game", "seed"]).any()
        d[name] = np.log10(x.nash_conv).groupby(x.game).mean() - np.log10(d["range"])
    return d


def logs(d, p):
    """The predictor's columns, in log10"""
    return np.log10(d[list(SLOPES[p])].to_numpy(float)).reshape(len(d), -1)


def free(y, x):
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]), y, rcond=None)[0]


def left_out(y, x, family, slopes=None):
    """Errors when a family's constant (and slopes, if not given) come from the other families"""
    e = np.zeros(len(y))
    for f in family.unique():
        own = (family == f).to_numpy()
        if slopes is None:
            c = free(y[~own], x[~own])
            e[own] = y[own] - c[0] - x[own] @ c[1:]
        else:
            rest = y - x @ slopes
            e[own] = rest[own] - rest[~own].mean()
    return e


def measures(y, rest, constant=None):
    """within3, r2, typical, bias over the last axis (games); rest = y minus the slopes' part. The constant is the mean of `rest` unless given"""
    e = rest - (rest.mean(-1, keepdims=True) if constant is None else constant)
    r2 = 1 - (e ** 2).sum(-1) / ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1)
    return {"within3": (np.abs(e) <= np.log10(3)).mean(-1), "r2": r2, "typical": 10 ** np.sqrt((e ** 2).mean(-1)), "bias": 10 ** e.mean(-1)}


def fit():
    d = corpus()
    print(f"{len(d)} unsettled games:", d.family.value_counts().to_dict())
    for nodes in ("e7", "e8"):
        y = d[nodes].to_numpy()
        for p in list(SLOPES)[1:]:
            x = logs(d, p)
            c = free(y, x)
            m = measures(y, y - x @ c[1:])
            out = (np.abs(left_out(y, x, d.family)) <= np.log10(3)).mean()
            print(f"{nodes} {p:14s} constant and slopes {np.array2string(c, precision=4)}  r2 {m['r2']:.3f}  typical {m['typical']:.2f}  within 3 times "
                  f"{m['within3']:.1%}, families left out {out:.1%}")


def measure(name):
    row = t11.measure(name)
    with tempfile.TemporaryDirectory() as tmp:
        row["infosets"] = len(t11.t08.export(name, tmp)[3])
    return row


def many(names):
    rows = []
    for k in range(0, len(names), 60):
        with Pool(min(room(), 6)) as pool:
            rows += pool.map(measure, names[k:k + 60], chunksize=1)
    return pd.DataFrame(rows).set_index("game")


def traits():
    now = training()
    if now and now > 24.7:
        sys.exit(f"training at {now:.1f} s an iteration: not starting")
    HOME.mkdir(exist_ok=True)
    tempfile.tempdir = str(HOME)                                           # `measure`'s trees; workers get it from __main__ below
    stored = pd.read_csv(RESULTS / "t11-traits.csv.gz").set_index("game")
    stored = stored.join(pd.read_csv(RESULTS / "features.csv").set_index("game").infosets)
    c = pd.read_csv(RESULTS / "e4-corpus.csv").sort_values(["nodes", "game"])
    some = [x.game.iloc[len(x) // 2] for _, x in c.groupby("family")]       # the middle one by size
    mine, cols = many(some), ["nodes", "infosets", "range", "nash_conv", "evpi", "G_p1", "G_p2", "G"]
    off = (mine[cols] / stored.loc[some, cols] - 1).abs().where(mine[cols] != stored.loc[some, cols], 0)
    print(off.assign(G=mine.G, stored=stored.G[some]).to_string())
    if not off.max().max() < 1e-9:
        sys.exit("the traits differ from topic 11's")
    g = pd.read_csv(RESULTS / "t35-games.csv")
    g = g[g["set"] == "new"].set_index("game")
    d = many(g.sort_values("nodes", ascending=False).index.tolist()).loc[g.index]
    assert (d.nodes == g.nodes).all() and np.allclose(d["range"], g["range"], rtol=1e-12)
    d.insert(0, "family", g.family)
    d.insert(1, "settled", g.settled)
    d.reset_index().to_csv(RESULTS / "t38-traits.csv", index=False)
    print(f"{len(d)} games, {(d.seconds.sum() + mine.seconds.sum()) / 3600:.4f} core-hours, training at {training() or 0:.1f} s")


def runs(games):
    """log10 of NashConv over the range, per game (rows) and rule (columns)"""
    s = pd.concat([pd.read_csv(RESULTS / f"t35-{f}.csv.gz") for f in ("new", "refs")])
    s = s[(s.budget == 10_000_000) & s.game.isin(games.index)]
    out = {}
    for rule, config in RULES.items():
        x = s[s.config == " ".join(config)]
        n = x.groupby("game").seed.nunique()
        assert len(x) == n.sum() and n.nunique() == 1 and set(n.index) == set(games.index) and (x.nash_conv > 0).all()
        out[rule] = np.log10(x.nash_conv).groupby(x.game).mean() - np.log10(games["range"])
    return pd.DataFrame(out).loc[games.index]


def spread(name, x):
    return dict(zip((f"{name}_lo", f"{name}_hi"), np.percentile(x, [5, 95])))


def test():
    old, d = corpus(), pd.read_csv(RESULTS / "t38-traits.csv").set_index("game")
    for t in ("G", "evpi"):
        d[f"low_{t}"] = d[t] < old[t].min()
        d[f"raw_{t}"], d[t] = d[t], d[t].clip(lower=old[t].min())
    print("below the smallest fitted value:\n", d.groupby("settled")[["low_G", "low_evpi"]].sum().to_string())
    Y, open_ = runs(d), ~d.settled.to_numpy(bool)
    rng, rows, games = np.random.default_rng(SEED), [], []
    pick = {s: rng.integers(n, size=(DRAWS, n)) for s, n in (("unsettled", open_.sum()), ("settled", (~open_).sum()))}
    for rule in RULES:
        y, g = Y[rule].to_numpy(), d[["family", "settled", "infosets", "raw_G", "raw_evpi", "low_G", "low_evpi"]].assign(rule=rule, measured=10 ** Y[rule])
        value, draws = {}, {}                                              # by predictor and set, for the gains
        for p, slopes in SLOPES.items():
            b = np.array(list(slopes.values()))
            x = logs(d, p)
            rest = y - x @ b
            c = rest[open_].mean()
            g[f"pred_{p}"] = 10 ** (y - rest + c)
            g[f"ratio_{p}"] = g.measured / g[f"pred_{p}"]
            for which, sel in (("unsettled", open_), ("settled", ~open_)):
                fixed = None if which == "unsettled" else c
                m = value[p, which] = measures(y[sel], rest[sel], fixed)
                i = pick[which]
                r = draws[p, which] = measures(y[sel][i], rest[sel][i], fixed)
                row = dict(rule=rule, predictor=p, set=which, family="all", games=sel.sum(), constant=c)
                for k in m:
                    row |= {k: m[k]} | spread(k, r[k])
                for q in SLOPES:
                    if q != p:
                        for k in ("within3", "r2"):
                            row |= {f"over_{q}_{k}": m[k] - value[q, which][k]} | spread(f"over_{q}_{k}", r[k] - draws[q, which][k]) if (q, which) in value else {}
                if which == "unsettled":
                    e = np.abs(left_out(y[sel], x[sel], d.family[sel], b)) <= np.log10(3)
                    row["within3_other"] = e.mean()
                    f = free(y[sel], x[sel])
                    fs = np.array([free(y[sel][j], x[sel][j]) for j in i])
                    m = measures(y[sel], y[sel] - x[sel] @ f[1:])
                    row |= dict(free_within3=m["within3"], free_r2=m["r2"], free_typical=m["typical"])
                    for k, name in enumerate(["constant", *slopes]):
                        row |= {f"free_{name}": f[k]} | spread(f"free_{name}", fs[:, k])
                rows.append(row)
                for fam in sorted(d.family[sel].unique()):
                    own = sel & (d.family == fam).to_numpy()
                    row = dict(rule=rule, predictor=p, set=which, family=fam, games=own.sum(), constant=c, **measures(y[own], rest[own], c))
                    if which == "unsettled":
                        row["within3_other"] = e[own[sel]].mean()
                    rows.append(row)
        games.append(g)
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "t38-test.csv", index=False)
    pd.concat(games).rename(columns=lambda c: c.removeprefix("raw_")).reset_index().to_csv(RESULTS / "t38-games.csv", index=False)
    pd.set_option("display.width", 250)
    whole = t[t.family == "all"]
    print(whole.drop(columns=[c for c in t if c.startswith(("free", "over")) or c == "family"]).round(3).to_string())
    for x in (whole[whole["set"] == "unsettled"], whole[whole["set"] == "settled"]):
        print(x.set_index(["rule", "predictor", "set"])[[c for c in t if c.startswith("over")]].T.round(3).to_string())
    print(whole[whole["set"] == "unsettled"].set_index(["rule", "predictor"])[[c for c in t if c.startswith("free")]].T.round(3).to_string())
    print(t[t.family != "all"].pivot_table(index=["rule", "set", "family", "games"], columns="predictor", values=["within3", "within3_other", "bias"], sort=False).round(2).to_string())
    np.set_printoptions(suppress=True)
    new = d[open_]
    X, Z = (np.column_stack([np.ones(len(x)), logs(x, "infosets+G")]) for x in (old, new))
    lever = [np.einsum("ij,jk,ik->i", x, np.linalg.inv(X.T @ X), x) for x in (X, Z)]
    for name in ("infosets", "raw_G", "raw_evpi"):
        a, b = old[name.replace("raw_", "")], new[name]
        print(f"{name}: fitted {np.percentile(a, [0, 5, 50, 95, 100]).round(5)}, new {np.percentile(b, [0, 5, 50, 95, 100]).round(5)}, new ones outside {((b < a.min()) | (b > a.max())).sum()}")
    print(f"infosets and G together: leverage above the fitted games' largest ({lever[0].max():.3f}): {(lever[1] > lever[0].max()).sum()} of {len(new)}")


if __name__ == "__mp_main__":
    tempfile.tempdir = str(HOME)
if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("fit", "traits", "test"):
        sys.exit(__doc__)
    t27_noise.idle()
    {"fit": fit, "traits": traits, "test": test}[sys.argv[1]]()
