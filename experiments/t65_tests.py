"""Topic 65: the reading, the table and the verdict on made-up numbers, and the scorer on a stored game. No network's reading is printed

    python experiments/t65_tests.py
"""

import math
import sys

import t65_core as C

import numpy as np

import t65_cards as T
import t65_reading as R

BAD = []


def check(what, fine, more=""):
    print(f"  {'ok ' if fine else 'NO '} {what}{': ' + str(more) if str(more) else ''}", flush=True)
    if not fine:
        BAD.append(what)


def made(rng, n=27_500, wins=None, spread=1.15, mean=-0.25):
    """39 made-up inputs and gains. wins: what the forced move gains where two inputs are both high (9.5% of the pairs); elsewhere it loses so much that the mean stays"""
    X = rng.standard_normal((n, 39))
    true = np.full(n, mean)
    inside = (X[:, 0] > 0.5) & (X[:, 1] > 0.5)
    if wins is not None:
        true = np.where(inside, wins, (mean - 0.0952 * wins) / 0.9048)
    return X, true + spread * rng.standard_normal(n), true, inside


def theirs(X, gain, w, half):
    """switch_score.py, lines 50 to 75, copied for one arm: inputs and squares, fitted on the first half. Returns its picks in the second half"""
    t = ~half
    c, s = np.average(X[t], 0, w[t]), np.sqrt(np.cov(X[t].T, aweights=w[t]).diagonal()) + 1e-9
    Z = np.clip((X - c) / s, -4, 4)
    Z = np.column_stack([np.ones(len(Z)), Z, Z ** 2])
    v = w[t] / w[t].mean()
    A = (Z[t] * v[:, None]).T @ Z[t] + 300 * np.diag([0.0] + [1.0] * (Z.shape[1] - 1))
    b = np.linalg.solve(A, (Z[t] * v[:, None]).T @ gain[t])
    pred, sel = Z @ b, half
    o = np.argsort(-pred[sel])
    c = np.cumsum(w[sel][o])
    return np.flatnonzero(sel)[o[c <= 0.1 * c[-1]]]


def reading():
    print("the reading")
    rng = np.random.default_rng(1)
    one = np.ones(27_500)
    found, share = {0.3: [], 1.0: [], None: []}, {0.3: [], 1.0: [], None: []}
    for _ in range(4):
        half = rng.random(27_500) < 0.5
        for wins in found:
            X, y, true, inside = made(rng, wins=wins)
            m, _, rows = R.reading(X, y, one, half, True, np.float32)
            found[wins].append(m)
            share[wins].append(inside[np.concatenate(rows)].mean())
    noise, error = found[None], 1.15 / math.sqrt(4 * 2750)
    check("a planted group (9.5% of the pairs) that wins 1.0 is found: the tenth wins, and holds over four times the group's share of all pairs", max(found[1.0]) < 0 and min(share[1.0]) > 4 * 0.0952, f"losses {np.round(found[1.0], 3)}, shares {np.round(share[1.0], 2)}")
    check("one that wins 0.3 is found in part: the mean of four readings is 4 standard errors under 0.25", np.mean(found[0.3]) < 0.25 - 4 * error, f"losses {np.round(found[0.3], 3)}, shares {np.round(share[0.3], 2)}")
    check("pure noise around a loss of 0.25: the tenth loses 0.25", abs(np.mean(noise) - 0.25) < 4 * error and min(noise) > 0.13, np.round(noise, 3))

    X, y, _, _ = made(rng, wins=0.3)
    w, half = rng.integers(1, 15, 27_500).astype(float), rng.random(27_500) < 0.5
    m, each, rows = R.reading(X, y, w, half)
    parts = [w[r].sum() / w[h].sum() for r, h in zip(rows, (half, ~half))]
    check("a tenth by weight, not by number, in each half", all(0.1 - 15 / w[half].sum() < p <= 0.1 + 1e-12 for p in parts), np.round(parts, 5))
    check("both ways round: the first tenth lies in the second half, the second in the first", half[rows[0]].all() and not half[rows[1]].any())
    check("its loss is the mean of both, each minus the weighted mean gain", math.isclose(m, -(np.average(y[rows[0]], weights=w[rows[0]]) + np.average(y[rows[1]], weights=w[rows[1]])) / 2, rel_tol=1e-12))
    back = R.reading(X, y, w, ~half)
    check("halves exchanged: the same two tenths in the other order", all(np.array_equal(np.sort(a), np.sort(b)) for a, b in zip(rows, back[2][::-1])))
    z = np.where(half, rng.permutation(y), y)
    check("other gains in the second half don't change which of its rows are picked", np.array_equal(rows[0], R.one_way(X, z, w, ~half)))
    check("... and the rows picked in the first half do change", not np.array_equal(np.sort(rows[1]), np.sort(R.one_way(X, z, w, half))))
    single = R.reading(X, y, w, half, True, np.float32)
    check("single precision for the products: the same tenths but for a few rows at the edge", all(len(np.intersect1d(a, b)) > 0.995 * len(a) for a, b in zip(rows, single[2])) and abs(single[0] - m) < 2e-3, f"{abs(single[0] - m):.1e}")

    check("squares only: the very picks of the ML session's code", np.array_equal(np.sort(theirs(X, y, w, half)), np.sort(R.one_way(X, y, w, ~half, products=False))))
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures
    on, off = ~half, half
    c = (w[on] @ X[on]) / w[on].sum()
    s = np.sqrt((w[on] @ (X[on] - c) ** 2) / (w[on].sum() - (w[on] ** 2).sum() / w[on].sum()))
    F = PolynomialFeatures(2, include_bias=False).fit_transform(np.clip((X - c) / s, -4, 4))
    f = Ridge(alpha=300, fit_intercept=True).fit(F[on], y[on], sample_weight=w[on] / w[on].mean()).predict(F[off])
    p = R.fit(X[on], y[on], w[on])
    mine = R.columns(X[off], p[0], p[1]) @ p[2]
    check("all products: the same forecasts from scikit-learn", F.shape[1] == 819 and np.abs(f - mine).max() < 1e-6, f"{F.shape[1]} columns and the constant, largest difference {np.abs(f - mine).max():.1e}")

    game = rng.integers(0, 3000, 27_500)
    a = R.interval(y, w, game, rows[0])
    many = []
    u = np.unique(game[rows[0]])
    gx = {g: rows[0][game[rows[0]] == g] for g in u}
    for _ in range(400):
        r = np.concatenate([gx[g] for g in rng.choice(u, len(u))])
        many.append(-np.average(y[r], weights=w[r]))
    check("the interval by games against redrawing games", math.isclose(a[0], R.loss(y, w, rows[0]), rel_tol=1e-9) and abs(1.96 * np.std(many) / a[1] - 1) < 0.15, f"{a[1]:.4f} and {1.96 * np.std(many):.4f}")


def power():
    """No check: what a reading gives on made-up pairs, by how much the planted tenth wins. The whole always loses 0.25"""
    print("power on made-up pairs (16 draws each): what the forced move gains in the planted 9.5% | mean loss of the best tenth, its spread between draws | share of draws under 0.01, between, 0.13 or more")
    rng, lines = np.random.default_rng(6), ["wins,draws,loss,spread,under_0.01,between,0.13_or_more"]
    for wins in (-0.25, 0.0, 0.1, 0.3, 0.6, 1.0):
        x = []
        for _ in range(16):
            X, y, _, _ = made(rng, wins=wins)
            x.append(R.reading(X, y, np.ones(len(y)), rng.random(len(y)) < 0.5, True, np.float32)[0])
        n = np.bincount([R.range_of(v) for v in x], minlength=3) / len(x)
        print(f"  {wins:+.2f} | {np.mean(x):+.3f}, {np.std(x, ddof=1):.3f} | {n[0]:.0%} {n[1]:.0%} {n[2]:.0%}", flush=True)
        lines.append(f"{wins},16,{np.mean(x):.4f},{np.std(x, ddof=1):.4f},{n[0]:.4f},{n[1]:.4f},{n[2]:.4f}")
    (C.RESULTS / "t65-power.csv").write_text("\n".join(lines) + "\n")


def split():
    """Forty made-up places, each with its own worth, which has nothing to do with the inputs that places share"""
    print("the split")
    rng = np.random.default_rng(2)
    place, pair, spreads, tests = [], [], [], []
    for k in range(6):
        x = (rng.random((400, 27)) < 0.5).astype(float)
        I, a = np.repeat(np.arange(400), 2), np.tile([1, 2], 400)
        w = rng.random(800)
        gain = rng.normal(-0.25, 0.4, 800)
        cases = I, a, w / w.sum(), gain, rng.normal(0, 0.5, 400)[I], 10 ** rng.uniform(-25, -5, 800)
        for how, out in (("place", place), ("pair", pair)):
            X, y, second = T.draw(rng, cases, x, 7, 3, how)
            out.append(R.reading(X, y, np.ones(len(y)), second, True, np.float32)[0])
            spreads.append(y.std())
            key = X[:, :27] @ 2.0 ** np.arange(27)
            tests.append(not set(key[second]) & set(key[~second]) if how == "place" else len(set(key[second]) & set(key[~second])) > 390)
            tests.append(X.shape == (27_500, 39) and X[:, 30].min() >= -20 and abs(X[:, 32:].mean()) < 0.02 and len(np.unique(X[:, 38])) == 27_500)
            tests.append(np.array_equal(X[:, 27:30].sum(1), np.ones(27_500)))
    check("split by place: no place in both halves; by pair: nearly all in both; 39 inputs, seven random ones new for every pair", all(tests))
    check("one pair's gain spreads by 1.15 in all", abs(np.mean(spreads) - 1.15) < 0.01, round(float(np.mean(spreads)), 4))
    check("worth learned by heart: found by pair, not by place", np.mean(pair) < 0.05 < 0.15 < np.mean(place), f"loss by pair {np.mean(pair):.3f}, by place {np.mean(place):.3f}, all {0.25}")


def verdicts():
    print("table and verdicts")
    check("ranges at their limits", [R.range_of(x) for x in (-1, 0.0099, 0.01, 0.1299, 0.13, 2)] == [0, 0, 1, 1, 2, 2])
    check("sides at 2 to 1", [R.side(o) for o in (math.inf, 2, 1.99, 1, 0.51, 0.5, 0, math.nan)] == ["for the fault"] * 2 + ["nothing"] * 3 + ["against the fault"] * 2 + ["nothing"])
    check("odds with empty ranges", R.odds(0.1, 0) == math.inf and R.odds(0, 0.1) == 0 and math.isnan(R.odds(0, 0)) and R.odds(0.3, 0.1) == 0.3 / 0.1)
    s = R.SIDES
    check("two splits on different sides say nothing", all(R.both(a, b) == (a if a == b else s[1]) for a in s for b in s))

    rows = []
    for run, fault, losses in (("a", True, [0.0, 0.0, 0.0, 0.05]), ("b", True, [0.0]), ("c", False, [0.2, 0.2]), ("d", False, [0.2, 0.05]), ("e", False, [0.0, 0.2, 0.2, 0.2])):
        rows += [dict(run=run, fault=fault, loss=x) for x in losses]
    t = R.table(rows)
    want = [(1.75, 0.25, 0.875, 1 / 12, "for the fault"), (0.25, 0.5, 0.125, 1 / 6, "nothing"), (0, 2.25, 0, 0.75, "against the fault")]
    check("a table of five runs with one to four draws each, by hand", all(np.allclose([r["runs_with"], r["runs_without"], r["share_with"], r["share_without"]], w[:4]) and r["side"] == w[4] for r, w in zip(t, want)) and math.isclose(t[0]["odds"], 10.5))
    one = R.table([r for r in rows if r["fault"]])
    check("no run without the fault: every range says nothing", all(r["side"] == "nothing" for r in one))

    import pandas as pd
    def frame(place, pair):                                                 # share of readings per range, with and without the fault
        runs, draws = [], []
        for family, top in (("55 and 61", "t61"), ("53", "t53")):
            for split, (a, b) in (("place", place), ("pair", pair)):
                for fault, sh in ((True, a), (False, b)):
                    for k, n in enumerate(sh):
                        for j in range(n):
                            key = dict(family=family, top=top, game=f"{split}{fault}{k}-{j}", arm="a", seed=1)
                            runs.append(key | dict(fault=fault))
                            draws.append(key | dict(split=split, loss=(0.0, 0.05, 0.2)[k]))
        return T.tables(pd.DataFrame(runs), pd.DataFrame(draws)[["family", "top", "game", "arm", "seed", "split", "loss"]])
    A, B = ([5, 3, 2], [1, 2, 7]), ([5, 3, 2], [4, 2, 4])
    says = lambda a, b: [x for x in frame(a, b).says if x]                    # noqa: E731
    check("what each range says: both splits agree", says(A, A) == ["for the fault", "nothing", "against the fault"])
    check("... the split by pair differs at both ends", says(A, B) == ["nothing", "nothing", "against the fault"], says(A, B))
    check("... the split by place differs", says(B, A) == ["nothing", "nothing", "against the fault"], says(B, A))
    check("... nothing by place, something by pair", says(([5, 3, 2], [4, 3, 3]), A) == ["nothing"] * 3)

    usual = ["for the fault", "nothing", "against the fault"]
    v = R.verdict
    check("verdict under 0.01", v(-0.02, 0.01, usual)["then"] == R.THEN["for the fault"] and v(-0.02, 0.01, usual)["crossed"] == [])
    check("verdict between, with the interval over one limit, both and none", [v(0.07, h, usual)["crossed"] for h in (0.05, 0.0605, 0.061)] == [[], [0.01, 0.13], [0.01, 0.13]] and v(0.03, 0.05, usual)["crossed"] == [0.01] and v(0.07, 0.05, usual)["then"] == R.THEN["nothing"])
    check("verdict 0.13 or more", v(0.13, 0.02, usual) == dict(range="0.13 or more", says="against the fault", then=R.THEN["against the fault"], crossed=[0.13]))
    check("a range at the end that says nothing", v(-0.1, 0.05, ["nothing"] * 3)["then"] == R.THEN["nothing"] and v(0.3, 0.05, ["nothing"] * 3)["then"] == R.THEN["nothing"])
    check("the middle may say something, too", v(0.05, 0.01, [usual[0], usual[0], usual[2]])["then"] == R.THEN["for the fault"] and v(0.05, 0.01, [usual[0], usual[2], usual[2]])["then"] == R.THEN["against the fault"])
    check("a table turned round: no action", all(v(x, 0.01, usual[::-1])["then"].startswith("the table turns") for x in (-0.1, 0.3)))


def scorer():
    """The scorer on two stored games against the lab's, against answers found move by move, and with a hole that is made by hand"""
    print("the scorer")
    import json
    for top, k in (("t61", 0), ("t53", 0)):
        path = T.games(top)[k]
        g = T.Cards(path)
        rng = np.random.default_rng(3)
        q = np.where(g.mask, rng.random((g.n, g.A)) + 0.05, 0)
        q /= q.sum(1, keepdims=True)
        whole, hidden = g.errors(q)
        check(f"{path.stem[:18]}: whole error is twice the lab's NashConv over the range, and nothing is hidden where every move has 0.1%", math.isclose(whole, 2 * g.error(q), rel_tol=1e-9) and hidden == 0 and (q[g.mask] >= 1e-3).all())
        # a hole: the best move of one visited place goes to 1e-7
        Q, n = g.worth(q), g.visits(q, 1)
        many = np.flatnonzero(g.mask.sum(1) > 1)
        i = many[np.argmax((np.where(g.mask, np.nan_to_num(Q, nan=-9), -9).max(1) * n)[many])]
        a = int(np.where(g.mask[i], np.nan_to_num(Q[i], nan=-9), -9).argmax())
        z = q.copy()
        z[i, a] = 0
        z[i] *= (1 - 1e-7) / z[i].sum()
        z[i, a] = 1e-7
        whole, hidden = g.errors(z)
        limited = g.mask.copy()
        limited[i, a] = False
        check("... a dropped move makes hidden error, which is what perfect answers lose without that move", hidden >= 0 and math.isclose(hidden, g.winnings(z, g.mask) - g.winnings(z, limited), abs_tol=1e-12), f"{hidden:.4f} of {whole:.4f}")
        # the worth of the forced move, by changing the policy and going through all endings
        I, moves, w, gain, V, chance = g.cases(z)
        p = g.player[i]
        def payoff(policy):                                                 # the place's worth to its player when `policy` is played from there on
            f, total, reach = np.append(policy.ravel(), 1.0), 0.0, 0.0
            for c, v, own in zip(g.chance, g.value, json_own):
                at = [j for j, s in enumerate(own[p]) if s // g.A == i]
                if at:
                    r = c * np.prod([f[s] for s in own[1 - p]])
                    total += r * np.prod([f[s] for s in own[p][at[0]:]]) * v * (1 - 2 * p) * 2 / g.range
                    reach += r * np.prod([f[s] for s in own[p][at[0]:]])
            return total / reach
        json_own = json.load(open(path))["own"]
        force = z.copy()
        force[i] = np.eye(g.A)[a]
        want = payoff(force) - payoff(z)
        check("... one case, that place and move; its gain and worth as counted through all endings", len(I) == 1 and (I[0], moves[0]) == (i, a) and math.isclose(gain[0], want, abs_tol=1e-9) and math.isclose(V[0], payoff(z), abs_tol=1e-9) and w[0] == 1 and chance[0] == 1e-7, f"{gain[0]:.4f}")


if __name__ == "__main__":
    with C.job(C.T65, "tests"):
        for part, seconds in ((verdicts, 10), (scorer, 30), (split, 30), (reading, 40), (power, 50)):
            with C.turn(C.T65, seconds):
                part()
        print("ALL HOLD" if not BAD else f"FAILED: {BAD}")
    sys.exit(bool(BAD))
