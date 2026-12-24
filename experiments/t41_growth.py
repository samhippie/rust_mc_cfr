"""Topic 41, added after P2 failed: is a run thrown out where its sums are below the edge for the guess it uses?

    python experiments/t41_growth.py      from t41_undo.py's recordings, no new runs      -> results/t41-growth.csv.gz, one row a late restart; prints the counts
    python experiments/t41_growth.py tables      the counts again, by the error at the restart and by what the undo lifted (needs t41-restarts.csv.gz)

Recounted here from the raw curves, events and recordings, apart from t41_undo.py: failed runs, last late restarts, lowest products, and E0 by the formula.

THE EDGE IN USE. Along the usual choice both decisions' moves follow x -= a (y + m1 (y - y')), y += b (x + m2 (x - x')), where a b = 4 E0 / product and m1, m2 are the
guess's scales. The swing grows by itself where the product is below (1 + 2 m1)(1 + 2 m2) E0. `rate` is the map's largest eigenvalue; `growth` adds up its log10 over the
window, never below 0 (what shrinks can't shrink below what is there): the most decades a small swing gains, with the sums and scales as recorded. `at_out` is the same up to
the pass before the last strategy's error first passes OUT = 1e-3 (`out`; -1: it doesn't within the window). It uses the sums a run had, so it explains a throw-out and
doesn't foresee one.

Columns: draw, copy, rule, failed, useful (the last late restart of a failing run), pass, kind, error, low (lowest product over E0), low_use (lowest product over the edge in
use), growth, at_out, out, worst (largest error of the last strategy in the window).
"""
import sys

import numpy as np
import pandas as pd

import t37_rare as X
import t41_undo as T
from t17_runs import RESULTS

OUT, RULES = 1e-3, {"UCF": "UCF", "UCF, no undo": "UCFnoundo", "R/sparse": "Rsparse"}


def rates(loop, m1, m2):
    """The largest eigenvalue, pass by pass, of the map on (x, x', y, y'): x' and y' are a pass older"""
    a = np.zeros((len(loop), 4, 4))
    a[:, 0, 0], a[:, 0, 2], a[:, 0, 3] = 1, -loop * (1 + m1), loop * m1
    a[:, 1, 0] = a[:, 3, 2] = a[:, 2, 2] = 1
    a[:, 2] += (1 + m2)[:, None] * a[:, 0]
    a[:, 2, 0] -= m2
    return np.abs(np.linalg.eigvals(a)).max(1)


def error(M, N, eps, x, y):
    """NashConv of strategies on (i, a) and (j, b): the usual case's part in i and j, the event's in a and b"""
    x, y, total = x.reshape(-1, 2, 2), y.reshape(-1, 2, 2), 0
    for A, weight, over in ((M, 1 - eps, 2), (N, eps, 1)):
        p, q = x.sum(over), y.sum(over)
        total = total + weight * ((q @ A.T).max(1) - (p @ A).min(1))
    return total


def main():
    rows, bad = [], 0
    for rule, short in RULES.items():
        for n in range(11, 41):
            (p, q, c), N = X.draw(n)[0], X.table(X.draw(n)[1])
            M, E0 = X.table((p, q, c)), (1 - T.EPS) ** 2 * c * c * (p * p + (1 - p) ** 2) * (q * q + (1 - q) ** 2)
            span = np.ptp(np.r_[M.ravel(), N.ravel()])
            for k in range(1, 6):
                name = T.HOME / "parts" / f"{n}-{k}-{short}"
                curve, e, z = pd.read_csv(f"{name}.curve.csv.gz"), pd.read_csv(f"{name}.events.csv"), np.load(f"{name}.npz")
                failed = curve.nash_conv.iloc[-1] / span >= T.DONE
                e = e[e.kind != "check"].reset_index(drop=True)
                err = np.where(e.kind == "reanchor", e.iterate, e[["average", "extrapolated"]].min(axis=1)) / span
                late = np.flatnonzero((err < T.LATE) & (err >= T.DONE))
                for r in late:
                    s, following = e["step"][r], e["step"][r + 1] if r + 1 < len(e) else 10 ** 9
                    w = np.flatnonzero((z["t"] > s) & (z["t"] <= s + T.WINDOW) & (z["t"] < following))
                    if not len(w):
                        continue
                    S, m = np.maximum(z["regret"][w], 0).sum(2), z["one"][w][:, :, SCALE]
                    if z["t"][w[0]] != s + 1:
                        bad += 1
                    product, x = S.prod(1) / E0, z["sigma"][w]
                    lam = np.log10(np.maximum(rates(4 / product, m[:, 0], m[:, 1]), 1e-300))
                    g = np.zeros(len(w) + 1)
                    for i, v in enumerate(lam):
                        g[i + 1] = max(0.0, g[i] + v)
                    off = error(M, N, T.EPS, x[:, 0], x[:, 1]) / span
                    out = np.flatnonzero(off > OUT)
                    rows.append(dict(draw=n, copy=k, rule=rule, failed=int(failed), useful=int(failed and r == late[-1]), kind=e.kind[r], error=err[r], low=product.min(), low_use=(product / ((1 + 2 * m[:, 0]) * (1 + 2 * m[:, 1]))).min(),
                                     growth=g.max(), at_out=g[:out[0] + 1].max() if len(out) else np.nan, out=out[0] + 1 if len(out) else -1, worst=off.max(), **{"pass": s}))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t41-growth.csv.gz", index=False, float_format="%.8g", compression=dict(method="gzip", mtime=0))
    print("windows that don't start right after the restart:", bad)
    for rule, x in d.groupby("rule", sort=False):
        u = x.useful == 1
        print(f"\n{rule}: failed {x[x.failed == 1].groupby(['draw', 'copy']).ngroups}; late restarts {len(x)}; product below E0 after the last useful one {(x.low[u] < 1).sum()} of {u.sum()}, after the others {(x.low[~u] < 1).sum()} of {(~u).sum()}")
        for what, hit in (("product below E0", x.low < 1), ("below the edge in use", x.low_use < 1), ("growth over 2 decades", x.growth > 2), ("growth over 3 decades", x.growth > 3), ("growth over 4 decades", x.growth > 4)):
            o = x.out > 0
            print(f"  {what:24s} thrown out {(hit & o).sum()} of {o.sum()}, not thrown out {(hit & ~o).sum()} of {(~o).sum()}")


def tables():
    k = ["draw", "copy", "rule", "pass"]
    d = pd.read_csv(RESULTS / "t41-growth.csv.gz").merge(pd.read_csv(RESULTS / "t41-restarts.csv.gz")[k + ["wait", "under", "before", "after"]], on=k)
    d = d[d.rule == "UCF"].assign(lift=d["after"] / d["before"], ends=d.useful == 1)
    print("UCF's late restarts: all, those with the product below the edge (`under`) in the window, and the last useful ones of failing runs among each")
    for what, bins in (("error", [1e-11, 1e-7, 1e-6, 1e-4]), ("lift", [0, 1.0001, 2, 100, 1e5, np.inf])):
        print(d.groupby(pd.cut(d[what], bins)).apply(lambda x: pd.Series(dict(restarts=len(x), ends=x.ends.sum(), under=int(x.under.sum()), under_ends=int((x.ends & (x.under == 1)).sum()), worst_over_1e2=(x.worst > 1e-2).sum()))).to_string())
    x = d[(d.under == 1) & ~d.ends]
    print("undershoot, then another restart: error times the wait, quartiles", (x.error * x.wait).quantile([0.25, 0.5, 0.75]).round(2).tolist())


SCALE = 1                                                                   # the guess's scale among the recording's `one`
if __name__ == "__main__":
    tables() if sys.argv[1:] == ["tables"] else main()
