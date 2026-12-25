"""Topic 60, part C: rank correlation with tree size taken out by a curve for each family; its band, its control, the lines of C1 and C2

    python experiments/t60_measure.py old      the measure on topic 53's stored numbers, before anything new: should give about +0.80 (0.63 to 0.91) for network with table and +0.53 (0.38 to 0.67) with UCF
    python experiments/t60_measure.py test     measure, band, control and lines on made-up numbers

MEASURE. Both quantities and ln(nodes) are ranked over all games (ties share a rank). In each family both are regressed on 1, r, r^2, r^3 with r the rank of size, and what is left is correlated over all games
(Pearson). Something else can be taken out as well: its rank, as one more line (or curve) for each family. For one family alone everything is ranked within it.
BAND. 5% to 95% of 10,000 redrawings of the games within each family, ranks and curves anew each time.
CONTROL. The second quantity goes to another game of like size in the same family: games in order of size (equal sizes in random order) are cut into fives, and in each five the numbers change places until no game has its
own (as in topic 53's control). Mean, 5% and 95% of 2,000 such swaps.
  By the made-up numbers it shows size that is left in, and lies a little under 0 where there is a strong link and none is (-0.1 at a link of +0.73): what the curve leaves sums to 0 in each family.
LINES of C1 and C2. holds: at least +0.35 and the band above 0. against: at most +0.15. between: the rest.
"""

import math
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import t60_core as C

DRAWN, SWAPS, SEED, HIGH, LOW = 10_000, 2_000, 60, 0.35, 0.15
GROUP = 5


def left(columns, family, ranks, more=None, power=1, curve=3):
    """What size (and MORE) leave of each of the first columns. columns: [a, b, ..., size], each redrawings x games"""
    *ys, size = columns
    if ranks == "all":
        ys, size = [rankdata(y, axis=1) for y in ys], rankdata(size, axis=1)
        more = None if more is None else rankdata(more, axis=1)
    out = [np.empty(y.shape) for y in ys]
    for f in np.unique(family):
        m = family == f
        rank = (lambda x: rankdata(x[:, m], axis=1)) if ranks == "family" else (lambda x: x[:, m])
        mid = lambda r: (r - r.mean(1, keepdims=True)) / np.maximum(r.std(1, keepdims=True), 1e-300)                 # noqa: E731  only for the arithmetic: the curves are the same
        s = mid(rank(size))
        X = [s ** k for k in range(curve + 1)]
        if more is not None:
            t = mid(rank(more))
            X += [t ** k for k in range(1, power + 1)]
        X = np.stack(X, 2)
        P = np.linalg.pinv(X, rcond=1e-9)                                   # a redrawing may hold fewer than four sizes
        for y, o in zip(ys, out):
            r = rank(y)
            o[:, m] = r - np.einsum("igk,ik->ig", X, np.einsum("ikg,ig->ik", P, r))
    return out


def corr(a, b, size, family, more=None, power=1, ranks="all", curve=3):
    a, b = left([a, b, size], family, ranks, more, power, curve)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))    # each family's leftovers sum to 0


def redrawn(family, n, seed=SEED):
    rng, out = np.random.default_rng(seed), np.empty((n, len(family)), int)
    for f in sorted(set(family)):
        i = np.nonzero(family == f)[0]
        out[:, i] = i[rng.integers(len(i), size=(n, len(i)))]
    return out


def swapped(nodes, family, n, seed=SEED):
    """n rows; game g gets the number of game row[g] of its five, never its own"""
    rng, out = np.random.default_rng(seed), np.empty((n, len(family)), int)
    for f in sorted(set(family)):
        i = np.nonzero(family == f)[0]
        for k in range(n):
            o = i[np.lexsort((rng.random(len(i)), nodes[i]))]
            for b in np.array_split(o, max(1, round(len(o) / GROUP))):
                q = rng.permutation(len(b))
                while (q == np.arange(len(b))).any():
                    q = rng.permutation(len(b))
                out[k, b] = b[q]
    return out


def number(d, a, b, more=None, power=1, ranks="all", curve=3, n=DRAWN, swaps=SWAPS):
    """r, band and control of two columns of a frame with `family` and `nodes`; games without one of them are left out"""
    d = d[np.isfinite(d[[a, b] + ([more] if more else [])].to_numpy(float)).all(1)]
    x, y, s, f = d[a].to_numpy(float), d[b].to_numpy(float), np.log(d.nodes.to_numpy(float)), d.family.to_numpy()
    z = d[more].to_numpy(float) if more else None
    at = lambda i, j=None: corr(x[i], y[i if j is None else j], s[i], f, None if z is None else z[i], power, ranks, curve)       # noqa: E731
    one = np.arange(len(d))[None]
    out = dict(r=float(at(one)[0]), games=len(d))
    if n:
        many = np.concatenate([at(k) for k in np.array_split(redrawn(f, n), max(1, n // 1000))])
        low, high = np.nanquantile(many, (0.05, 0.95))
        out |= dict(low=float(low), high=float(high), lost=int(np.isnan(many).sum()))
    if swaps:
        many = at(np.repeat(one, swaps, 0), swapped(s, f, swaps))
        out |= dict(control=float(many.mean()), control_low=float(np.quantile(many, 0.05)), control_high=float(np.quantile(many, 0.95)))
    return out


def verdict(x):
    return "holds" if x["r"] >= HIGH and x["low"] > 0 else "against" if x["r"] <= LOW else "between"


def text(x):
    return f"{x['r']:+.2f} ({x['low']:+.2f} to {x['high']:+.2f}), control {x['control']:+.2f} ({x['control_low']:+.2f} to {x['control_high']:+.2f}), {x['games']} games"


# ---------------------------------------------------------------- the old results


def old():
    """Topic 53's lab numbers came from a curve up to the second power (its author's scratch script), the analysis session's from the third, which the plan of topic 60 asks for"""
    d = pd.read_csv(C.RESULTS / "t53-numbers.csv")
    d["ucf_twice"] = d.ucf / d["range"]
    for how, k in (("second power, ranks over all", dict(curve=2)), ("THIRD POWER, RANKS OVER ALL (used)", {}), ("third power, ranks in each family", dict(ranks="family"))):
        for name, b in (("network with table", "table_1000"), ("network with UCF 100", "ucf"), *([("the same, UCF's error over the range twice", "ucf_twice")] if not k else [])):
            print(f"{how}: {name} {text(number(d, 'net_1000', b, **k))}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("old", "test"):
        sys.exit(__doc__)
    C.settle()
    if what == "old":
        with C.turn():
            old()
    else:
        import t60_tests
        with C.turn():
            fine = t60_tests.main()
        if not fine:
            sys.exit(1)
    C.note(f"measure {what}", C.cpu())
    print(f"{C.cpu():.1f} core-seconds")
