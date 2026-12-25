"""Topic 49, exploring (amendment 21): which trait of a two-stage game puts it into its group?

    python experiments/t49_traits.py --fresh     draws 1 to 12 and 231 to 310 -> results/t49-traits.csv; t49_tables.py makes the tables

Solved with the lab's recommended exact rule (UC) until NashConv is at most 1e-13 of the payoff range or 20,000 passes. An equilibrium need not be the only one. Per draw:
  nash_conv, passes     of that solution, over the range
  mix_reached, mix_all  infosets where no action has 98% or more: among those that play of both reaches with a chance above 1e-6, and among all 20
  mix_share             the share of play at such places: reach summed over them, over the reach of all
  G                     what the players would gain by seeing the other's type, summed over both, over the range: topic 11's, as in t38_forecast.py (at plain CFR's average after 100 passes)
  gap_min               the smallest difference between the two actions' values at a reached infoset, times 2 / range. Practically 0 as soon as one mixes
  gap_min_pure          the same among the reached infosets that don't mix
  range                 of the payoffs
"""
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy.stats as st

import t49_easing as T

RUN = T.HOME / "bin" / "t30_run-20261222.exe"
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RESULTS = T.Path(__file__).resolve().parent.parent / "results"
TRAITS = ["mix_reached", "mix_all", "mix_share", "G", "gap_min", "gap_min_pure", "range"]


def solve(game, d):
    p = T.subprocess.Popen([str(RUN), game, UC, "0", "20000", "1e-13", "-", "1", f"{d}/x"], stdout=T.subprocess.PIPE, stderr=T.subprocess.PIPE, text=True, creationflags=T.IDLE)
    err = p.communicate()[1]
    assert p.returncode == 0, err[-500:]
    c, m = pd.read_csv(f"{d}/x.csv").iloc[-1], int(open(f"{d}/x.info").read().split()[1])
    x = np.fromfile(f"{d}/x.bin")
    answer, last = x[-2 * m:-m], x[-m:]
    better = answer if c.nash_conv <= c.nash_conv_last else last
    return better, min(c.nash_conv, c.nash_conv_last), int(c.iteration), T.processor(p)


def traits(draw, fresh):
    import t11_traits as t11
    t11.lower_priority = T.idle                                             # `measure` calls it
    t11.t08.export = lambda name, tmp: t11.t08.equilibria.load(name[5:])      # the file itself, without a lab process
    game = T.tree(draw, 2, fresh)
    with tempfile.TemporaryDirectory(dir=T.HOME) as d:
        x, nc, passes, cpu = solve(game, d)
    tree = t11.t08.Tree(t11.t08.equilibria.load(game[5:]))
    assert (tree.nact == 2).all()
    pe = tree.pe(x)
    v, reach = tree.up(pe, tree.leaf), tree.down(pe)
    at = np.nonzero(tree.dec)[0]
    r = np.bincount(tree.infoset[at], reach[at], minlength=tree.NI)
    gap = np.zeros(tree.NI)
    for p in (0, 1):
        others = tree.down(np.where(tree.eplayer == p, 1.0, pe))
        e = np.nonzero(tree.eplayer == p)[0]
        q = np.bincount(tree.slot[e], others[tree.eparent[e]] * v[tree.echild[e]], minlength=tree.NS)
        w = np.bincount(tree.infoset[at], others[at], minlength=tree.NI)
        mine = (tree.player == p) & (w > 0)
        gap[mine] = np.abs(q[tree.off[mine]] - q[tree.off[mine] + 1]) / w[mine]
    gap *= 2 / tree.range
    mix, on = np.maximum(x[tree.off], x[tree.off + 1]) < .98, r > 1e-6
    row = t11.measure(game)
    return dict(draw=draw, nash_conv=nc / tree.range, passes=passes, mix_reached=int((mix & on).sum()), mix_all=int(mix.sum()), mix_share=r[mix].sum() / r.sum(), G=row["G"],
                gap_min=gap[on].min(), gap_min_pure=gap[on & ~mix].min() if (on & ~mix).any() else np.nan, range=tree.range), cpu


def rank(x, y, i):
    """Rank correlation of the draws, and its band over the redrawings I"""
    c = lambda a, b: ((a - a.mean(-1, keepdims=True)) * (b - b.mean(-1, keepdims=True))).sum(-1) / np.sqrt(((a - a.mean(-1, keepdims=True)) ** 2).sum(-1) * ((b - b.mean(-1, keepdims=True)) ** 2).sum(-1))  # noqa: E731
    f = lambda a, b: c(st.rankdata(a, axis=-1), st.rankdata(b, axis=-1))       # noqa: E731
    with np.errstate(invalid="ignore"):
        z = f(x[i], y[i])
    return f(x, y), *np.nanquantile(z, (.05, .95))


def groups(r):
    """Draws at two stages, base B, 100 traversals: ln(gauge), mean of both seeds, and the group if both runs are in the same"""
    x = r[(r.base == "B") & (r.stages == 2) & (r.batch == 100)]
    g = x.groupby("draw").group.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "apart")
    return x.groupby("draw").gauge.mean(), g


def chance(a, b):
    """The chance that a value of A is above one of B, ties half"""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    return ((a > b) + .5 * (a == b)).mean()


def cut(a, b):
    """The threshold and side (1: A above it) with the most even share of A and B sorted rightly"""
    v = np.unique(np.concatenate([a, b]))
    best = (0, 0, 1)
    for c in (v[1:] + v[:-1]) / 2:
        for side in (1, -1):
            s = ((side * (a - c) > 0).mean() + (side * (b - c) > 0).mean() * -1 + 1) / 2
            best = max(best, (s, c, side))
    return best


def tables(r, used):
    t = pd.read_csv(RESULTS / "t49-traits.csv").set_index("draw")
    out = ["## Exploring: which trait puts a game into its group?", "",
           "Two stages, base B, 100 traversals. The words are explained in t49_traits.py. Rank correlation with ln(gauge), mean of both seeds, 90% band over the draws. "
           "\"Sorted\": the chance that the trait is larger in a luck-bound draw than in a pull-bound one (0.5: no use; 0 or 1: perfect), for draws with both runs in the same group. "
           "Threshold: the best one on the fresh draws, and how many draws it puts into the right group there and, unchanged, on the used ones.", "",
           "| Trait | Rank correlation, fresh | Used | Sorted, fresh | Sorted, used | Luck-bound if | Right, fresh | Right, used | Median: luck-bound, pull-bound |", "|" + "---|" * 9]
    (g, who), (g0, who0) = groups(r), groups(used)
    i, i0 = np.random.default_rng(49).integers(len(g), size=(10_000, len(g))), np.random.default_rng(49).integers(len(g0), size=(10_000, len(g0)))
    for name in TRAITS:
        x, x0 = t.loc[g.index, name].fillna(np.inf), t.loc[g0.index, name].fillna(np.inf)
        c, low, high = rank(x.values, g.values, i)
        c0, low0, high0 = rank(x0.values, g0.values, i0)
        a, b, a0, b0 = x[who == "luck-bound"], x[who == "pull-bound"], x0[who0 == "luck-bound"], x0[who0 == "pull-bound"]
        _, at, side = cut(a.values, b.values)
        right = lambda a, b: f"{(side * (a - at) > 0).sum() + (side * (b - at) < 0).sum()} of {len(a) + len(b)}"      # noqa: E731
        out.append(f"| {name} | {c:+.2f} ({low:+.2f} to {high:+.2f}) | {c0:+.2f} ({low0:+.2f} to {high0:+.2f}) | {chance(a, b):.2f} | {chance(a0, b0):.2f} | {'above' if side > 0 else 'below'} {at:.3g} | "
                   f"{right(a, b)} | {right(a0, b0)} | {a.median():.3g}, {b.median():.3g} |")
    n = pd.crosstab(t.loc[g.index].mix_reached, who)
    out += ["", "Fresh draws by the number of reached places that mix:", "", "| Mixing places reached | " + " | ".join(n.columns) + " |", "|" + "---|" * (1 + n.shape[1])]
    out += [f"| {k} | " + " | ".join(map(str, v)) + " |" for k, v in zip(n.index, n.values)]
    out += ["", f"The solutions' NashConv over the range: at most {t.nash_conv.max():.0e}. Always putting a draw into the larger group is right for {max((who == 'luck-bound').sum(), (who == 'pull-bound').sum())} of {who.isin(['luck-bound', 'pull-bound']).sum()}."]
    return out


if __name__ == "__main__":
    T.idle()
    fresh = "--fresh" in sys.argv[1:]
    rows, cpu = [], 0
    for draw in [*T.USED, *(T.FRESH if fresh else [])]:
        while why := T.slow():
            print(why, flush=True)
            time.sleep(60)
        row, c = traits(draw, fresh)
        rows.append(row)
        cpu += c
    d = pd.DataFrame(rows)
    if fresh:
        d.to_csv(RESULTS / "t49-traits.csv", index=False)
    else:
        print(d.to_string(index=False))
    with open(T.HOME / "spent.csv", "a") as f:
        f.write(f"traits,{cpu + time.process_time():.3f},{len(d)}\n")
    print(f"{len(d)} draws, {cpu + time.process_time():.1f} core-seconds, largest NashConv {d.nash_conv.max():.1e}")
