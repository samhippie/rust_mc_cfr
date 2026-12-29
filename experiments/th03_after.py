"""Topic T3, everything SEEN AFTERWARDS: no line of topics/theory/batch-01/T3.md depends on it. Its output is kept in topics/theory/batch-01/T3-printed/after.txt.

    python th03_after.py kinds         both halves, stored runs: last strategy and average with and without a rotation, clocks, other rules (points 1, 3, 7; line 6)
    python th03_after.py waits         trees without a rotation that were exact late: which losing move they waited for (point 2)
    python th03_after.py firm          who carries line 1, the misses of lines 1, 2 and 4, the falls of the tables (the misses, How firm, point 6)
    python th03_after.py paths         the misses of line 1 pass by pass: run beside law (the table of the six misses)
    python th03_after.py mended        lines 1, 2 and 4 with the mended law, and how far all other forecasts move (How firm). 35 core-seconds, so through th_slot.py
    python th03_after.py randoms       line 12: who is fed at the end, and which speeds stand near 1 : 2 (points 4 and 5)
    python th03_after.py size          line 12's `kept` by the plain formula, without the law's own split into swings (To count it again)
    python th03_after.py example       quiet test trees with one rotation: step, angle, clock, told and run (the page's example)
    python th03_after.py recount       what I looked up for "After the recount": how far the sums really get in D passes, games with many solutions, how picky the builder is

    python th03_after.py all           all of them in this order, about a minute, so through th_slot.py

Needs the raw files of `th03_read.py` in th03_law.HOME, the results/th03-*.csv and the pool's stored runs. Errors are NashConv, as shares of the payoff range.
`waits` and `paths` run CFR+ again on a few trees, for a second or two. Nothing is written.
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th03_games as M                                            # noqa: E402  (sets the number of threads first)
import th_games as G                                              # noqa: E402
import th03_law as T                                              # noqa: E402
import th03_read as R                                             # noqa: E402
import th_pool as P                                               # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402

EXACT = 1e-12
stored = lambda name: pickle.loads((T.HOME / f"{name}.pkl").read_bytes())
table = lambda part, half, key: pd.read_csv(R.RESULTS / f"th03-{part}-{half}.csv").set_index(key)
quant = lambda v, p=(.1, .5, .9): [float(f"{x:.3g}") for x in v.dropna().quantile(list(p))]


def share(right):
    k, n = int(np.sum(right)), len(right)
    return f"{k} of {n} ({R.band(k, n, .95)[0]:.0%} to {R.band(k, n, .95)[1]:.0%})"


def standard(half):
    r = P.runs(half)
    return r[r.id.isin(R.pick(half, 0))]


def kinds():
    t, r, d = P.table().set_index("id"), pd.concat(map(standard, ("look", "test"))), pd.concat([table("trees", h, "id") for h in ("look", "test")])
    at = lambda rule, what: r[r.rule == rule].pivot(index="id", columns="pass", values=what)
    avg, last, other = at("CFR+", "average"), at("CFR+", "last"), at("half prediction", "last")
    none = t.rotations[last.index] == 0
    print(f"{len(last)} trees, {none.sum()} without a rotation. Last strategy exact after 100, 1000, 10,000 passes:")
    for name, k in (("no rotation", none), ("a rotation", ~none)):
        print(f"   {name}:", *(share(last[c][k] < EXACT) for c in (100, 1000, 10_000)))
    print("   no rotation: the solution mixes nowhere in", (t.mixes[last.index][none] == 0).sum(), "| mixes, and somebody is free in",
          ((t.mixes[last.index] > 0) & (t.free_path0[last.index] + t.free_path1[last.index] > 0))[none].sum())
    power = -np.log10(np.maximum(avg[10_000], 1e-300) / avg[1000])
    print("average's power from pass 1000 to 10,000. Up to 1.8: a rotation in", share(~none[power <= 1.8]), "| above: none in", share(none[power > 1.8]),
          "| up to 1.8 without one:", power.index[(power <= 1.8) & none].tolist())
    a, b = np.exp(d.near_average - d.far_average), np.exp(d.near_last - d.far_last)
    print("a rotation, around pass 8660 to 86,600: average's error falls", quant(a), "times, last strategy's", quant(b), "| average slower than 1/T:", share(a < 10),
          "| last strategy got worse:", b[b < 1].round(3).to_dict())
    x, fall = (86_600 - 10_000) / d.from4_clock, np.exp(d.from4_start_last - d.far_last)
    print("clock over the passes ahead (76,600), where told: average slower than 1/T", quant(1 / x[a < 10]), "| not slower", quant(1 / x[a >= 10]), "in", x[a >= 10].notna().sum(), "of", (a >= 10).sum())
    for name, k in (("less than a tenth of the clock", x <= .1), ("more", x > .1)):
        print(f"   passes ahead are {name}: {k.sum()} trees, last strategy's error falls {quant(fall[k])} times")
    A, H = ((v[~none] <= 1e-3).idxmax(axis=1).where((v[~none] <= 1e-3).any(axis=1), np.inf) for v in (avg, other))
    print("a rotation: half prediction's last strategy is at 0.1% of the range before CFR+'s average in", share(H < A), ", later in", (H > A).sum(), "| medians", H.median(), A.median(),
          "| better than it after 10,000 passes in", share((other[10_000] < avg[10_000])[~none]))
    print("   medians after 10,000 passes: CFR+ average, last; half prediction last:", *(f"{v[10_000][~none].median():.1e}" for v in (avg, last, other)))


def waits():
    t, ends = P.table().set_index("id"), [90, 100, 300, 1000, 2000, 3000, 5000, 7000, 10_000, 12_000]
    for half in ("look", "test"):
        last = standard(half).query("rule == 'CFR+'").pivot(index="id", columns="pass", values="last")
        last = last[t.rotations[last.index] == 0]
        late = last.index[last[100] >= EXACT]
        D = T.run([dict(name=i, game=P.load(i)[0], passes=ends[-1], states=ends, ends=ends) for i in late], "after-waits")
        for i in late:
            game = P.load(i)[0]
            print(f"{i}: exact at the look after pass {last.columns[last.loc[i] < EXACT].min()}, last move came or went at pass {int(D[i]['win'][-1, 8])}, range {game.range:.3g}")
            for p in (0, 1):
                r = D[i]["R"][p]
                on = r > T.DUST * game.size
                for j in np.flatnonzero(on[1] & ~on[-1]):
                    loss = (r[0, j] - r[1, j]) / 10
                    print(f"   player {p + 1}, move {j}: regret sum after pass 100 {r[1, j]:.4g}, loses {loss:.3g} a pass, so told to leave at pass {100 + r[1, j] / loss:.0f}")


def firm():
    d = table("trees", "test", "id")
    d = d[d.rotations <= R.MOST]
    q3, q4 = d[d.quiet3], d[d.quiet4]
    near = lambda a, b: (a - b).abs() < R.CLOSE
    for name, q, a, b in (("1", q3, "from3_far_average", "far_average"), ("2", q4, "from4_far_average", "far_average"), ("4", q3, "from3_far_last", "far_last")):
        print(f"line {name}, told over run of the misses:", np.exp(q[a] - q[b])[~near(q[a], q[b])].round(3).to_dict())
    hit = near(q3.from3_far_average, q3.far_average)
    for f in q3.family.unique():
        k = q3.family == f
        print(f"line 1, {f}: {hit[k].sum()} of {k.sum()}. All others: {hit[~k].sum()} of {(~k).sum()}, 98% {np.round(R.band(int(hit[~k].sum()), int((~k).sum()), .98), 2).tolist()}")
    D = stored("trees-test")["leduc-081"]
    print("line 4's border case leduc-081, told over run by the list of times (it sets the angles drawn):", {str(ts): round(float(np.exp(
        T.foretell(P.load("leduc-081")[0], D, 0, 1000, ts)[-1]["last"] - d.far_last["leduc-081"])), 4) for ts in ([1000, 8660, 86_600], [8660, 86_600], [86_600])})
    a = pd.read_csv(R.RESULTS / "th03-tables-test.csv")
    a["fall"] = np.where(a["last"] < 1e-9, 0, a["last"] / a.before)
    f, g = a.pivot(index="seed", columns="arm", values="fall"), a[a.arm == "fed"].set_index("seed")
    print("tables, last error against 100 times earlier, smallest and largest:", {k: [float(round(f[k].min(), 2)), float(round(f[k].max(), 2))] for k in f})
    print("fed: speeds 1 to", g.ratio.min(), "to", g.ratio.max(), "| line 10's misses:", g[~near(np.log(g.slow), np.log(g.told))][["slow", "told", "at0"]].to_dict("index"))
    print("from even play: above 0.9 in", (f.usual > .9).sum(), ", above 1 in", (f.usual > 1).sum(), "of", len(f), "| shares of prediction told:", quant(a[a.arm == "third"].theta * 3, (0, 1)))


def paths():
    ends = np.unique(np.geomspace(1000, 100_000, 13).round().astype(int)).tolist()
    ids = ["signal-119", "duel-018", "duel-063", "leduc-093", "goofspiel-007", "goofspiel-016"]
    P.check_open(ids)
    trees, S = {i: P.load(i)[0] for i in ids}, stored("trees-test")
    D = T.run([dict(name=i, game=g, passes=ends[-1], states=ends, ends=ends) for i, g in trees.items()], "after-paths")
    for i, g in trees.items():
        W, o, told = D[i]["win"], T.Own(g, [r[0] for r in D[i]["R"]]), {}
        f = {v["t"]: v for v in T.foretell(g, D[i], 0, 1000, ends[1:])}
        if o.ok:
            told = {t: (np.sqrt(o.angle2(v)), o.h.copy()) for t, v, _ in T.follow(o, o.swings(o.R)[2], ends[0], ends[1:])}
        dust = [float(r[(r > 0) & (r <= T.DUST * g.size)].max(initial=0)) for r in S[i]["R"]]
        print(f"\n{i}. Largest regret sum that is only rounding, per player: {dust}. Moves came or went, share of the passes up to",
              ", ".join(f"{int(w[0])}: {w[7] / w[1]:.3f}" for w in S[i]["win"]))
        print("A row: pass | share of the passes since the last row in which a move came or went | run: angles of the swings (fastest first), steps | law: the same | last error run, told")
        for k, t in enumerate(ends):
            e, q = T.Own(g, [r[k] for r in D[i]["R"]]), told.get(t)
            print(f"  {t:7d} | {W[k, 7] / W[k, 1]:.3f} |", f"{np.sqrt(e.angle2(e.swings(e.R)[2])).round(3).tolist()} {e.h.round(4).tolist()}" if e.ok else "-", "|",
                  f"{q[0].round(3).tolist()} {q[1].round(4).tolist()}" if q and f else "-", f"| {np.exp(W[k, 2]) / g.range:.2e}", f"{np.exp(f[t]['last']) / g.range:.2e}" if t in f else "-")


def mended():
    D, d, big = stored("trees-test"), table("trees", "test", "id"), {}
    d = d[d.rotations <= R.MOST].copy()
    for i in d.index:
        for n, k, t0, times, do in ((3, 0, 1000, (1000, 8660, 86_600) if d.quiet3[i] else (1000, 8660), True), (4, 1, 10_000, (10_000, 86_600), d.quiet4[i])):
            for v in T.foretell(P.load(i)[0], D[i], k, t0, times) if do else ():
                for q in ("average", "last"):
                    c = f"from{n}_{ {t0: 'start', 8660: 'near', 86_600: 'far'}[v['t']]}_{q}"
                    if np.isnan(d.at[i, c]):
                        print("only now:", i, c)
                        d.at[i, c] = v[q]
                    else:
                        big[i, c] = abs(v[q] - d.at[i, c])
    print(f"{len(big)} numbers that were there before, largest change in ln {max(big.values()):.4f}")
    q3, q4, near = d[d.quiet3], d[d.quiet4], lambda a, b: (a - b).abs() < R.CLOSE
    R.line("1 with the mended law", near(q3.from3_far_average, q3.far_average), 1 / 2, 2 / 3, .98)
    R.line("2 with the mended law", near(q4.from4_far_average, q4.far_average), 2 / 3, .8)
    R.line("4 with the mended law", near(q3.from3_far_last, q3.far_last), 2 / 3, 2 / 3)


def randoms():
    for half in ("look", "test"):
        D, v, rows = stored(f"randoms-{half}"), table("randoms", half, "seed"), {}
        for seed in v.index:
            row = {}
            for k, x in enumerate(("early", "late")):
                o = T.Own(M.two_steps(seed), [r[k] for r in D[str(seed)]["R"]])
                a, turn = o.angle2(o.swings(o.R)[2]), np.arcsin(o.h / 2)
                row[x] = np.delete(turn / turn[np.argmax(a)], np.argmax(a))
            rows[seed] = row
        w, bins = v.join(pd.DataFrame.from_dict(rows, orient="index")), [1.8, 1.9, 2.002, 2.1, 2.2]
        print(f"{half}, {len(w)} random trees. Other swings by their speed over the largest swing's, bins {bins}:", {x: np.histogram(np.concatenate(w[x].tolist()), bins)[0].tolist() for x in ("early", "late")})
    t, near = P.table().set_index("id"), []
    for half in ("look", "test"):
        D3 = stored(f"trees-{half}")
        for i in R.pick(half):
            if 2 <= t.rotations[i] <= R.MOST:
                k = [int(x) for x in D3[i]["t"]].index(10_000)
                o = T.Own(P.load(i)[0], [r[k] for r in D3[i]["R"]])
                if o.ok and len(o.h) > 1:
                    a, turn = o.angle2(o.swings(o.R)[2]), np.arcsin(np.minimum(o.h / 2, 1))
                    m = np.argmax(a)
                    near += [turn[j] / turn[m] for j in range(len(a)) if j != m and a[j] > 1e-3 * a.sum()]
    print("natural trees, both halves, after pass 10,000, the same with bins [1.8, 2.0, 2.2]:", np.histogram(near, [1.8, 2.0, 2.2])[0].tolist())
    w["pair"] = [((r > 1.8) & (r <= 2.002)).any() for r in w.late]
    kept, dead = w.kept >= .9, w.kept < .6
    print("kept at least 0.9:", share(kept), "| a pair at 1.8 to 2.0 at the end: the law missed", share(w.pair[kept & (w.law < .6)]), ", it told", share(w.pair[kept & (w.law >= .6)]), ", swing lost", share(w.pair[dead]))
    rows = {}
    for seed in [*w.index[kept], *w.index[dead][::5]]:
        o = T.Own(M.two_steps(seed), [r[1] for r in D[str(seed)]["R"]])
        z = o.swings(o.R)[2]
        m = T.groups(o.h)[np.argmax(o.angle2(z))]
        rows[seed] = [T.feeding(o, z, one_pace=x)[0][m] for x in (False, True)]
    f = pd.DataFrame.from_dict(rows, orient="index", columns=["own", "one"]).join(w.kept)
    for name, k in (("kept at least 0.9", f.kept >= .9), ("swing lost, every fifth", f.kept < .6)):
        print(f"by the law at the end the largest swing feeds itself, {name}: {share(f.own[k] > 0)}. With all sums at one pace: {(f.one[k] > 0).sum()}")


def size():
    D, v = stored("randoms-test"), table("randoms", "test", "seed")

    def plain(g, s, R):
        top, length = 0.0, 0.0
        for p, side in enumerate(g.side):
            x, sig = s.x[p], side.share(s.x[p])
            for k in range(side.m):
                j = slice(side.start[k], side.start[k] + side.count[k])
                reach, rho = x[side.parent[k]], np.linalg.norm(R[p][j])
                S = rho / np.linalg.norm(sig[j])
                top += reach * ((R[p][j] - S * sig[j]) ** 2).sum() / S
                length += reach * np.linalg.norm(sig[j]) * rho
        return np.sqrt(top / (length / 2))

    def kept(i):
        g = M.two_steps(int(i))
        s = G.solve(g)
        a, b = (plain(g, s, [R[k] for R in D[str(i)]["R"]]) for k in (0, 1))
        return b / a

    r = np.array([kept(i) / v.kept[i] for i in np.random.default_rng(1).choice(v.index, 40, replace=False)])
    print(f"`kept` by the plain formula over the stored one, 40 trees by lot: {r.min():.3f} to {r.max():.3f}, median {np.median(r):.3f}")
    print("trees with at least 0.9, of those stored above 0.8: plain", sum(kept(i) >= .9 for i in v.index[v.kept > .8]), "| stored", (v.kept >= .9).sum())


def example():
    d, D, t = table("trees", "test", "id"), stored("trees-test"), P.table().set_index("id")
    d = d[(d.rotations == 1) & d.quiet3 & d.from3_far_average.notna()]
    for i in d.index:
        g, r = P.load(i)[0], d.loc[i]
        o = T.Own(g, [x[0] for x in D[i]["R"]])
        z, e = o.swings(o.R)[2], lambda c: f"{np.exp(r[c]) / g.range:.2e}"
        print(f"{i:14s} {t.nodes[i]:5d} nodes, step {o.h[0]:.4f}, angle {np.sqrt(o.angle2(z)[0]):.5f}, clock {T.clock(o, z):9.0f} | last error at first {e('start_last')}, around 8660 told {e('from3_near_last')} run"
              f" {e('near_last')}, around 86,600 {e('from3_far_last')} {e('far_last')} | average {e('start_average')}, {e('from3_near_average')} {e('near_average')}, {e('from3_far_average')} {e('far_average')}")


def recount():
    rows, t = [], P.table().set_index("id")
    for half in ("look", "test"):                                 # the look half's states go up to pass 100,000
        D, d = stored(f"trees-{half}"), table("trees", half, "id")
        for i in d.index[(d.rotations <= R.MOST) & d.quiet3]:
            g, at = P.load(i)[0], [int(x) for x in D[i]["t"]]
            o = {x: T.Own(g, [r[k] for r in D[i]["R"]]) for k, x in enumerate(at)}
            if o[1000].ok and len(o[1000].h):
                c = T.clock(o[1000], o[1000].swings(o[1000].R)[2])
                rows += [(i, (x - 1000) / c, sum(o[x].L) / sum(o[1000].L)) for x in at[1:] if o[x].ok]
    v = pd.DataFrame(rows, columns=["id", "D", "grew"])
    print("the stored runs, trees quiet at pass 1000, D as read then, passes gone since in D: how many times as large the sums are, .1 .5 .9")
    for lo, hi in ((.7, 1.4), (1.4, 3), (3, 8), (8, 16), (16, 60)):
        w = v[(v.D > lo) & (v.D <= hi)].sort_values("D").groupby("id").tail(1)
        print(f"   {lo} to {hi} D: {len(w)} trees, {quant(w.grew)}, doubled in {(w.grew >= 2).sum()}")
    r = pd.concat(map(standard, ("look", "test"))).id.unique()
    turn, free = t.rotations[r] > 0, t.free_path0[r] + t.free_path1[r] > 0
    print(f"{len(r)} trees: somebody is free in {free.sum()}, with a rotation in {(free & turn).sum()} of {turn.sum()}, without in {(free & ~turn).sum()} of {(~turn).sum()}")
    tries = []
    for seed in range(937_500, 937_540):                          # T3's test tables: solutions drawn until one passes
        rng, k, n = np.random.default_rng(seed), 0, 3 + seed % 2
        while not rng_draw(rng, n):
            k += 1
        tries.append(k + 1)
    print("random solutions drawn for one of the 40 tables: mean", np.mean(tries), "median", np.median(tries))


def rng_draw(rng, n):
    """One turn of th03_games.directions, with table's marks"""
    x, y = rng.dirichlet(np.full(n, 3.0)), rng.dirichlet(np.full(n, 3.0))
    if min(x.min(), y.min()) < .08:
        return False
    p, q = (np.linalg.svd(v[None])[2][1:].T @ np.linalg.qr(rng.normal(size=(n - 1, n - 1)))[0] for v in (x, y))
    beta, g = (x @ x) * p.sum(0) ** 2 + (y @ y) * q.sum(0) ** 2, M.shares(np.r_[2.0, M.THIRD ** np.arange(n - 2.0)])
    return beta[0] - g[0, 1:] @ beta[1:] - .5 - 2 * beta[1] * g[0, 1] > .1


if __name__ == "__main__":
    parts = {f.__name__: f for f in (kinds, waits, firm, paths, mended, randoms, size, example, recount)}
    for part in parts if sys.argv[1] == "all" else sys.argv[1:]:
        print(f"\n==== {part}")
        parts[part]()
