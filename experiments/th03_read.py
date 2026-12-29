"""Topic T3: the deciding runs, and the answers to the lines of topics/theory/batch-01/T3.md. The first three go through th_slot.py.

    python th03_read.py trees look|test       part 2: CFR+ on the pool's trees with a rotation, 100,000 passes, and the forecasts
    python th03_read.py tables look|test      parts 1 and 4: tables with a dial, four arms, then three shares of prediction
    python th03_read.py randoms look|test     part 3: random trees, who is fed and by what
    python th03_read.py lines look|test       only the lines, from results/th03-*.csv and the pool's stored runs

`trees test` refuses to start before the coordinator has written the words "T3: go" into OPEN.md, and line 7 is read with it. Runs are kept in HOME, a second call goes on where the first was
stopped. Nothing is fitted: a forecast is made by th03_law.foretell from the state after pass T0 alone. What the rival needs (the typical
fall) is the look half's, written down in ALIKE below. In the csv files errors are natural logarithms of NashConv in payoffs, averaged over
the passes of a window. NEAR and FAR are the windows, T0 the two starts.
"""
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th03_games as M                                            # noqa: E402  (th_games sets the number of threads first)
import th03_law as T                                              # noqa: E402
import th_pool as P                                               # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
from scipy.stats import beta as beta_law                          # noqa: E402

RESULTS = Path(__file__).parents[1] / "results"
T0, NEAR, FAR, ENDS = (1000, 10_000), (7499, 10_000), (74_989, 100_000), [316, 1000, 3162, 7499, 10_000, 74_989, 100_000]
MOST = 15                                                         # rotations: beyond that the law takes too long
ALIKE = {"average": -4.561, "last": -1.113, "average4": -1.845}   # look half, quiet trees: median of ln(error in FAR / error in passes 317 to 1000), the third from NEAR
CLOSE = np.log(1.1)

# ------------------------------------------------------------------------------------------------ part 2


def pick(half, least=1):
    """The half's trees with at least so many rotations, without twins of used games, and of twins in the pool only the first (look first)"""
    t = P.table().set_index("id", drop=False)
    q = t[(t.half == half) & (t.rotations >= least) & t.used_twin.isna()]
    before = lambda i, j: (t.half[j] == "look", j < i) > (t.half[i] == "look", i < j)
    return [i for i in q.index if not any(before(i, j) for j in str(q.pool_twins[i]).split() if j in t.index)]


def over(W, a, b, column, share=False):
    """A window's column over the passes a + 1 to b"""
    q = W[(W[:, 0] > a) & (W[:, 0] <= b)]
    return q[:, column].sum() / q[:, 1].sum() if share else q[:, 1] @ q[:, column] / q[:, 1].sum()


def trees(half):
    ids, store = pick(half), T.HOME / f"trees-{half}.pkl"
    P.check_open(ids)
    if half == "test" and "T3: go" not in P.OPEN.read_text(encoding="utf-8"):
        raise SystemExit("Refused: the test half isn't open for T3 yet, OPEN.md doesn't say `T3: go`")
    D = pickle.loads(store.read_bytes()) if store.exists() else {}
    todo = [i for i in ids if i not in D]
    for k in range(0, len(todo), 40):
        jobs = []
        for i in todo[k:k + 40]:
            game, s = P.load(i)
            jobs.append(dict(name=i, game=game, passes=ENDS[-1], states=list(T0), ends=ENDS, watch=T.watched(game, s)))
        D.update(T.run(jobs, f"trees-{half}"))
        store.write_bytes(pickle.dumps(D))
    t, rows, begun = P.table().set_index("id"), [], time.time()
    for i in ids:
        W, game = D[i]["win"], P.load(i)[0]
        row = dict(id=i, family=t.family[i], rotations=t.rotations[i], free=int(t.free_path0[i] + t.free_path1[i]), range=game.range)
        for name, a, b in (("start", 316, 1000), ("near", *NEAR), ("far", *FAR)):
            row |= {f"{name}_last": over(W, a, b, 2), f"{name}_average": over(W, a, b, 4)}
        row |= dict(quiet3=over(W, 316, 1000, 7, True) == 0, quiet4=over(W, 3162, 10_000, 7, True) == 0, change=over(W, 10_000, 100_000, 7, True),
                    at0=over(W, 10_000, 100_000, 5, True))
        for name, t0, times in (("from3", 1000, (1000, 8660, 86_600) if row["quiet3"] else (1000, 8660)), ("from4", 10_000, (10_000, 86_600))):
            quiet = row["quiet" + name[-1]]
            if t.rotations[i] > MOST or name == "from4" and not quiet or half == "look" and not quiet and t.rotations[i] > 4:    # look: to save time
                continue
            try:
                f = T.foretell(game, D[i], list(D[i]["t"]).index(t0), t0, times)
            except Exception as e:                                # no forecast, so a miss
                print(f"no forecast for {i} from pass {t0}: {type(e).__name__}: {e}")
                f = []
            for v in f:
                w = {t0: "start", 8660: "near", 86_600: "far"}[v["t"]]
                row |= {f"{name}_{w}_{k}": v[k] for k in ("last", "average")} | {f"{name}_{w}_{k}": x for k, x in v["parts"].items()}
            if f:
                row |= {f"{name}_clock": f[0]["clock"], f"{name}_seen": f[0]["seen"]}
        rows.append(row)
    d = pd.DataFrame(rows).set_index("id")
    d.to_csv(RESULTS / f"th03-trees-{half}.csv", float_format="%.5g")
    print(f"{len(d)} trees, forecasts took {time.time() - begun:.0f} s")


# ------------------------------------------------------------------------------------------------ parts 1 and 4


def tables(half):
    """Per table: `fed` (kappa = -3), its mirror `over` 1 : 2, `zero` (kappa = 0), `even` and `exact` (1 : 2), all from a start on the slow swing
    at half the size that `held` foretells for the fed one. `usual`: the fed table from even play. Then the fed one from its full size with a third of the
    share of prediction that `dose` foretells, three times that share, and one half"""
    seeds, N, dosed = (range(937_030, 937_033), 3_000_000, 3) if half == "look" else (range(937_500, 937_540), 10_000_000, 12)
    store, rows, step = T.HOME / f"tables-{half}.pkl", [], 0.1
    D = pickle.loads(store.read_bytes()) if store.exists() else {}
    for number, seed in enumerate(seeds):
        n = 3 + seed % 2
        fed = M.table(kappa=-3, n=n, seed=seed)
        r, size = fed.speeds[0], M.held(fed)
        theta = M.dose(fed, size ** 2, step ** 2 * size ** 2 * N / 2)          # the sums grow like the square root of this
        runs = {k: (t, size / 2, 0.0) for k, t in dict(
            fed=fed, over=M.table(ratio=np.sqrt(8 - r * r), n=n, seed=seed), zero=M.table(kappa=0, n=n, seed=seed),
            even=M.table(ratio=r, n=n, seed=seed, even=True), exact=M.table(ratio=2, n=n, seed=seed)).items()} | {"usual": (fed, None, 0.0)}
        if number < dosed:
            runs |= {"third": (fed, size, theta / 3), "triple": (fed, size, 3 * theta), "half": (fed, size, 0.5)}
        todo = {k: v for k, v in runs.items() if f"{seed}-{k}" not in D}
        if todo:
            D.update(T.run([dict(name=f"{seed}-{k}", game=t.game, passes=N, states=[N // 100, N], ends=[N // 200, N // 100, N // 2, N], theta=share,
                                 watch=[np.r_[0, np.ones(n)]] * 2, start=None if angle is None else M.on_swing(t, angle, step))
                            for k, (t, angle, share) in todo.items()], f"tables-{half}"))
            store.write_bytes(pickle.dumps(D))
        for k, (t, angle, share) in runs.items():
            W, o = D[f"{seed}-{k}"]["win"], T.Own(t.game, [R[1] for R in D[f"{seed}-{k}"]["R"]])
            a = np.sqrt(o.angle2(o.swings(o.R)[2])) if o.ok and len(o.h) == n - 1 else np.full(n - 1, np.nan)       # nan: a move is out just now
            told = np.nan if angle is None else M.course(t, angle, step, [N], share)[0]
            rows.append(dict(seed=seed, n=n, arm=k, ratio=t.speeds[0], kappa1=t.kappa[0], kappa2=t.kappa[1], beta1=t.beta[0], beta2=t.beta[1], theta=share,
                             before=np.exp(W[1, 2]), last=np.exp(W[3, 2]), average=np.exp(W[3, 4]), at0=W[3, 5] / W[3, 1], fast=a[0], slow=a[1], told=told, held=M.held(t)))
    pd.DataFrame(rows).to_csv(RESULTS / f"th03-tables-{half}.csv", index=False, float_format="%.5g")


# ------------------------------------------------------------------------------------------------ part 3


def randoms(half):
    """Fresh random trees from even play. kept: size of the swings, as angles, after all passes over that after a hundredth of them. Where it
    is at least 0.6 (critique 1's mark), and in every 25th other tree, the law is followed over the same passes, as it is and with the
    sums of all of a player's places growing at one pace. partner: the largest swing has one of the same, half or double speed (5%)"""
    seeds, N = (range(937_200, 937_300), 300_000) if half == "look" else ([*range(937_300, 937_500), *range(937_540, 938_000)], 1_000_000)
    store, rows = T.HOME / f"randoms-{half}.pkl", []
    D = pickle.loads(store.read_bytes()) if store.exists() else {}
    for k in range(0, len(seeds), 60):
        jobs = [dict(name=str(i), game=M.two_steps(i), passes=N, states=[N // 100, N], ends=[N // 2, N], watch=[np.r_[0, np.ones(6)]] * 2)
                for i in seeds[k:k + 60] if str(i) not in D]
        if jobs:
            D.update(T.run(jobs, f"randoms-{half}"))
            store.write_bytes(pickle.dumps(D))
    for seed in seeds:
        S, game = D[str(seed)], M.two_steps(seed)
        row, (o, end) = dict(seed=seed, at0=S["win"][1, 5]), (T.Own(game, [R[j] for R in S["R"]]) for j in (0, 1))
        if o.ok and end.ok and len(o.h) == len(end.h) == 3:       # else a move is out just now
            z, a = o.swings(o.R)[2], end.angle2(end.swings(end.R)[2])
            before, i = o.angle2(z).sum(), int(np.argmax(a))
            r = np.array([end.h[j] / end.h[i] for j in range(3) if j != i and a[j] > .05 * a.sum()])
            row |= dict(kept=np.sqrt(a.sum() / before), size=np.sqrt(before), grew=sum(end.L) / sum(o.L),
                        partner=bool(((abs(r - 1) < .05) | (abs(r / 2 - 1) < .05) | (abs(2 * r - 1) < .05)).any()))
            for name in ("law", "one_pace") if row["kept"] >= .6 or seed % 25 == 0 else ():
                try:
                    o = T.Own(game, [R[0] for R in S["R"]])
                    row |= {name: np.sqrt(o.angle2(v).sum() / before) for _, v, _ in T.follow(o, z, N // 100, [N], one_pace=name == "one_pace")}
                except Exception as e:                            # no forecast, so a miss
                    print(f"no forecast for {seed}, {name}: {type(e).__name__}: {e}")
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / f"th03-randoms-{half}.csv", index=False, float_format="%.5g")


# ------------------------------------------------------------------------------------------------ the lines


def band(k, n, level):
    a = (1 - level) / 2
    return (beta_law.ppf(a, k, n - k + 1) if k else 0.0), (beta_law.ppf(1 - a, k + 1, n - k) if k < n else 1.0)


def line(name, right, yes, no, level=0.95):
    """yes: the whole band above `yes`. no: the whole band below `no`"""
    right = np.asarray(right, bool)
    k, n = int(right.sum()), len(right)
    lo, hi = band(k, n, level)
    print(f"{name}\n     {k} of {n} = {k / n:.3f}, {level:.0%} band {lo:.3f} to {hi:.3f}: {'YES' if lo > yes else 'NO' if hi < no else 'undecided'}"
          f"   (yes above {yes:.2f}, no below {no:.2f})")


def _trees(d, half):
    d = d.set_index("id")
    few = d[d.rotations <= MOST]
    q3, q4 = few[few.quiet3], few[few.quiet4]
    near = lambda told, true: (told - true).abs() < CLOSE         # nan, no forecast: a miss
    if half == "look":
        print("ALIKE from this half:", {"average": round((q3.far_average - q3.start_average).median(), 3), "last": round((q3.far_last - q3.start_last).median(), 3),
                                        "average4": round((q4.far_average - q4.near_average).median(), 3)})
    a3, a4 = q3.start_average + ALIKE["average"], q4.near_average + ALIKE["average4"]
    print(f"{half}: {len(d)} trees with a rotation, {len(few)} with at most {MOST}. Quiet in passes 317 to 1000: {len(q3)}, in 3163 to 10,000: {len(q4)}\n")
    line("1. MAIN. State after pass 1000, average around pass 86,600 within 10%", near(q3.from3_far_average, q3.far_average), 1 / 2, 2 / 3, 0.98)
    line("   the same by the typical fall", near(a3, q3.far_average), 1 / 2, 2 / 3, 0.98)
    print(f"     by a fall like 1/T: {near(q3.start_average - np.log(np.mean([74_990, 100_000]) / np.mean([317, 1000])), q3.far_average).sum()} of {len(q3)}")
    line("2. State after pass 10,000, the same", near(q4.from4_far_average, q4.far_average), 2 / 3, 4 / 5)
    line("   the same by the typical fall", near(a4, q4.far_average), 2 / 3, 4 / 5)
    line("3. As 1: the law is nearer than the typical fall", (q3.from3_far_average - q3.far_average).abs().fillna(np.inf) < (a3 - q3.far_average).abs(), 1 / 2, 1 / 2)
    line("4. As 1 for the last strategy", near(q3.from3_far_last, q3.far_last), 2 / 3, 2 / 3)
    line("   the same by the typical fall", near(q3.start_last + ALIKE["last"], q3.far_last), 2 / 3, 2 / 3)
    on = few[~few.quiet3 & few.from3_near_average.notna()]
    line("5. Moves still changing before pass 1000: around pass 8,660 the average isn't worse than 1.25 times the forecast",
         on.near_average < on.from3_near_average + np.log(1.25), 3 / 4, 3 / 4)
    print(f"     no forecast (the moves in play hold no solution, on the look half also more than 4 rotations): {(~few.quiet3).sum() - len(on)},",
          f"within 10%: {near(on.from3_near_average, on.near_average).sum()}")
    power = -(d.far_average - d.near_average) / np.log(10)
    line("6. All with a rotation: from pass 8,660 to 86,600 the average falls more slowly than 1/T", power < 1, 1 / 2, 1 / 2)
    print("     its power, quantiles .1 .25 .5 .75 .9:", power.quantile([.1, .25, .5, .75, .9]).round(2).tolist())
    r, t = P.runs(half), P.table().set_index("id")
    r = r[(r.rule == "CFR+") & r["pass"].isin([1000, 10_000]) & r.id.isin(pick(half, 0))].pivot(index="id", columns="pass", values="average")
    p, rot = -np.log10(np.maximum(r[10_000], 1e-300) / r[1000]), t.rotations[r.index]
    line("7. All trees: 1/T^2 from pass 1000 to 10,000 (power above 1.8) if and only if no rotation", (p > 1.8) == (rot == 0), 0.85, 0.85)
    for name, v in (("none", p[rot == 0]), ("some", p[rot > 0])):
        print(f"     rotations: {name}, {len(v)} trees, power above 1.8 in {(v > 1.8).sum()}, quantiles .1 .5 .9 {v.quantile([.1, .5, .9]).round(2).tolist()}")
    miss = (few.from3_far_average - few.far_average)[few.quiet3]
    print(f"\nmisses of line 1 (ln told / true): median size {miss.abs().median():.3f}, 80% below {miss.abs().quantile(.8):.3f}, none {miss.isna().sum()};",
          miss[(miss.abs() >= CLOSE) | miss.isna()].round(2).to_dict())
    print("     their shares of passes after 10,000 with a move that comes or goes, and with a used one at 0:",
          {i: (float(round(d.change[i], 3)), float(round(d.at0[i], 3))) for i in miss.index[(miss.abs() >= CLOSE) | miss.isna()]})
    slow = d[(d.near_last - d.far_last) < np.log(1.25)]
    print(f"last strategy better by less than 1.25 from pass 8,660 to 86,600: {len(slow)} trees. Passes there with a used move at 0:", slow.at0.round(3).to_dict())


def _randoms(t, half):
    told = lambda v: (v.law >= .6) & (v.one_pace < .6)
    print(f"\nRandom trees: {len(t)}, a move out at one of the two looks: {t.kept.isna().sum()}")
    line("12. Who keeps at least 0.9 of the swing: the law tells at least 0.6, and less than 0.6 if all sums grew at one pace", told(t[t.kept >= .9]), 1 / 2, 1 / 2)
    for name, v in (("at least 0.9", t[t.kept >= .9]), ("0.6 to 0.9", t[(t.kept >= .6) & (t.kept < .9)]), ("less than 0.6", t[t.kept < .6])):
        w = v[v.law.notna()]
        print(f"     kept {name}: {len(v)} trees, partner near 1:1 or 1:2 in {(v.partner == True).sum()}. Law followed in {len(w)}: medians kept {w.kept.median():.2f},"      # noqa: E712
              f" told {w.law.median():.2f}, at one pace {w.one_pace.median():.2f}. Told at least 0.6 in {(w.law >= .6).sum()}, at one pace in {(w.one_pace >= .6).sum()}")


def _tables(t, half):
    t["fall"] = np.where(t["last"] < 1e-9, 0, t["last"] / t["before"])                                 # payoffs are about 1
    f = t.pivot(index="seed", columns="arm", values="fall")
    print("\nTables: last strategy's error over the last half of the passes, against the one 100 times earlier, medians:", f.median().round(3).to_dict())
    line("8. The fed swing doesn't shrink (above 1), the three others do (below 0.6)", (f.fed > 1) & (f[["over", "zero", "even"]] < .6).all(axis=1), 2 / 3, 2 / 3)
    g = t[t.arm == "fed"].set_index("seed")
    v = t[t.arm == "exact"].set_index("seed")
    line("9. Exactly 1 : 2: it doesn't shrink either (above 0.6), and the fast swing has 0.71 times the angle of the slow one (within 10%)",
         (v.fall > .6) & (np.log(v.fast / v.slow * 2 ** .5).abs() < CLOSE), 2 / 3, 2 / 3)
    line("10. The fed swing's size at the end: within 10% of the foretold", np.log(g.slow / g.told).abs() < CLOSE, 2 / 3, 2 / 3)
    for k in ("fed", "zero", "even", "over", "exact"):
        v = t[t.arm == k]
        print(f"     {k}: run / told, median and extremes {(v.slow / v.told).quantile([.5, 0, 1]).round(3).tolist()}, passes with a move at 0 at most {v.at0.max():.3f}")
    print(f"     the fed swing's end by theory over its size now, median: {(g.held / g.slow).median():.3f}")
    print(f"     from the usual start the slow swing is the larger one in {(t.slow > t.fast)[t.arm == 'usual'].sum()} of {len(g)}")
    e = f.dropna(subset=["third"])
    line("11. Prediction: a third of the foretold share leaves the swing (above 0.6), three times the share and a half end it (below 0.1)",
         (e.third > .6) & (e.triple < .1) & (e.half < .1), 1 / 2, 1 / 2)
    print("     falls:", e[["third", "triple", "half"]].round(4).to_dict("list"), " foretold shares:", (t[t.arm == "third"].theta * 3).round(5).tolist())


def lines(half):
    for part, read in (("trees", _trees), ("randoms", _randoms), ("tables", _tables)):
        path = RESULTS / f"th03-{part}-{half}.csv"
        read(pd.read_csv(path), half) if path.exists() else print(f"\n{part}: not run yet")


if __name__ == "__main__":
    what, half = sys.argv[1], sys.argv[2]
    assert half in ("look", "test")
    if what != "lines":
        {"trees": trees, "tables": tables, "randoms": randoms}[what](half)
    else:
        lines(half)
