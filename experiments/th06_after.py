"""Topic 6, seen afterwards: looks at the runs that no line had asked for. Plan, lines and results: topics/theory/batch-01/T6.md, "Seen afterwards".

    python experiments/th06_after.py [PART ...]      through th_slot.py, about 40 core-seconds -> printed (kept in topics/theory/batch-01/T6-printed/after.txt)

runs        both halves together and the 40 larger trees, from the stored runs: who solves what, how soon, and where prediction's lead is missing
waits       the trees that came late or not at all: which losing move they wait for, how strong their rotations are in the run
blunders    trees without a rotation to which the generator had added blunders (moves that lose a fixed large amount at once): the same trees without them.
            WRITTEN BEFORE: of the five late ones at least four are then solved by pass 100 (75%)
standstill  goofspiel-053: where PCFR+ stops short of the solution
cures       part 2, both halves together
time        how long a pass takes under each rule, on three of the larger trees
"""
import sys
sys.dont_write_bytecode = True
import re
import time
import numpy as np
import pandas as pd
import th_games as G
import th_pool as P
from th06_lead import OUT, without
from th06_sort import RESULTS, RULES, band, first_below, first_solved

T = P.table()
F = pd.read_csv(RESULTS / "th06-forecasts.csv", index_col="id")
KIND = {"none": T.rotations == 0, "one": T.rotations == 1, "several": T.rotations > 1}
ERRORS = (1e-3, 1e-4, 1e-6, 1e-10)
CURVE = ["pass", "average", "last"]


def say(k, n):
    low, high = band(k, n)
    return f"{k} of {n} = {100 * k / n:.1f}% (98% band {100 * low:.1f} to {100 * high:.1f})"


def by_tree(runs, f, **more):
    """Table of trees by rules: f of each stored run"""
    return pd.DataFrame({q: g.groupby("id")[CURVE].apply(f, **more) for q, g in runs.groupby("rule")})[RULES]


def leads(runs, a, b):
    """Powers of ten by which each rule lies below CFR+ (better one of average and last, geometric mean over the passes a to b)"""
    r = runs[runs["pass"].between(a, b)]
    level = np.log10(np.maximum(np.minimum(r.average, r["last"]), 1e-16)).groupby([r["rule"], r.id]).mean().unstack("rule")
    return level[["CFR+"]].values - level


def runs():
    stored = {h: P.runs(h) for h in ("look", "test", "large")}
    small, large = pd.concat([stored["look"], stored["test"]]), stored["large"]
    fresh = F.index[F.fresh]
    for name, r, ids in (("Both halves, fresh trees", small, fresh), ("The larger trees", large, T.index[T.half == "large"])):
        s = by_tree(r, first_solved).loc[ids]
        none = (T.rotations == 0)[ids]
        print(f"\n{name}: {len(ids)}, {T.nodes[ids].min()} to {T.nodes[ids].max()} nodes")
        for q in ("CFR+", "DCFR"):
            print(f"  the count is right about '{q} solves it by pass 100' in {say(int((none == (s[q] <= 100)).sum()), len(ids))}")
        look = s["CFR+"] <= 100
        if r is small:
            needless = F.must_mix[ids] == 0
            print(f"  \"needn't mix\" is right about it in {int((needless == look).sum())}. It differs from the count in {int((needless != none).sum())}, there the count is right in {int(((needless != none) & (none == look)).sum())}")
        print(f"  a first look with CFR+ says 'none' in {int(look.sum())}, rightly in {int((look & none).sum())}, 'some' in {int((~look).sum())}, rightly in {int((~look & ~none).sum())}")
        for kind, m in KIND.items():
            m = m[ids]
            print(f"  {kind:8s}{int(m.sum()):4d} trees, solved by pass 100 / 10,000: " + ", ".join(f"{q} {int((s[q][m] <= 100).sum())} / {int((s[q][m] <= 1e4).sum())}" for q in RULES))
        some = ids[~none]
        for kind, chosen in (("one", ids[KIND["one"][ids]]), ("several", ids[KIND["several"][ids]]), ("one or more", some)):
            for e in ERRORS:
                w = by_tree(r[r.id.isin(chosen)], first_below, error=e)
                print(f"  {kind:12s}{len(chosen):4d} trees, passes to {e:.0e}: " + ", ".join(f"{q} {w[q].median():.0f} ({100 * np.isfinite(w[q]).mean():.0f}%)" for q in RULES))
        for a, b in ((800, 1000), (8000, 10000)):
            for kind, chosen in (("several, used games included", T.index[T.half.isin(["large"] if r is large else ["look", "test"]) & KIND["several"]]), ("one or more", some)):
                lead = leads(r[r.id.isin(chosen)], a, b)
                print(f"  passes {a} to {b}, {kind}: at most 0.3 powers of ten better than CFR+ in " + ", ".join(f"{q} {int((lead[q] <= 0.3).sum())}" for q in ("PCFR+", "half prediction", "UC", "DCFR")) + f" of {len(lead)}")
    every = pd.concat(stored.values())
    ids = T.index[KIND["none"]]
    s = by_tree(every[every.id.isin(ids)], first_solved)
    print(f"\nAll {len(s)} trees without a rotation. Not solved by pass 10,000: " + ", ".join(f"{q} {list(s.index[~(s[q] <= 1e4)])}" for q in RULES if not (s[q] <= 1e4).all()))
    print("Solved by CFR+ only after pass 100:\n" + s[s["CFR+"] > 100].astype(int).to_string())
    average = every[every.id.isin(ids) & (every["rule"] == "CFR+")].assign(last=np.inf)
    print(f"CFR+'s average alone needs {average.groupby('id')[CURVE].apply(first_below, error=1e-6).median():.0f} passes to 1e-06 (median)")


def waits():
    print("\nWHAT THEY WAIT FOR. Losses and errors as shares of the payoff range")
    for rule, passes, ids in (("plus", None, ["duel-033", "leduc-019", "leduc-111", "goofspiel-059", "leduc-017", "leduc-097"]), ("pcfr+", 10_000, ["leduc-059", "duel-063", "leduc-116"])):
        for i in ids:
            game, s = P.load(i)
            run, last = G.State(game, G.RULES[rule]), [np.zeros(side.n) for side in game.side]
            end, high = passes or 10_000, 0.0
            while run.t < end:
                run.step()
                x = game.plans(run.current())
                for p in (0, 1):
                    last[p][(x[p] > 0) & ~s.used[p]] = run.t
                if passes is None and run.t >= 150 and run.t > 1.2 * max(v.max() for v in last):
                    break
            print(f"  {i} ({T.name[i]}), {'CFR+' if rule == 'plus' else 'PCFR+'}, {run.t} passes, error of the last strategy then {run.errors()[1] / game.range:.1e}")
            for p in (0, 1):
                lose = game.losses(p, s.x) / game.range
                for k in np.argsort(-last[p])[:6]:
                    if last[p][k] > 100 and lose[k] > 1e-12:
                        print(f"     player {p + 1} plays {game.side[p].name(k)} until pass {last[p][k]:.0f}. It loses {lose[k]:.1e} a pass, share at the end {x[p][k]:.2g}")
            if T.rotations[i]:
                h = np.linalg.svd(G.coupling(game, game.only(x, s.used), run.sums()), compute_uv=False)[0]
                print(f"     smallest share that every solution needs {T.least_forced[i]:.2g}. Strength of the rotation in the run {h:.3g}, " + (f"its swing takes {np.log(10) / h ** 2:.0f} passes for a power of ten" if h < 2 / 3 else "above its edge of 0.667"))


def blunders_of(game, amount):
    """The moves (by player, by sequence) that end the game at once and cost their player `amount`"""
    gone = []
    for p in (0, 1):
        bad = np.ones(game.side[p].n, bool)
        bad[0] = False
        mine = np.flatnonzero(game.mover == 2 + p)
        ends = game.nodes[game.child[mine]]
        fine = (ends["kind"] == 0) & np.isclose(ends["value"], -amount if p == 0 else amount)
        bad[game.step[mine][~fine]] = False
        gone.append(bad)
    return gone


def solved_from(game, passes):
    run, late = G.State(game, G.RULES["plus"]), 0
    while run.t < passes:
        run.step()
        if run.errors()[1] > 1e-10 * game.range:
            late = run.t
    return late + 1


def blunders():
    print("\nBLUNDERS TAKEN OUT, nothing else changed. CFR+ solves the tree from pass:")
    s = pd.concat([pd.read_csv(RESULTS / f"th06-read-{h}.csv", index_col="id") for h in ("look", "test")])
    ids = F.index[(F.rotations == 0) & F.fresh]
    marked = [i for i in ids if "mistake" in T.name[i]]
    late = s["CFR+"][ids] > 100
    print(f"  fresh trees without a rotation: {len(marked)} with blunders, {int(late[marked].sum())} of them late. {len(ids) - len(marked)} without, {int(late.drop(marked).sum())} late")
    was, now = {}, {}
    for i in marked:
        game, solution = P.load(i)
        amount = float(re.search(r"mistake:([\d.]+)", T.name[i]).group(1))
        new = without(game, blunders_of(game, amount))
        assert abs(G.solve(new).value - solution.value) < 1e-9 * game.range, i
        passes = 10_000 if late[i] else 400
        was[i], now[i] = solved_from(game, passes), solved_from(new, passes)
        print(f"  {i:15s} {was[i]:5d} -> {now[i]:4d}   a blunder costs {amount:.0f}, the other payoffs span {new.range:.0f}" + ("   LATE" if late[i] else ""))
    ratio = pd.Series(was) / pd.Series(now)
    print(f"  sooner in {int((ratio > 1).sum())} of {len(ratio)}, median {ratio.median():.1f} times. Of the {int(late[marked].sum())} late ones by pass 100: {sum(now[i] <= 100 for i in marked if late[i])}")


def standstill():
    game, _ = P.load("goofspiel-053")
    run = G.State(game, G.RULES["pcfr+"])
    while run.t < 10_000:
        run.step()
    y = run.current()
    x, side, unit = game.plans(y), game.side[0], game.range
    best, sigma = game.best_response(0, x)
    plan = game.plans([sigma, y[1]])[0]
    print(f"\nSTANDSTILL, goofspiel-053, PCFR+, pass {run.t}: error of the last strategy {run.errors()[1] / unit:.2e}, player 1 could win {(best - game.value(x)) / unit:.2e} more")
    regret = side.regrets(game.gradient(0, x[1]), y[0])
    regret[0] = 0
    k = int(np.argmax(np.where(plan > 0, regret, 0)))
    j = int(np.searchsorted(side.start, k, side="right") - 1)
    m = slice(side.start[j], side.start[j] + side.count[j])
    sigma[m] = y[0][m]
    print(f"  it lies at {side.name(k)}: own play gets there with {x[0][side.parent[j]]:.2g}, the best answer with {plan[side.parent[j]]:.2g}. With the run's own mix at this one place the best answer wins {(game.value(game.plans([sigma, y[1]])) - game.value(x)) / unit:.1e}")
    worse = [a for a in range(m.start, m.stop) if regret[a] < 0 and run.R[0][a] > 0]
    print(f"  shares there {np.round(y[0][m], 3)}, regrets a pass {regret[m] / unit}, sums {run.R[0][m] / unit}: the worse move is out after about {max(run.R[0][a] / -regret[a] for a in worse):.1e} passes more")


def cures():
    c = pd.concat([pd.read_csv(RESULTS / f"th06-cures-{h}.csv") for h in ("look", "test")])
    a = c.pivot(index="id", columns="version", values="lead")
    print(f"\nPART 2, both halves together: {len(a)} trees without a lead. Back in " + ", ".join(f"{v} {int((a[v] > 1).sum())}" for v in ("S", "P", "H", "kick", "SP", "SH", "PH", "SPH", "shamP", "shamH")))
    print(f"  all three {say(int((a.SPH > 1).sum()), len(a))}, each sham {say(0, len(a))}. One of S, P, H is enough in {int((a[['S', 'P', 'H']] > 1).any(axis=1).sum())}")
    for h in ("look", "test"):
        d = pd.read_csv(RESULTS / f"th06-cures-{h}.csv")
        miss = d[d.version == "P"].set_index("id")["miss"]
        good, back = miss.index[miss <= 0.05], a.P > 1
        print(f"  {h}: P got to its goal in {len(good)} of {len(miss)}, the lead is back in {int(back[good].sum())} of these and in {int(back[miss.index.difference(good)].sum())} of the others. Payoffs moved in SPH: median {d[d.version == 'SPH'].moved.median():.3f}, most {d[d.version == 'SPH'].moved.max():.2f} of the range")
    lead = pd.concat([pd.read_csv(RESULTS / f"th06-lead-{h}.csv", index_col="id") for h in ("look", "test")])
    lead = lead[lead.fresh]
    lost = lead.lead <= 0.3
    print(f"  the arms, {len(lead)} fresh trees with several rotations: lead lost with full prediction in {int(lost.sum())}, with half in {int((lead.lead_half <= 0.3).sum())}. Of those lost with full, half leads by more than 1 in {int((lead.lead_half[lost] > 1).sum())}")


def timed():
    print("\nTIME of a pass, shares of CFR+'s (compiled program, one thread, best of three)")
    for i in ("leduc-L08", "signal-L07", "duel-L11"):
        path = "file:" + str(P.load(i)[0].save(OUT / "time.tree")).replace("\\", "/")

        def seconds(call, steps):
            took = []
            for _ in range(3):
                start = time.perf_counter()
                G.lab("run", "--games", path, "--algos", call, "--est", "full", "--steps", steps, "--points", 1, "--jobs", 1)
                took.append(time.perf_counter() - start)
            return min(took)
        start = seconds("cfr", 1)
        each = {q: (seconds(P.RULES[q], 600) - start) / 600 for q in RULES}
        print(f"  {i}, {T.nodes[i]} nodes: CFR+ {1e6 * each['CFR+']:.0f} microseconds. " + ", ".join(f"{q} {v / each['CFR+']:.2f}" for q, v in each.items()))


if __name__ == "__main__":
    parts = dict(runs=runs, waits=waits, blunders=blunders, standstill=standstill, cures=cures, time=timed)
    P.check_open(["duel-033"])
    for part in sys.argv[1:] or parts:
        parts[part]()
        sys.stdout.flush()
