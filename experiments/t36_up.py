"""Topic 36, prediction P4: twenty small duels that are nearly flat, and the same with one thing added

    python experiments/t36_up.py games      seeds from 40001 on, by flatness alone, before any rule is run  -> results/t36-up-games.csv
    python experiments/t36_up.py check      what the generator keeps when one of its numbers goes up        -> results/t36-up-check.csv
    python experiments/t36_up.py traits     flatness and gaps of every version                              -> results/t36-up-traits.csv
    python experiments/t36_up.py cost       the runs of two of the games, and what all twenty would cost
    python experiments/t36_up.py runs       every run, up to 200,000 iterations                             -> results/t36-up.csv.gz
    python experiments/t36_up.py gather     the runs that are there, if `runs` had to stop                  -> the same file
    python experiments/t36_up.py table      UCF's iterations over R/sparse's, from the stored runs          -> results/t36-up-ratios.csv

THE GAMES. One-shot duels with three types, `duel:seed=N:stages=1:types=3`. A seed is kept if t36_traits' F1 at `wide` is 0.0015 to 0.01.

THE VERSIONS, one change each:
  as is
  stage       a second stage with the first one's payoffs kept (`twice`): after stage 1 is paid, the same duel is played once more from the
              starting level, with the same hidden types, and both payoffs are added. Everybody knows after stage 1 what the generator lets them
              know: the level, their own choice, and with `see` the other's
  stage (lab) the generator's `stages=2`: stage 1 keeps its chances but is no longer paid. Only the level after stage 2 is, and that stage starts
              from the level stage 1 ended on. Where no level is cut off at the ends and the draw band doesn't matter, the last level is the sum
              of both moves, and this is `stage` again, up to a shift (`check`: `same_stage`). There the runs of `stage` stand for it (`taken`)
  type        `types=4`. The old nine deals keep their choices, chances and payoffs, and go from 1/9 to 1/16 each
  action      one more action for both players. The old choices keep their chances and payoffs
  level       `levels` + 1. In a one-shot duel this is the SAME game with every payoff shifted and scaled: the level can only go up, down or
              stay, and staying doesn't depend on the choices. So it is a control: only rounding differs
Chance's last move is folded into the mean of its payoffs (t36_games.fold). The range is the unfolded tree's own, for every version.

THE RULES. UCF, R/sparse and RSHALF on all versions; on `as is` and the two with a second stage also UCF with one part removed (WITHOUT):
  no pace      without /pace, and so without its cap and undo          no cap       without /pacecap          no undo      without :undo
  full guess   the gain no longer holds the guess, only the pace reads it (:noguess). Without the gain altogether nothing is left for the pace
               to read, and the rule is R/sparse
  no restarts  the binary takes :undo, /extrapolate and /sparse only with restarts, so all four are gone
Copies 1 to 3 (t36_games.nudge). `to6`, `to9`, `to11`: the first checkpoint (3% apart) where the better of the answer and the last iterate is at or
below that share of the range. `ratio`: the median of `to11` over the copies, UCF's over R/sparse's; `bound`: only one of the two finishes, so
the ratio is at least (>) or at most (<) this, with 200,000 for the other. Neither finishes: no ratio.

Runs are kept in t36/parts and used again (t36_runs.one, with its guard for the training). JOBS runs at a time (default 6), idle priority.
"""
import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import t36_games as G
import t36_runs as R
from t17_runs import RESULTS, RULES

LOW, HIGH, WANTED, FIRST, MOST = 0.0015, 0.01, 20, 40_001, 200_000
THREE, U = ["UCF", "R/sparse", "RSHALF"], RULES["UCF"]
WITHOUT = {"no pace": RULES["no pace"], "no cap": U.replace("/pacecap:100:0.001", ""), "no undo": U.replace(":undo", ""),
           "full guess": U.replace("/gainp:10:0.6", "/gainp:10:0.6:noguess"), "no restarts": "pdcfr+/gainp:10:0.6/pace:0.1/pacecap:100:0.001"}
VERSIONS = ["as is", "stage", "stage (lab)", "type", "action", "level"]
CUT = ["as is", "stage", "stage (lab)"]                                    # versions that also get the rules of WITHOUT
R.HOURS["up"] = 0.92                                                       # with the 0.08 of `cost`, 1 core-hour in all


# ---------------------------------------------------------------- the games


def drawn(seed):
    """What the generator draws from the seed (src/lab/games/duel.rs), as far as it is needed here"""
    pick = lambda what, n: G.mix([seed, what, 0xD0E1]) % n                 # noqa: E731
    return dict(actions=2 + pick(2, 2), levels=3 + pick(4, 5), see=pick(5, 2))


def name(seed, version="as is"):
    d = drawn(seed)
    more = {"as is": "stages=1:types=3", "stage (lab)": "stages=2:types=3", "type": "stages=1:types=4", "action": f"stages=1:types=3:actions={d['actions'] + 1}",
            "level": f"stages=1:types=3:levels={d['levels'] + 1}"}
    return f"duel:seed={seed}:{more[version]}"


def nodes(raw):
    """The lab's tree as Nodes. An edge is named by its place"""
    def go(x):
        k, a, b = int(raw.nd["k"][x]), raw.at[x], raw.at[x + 1]
        return G.Node(k, int(raw.nd["i"][x]) if k > 1 else None, [go(y) for y in raw.ch[a:b].tolist()], raw.pr[a:b].tolist() if k == 1 else None,
                      float(raw.nd["v"][x]) if k == 0 else 0.0, [str(j) for j in range(b - a)])
    return go(0)


def twice(t, see, who):
    """The one-shot duel t, and after its payoff the same duel again: (tree, its infosets' labels)"""
    ids, labels = {}, []

    def known(p, *what):
        if (p, *what) not in ids:
            ids[p, *what] = len(labels)
            labels.append((p, *what))
        return ids[p, *what]

    def again(x, paid, saw):
        if x.k == 0:
            return x.but(v=x.v + paid)
        return x.but(kids=[again(y, paid, saw) for y in x.kids], i=known(x.k - 2, x.i, saw[x.k - 2]) if x.k > 1 else None)

    def first(deal):
        rows = []
        for a, second in enumerate(deal.kids):
            cells = []
            for b, move in enumerate(second.kids):
                assert deal.k == 2 and second.k == 3 and move.k == 1 and all(e.k == 0 for e in move.kids)
                cells.append(move.but(kids=[again(deal, e.v, ((l, a, b if see else None), (l, b, a if see else None))) for l, e in enumerate(move.kids)]))
            rows.append(second.but(kids=cells, i=known(1, second.i, None)))
        return deal.but(kids=rows, i=known(0, deal.i, None))
    return t.but(kids=[first(d) for d in t.kids]), labels


def whole(seed, version):
    """(tree, labels, payoff range), not folded"""
    raw = G.export(name(seed, "as is" if version == "stage" else version))
    t, labels, span = nodes(raw), [(int(p), i) for i, p in enumerate(raw.who)], raw.range
    if version == "stage":
        t, labels = twice(t, drawn(seed)["see"], raw.who)
        span *= 2
    return t, labels, span


@functools.lru_cache(maxsize=200)
def built(seed, version):
    t, labels, span = whole(seed, version)
    return G.flat(G.fold(t), span, labels)


def chosen():
    d = pd.read_csv(RESULTS / "t36-up-games.csv")
    return d.seed[d.chosen].tolist()


def measure(job):
    """Flatness and gaps at `wide`; F3 needs a run's regret sums and is left out"""
    import t36_traits as T
    seed, version, least = job
    G.idle()
    home, f, start = G.HOME / "up", G.temp("up"), time.time()
    home.mkdir(parents=True, exist_ok=True)
    r = built(seed, version)
    g = T.Tree(r.save(f), home)
    f.unlink()
    on, plans, how = T.settle(g)
    q = T.flatness(g, on, plans, [np.ones(a.m) for a in g.side], r.range)
    if not least:
        q |= T.gaps(g, on, plans, r.range) | T.rest(g, on, plans) | dict(nodes=len(r.nd), sequences=r.sequences())
    return dict(seed=seed, version=version) | {k: v for k, v in q.items() if not k.startswith("F3")} | dict(seconds=time.time() - start)


def between(f1):
    return (f1 >= LOW) & (f1 <= HIGH)


def games():
    rows, at = [], FIRST
    with ProcessPoolExecutor(min(R.JOBS, 4)) as pool:
        while sum(between(r["F1"]) for r in rows) < WANTED:
            assert at < FIRST + 2000
            rows += pool.map(measure, [(s, "as is", True) for s in range(at, at + 40)])
            at += 40
    d = pd.DataFrame(rows)
    keep = between(d.F1)
    d.insert(1, "chosen", keep & (keep.cumsum() <= WANTED))
    last = d.seed[d.chosen].max()
    d["game"] = d.seed.map(name)
    d[["seed", "game", "chosen", "F1", "F1_min", "F1_max", "F1_cut", "F1_unclear", "free1", "free2", "ranks_agree"]].to_csv(RESULTS / "t36-up-games.csv", index=False)
    print(f"{len(d)} seeds looked at, {FIRST} to {d.seed.max()}; the 20th is {last}. In the range: {keep.sum()}. No flatness (a player with nothing free): {d.F1.isna().sum()}. "
          f"Unclear cut among the chosen: {d[d.chosen].F1_unclear.sum()}. {d.seconds.sum():.0f} s of computing")
    print(f"flatness up to the 20th: below {LOW}: {(d.F1[d.seed <= last] < LOW).sum()}, above {HIGH}: {(d.F1[d.seed <= last] > HIGH).sum()}")
    print(d[d.chosen][["seed", "F1", "free1", "free2"]].to_string(index=False))
    return 0


# ---------------------------------------------------------------- what the generator keeps


def kept(seed):
    """How the generator's bigger games contain the small one: every difference in the old part, as a largest absolute difference"""
    one, _, span = whole(seed, "as is")
    d, out = drawn(seed), dict(seed=seed, **drawn(seed))
    a = d["actions"]
    assert len(one.kids) == 9 and all(len(x.kids) == a and len(y.kids) == a for x in one.kids for y in x.kids)

    def cells(t, deals, n):
        """[(chances, payoffs)] of the first n actions in these deals"""
        return [t.kids[i].kids[x].kids[y] for i in deals for x in range(n) for y in range(n)]

    def off(s, t, what):
        assert len(s) == len(t) and all(len(x.kids) == len(y.kids) for x, y in zip(s, t))
        return max(abs(p - q) for x, y in zip(s, t) for p, q in (zip(x.p, y.p) if what == "p" else zip((e.v for e in x.kids), (e.v for e in y.kids))))
    old = cells(one, range(9), a)

    t, labels, _ = whole(seed, "action")
    out |= dict(action_chances=off(old, cells(t, range(9), a), "p"), action_payoffs=off(old, cells(t, range(9), a), "v"), action_deals=max(abs(p - 1 / 9) for p in t.p))
    t, labels, _ = whole(seed, "type")
    deals = [4 * i + j for i in range(3) for j in range(3)]
    out |= dict(type_chances=off(old, cells(t, deals, a), "p"), type_payoffs=off(old, cells(t, deals, a), "v"), type_deals=max(abs(p - 1 / 16) for p in t.p))

    t, labels, wide = whole(seed, "level")
    new = cells(t, range(9), a)
    out |= dict(level_chances=off(old, new, "p"), level_payoffs=off(old, new, "v"))
    x, y = (np.array([sum(p * e.v for p, e in zip(c.p, c.kids)) for c in s]) for s in (old, new))
    out |= dict(level_scale=wide / span, level_shift=(y - wide / span * x).mean(), level_rest=np.ptp(y - wide / span * x) / wide)

    lab, lab_labels, _ = whole(seed, "stage (lab)")
    mine, my_labels, _ = whole(seed, "stage")
    late, seen, differ, paid = cells(lab, range(9), a), {}, 0.0, 0.0
    out |= dict(stage_chances=max(abs(p - q) for c, e in zip(old, late) for p, q in zip(c.p, e.p)), stage_paid=sum(e.k == 0 for c in late for e in c.kids))
    both = [(lab, mine)]
    while both:                                                            # my second stage beside the generator's: turns, chances, who knows what
        s, t = both.pop()
        assert s.k == t.k
        if s.k > 1:
            assert seen.setdefault(("lab", s.i), t.i) == t.i and seen.setdefault(("mine", t.i), s.i) == s.i and len(s.kids) == len(t.kids)
        if s.k == 1 and s.kids[0].k == 0:
            differ = max(differ, abs(sum(s.p) - sum(t.p)), *(abs(p - q) for p, q in zip(s.p, t.p) if len(s.p) == len(t.p)))
        elif s.k:
            assert s.k > 1 or s.p == t.p
            both += zip(s.kids, t.kids)
    assert len(lab_labels) == len(my_labels)
    for deal, first in zip(mine.kids, one.kids):                           # stage 1's payoff is there: each second stage is the first one plus it
        for x in range(a):
            for y in range(a):
                for e, sub in zip(first.kids[x].kids[y].kids, deal.kids[x].kids[y].kids):
                    paid = max(paid, *(abs(v.v - w.v - e.v) for c, o in zip(sub.kids, first.kids) for g, h in zip(c.kids, o.kids) for v, w in zip(g.kids, h.kids)))
    x, y = built(seed, "stage"), built(seed, "stage (lab)")
    same = len(x.nd) == len(y.nd) and (x.nd["i"] == y.nd["i"]).all() and np.abs(x.pr - y.pr).max() < 1e-12
    ends = x.nd["k"] == 0
    return out | dict(mine_chances=differ, mine_paid=paid, infosets=len(my_labels), range_mine=x.range, range_lab=y.range, same_stage=bool(same and np.ptp(x.nd["v"][ends] - y.nd["v"][ends]) < 1e-6))


def check():
    d = pd.DataFrame(map(kept, chosen()))
    d.to_csv(RESULTS / "t36-up-check.csv", index=False)
    print(d.T.to_string(header=False, float_format=lambda v: f"{v:.3g}"))
    r = [built(s, v) for s in chosen() for v in VERSIONS]
    f = G.temp("same")
    back = [G.Raw(x.save(f)) for x in r]
    f.unlink()
    print(f"{len(r)} trees written and read back the same: {all((x.nd == y.nd).all() and (x.pr == y.pr).all() for x, y in zip(r, back))}")
    return 0


def traits():
    with ProcessPoolExecutor(min(R.JOBS, 4)) as pool:
        d = pd.DataFrame(pool.map(measure, [(s, v, False) for s in chosen() for v in VERSIONS]))
    d.insert(2, "between", between(d.F1))
    d.to_csv(RESULTS / "t36-up-traits.csv", index=False)
    old = pd.read_csv(RESULTS / "t36-up-games.csv").set_index("seed").F1
    print(f"{len(d)} games, {d.seconds.sum():.0f} s of computing; `as is` has the flatness it was chosen by: {(d[d.version == 'as is'].set_index('seed').F1 == old[chosen()]).all()}; "
          f"ranks agree in {d.ranks_agree.sum()}, unclear cut in {d.F1_unclear.sum()}, no flatness in {d.F1.isna().sum()}, largest NashConv over range {(d.nc).max():.1g}")
    for what in ("F1", "gap"):
        print(f"\n{what}\n" + d.pivot(index="seed", columns="version", values=what)[VERSIONS].map(lambda v: f"{v:.2g}").to_string())
    print("\n" + d.groupby("version").agg(between=("between", "sum"), below=("F1", lambda x: (x < LOW).sum()), above=("F1", lambda x: (x > HIGH).sum()), none=("F1", lambda x: x.isna().sum()),
                                           F1=("F1", "median"), under6=("under6", lambda x: (x > 0).sum()), ties=("ties", lambda x: (x > 0).sum()), nodes=("nodes", "median")).loc[VERSIONS].to_string())
    return 0


# ---------------------------------------------------------------- runs


R.tree = lambda j: G.nudge(built(int(j["game"].split("=")[1]), j["kind"]), j["copy"])


def same():
    d = pd.read_csv(RESULTS / "t36-up-check.csv")
    return d.seed[d.same_stage].tolist()


def jobs(seeds):
    skip = {(s, "stage (lab)") for s in same()}
    return [R.job(f"duel:seed={s}", "up", k, rule, kind=v) | dict(most=MOST) for s in seeds for v in VERSIONS if (s, v) not in skip for rule in THREE + (list(WITHOUT.values()) if v in CUT else []) for k in (1, 2, 3)]


def named(d):
    d = d.rename(columns={"kind": "version"}).drop(columns=["set", "n", "what", "e", "settles"])
    return d.assign(seed=d.game.str.split("=").str[1].astype(int), rule=d.rule.replace({v: k for k, v in WITHOUT.items()}))


def cost():
    some = chosen()[::10]
    d = R.run("up", jobs(some))
    if d is None:
        return 1
    d = named(d)
    t = d.pivot_table(index="rule", columns="version", values="seconds", sort=False)[VERSIONS]
    print(f"seconds a run\n{t.round(2).to_string()}\nall {WANTED}: {d.seconds.sum() / len(some) * WANTED / 3600:.2f} core-hours")
    return 0


def runs():
    done = R.run("up", jobs(chosen())) is not None
    return gather() or (0 if done else 1)


def gather():
    todo = jobs(chosen())
    d = named(pd.DataFrame([R.one(j, 0) for j in todo if R.part(j).exists()]))
    if len(d) < len(todo):
        print(f"{len(todo) - len(d)} runs are missing. A game, version and rule without all three copies is left out of the table")
    twin = d[(d.version == "stage") & d.seed.isin(same())].assign(version="stage (lab)", taken=True, seconds=0.0)
    pd.concat([d.assign(taken=False), twin], ignore_index=True).to_csv(RESULTS / "t36-up.csv.gz", index=False)
    return table()


def ratios(d, over="R/sparse"):
    """One row a game, version and rule: the medians over the copies, and the ratio to `over`"""
    d = d[d.groupby(["seed", "version", "rule"])["copy"].transform("size") == 3]
    m = d.assign(to11=d.to11.fillna(np.inf)).groupby(["seed", "version", "rule"]).to11.median().unstack()
    rows = []
    for (seed, version), x in m.iterrows():
        for rule in x.index[x.notna()]:
            a, b = x[rule], x[over]
            sign = "" if np.isfinite([a, b]).all() else "none" if np.isinf([a, b]).all() else ">" if np.isinf(a) else "<"
            rows.append(dict(seed=seed, version=version, rule=rule, to11=a, other=b, ratio=np.nan if sign == "none" else min(a, MOST) / min(b, MOST), bound=sign))
    return pd.DataFrame(rows)


def summary(x):
    """Median and quartiles with every bound taken at its value; `least` and `most`: the median if the bounds were 0 or endless"""
    y = x[x.bound != "none"]
    q = y.ratio.quantile([0.25, 0.5, 0.75]).tolist() if len(y) else [np.nan] * 3
    far = np.where(y.bound == ">", 1e9, np.where(y.bound == "<", 0.0, y.ratio))
    return pd.Series(dict(games=len(x), median=q[1], low=q[0], high=q[2], over3=int((y.ratio > 3).sum()), at_least=int((y.bound == ">").sum()), at_most=int((y.bound == "<").sum()), neither=int((x.bound == "none").sum()),
                          median_far=np.median(far) if len(y) else np.nan))


def table():
    d = pd.read_csv(RESULTS / "t36-up.csv.gz")
    f = pd.read_csv(RESULTS / "t36-up-traits.csv")[["seed", "version", "between", "F1", "gap"]]
    r = ratios(d).merge(f, on=["seed", "version"])
    r.to_csv(RESULTS / "t36-up-ratios.csv", index=False)
    u = r[r.rule == "UCF"]
    u = u.assign(text=[f"{'-' if b == 'none' else f'{b}{q:.2f}'}{'' if i else ' o'}" for b, q, i in zip(u.bound, u.ratio, u.between)])
    print("UCF over R/sparse, iterations to 1e-11 (o: flatness outside 0.0015 to 0.01)\n" + u.pivot(index="seed", columns="version", values="text")[VERSIONS].to_string())
    show = lambda x: x.apply(summary, include_groups=False).reindex(VERSIONS, level=0).round(2).to_string()      # noqa: E731
    print(f"\nall games\n{show(u.groupby(['version']))}\n\nstill between 0.0015 and 0.01\n{show(u[u.between].groupby(['version']))}")
    print(f"\nevery rule over R/sparse\n{show(r[r.rule != 'R/sparse'].groupby(['version', 'rule']))}")
    n = d.assign(to11=d.to11.fillna(np.inf)).groupby(["version", "rule"]).agg(runs=("end", "size"), to11=("to11", "median"), unfinished=("to11", lambda x: int(np.isinf(x).sum())), seconds=("seconds", "mean"))
    print(f"\nall copies together\n{n.reindex(VERSIONS, level=0).round(2).to_string()}\n{d.seconds.sum() / 3600:.3f} core-hours, {(~d.taken).sum()} runs, {d.taken.sum()} rows taken from `stage`")
    return 0


if __name__ == "__main__":
    stages = dict(games=games, check=check, traits=traits, cost=cost, runs=runs, gather=gather, table=table)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    G.idle()
    sys.exit(stages[sys.argv[1]]())
