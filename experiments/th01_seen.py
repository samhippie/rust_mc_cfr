"""Topic T1, weak holds: looks that sentences of "What came out" needed. Written after the lines and th01_after.py had been read, so
everything here is seen afterwards. Printed: topics/theory/batch-01/T1-printed/seen.txt

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who T01 --most 60 -- $PY experiments/th01_seen.py tables        # or more, or choice; from the stored cases, 2 s
    $PY experiments/th_slot.py --who T01 --most 60 -- $PY experiments/th01_seen.py flicker       # small restless trees run again

tables   the cases without a T0 by pass 3,000, which the lines leave out; the wait at each dose, and how it goes with the dose; where calm
         cases are missed, and on which side; the size of the waits
more     line 5 by the kind of wait; line 8 with the games left out, and how many restless games came as told; near-ties in quick games;
         the three rules on quick and on slow games
choice   after the recount: how far off the forecast is for restless cases, picked by when they came (known only afterwards) or by when they
         were told to come (known at T0)
flicker  own payoffs, restless, not done after 7,000 passes, up to 1,300 nodes. Between passes 9,000 and 10,000: in how many passes does a
         move in use come or go, how large is the largest h? Then 3,000 passes more, with all sums as they are or 1.3 times as large
"""

import math
import sys
import time
import warnings

import numpy as np

import th01_read as T
import th01_run as R
import th_games as G
import th_slow as S

LAST = T.LAST
show = lambda v: "never" if v > LAST else f"{v:,.0f}"


def tables():
    d = T.cases("test")
    d = d[d.fresh]
    no = d[d.high.isna() & (d.failed == "")]
    print(f"no T0 by pass {R.EARLY}: {len(no)} cases, by dose {no.dose.value_counts().to_dict()}, trees with somebody free {no[no.free > 0].tree.nunique()}")
    for r in no[no.dose == 0].itertuples():
        print(f"  own payoffs {r.tree}, {r.nodes} nodes, {r.rotations} rotations: 1e-6 at {show(r.came6)}, RSHALF {show(r.RSHALF6)}, UC {show(r.UC6)}")
    q = d[(d.free > 0) & (d.dose > 0)]
    lost = q[q.high.isna() & (q.failed == "")]
    print(f"line 1 if the {len(lost)} noisy cases without a T0 counted as misses:", end=" ")
    a = q[(q.error > 1e-6)].assign(told6=lambda x: x.told6.where(x.high.notna(), np.nan))
    print("typical miss", T.times(T.band(a, T.miss(a.told6, a.came6), "median")), "closer than `fitted`", T.percent(T.band(a, np.where(a.told6.isna(), 0.0, T.closer(a, 6, T.fitted)))), len(a), "cases")
    w = d[d.free > 0].pivot(index="tree", columns="dose", values="came6").clip(upper=2 * LAST)
    print(f"passes to 1e-6, half prediction, {len(w)} trees with somebody free, median and quarters:")
    for dose in (0.0, 1e-2, 1e-3, 1e-4, 1e-5):
        v = w[dose]
        print(f"  dose {dose:g}: {show(v.median())} ({show(v.quantile(.25))} to {show(v.quantile(.75))}), 1,000 or more {np.mean(v >= 1000):.0%}")
    v = d[(d.free == 0) & (d.dose == 0)].came6.clip(upper=2 * LAST)
    print(f"  nobody free, own payoffs: {show(v.median())} ({show(v.quantile(.25))} to {show(v.quantile(.75))}), 1,000 or more {np.mean(v >= 1000):.0%}, {len(v)} trees")
    r = d[(d.free > 0) & (d.dose == 1e-3)]
    print(f"  RSHALF and UC at dose 0: {show(d[(d.free > 0) & (d.dose == 0)].RSHALF6.median())}, {show(d[(d.free > 0) & (d.dose == 0)].UC6.median())}; at 1e-3: {show(r.RSHALF6.median())}, {show(r.UC6.median())}")
    s = T.noisy(d, 6)
    for kind in ("slide", "last turn", "short", "restless"):
        k = s[s.kind == kind]
        x = np.minimum(k.came6, LAST) / np.minimum(T.never(k.told6), LAST)
        print(f"{kind}: {len(k)} noisy cases, {k.tree.nunique()} trees, typical miss {T.times(T.band(k, T.miss(k.told6, k.came6), 'median'))}, too early by 1.5 in {np.mean(x > 1.5):.0%}, too late in {np.mean(x < 1 / 1.5):.0%}; came, median {show(k.came6.median())}, longest foretold to within 1.25: "
              + show(k.came6[(abs(np.log(x)) < math.log(1.25)) & np.isfinite(k.came6)].max()))
    c = T.own(d)
    c = c[(c.kind == "last turn") & (c.came6 >= 1000)]
    print("own payoffs, last turns of 1,000 passes or more, told over came:", ", ".join(f"{r.tree} {min(r.told6, LAST) / min(r.came6, LAST):.2f}" for r in c.itertuples()))
    b = d[(d.dose == 1e-3) & (d.free > 0)].copy()
    b["r"] = np.log(b.RSHALF6.clip(upper=2 * LAST) / b.UC6.clip(upper=2 * LAST))
    print("noise 1e-3, somebody free, all trees, RSHALF over UC:", T.times(T.band(b, b.r, "median")), f"UC never {np.isinf(b.UC6).mean():.0%}, RSHALF never {np.isinf(b.RSHALF6).mean():.0%}, UC 1,000 or more {np.mean(b.UC6 >= 1000):.0%}")
    c = T.own(d)
    c = c[c.came6 >= 1000]
    print(f"own payoffs, the {len(c)} slow games: passes of half prediction median {show(c.came6.median())}, RSHALF {show(c.RSHALF6.median())}, UC {show(c.UC6.median())}; near-tie under 1e-4 in slides {np.mean(c[c.kind == 'slide'].least_loss < 1e-4):.0%}, "
          f"in the others {np.mean(c[c.kind != 'slide'].least_loss < 1e-4):.0%}")


def more():
    d = T.cases("test")
    d = d[d.fresh]
    cap = lambda v: v.clip(upper=2 * LAST)
    a, b = (d[(d.free > 0) & (d.dose == x)].set_index("tree") for x in (1e-3, 0.0))
    kind = np.where(a.failed != "", "failed", np.where(a.high.isna(), "no T0", np.where(a.error <= 1e-6, "there at T0", a.kind)))
    for rule in ("RSHALF6", "UC6", "came6"):
        times = np.log(cap(a[rule]) / cap(b[rule].reindex(a.index)))
        print(f"noise 1e-3 over own payoffs, {rule}, median factor by the wait foretold with noise:",
              ", ".join(f"{k} {math.exp(times[kind == k].median()):.2f} ({(kind == k).sum()})" for k in sorted(set(kind))))
    o = d[d.dose == 0]
    slow = o[o.came6 >= 1000]
    known = slow[slow.high.notna()]
    print(f"own payoffs, 1,000 passes or more: {len(slow)} games, {len(slow) - len(known)} without a T0; kinds {known.kind.value_counts().to_dict()}")
    r = known[known.kind == "restless"]
    x = np.minimum(r.came6, LAST) / np.minimum(T.never(r.told6), LAST)
    print(f"  restless ones: later than told by more than 1.5 times {(x > 1.5).sum()}, as told or earlier {(x <= 1.5).sum()}: " + ", ".join(f"{t} h {h:.2f} x{v:.2f}" for t, h, v in zip(r.tree, r.high, x)))
    for name, q in (("slow slides", known[known.kind == "slide"]), ("other slow games", known[known.kind != "slide"]), ("quick games", o[o.came6 < 1000])):
        v = q.least_loss.dropna()
        print(f"  an unused move that loses less than 1e-4 of the range: {name} {np.mean(v < 1e-4):.0%} of {len(v)}; less than 1e-5: {np.mean(v < 1e-5):.0%}")
    v = known[known.kind == "slide"].least_loss
    print(f"  slow slides, least loss from {v.min():.1e} to {v.max():.1e}; somebody free in {(known[known.kind == 'slide'].free > 0).sum()} of {len(v)}")
    for name, q in (("all own payoffs", o), ("slow", slow), ("quick", o[o.came6 < 1000])):
        half, rs = (np.log(cap(q[k]) / cap(q.UC6)) for k in ("came6", "RSHALF6"))
        print(f"  {name}, {len(q)} games: over UC's passes, median: half prediction {math.exp(half.median()):.2f}, RSHALF {math.exp(rs.median()):.2f}; never by 100,000: half {np.isinf(q.came6).sum()}, RSHALF {np.isinf(q.RSHALF6).sum()}, UC {np.isinf(q.UC6).sum()}")


def choice():
    d = T.cases("test")
    q = T.noisy(d[d.fresh], 6)
    q = q[(q.failed == "") & (q.high > 1)].copy()
    q["x"] = np.log(q.came6.clip(upper=2 * LAST) / np.minimum(T.never(q.told6), 2 * LAST))
    start = q["T0"]
    for name, k in (("all", q), ("came at 10 T0 or later", q[q.came6 >= 10 * start]), ("told to come at 10 T0 or later", q[q.told6 >= 10 * start]), ("told to come before", q[q.told6 < 10 * start])):
        w = 1 / k.groupby("tree").tree.transform("count")
        share = lambda m: f"{(w * m).sum() / w.sum():.0%}"

        def middle(v):
            v = v.sort_values()
            c = w[v.index].cumsum()
            return f"{math.exp(v[c >= w.sum() / 2].iloc[0]):.2f}"
        print(f"restless, {name}: {len(k)} cases, {k.tree.nunique()} trees; came over told {middle(k.x)}, typical miss {middle(k.x.abs())}; too early by more than 1.5 times {share(k.x > math.log(1.5))}, "
              f"too late {share(k.x < -math.log(1.5))}; not there by {LAST:,} {share(np.isinf(k.came6))} (cases {np.isinf(k.came6).mean():.0%})")


def flicker():
    d = T.cases("test")
    d = d[d.fresh & (d.dose == 0) & (d.high > 1) & (d.came6 > 7000) & (d.nodes <= 1300)].sort_values("nodes")
    begin = time.process_time()
    for r in d.itertuples():
        if time.process_time() - begin > 45:
            print("no time left before", r.tree)
            break
        game = G.Game.lab(R.called(r.tree, 0.0, "test"))
        used = lambda s: np.concatenate([x > 0 for x in s.current()])
        state = G.run(game, R.HALF, 9000)
        now, flips, h = used(state), 0, []
        for k in range(1000):
            state.step()
            now, old = used(state), now
            flips += bool((now != old).any())
            if k % 100 == 99:
                h.append(S.largest(game, game.plans(state.current()), S.start(state)[1]))
        said = []
        for f in (1.0, 1.3):
            s = G.State(game, R.HALF)
            s.t, s.X, s.R, s.m = state.t, [v.copy() for v in state.X], [v * f for v in state.R], [v * f for v in state.m]
            worst = []
            for k in range(3000):
                s.step()
                if k >= 2900:
                    worst.append(game.nash_conv(game.plans(s.current())) / game.range)
            said.append(f"sums times {f:g}: {max(worst):.0e}")
        print(f"{r.tree}, {r.nodes} nodes, least share {r.least_share:.1e}: a move comes or goes in {flips / 1000:.0%} of the passes, largest h {np.median(h):.2f}; largest error 3,000 passes later, " + ", ".join(said), flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1:] not in (["tables"], ["more"], ["choice"], ["flicker"]):
        sys.exit(__doc__)
    {"tables": tables, "more": more, "choice": choice, "flicker": flicker}[sys.argv[1]]()
