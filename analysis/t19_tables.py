"""Topic 19's tables, from the committed .csv.gz files alone -> results/t19-tables.md

    python analysis/t19_tables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEVEN = ["leduc+skew:2:883+drop:0.25:838", "signal:seed=63", "signal:seed=5", "signal:seed=890+skew:1:891", "signal:seed=29", "signal:seed=43", "signal:seed=44"]
HALF_B = SEVEN[4:]
AGAINST = ["leduc", "signal:seed=13", "signal:seed=554+mistake:30:1:257", "signal:seed=6", "signal:seed=18", "signal:seed=12", "signal:seed=65"]
NEVER = ["signal:seed=63", "signal:seed=44", "signal:seed=9", "signal:seed=19", "leduc:bets=2-2", "leduc+noise:0.1:953+skew:2:122"]
COPIES = ["1", "1.0000000001"]
THETAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SOLVED = 2e-13
EDGE = 2 / 3
OUT = []


def get(name):
    return pd.read_csv(RESULTS / f"{name}.csv.gz", dtype={"copy": str})


def say(s=""):
    OUT.append(s)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


def f(x, k=3):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{k}f}"


def e(x):
    return "–" if not np.isfinite(x) else f"{x:.1e}"


def pc(x, k=0):
    return "–" if not np.isfinite(x) else f"{100 * x:.{k}f}%"


def no(k):
    return COPIES.index(k) + 1


def pick(g, stall=True):
    """The budgets a verdict reads: 5,000 for half B, 50,000 for the four"""
    return 5000 if g in HALF_B else 50000


def long_runs():
    d, r = get("t19-long-track"), get("t19-long").set_index(["game", "copy"])
    say("## Plain `pdcfr+` on the runs that never settle\n")
    say("S at the recorded cycling infoset (in units of payoff), its share at the passes it is played, between passes 100,000 and 1,000,000. Growth ratio: (S at 1,000,000 less S at 500,000) over "
        "(S at 200,000 less S at 100,000): 5 for a sum that grows steadily, 0.2 for one that closes in on a limit as 1/T. P4b's `share x T constant` is within 20%. A dash: the action did not flicker there.\n")
    rows = []
    for g in NEVER:
        for k in COPIES:
            x = d[(d.game == g) & (d["copy"] == k)].set_index("T")
            y = x.loc[[100_000, 200_000, 500_000, 1_000_000]]
            S = y.S_target.to_numpy()
            sT = (x.share_max * x.index)
            rows.append([f"`{g}`", no(k), f"{int(r.loc[(g, k)].t_settle):,}", f(S[0], 5), f(S[3], 5), pc(S[3] / S[0] - 1, 2), f((S[3] - S[2]) / (S[1] - S[0]), 2),
                         e(y.share_max.iloc[0]), e(y.share_max.iloc[3]), f(sT[100_000], 1), f(sT[1_000_000], 1), f(sT[1_000_000] / sT[100_000], 2)])
    table(["Game", "Copy", "Last support change", "S, 100k", "S, 1M", "Change", "Growth ratio", "Share, 100k", "Share, 1M", "Share x T, 100k", "1M", "Ratio"], rows)
    for k in COPIES:
        still, held, steady = [], [], []
        for g in NEVER:
            x = d[(d.game == g) & (d["copy"] == k)].set_index("T")
            S, q = x.S_target, x.share_max * x.index
            if S[1_000_000] / S[100_000] - 1 < 0.01:
                still.append(g)
            if abs(q[1_000_000] / q[100_000] - 1) <= 0.2:
                held.append(g)
            if (S[1_000_000] - S[500_000]) / (S[200_000] - S[100_000]) < 1:
                steady.append(g)
        say(f"Copy {no(k)}: S moves by under 1% on {', '.join(still)}; share x T is constant within 20% on {', '.join(held)}; the growth ratio is below 1 on {', '.join(steady)}.\n")
    say("### h max along the runs\n")
    say("Closed form at the midpoint of two consecutive iterates. Union: every action either plays. Core: without the actions that flicker. Without: without the recorded cycling action only.\n")
    rows = []
    for g in NEVER:
        for k in COPIES:
            x = d[(d.game == g) & (d["copy"] == k)].set_index("T")
            for what, c in (("union", "h_max"), ("core", "h_max_core"), ("without", "h_max_without")):
                y = x.loc[[10_000, 31_623, 100_000, 316_228, 500_000, 1_000_000], c]
                rows.append([f"`{g}`", no(k), what, *[f(v, 4) for v in y], pc(y.loc[1_000_000] / y.loc[100_000] - 1, 2)])
    table(["Game", "Copy", "Support", "10,000", "31,623", "100,000", "316,228", "500,000", "1,000,000", "100k to 1M"], rows)


def ends():
    d, t = get("t19-ends"), get("t19-ends-track")
    say("## Where a cycle ends, and where h max crosses 2/3\n")
    say("Before, after: h max (union) at the last reading with the action still swinging and at the first one after.\n")
    rows = []
    for r in d.itertuples():
        x = t[(t.game == r.game) & (t["copy"] == r.copy)]
        a, b = x[x["T"] <= r.target_ends].iloc[-1], x[x["T"] > r.target_ends].iloc[0]
        last = x.iloc[-1]
        rows.append([f"`{r.game}`", no(r.copy), f"{int(r.target_ends):,}", f"{int(r.t_settle):,}", f"{r.h_crosses:,.0f}", pc(r.cross_over_end - 1, 2), f(a.h_max, 5), f(b.h_max, 5), f(last.h_max, 5)])
    table(["Game", "Copy", "Cycling action's last change", "Run settles", "h max crosses 2/3", "Off by", "h before", "h after", "h at the end"], rows)


def family():
    d = get("t19-family")
    say("## Is the cycling action free at the equilibrium? (P4d)\n")
    say("Least and greatest realisation probability of the action over all equilibria of its player (two linear programs, value slack 1e-11 of the range, and 1e-10). "
        "An isolated value's bounds open tenfold with the slack; a family's do not.\n")
    table(["Game", "Action", "Least", "Greatest", "Greatest at 1e-10", "Family", "Its infoset's own reach"],
          [[f"`{r.game}`", f"{r.action}{'' if r.kind == 'recorded' else ' (another that flickers at the end)'}", f"{r.least:.6g}", f"{r.greatest:.6g}", f"{r.greatest_10:.6g}", "yes" if r.family else "no",
            f"{r.infoset_least:.4f} to {r.infoset_greatest:.4f}"] for r in d.itertuples()])


def law():
    d, c = get("t19-swing"), get("t19-conserved")
    say("## The 1/T law\n")
    say("q: the share at the midpoint of the two iterates. Drift: change of q a pass over q squared, measured from the run and predicted from the conservation and the identity's growth at the same pass. "
        "If it stays constant, q T tends to 1 / drift (sign aside). NashConv over the range, times T, at the two iterates and at their mean.\n")
    rows = []
    for g in ("signal:seed=63", "signal:seed=44"):
        for k in COPIES:
            x = d[(d.game == g) & (d["copy"] == k)]
            for T in (17_783, 56_234, 100_000, 177_827, 350_000, 562_341, 1_000_000):
                y = x[(x["T"] >= T) & (x["T"] <= T + 1)]
                for r in y.itertuples():
                    rows.append([f"`{g}`", no(k), f"{r.T:,}", f"{r.share_mid:.3e}", f(r.share_mid_x_T, 3), f(1 / abs(r.drift_predicted), 3), f(r.drift_measured, 5), f(r.drift_predicted, 5), f(r.nc_x_T, 3), f(r.nc_next_x_T, 3), e(r.nc_mid_x_T)])
    table(["Game", "Copy", "T", "q", "q T", "1 / drift predicted", "Drift measured", "Drift predicted", "NC T", "NC T, next", "NC T, midpoint"], rows)
    late = d[d["T"] >= 350_000]
    say(f"From pass 350,000 on, {len(late)} readings: the largest gap between the two drifts is {pc((late.drift_measured / late.drift_predicted - 1).abs().max(), 2)}. The regret sums R are never clipped at the infoset "
        f"(largest u-.u- {late.minus_uu.abs().max():g}).\n")
    say("The identity's terms at the cycling infoset over two passes, divided by the first (r.r):\n")
    rows = []
    for g in ("signal:seed=63", "signal:seed=44"):
        x = d[(d.game == g) & (d["copy"] == "1")]
        for r in x[x["T"].isin([100_000, 100_001, 350_000, 350_001, 1_000_000, 1_000_001])].itertuples():
            rows.append([f"`{g}`", f"{r.T:,}", e(r.rr), f(r.minus_2mr / r.rr, 4), f(r.minus_2zr / r.rr, 4), f(abs(r.minus_uu / r.rr), 4), f(1 + (r.minus_2mr + r.minus_2zr + r.minus_uu) / r.rr, 4)])
    table(["Game", "T", "Sum of r.r", "-2 m.r", "-2 z-.r", "-u-.u-", "Growth of R.R"], rows)
    say("What the regrets conserve: the projections of the player's regret vector (discount divided out) on the moves inside its equilibrium set, since pass 100,000.\n")
    rows = []
    for (g, k), x in c.groupby(["game", "copy"], sort=False):
        r = x.iloc[-1]
        rows.append([f"`{g}`", no(k), int(r.moves), e(x.largest_change_since_100k.max()), f(r.largest_value, 3), e(r.regrets_change_since_100k)])
    table(["Game", "Copy", "Moves", "Largest change of a projection, over the size of R", "Largest projection, over the size of R", "Change of R itself, over its size"], rows)


def matrix():
    d, c = get("t19-matrix"), get("t19-matrix-counts")
    say("### Random 2 x 3 matrix games\n")
    say("P2 has a line of equilibria; s0 is the point of that line's hull nearest to the origin. Flicker: an action's support status changes on each of the 8 passes after T.\n")
    table(["T", "Games", "s0 outside the simplex", "Flicker", "of them with s0 outside", "h max above 2/3", "of them flicker", "Largest h max of the rest"], [[f"{r.T:,}", r.games, r.origin_point_outside, r.flicker, r.flicker_origin_point_outside, r.above_edge, r.above_edge_flicker, f(r.h_max_rest, 4)] for r in c.itertuples()])
    x = d.assign(err=(d.shareT_300000 / d.shareT_predicted - 1), err1=(d.shareT_100000 / d.shareT_predicted - 1))
    w = x.sort_values("err", key=abs, ascending=False)
    say(f"The {len(x)} games that still flicker at 300,000: s0 at the flickering action from {x.origin_point_there.min():.3f} to {x.origin_point_there.max():.3f}; h max from {x.h_max.min():.4f} to {x.h_max.max():.4f} with the action and "
        f"{x.h_max_without.min():.3f} to {x.h_max_without.max():.3f} without it. Share x T at 300,000 against the formula: within 1% on {int((x.err.abs() <= 0.01).sum())}, within 5% on {int((x.err.abs() <= 0.05).sum())}; median error "
        f"{pc(x.err.abs().median(), 1)} ({pc(x.err1.abs().median(), 1)} at 100,000). The three furthest, still falling towards it:\n")
    table(["Game", "h max", "Share x T, 100k", "200k", "300k", "Formula", "Error"], [[int(r.game), f(r.h_max, 4), f(r.shareT_100000, 2), f(r.shareT_200000, 2), f(r.shareT_300000, 2), f(r.shareT_predicted, 2), pc(r.err)] for r in w.head(3).itertuples()])


def stall():
    d = get("t19-stall")
    say("## The seven at the stall under R/sparse (P1, P1a, P1b)\n")
    say("Last stretch without a restart before the budget (200 passes recorded at most). h max as in t19-ladder (union, core). Swing: variance of the played sums over the stretch in the map's coordinates; "
        "unstable: all modes above 2/3; then the two largest shares with their h. Fit: R2 of each pass's regrets from the map; from the strategies, and from R + m without the clipping. Period 2: variance a strict alternation explains.\n")
    lad = get("t19-ladder")
    lad = lad[lad.theta == 1].set_index(["game", "copy", "budget"])
    rows = []
    for g in SEVEN:
        for k in COPIES:
            for r in d[(d.game == g) & (d["copy"] == k)].sort_values("budget").itertuples():
                q = lad.loc[(g, k, r.budget)]
                rows.append([f"`{g}`", no(k), f"{r.budget:,}", int(r.passes), e(q.nc_answer), e(q.nc_last), f(q.h_max), f(q.h_max_core), pc(r.share_unstable), f"{pc(r.share_top)} at {r.h_top:.3f}",
                             f"{pc(r.share_second)} at {r.h_second:.3f}", pc(r.share_off, 1), f(r.fit), f(r.fit_z), f(r.period), f"{r.alternating_infosets} of {r.played_infosets}", r.flickering_infosets])
    table(["Game", "Copy", "Budget", "Passes", "NC answer", "NC last", "h max", "core", "Unstable modes", "Largest", "Second", "In no mode", "Fit", "Fit, unclipped", "Period 2", "Alternating infosets", "Flickering"], rows)
    say("Comparison games at the same budgets (they were chosen as solved there):\n")
    rows = []
    for g in AGAINST:
        b = 5000 if AGAINST.index(g) >= 4 else 50000
        for k in COPIES:
            q = lad.loc[(g, k, b)]
            rows.append([f"`{g}`", no(k), f"{b:,}", e(q.nc_answer), e(q.nc_last), f(q.h_max)])
    table(["Game", "Copy", "Budget", "NC answer", "NC last", "h max"], rows)
    for k in COPIES:
        a = [lad.loc[(g, k, pick(g))].h_max for g in SEVEN]
        c = [lad.loc[(g, k, 5000 if AGAINST.index(g) >= 4 else 50000)].h_max for g in AGAINST]
        x = d[(d["copy"] == k)].set_index(["game", "budget"])
        top = [x.loc[(g, pick(g))] for g in SEVEN]
        say(f"Copy {no(k)}: h max above 2/3 on {sum(v > EDGE for v in a)} of 7 stall games and {sum(v > EDGE for v in c)} of 7 comparison games; between 2/3 and 1 on {sum(EDGE < v < 1 for v in a)}; "
            f"an unstable mode has the largest share of the swing on {sum(t.h_top > EDGE for t in top)}; a mode with h above 0.65 on {sum(t.h_top > 0.65 for t in top)}.\n")


def swap():
    d, g_ = get("t19-stall-swap"), get("t19-stall-group")
    say("### The swap test\n")
    say("Last iterate, reference: the equilibrium nearest to it. Fault: fall in NashConv when one infoset's row is replaced. Gain: the largest singular value of the infoset's own rows of H (its h if it moved alone). "
        "Group: every alternating infoset at once, against 200 random sets of as many played infosets matched on reach. Dead rows: change of NashConv, over the range, from the reference's rows where its own player never goes.\n")
    rows = []
    for g in SEVEN:
        for k in COPIES:
            b = pick(g)
            x = d[(d.game == g) & (d["copy"] == k) & (d.budget == b) & (d.profile == "last") & (d.reference == "nearest")].sort_values("place").head(3)
            y = g_[(g_.game == g) & (g_["copy"] == k) & (g_.budget == b)].set_index(["profile", "reference"])
            n = y.loc[("last", "nearest")]
            rows.append([f"`{g}`", no(k), f"{b:,}", "; ".join(f"{r.infoset} {pc(r.fault_share)} (g {r.gain:.2f}{'' if r.alternates else ', steady'})" for r in x.itertuples()), f"{n.infosets} of {n.played}",
                         pc(n.group_share, 1), pc(y.loc[("last", "ucf")].group_share, 1), f"{pc(n.control_median, 1)}, {pc(n.control_p95, 1)}", pc(y.loc[("answer", "nearest")].group_share, 1),
                         f"{pc(y.loc[('answer', 'nearest')].control_median, 1)}, {pc(y.loc[('answer', 'nearest')].control_p95, 1)}", e(abs(n.dead_rows_rise))])
    table(["Game", "Copy", "Budget", "Three largest faults", "Group", "Group removes", "with UCF as reference", "Random sets: median, 95%", "Answer: group removes", "Random sets", "Dead rows"], rows)
    for k in COPIES:
        x = d[(d["copy"] == k) & (d.profile == "last") & (d.reference == "nearest")]
        top = {g: x[(x.game == g) & (x.budget == pick(g)) & (x.place == 1)].iloc[0] for g in SEVEN}
        say(f"Copy {no(k)}: the infoset most at fault alternates on {sum(t.alternates for t in top.values())} of 7, and its gain lies between 0.6 and 1.1 on {sum(0.6 <= t.gain <= 1.1 for t in top.values())} "
            f"({', '.join(f'{t.gain:.2f}' for t in top.values())}). ")
    say()


def ladder():
    d = get("t19-ladder")
    d = d[d.game.isin(SEVEN)].copy()
    d["best"] = d[["nc_answer", "nc_last"]].min(axis=1).clip(lower=1e-17)
    d["solved"] = d.best <= SOLVED
    say("## The dose ladder (P2, P2a, P2b)\n")
    say("log10 of the better of the answer's and the last iterate's NashConv over the range (bold: within two orders of the floor, 2e-13), with h max (union) below. Edge: 2 / (1 + 2 theta).\n")
    gain = get("t19-stall-swap")
    gain = gain[(gain.profile == "last") & (gain.reference == "nearest") & (gain.place == 1)].set_index(["game", "copy", "budget"]).gain
    rows, crit = [], []
    for b, games in ((5000, HALF_B), (20000, SEVEN[:4]), (50000, SEVEN[:4])):
        for g in games:
            for k in COPIES:
                x = d[(d.game == g) & (d["copy"] == k) & (d.budget == b)].set_index("theta").loc[THETAS]
                rows.append([f"`{g}`", no(k), f"{b:,}", *[(f"**{np.log10(r.best):.1f}**" if r.solved else f"{np.log10(r.best):.1f}") + f"<br>{r.h_max:.3f}{'*' if r.h_max >= r.edge else ''}" for r in x.itertuples()]])
                ok, over = x.solved.to_numpy(), (x.h_max >= x.edge).to_numpy()
                a = int(np.argmin(ok)) if not ok.all() else 6                # first level that is not solved
                m = int(np.argmax(over)) if over.any() else 6
                th = 1 / x.h_max.loc[1.0] - 0.5
                lo = -np.inf if a == 0 else (THETAS[a - 1] + (THETAS[a] if a < 6 else np.inf)) / 2
                bottom = x.best.iloc[-1] * 10                             # the stall: within one order of the value at full prediction
                stalled = (x.best >= x.best.iloc[-1] / 10).to_numpy()
                first = int(np.argmax(stalled))
                gth = 1 / gain[(g, k, b)] - 0.5
                crit.append({"game": g, "copy": k, "budget": b, "a": a, "m": m, "lo": lo, "from1": th, "gain": gth, "first_stall": first, "width": first - a + 1, "solved": int(ok.sum()), "bottom": bottom})
    table(["Game", "Copy", "Budget", *[f"{t:g} (edge {2 / (1 + 2 * t):.3f})" for t in THETAS]], rows)
    say("An asterisk: h max is at or above the edge.\n")
    c = pd.DataFrame(crit)
    name = lambda i: "none" if i == 6 else f"{THETAS[i]:g}"  # noqa: E731
    say("Critical theta: midpoint between the highest solved level below the first unsolved one and that one. Width: levels from the first unsolved one to the first within ten times the NashConv at theta 1 (1: a step between two neighbours). "
        "P2a: first level with h max at or above the edge. P2b: 1 / h max - 1/2 from the run at theta 1. P2: 1 / g - 1/2 with g the own gain of the infoset most at fault there.\n")
    table(["Game", "Copy", "Budget", "First unsolved", "Critical theta", "Width", "P2a: first above the edge", "P2b: from theta 1", "P2: from the gain"],
          [[f"`{r.game}`", no(r.copy), f"{r.budget:,}", name(r.a), "below 0.5" if r.a == 0 else f(r.lo, 2), r.width, name(r.m), f(r.from1, 2), f(r.gain, 2)] for r in c.itertuples()])
    for label, x in (("half B at 5,000 and the four at 50,000", c[c.budget != 20000]), ("half B at 5,000 and the four at 20,000", c[c.budget != 50000])):
        near = (x.lo - x.from1).abs() <= 0.1
        kind = near | ((x.a == 0) & (x.from1 <= 0.6))
        g15 = (x.lo - x.gain).abs() <= 0.15
        say(f"{label[0].upper() + label[1:]}, 14 ladders: P2a within one level on {int(((x.a - x.m).abs() <= 1).sum())} (exact on {int((x.a == x.m).sum())}); P2b within 0.1 on {int(near.sum())} "
            f"({int(kind.sum())} if a forecast of at most 0.6 counts where no level solves the game); P2: a step of width 1 or 2 with both sides seen on {int(((x.a > 0) & (x.width <= 2)).sum())} ladders, "
            f"critical theta within 0.15 of the gain's on {int(g15.sum())}.\n")


def damp():
    d = get("t19-damp")
    lad = get("t19-ladder")
    lad = lad.assign(best=lad[["nc_answer", "nc_last"]].min(axis=1).clip(lower=1e-17)).set_index(["game", "copy", "budget", "theta"]).best
    d["best"] = d.best.clip(lower=1e-17)
    say("## Damping by infoset (P3, P3a)\n")
    say("Prediction at 0.5 on the set and 1 elsewhere, from the first pass. log10 of the better NashConv over the range at the budget; bold: solved (2e-13). In brackets: infosets in the set. +n: infosets outside the set that alternate at the end.\n")
    show = lambda v: f"**{np.log10(v):.1f}**" if v <= SOLVED else f"{np.log10(v):.1f}"  # noqa: E731
    rows = []
    for g in SEVEN:
        for k in COPIES:
            x = d[(d.game == g) & (d["copy"] == k)].set_index("set")
            b = pick(g)
            one = lambda s: f"{show(x.loc[s].best)} ({int(x.loc[s].infosets)}) +{int(x.loc[s].new_cycling)}" if s in x.index else "–"  # noqa: E731
            r = np.sort(x[x.index.str.startswith("random")].best.to_numpy())
            rows.append([f"`{g}`", no(k), f"{b:,}", int(x.played.iloc[0]), show(lad[(g, k, b, 1.0)]), show(lad[(g, k, b, 0.5)]), one("fault"), one("cycle1"), one("cycle2"), one("cycle3"),
                         show(np.median(r)), " ".join(show(v) for v in r)])
    table(["Game", "Copy", "Budget", "Played", "None damped", "All damped", "P3: at fault", "P3a: round 1", "Round 2", "Round 3", "Random: median", "The five"], rows)
    for k in COPIES:
        x = d[d["copy"] == k]
        final = x[x.set.str.startswith("cycle")].groupby("game").best.last()
        r1 = x[x.set == "cycle1"].set_index("game").best
        med = x[x.set.str.startswith("random")].groupby("game").best.median()
        fau = x[x.set == "fault"].set_index("game").best
        al = [lad[(g, k, pick(g), 0.5)] for g in SEVEN]
        say(f"Copy {no(k)}, solved of 7: at fault {int((fau <= SOLVED).sum())}, round one {int((r1 <= SOLVED).sum())}, last round {int((final <= SOLVED).sum())}, median random set {int((med <= SOLVED).sum())}, all damped {sum(v <= SOLVED for v in al)}.\n")


def p4():
    d, s = get("t19-p4"), get("t19-p4-cycling")
    say("## R/sparse to 500,000 (P4)\n")
    d["best"] = d[["nc_answer", "nc_last"]].min(axis=1).clip(lower=1e-17)
    bs = sorted(d.budget.unique())
    rows = []
    for (g, k), x in d.groupby(["game", "copy"], sort=False):
        x = x.set_index("budget")
        rows.append([f"`{g}`", no(k), *[f"{np.log10(x.best[b]):.1f}<br>{x.h_max[b]:.3f}" for b in bs], int(x.restarts.iloc[-1])])
    table(["Game", "Copy", *[f"{b // 1000}k" for b in bs], "Restarts"], rows)
    say("Above: log10 of the better NashConv over the range; below: h max (union).\n")
    say("S at every infoset that flickers at 100,000 or later, in units of the range:\n")
    rows = []
    for (g, k, p, i), x in s.groupby(["game", "copy", "player", "infoset"], sort=False):
        x = x.set_index("budget")
        if not x[x.index >= 100_000].flickers.any():
            continue
        last = max(b for b in x.index if x.flickers[b])
        rows.append([f"`{g}`", no(k), f"P{p}I{i}", f"{last:,}", *[f(x.S[b], 6) for b in (100_000, 200_000, 300_000, 400_000, 500_000)], pc(x.S[500_000] / x.S[100_000] - 1, 2)])
    table(["Game", "Copy", "Infoset", "Last seen flickering", "100k", "200k", "300k", "400k", "500k", "Change"], rows)


def cost():
    long, lad, dmp, p = get("t19-long"), get("t19-ladder"), get("t19-damp"), get("t19-p4")
    a = [("Plain `pdcfr+` to 1,000,000 or 1,500,000 (14 runs, Python)", long.seconds.sum()), ("Dose ladder and comparison games (98 runs, lab)", lad[lad.budget == 50000].seconds.sum()),
         ("Damping by infoset (98 runs, lab, with their windows)", dmp.seconds.sum()), ("R/sparse to 500,000 (6 runs, lab)", p[p.budget == 500_000].seconds.sum())]
    say("## Recorded run times\n")
    table(["Part", "Hours"], [[n, f(v / 3600, 2)] for n, v in a] + [["Sum", f(sum(v for _, v in a) / 3600, 2)]])


def main():
    say("# Topic 19: tables\n")
    say("Built by `analysis/t19_tables.py` from `results/t19-*.csv.gz`. Copy 2 is the game with its payoffs times 1.0000000001.\n")
    for part in (long_runs, ends, family, law, matrix, stall, swap, ladder, damp, p4, cost):
        part()
    (RESULTS / "t19-tables.md").write_text("\n".join(OUT).rstrip() + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
