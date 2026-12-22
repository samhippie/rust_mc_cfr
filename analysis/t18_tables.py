"""Topic 18's tables, from the committed .csv.gz files alone -> results/t18-tables.md

    python analysis/t18_tables.py
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEVEN = ["duel:seed=9", "duel:seed=68", "duel:seed=10", "duel:seed=64", "duel:seed=932+reveal:0.7", "duel:seed=55", "duel:seed=56"]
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
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{k}f}"


def e(x):
    return "–" if not np.isfinite(x) else f"{x:.1e}"


def halves(games):
    """analysis/e10.py's split"""
    s = sorted(games)
    random.Random(7).shuffle(s)
    return sorted(s[: len(s) // 2]), sorted(s[len(s) // 2:])


def off(a, b):
    """the ratio of two rates, whichever way round is above 1"""
    return max(a / b, b / a)


def p1():
    d = get("t18-p1").set_index(["game", "copy"])
    x = get("t18-extend").set_index("game")
    say("## P1. The seven duels: the measured rate and the map's\n")
    say("Rates in decades per 100,000 iterations. Slopes: the last two windows of 100,000 before T. Map: the slowest mode at T. "
        "Curve: the slope of the linear map's own NashConv over the same 200,000 passes, from the state at their start. "
        "S: the largest relative change of any played infoset's sum over them. Copy 1.\n")
    rows = []
    for g in SEVEN:
        r = d.loc[(g, "1")]
        m = (r.slope_1 + r.slope_2) / 2
        rows.append([g, f"{int(r['T']):,}", f(r.slope_1, 4), f(r.slope_2, 4), f(m, 4), f(r.rate_slowest, 4), f(r.rate_slowest / m, 2), f(r.rate_curve, 4), f(r.rate_curve / r.slope, 2),
                     e(r.S_change_max), f(r.h_max), f"{r.h_min:.5f}", f"{int(r.neutral_map)} = {int(r.neutral_game)}" if r.neutral_map == r.neutral_game else f"{int(r.neutral_map)} vs {int(r.neutral_game)}"])
    table(["Game", "T", "Window 1", "Window 2", "Mean", "Map", "Map / mean", "Curve", "Curve / slope", "S change", "h max", "h min", "Neutral: map = game"], rows)
    for k in ("1", "1.0000000001"):
        a = [off(d.loc[(g, k)].rate_slowest, (d.loc[(g, k)].slope_1 + d.loc[(g, k)].slope_2) / 2) for g in SEVEN]
        b = [off(d.loc[(g, k)].rate_slowest, d.loc[(g, k)].slope) for g in SEVEN]
        r = [off(d.loc[(g, k)].rate_raw, (d.loc[(g, k)].slope_1 + d.loc[(g, k)].slope_2) / 2) for g in SEVEN]
        say(f"- Copy {k}: within 1.5x on {sum(v <= 1.5 for v in a)} of 7, within 10% on {sum(v <= 1.1 for v in a)} (one fit over both windows: {sum(v <= 1.1 for v in b)}; "
            f"the map at the raw last strategies: {sum(v <= 1.1 for v in r)}); worst {max(a):.2f}x.")
    const = [off(0.165, (d.loc[(g, '1')].slope_1 + d.loc[(g, '1')].slope_2) / 2) for g in SEVEN]
    say(f"- A constant guess of 0.165: within 1.5x on {sum(v <= 1.5 for v in const)}, within 10% on {sum(v <= 1.1 for v in const)}.\n")
    say("**Following the slowest mode itself** (post hoc; 1,000,000 passes more, `t18-extend.csv`): decay of its amplitude over the last 500,000 passes against its eigenvalue.\n")
    table(["Game", "Mode's rate, measured", "Map", "Ratio - 1", "NashConv's slope, last two windows", "Share of the amplitude at the start", "at the end"],
          [[g, f"{x.loc[g].mode0_rate:.6f}", f"{x.loc[g].map_rate_end:.6f}", e(x.loc[g].mode0_rate / x.loc[g].map_rate_end - 1), f"{f(x.loc[g].slope_1, 4)}, {f(x.loc[g].slope_2, 4)}",
            f(x.loc[g].mode0_share_start, 2), f(x.loc[g].mode0_share_end, 2)] for g in SEVEN])
    t = get("t18-p1-trace")
    say(f"Trace against topic 03's recorded one: {t.checkpoints.min()} to {t.checkpoints.max()} checkpoints a duel, largest absolute difference {t.max_abs_difference.max():.1e}, relative {t.max_rel_difference.max():.1e}.\n")


def sums():
    s = get("t18-p1-sums")
    s = s[(s["copy"] == "1") & (s.actions_played > 1)]
    say("**S per infoset** (`t18-p1-sums.csv`; infosets that mix, copy 1): relative change from pass 100,000 to T, and over the last 200,000.\n")
    rows = []
    for g in SEVEN:
        x = s[s.game == g]
        a, b = (x["S_T"] / x["S_100k"] - 1).abs(), (x["S_T"] / x["S_T-200k"] - 1).abs()
        rows.append([g, len(x), e(a.median()), e(a.max()), e(b.median()), e(b.max())])
    table(["Game", "Infosets", "100k to T: median", "largest", "Last 200k: median", "largest"], rows)
    h = get("t18-p1-spectrum")
    h = h[h["copy"] == "1"]
    say("**The largest singular value along the run** (at the final equilibrium, with the sums of pass t):\n")
    ts = [1, 10, 100, 1000, 10_000, 100_000, 1_000_000]
    rows = []
    for g in SEVEN:
        x = h[h.game == g].set_index("t").h_max
        rows.append([g] + [f(float(x.iloc[np.argmin(np.abs(np.log(x.index.to_numpy() / t)))])) for t in ts])
    table(["Game"] + [f"{t:,}" for t in ts], rows)


def arms():
    d = get("t18-arms")
    say("## P2 and P3. Sums doubled or halved, prediction halved or off\n")
    say("Slope of NashConv over the last 300,000 of 500,000 passes after the change (decades per 100,000); factor = untouched run / arm. Curve: the linear map's factor from the same state. "
        "The slowest mode's own factor is 4.00 and 2.00 on every duel.\n")
    for start, k in (("100k", "1"), ("100k", "1.0000000001"), ("end", "1")):
        x = d[(d.start == start) & (d["copy"] == k)].set_index(["game", "arm"])
        rows, dbl, hlf = [], [], []
        for g in SEVEN:
            b, u, th, z, q = (x.loc[(g, a)] for a in ("base", "double", "theta0.5", "theta0", "half"))
            dbl.append(b.slope / u.slope)
            hlf.append(b.slope / th.slope)
            rows.append([g, f(b.slope, 4), f(u.slope, 4), f(dbl[-1], 2), f(b.rate_curve / u.rate_curve, 2), f(th.slope, 4), f(hlf[-1], 2), f(b.rate_curve / th.rate_curve, 2), f(z.slope, 4),
                         f(q.slope, 4), f(q.slope / b.slope, 2), f(q.h_max, 2), int(q.unstable_modes)])
        say(f"**From {'pass 100,000' if start == '100k' else 'the end of the P1 run'}, copy {k}**\n")
        table(["Game", "Untouched", "S x2", "Factor", "Curve's", "theta 0.5", "Factor", "Curve's", "theta 0", "S / 2", "Speed-up", "h max at S / 2", "Modes above 2/3"], rows)
        say(f"- Doubling slows by 3 to 5.5x on {sum(3 <= v <= 5.5 for v in dbl)} of 7, by 2.5x or less on {sum(v <= 2.5 for v in dbl)}; half prediction by 1.6 to 2.5x on {sum(1.6 <= v <= 2.5 for v in hlf)} of 7.\n")
    s = get("t18-arms-spectrum")
    s = s[(s.arm == "half") & (s["copy"] == "1")]
    n = d[(d.arm == "half") & (d["copy"] == "1")].set_index(["start", "game"])
    say("**After halving**: the largest singular value as the sums grow back, and NashConv.\n")
    rows = []
    for start in ("100k", "end"):
        for g in SEVEN:
            x = s[(s.start == start) & (s.game == g)].set_index("passes").h_max
            r = n.loc[(start, g)]
            rows.append([start, g, f(r.h_max)] + [f(x[p]) for p in (100, 1000, 10_000, 500_000)] + [e(r.nc_start), e(r.nc_max), e(r.nc_end)])
    table(["From", "Game", "At once", "100 passes", "1,000", "10,000", "500,000", "NashConv before", "highest after", "at the end"], rows)


def p4():
    d = get("t18-p4").copy()
    say("## P4. Topic 03's settled games\n")
    r = get("f09-restricted")
    r = r.drop_duplicates("game").set_index("game").restricted_sharpness
    t2 = get("t02-games").set_index("game").face_sharpness
    d["inv_S2"] = 1 / d.S_geomean ** 2
    d["sharpness"] = d.game.map(r)
    d["face_sharpness"] = d.game.map(t2)
    d["edge_ratio"] = (d.h_min / d.h_max) ** 2
    n = d[d["copy"] == "1"].game.nunique()
    say(f"{n} settled games. T_settle equals topic 03's on {int((d[d['copy'] == '1'].t_settle == d[d['copy'] == '1'].t_settle_recorded).sum())} of {n} (copy 1). "
        f"Map built on {int(d[d['copy'] == '1'].rate_slowest.notna().sum())}; its neutral count equals the game's on {int((d[d['copy'] == '1'].neutral_map == d[d['copy'] == '1'].neutral_game).sum())}.\n")
    ok = (d.tail_passes >= 200) & (d.tail_decades >= 1)
    a, b = halves(sorted(d.game.unique()))
    rows = []
    for k in ("1", "1.0000000001"):
        for label, keep in (("fittable", ok), ("fittable, fit R2 above 0.9", ok & (d.r2 > 0.9))):
            x = d[(d["copy"] == k) & keep]
            for part, games in (("all", None), ("half A", a), ("half B", b)):
                y = x if games is None else x[x.game.isin(games)]
                sp = [f"{y.slope.corr(y[c], method='spearman'):.3f} ({y[c].notna().sum()})" for c in ("rate_slowest", "rate_slowest_game_count", "rate_curve", "inv_S2", "sharpness", "face_sharpness")]
                rows.append([k, label, part, len(y)] + sp)
    say("Spearman with the measured rate (the number of games in brackets). The lines were 0.8 and 0.6 on both halves, for the map's slowest mode.\n")
    table(["Copy", "Games", "Part", "n", "Map, slowest mode", "with the game's count of neutral directions", "Map's curve", "1/S^2 alone", "Restricted sharpness", "Face sharpness"], rows)
    x = d[(d["copy"] == "1") & ok].copy()
    both = x[x.sharpness.notna()]
    say(f"On the {len(both)} fittable games with a restricted sharpness: map {both.slope.corr(both.rate_slowest, method='spearman'):.2f}, 1/S^2 {both.slope.corr(both.inv_S2, method='spearman'):.2f}, "
        f"sharpness {both.slope.corr(both.sharpness, method='spearman'):.2f}.")
    q = np.maximum(x.rate_slowest / x.slope, x.slope / x.rate_slowest)
    c = np.maximum(x.rate_curve / x.slope_same_passes, x.slope_same_passes / x.rate_curve)
    say(f"Sizes, copy 1, {len(x)} fittable games: the slowest mode is within 10% of the measured rate on {int((q <= 1.1).sum())}, within 1.5x on {int((q <= 1.5).sum())}, and below it by more than 1.5x on "
        f"{int((x.slope / x.rate_slowest > 1.5).sum())}. The map's curve against the run over the same passes: within 10% on {int((c <= 1.1).sum())} of {int(c.notna().sum())}, within 1.5x on {int((c <= 1.5).sum())}.\n")
    say(f"The largest singular value at the tail's end, all {n} games: {f(d[d['copy'] == '1'].h_max.min())} to {f(d[d['copy'] == '1'].h_max.max(), 4)}, median {f(d[d['copy'] == '1'].h_max.median())}; "
        f"above 2/3 on {int((d[d['copy'] == '1'].h_max > 2 / 3).sum())}, between 0.6 and 2/3 on {int(d[d['copy'] == '1'].h_max.between(0.6, 2 / 3).sum())}.")
    big = x[x.slow_h > x.h_min * (1 + 1e-9)]
    say(f"The slowest mode is the smallest singular value on {len(x) - len(big)} of the {len(x)} fittable games (rate about h_min^2) and the largest, whose real root is just above -1, on {len(big)}: "
        f"{', '.join(big.game)}. Spearman of h_min^2 alone with the measured rate: {x.slope.corr(x.h_min ** 2, method='spearman'):.2f}, of (h_min/h_max)^2: {x.slope.corr(x.edge_ratio, method='spearman'):.2f}.\n")
    table(["Game", "T_settle", "Tail, passes", "Decades", "Measured", "R2", "Map", "Curve (same passes: run)", "h max", "h min", "S", "Half"],
          [[r.game, f"{int(r.t_settle):,}", f"{int(r.tail_passes):,}", f(r.tail_decades, 1), f"{r.slope:.3g}" if np.isfinite(r.slope) else "–", f(r.r2, 2), f"{r.rate_slowest:.3g}",
            f"{r.rate_curve:.3g} ({r.slope_same_passes:.3g})" if np.isfinite(r.rate_curve) else "–", f(r.h_max), f"{r.h_min:.2g}", f"{r.S_geomean:.2g}", "A" if r.game in a else "B"]
           for r in d[(d["copy"] == "1")].sort_values("slope").itertuples()])


def edge():
    d = get("t18-edge").set_index(["game", "theta"])
    say("## P6. Where the largest singular value stops when theta changes\n")
    say("From scratch, 300,000 passes, copy 1. The threshold 2/(1+2 theta) is 0.667 at theta = 1 and 1 at 0.5.\n")
    rows = []
    for g in SEVEN:
        a, b = d.loc[(g, 1.0)], d.loc[(g, 0.5)]
        rows.append([g, f(a.h_max), f(b.h_max), f(b.h_max / a.h_max, 2), f"{a.kappa:.0f}", f"{b.kappa:.0f}", f(a.rate_slowest, 4), f(b.rate_slowest, 4), f(b.rate_slowest / a.rate_slowest, 2), e(a.nc), e(b.nc)])
    table(["Game", "h max, theta 1", "theta 0.5", "Ratio", "h max / h min, theta 1", "theta 0.5", "Map's rate, theta 1", "theta 0.5", "Ratio", "NashConv, theta 1", "theta 0.5"], rows)
    x = d.xs(0.5, level="theta").h_max
    say(f"- With theta = 0.5, h_max ends between 0.67 and 1 on {int(x.between(2 / 3, 1).sum())} of 7, below 2/3 on {int((x < 2 / 3).sum())}.\n")


def cycles():
    d = get("t18-cycles").set_index(["game", "copy", "point"])
    x = get("t18-cycles-eigen")
    say("## P5, cycles\n")
    say("The derivative frozen at the midpoint of two consecutive iterates, own terms kept. cycle: T = 17,783. late (post hoc): the last of topic 03's windows in which the recorded infoset cycles. "
        "after: min(1.2 T_settle, T_conv).\n")
    rows = []
    for (g, k, p), r in d.sort_index().iterrows():
        y = x[(x.game == g) & (x["copy"] == k) & (x.point == p) & (x.kind.isin(["own terms kept", "own terms kept, most negative"]))].sort_values("eigenvalue")
        top = y.iloc[0]
        rows.append([g, k, p, f"{int(r['T']):,}", int(r["eigenvalues_at_or_below_-1"]), ", ".join(f(v, 4) for v in y.eigenvalue), f(r.h_max, 4), r.recorded, f"{100 * top.weight_recorded:.1f}%",
                     f"{top.top1} {100 * top.top1_weight:.0f}%, {top.top2} {100 * top.top2_weight:.0f}%", f(top.cosine_with_cycle, 2), e(r.nc_T), e(r.nc_midpoint)])
    table(["Game", "Copy", "Point", "T", "At or below -1", "Values", "h max", "Recorded", "Its weight", "Heaviest", "Cosine with the cycle", "NashConv, iterate", "midpoint"], rows)
    t = get("t18-cycles-track")
    say("**The largest singular value and the end of the cycle** (post hoc, `t18-cycles-track.csv`):\n")
    marks = [0.1, 0.5, 0.9, 0.95, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.2]
    rows = []
    for (g, k), y in t.groupby(["game", "copy"]):
        z = [y.iloc[int(np.argmin(np.abs(y.T_over_settle - m)))] for m in marks]
        rows.append([g, k] + [f(v.h_max, 4) for v in z])
    table(["Game", "Copy"] + [f"{m:g} T_settle" for m in marks], rows)


def dip():
    d = get("t18-dip")
    say("## P5a, the dip on `leduc:bets=2-2`\n")
    names = [("support_changes", "Support changes in the window"), ("pairs", "Complex pairs"), ("pairs_45_75", "with a period of 45 to 75"), ("best_45_75_period", "its period"), ("best_45_75_modulus", "its modulus a pass"),
             ("best_45_75_r2_now", "**its share of the variance of 254's strategy** (read from each state)"), ("best_45_75_r2_first", "the same, run from the first state"),
             ("best_pair_r2_now", "the best pair of any period"), ("best_pair_period", "that pair's period"), ("drift_share_of_variance", "Share of the variance in a parabola through the window (the drift)"),
             ("best_45_75_flat_now", "the 45 to 75 pair's share of the rest (post hoc)"), ("best_45_75_flat_first", "the same, run from the first state (post hoc)"),
             ("second_flat_now", "the next best pair's share of the rest"), ("whole_map_first_r2", "The whole linear map from the first state: share of the variance"), ("whole_map_flat_r2", "of the rest"),
             ("linearised_share_r2", "254's strategy linear in the state"), ("real_at_or_below_-1", "Eigenvalues at or below -1"), ("varying_S_r2", "Linear pass with each pass's own sums, median theta"),
             ("varying_theta_r2", "with each pass's own theta, median sums"), ("varying_r2", "with both"), ("log_check", "Largest error of the engine's next regrets from the recorded state")]
    rows = []
    for key, label in names:
        rows.append([label] + [(f"{v:.1e}" if abs(v) > 100 or (v != 0 and abs(v) < 1e-3) else f"{v:.0f}" if float(v).is_integer() else f(v)) for v in d[key]])
    table(["", *[f"copy {r['copy']}, {r['map']} theta and S" for _, r in d.iterrows()]], rows)
    p = get("t18-dip-pairs")
    say("The pairs with a period above 40:\n")
    table(["Copy", "Map", "Period", "Modulus", "Share", "Share of the rest", "Strategy weight"],
          [[r.copy, r.map, f(r.period, 1), f(r.modulus, 4), f(r.r2_now), f(r.r2_flat_now), r.weights] for r in p[p.period > 40].rename(columns={"map": "map"}).itertuples(index=False)])
    s = get("t18-dip-sums")
    say("Sums the pace moved in the window:\n")
    table(["Copy", "Infoset", "Passes", "Product", "S first", "S last"], [[r.copy, r.infoset, r.passes, f(r.product), e(r.S_first), e(r.S_last)] for r in s.itertuples(index=False)])


def slow():
    m = get("t18-p1-modes")
    m = m[(m["copy"] == "1")]
    d = get("t18-flat")
    say("## Which mode is the slow one\n")
    say("Share of the strategy's change per infoset, slowest mode (copy 1); then its plan move against topic 02's flattest direction of the same player.\n")
    rows = []
    for g in SEVEN:
        r = m[(m.game == g) & (m.rank_from_slowest == 0)].iloc[0]
        z = d[d.game == g].sort_values("player")
        rows.append([g, int(r.infosets), f"{r.top1} {100 * r.top1_share:.0f}%", f"{100 * r.top2_share:.0f}%", int(r.for_half), f(r.effective_infosets, 1), f"{r.period:,.0f}"]
                    + (["/".join(f(v, 2) for v in z.cos_slow), "/".join(f(v, 2) for v in z.cos_others), "/".join(f"{f(a, 2)} ({b})" for a, b in zip(z.cos_best, z.best_from_slowest)),
                        "/".join(f"{a / b:.2g}" for a, b in zip(z.flat_slow, z.flat_flat)), "/".join(f"{a / b:.2g}" for a, b in zip(z.flat_others, z.flat_flat))] if len(z) == 2 else ["–"] * 5))
    table(["Game", "Infosets", "Heaviest", "Two heaviest", "Needed for half", "Effective number", "Turn, passes", "Cosine with the flattest direction, P1/P2", "Median other mode", "Best mode (places from the slowest)",
           "NashConv per unit move: slow mode / flattest", "median other mode / flattest"], rows)


def ucf():
    d = get("t18-ucf")
    s = get("t18-ucf-stretches")
    say("## UCF: what falls between restarts and what falls at them\n")
    rows = []
    for (g, k), r in d.set_index(["game", "copy"]).iterrows():
        rows.append([g, k, int(r.restarts), e(r.nc_start), e(r.nc_end), f(r.decades_within, 2), f(r.decades_at_restarts, 2), f(r.theta_mean, 2), f"{100 * r.theta_zero_share:.0f}%"])
    table(["Game", "Copy", "Restarts in 4,000 passes", "NashConv first", "last", "Decades fallen between restarts", "at restarts", "Mean theta", "Infoset-passes at theta 0"], rows)
    x = s.loc[s.groupby(["game", "copy", "from"]).amp_first.idxmax()]
    x = x.assign(change=np.log(x.amp_first / x.amp_last), at_full=x.full * x.passes, at_law=x.law * x.passes)
    say("The heaviest mode of each stretch (R/S; e-folds lost over the stretch, negative = grown):\n")
    table(["Game", "Stretches", "Median passes", "Median turns", "Lost: median (lowest, highest)", "Full prediction would lose", "The law with the run's theta", "law / full"],
          [[g, len(y), int(y.passes.median()), f(y.turns.median(), 2), f"{y.change.median():.3f} ({y.change.min():.3f}, {y.change.max():.3f})", f(y.at_full.median()), f(y.at_law.median()), f((y.law / y.full).median(), 2)]
           for g, y in x.groupby("game")])


def theory():
    d = get("t18-theory")
    say("## Theory, checked on five duels' equilibria with random sums\n")
    c = d[d.kind == "common"].groupby("theta").spectrum_distance.agg(["size", "max"])
    g = d[d.kind == "edge"].groupby("theta").smallest_real.agg(["min", "max"])
    table(["theta (one for all)", "Maps", "Largest distance, spectrum to closed form", "Smallest real eigenvalue at h max = 2/(1+2 theta)"],
          [[f"{t:g}", int(c.loc[t, "size"]), e(c.loc[t, "max"]), f"{g.loc[t, 'min']:.10f} to {g.loc[t, 'max']:.10f}"] for t in c.index])
    x = d[d.kind.str.startswith("mixed")]
    live = x.law > 1e-12
    r, m = (x.law / x.decay - 1)[live].abs(), (x.mean_theta_law / x.decay - 1)[live].abs()
    say(f"One theta per infoset: {len(x)} modes with h below 0.1. The first-order law is within {100 * r.max():.2f}% on all {int(live.sum())} that decay (median {100 * r.median():.4f}%); the mean theta in its place is off by {100 * m.median():.0f}% in the median. "
        f"The other {int((~live).sum())} have no weight on an infoset with prediction, and 1 - |l| is {x.decay[~live].abs().max():.0e} at most.\n")


def main():
    say("# Topic 18: tables\n")
    say("Built by `analysis/t18_tables.py` from `results/t18-*.csv.gz`, `f09-restricted.csv.gz` and `t02-games.csv.gz`.\n")
    for part in (p1, sums, arms, p4, edge, cycles, dip, slow, ucf, theory):
        part()
    (RESULTS / "t18-tables.md").write_text("\n".join(OUT).rstrip() + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
