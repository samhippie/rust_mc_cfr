"""Topic 07 follow-ups: tables

    python analysis/f07_tables.py

Reads results/f07-*.csv (or .csv.gz) from experiments/f07_*.py, writes results/f07-tables.md and
gzips the raw result files.

FU4  opponent coupling weighted by each infoset's share of the best-response gain at CFR's
     100-iteration average, against prediction's gain (plus / pcfr+, 1,000 iterations)
FU3  fast and slow feedback in the pair model
FU5  P8 on ten 400-pass UNDO windows per game
FU2  a lift at 2098: UCF, UC and both with MASS on leduc:ranks=9+mistake:10:0.5
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import e10  # noqa: E402  (E9's half split)

RAW = ["f07-errweight.csv", "f07-p1-runs.csv", "f07-pair.csv", "f07-pair-est.csv", "f07-p8.csv", "f07-windows.csv",
       "f07-match.csv", "f07-match-runs.csv", "f07-oldmatch.csv", "f07-undo-events.csv", "f07-undo-runs.csv",
       "f07-lift.csv", "f07-lift-cycle.csv", "f07-cluster.csv", "f07-floor.csv"]
FLOORS = {"rel2": 2e-15, "rel1": 1e-15}


def read(name):
    path = RESULTS / name
    if path.exists():
        return pd.read_csv(path)
    if Path(f"{path}.gz").exists():
        return pd.read_csv(f"{path}.gz")
    raise FileNotFoundError(name)


def mixed():
    t = read("e4-targets.csv")
    d = t.groupby("game").degenerate.first()
    return sorted(d[~d.astype(bool)].index)


def halves():
    return e10.halves(mixed())


def family(index):
    return pd.Index(index).str.split(r"[:+]", regex=True).str[0]


# ---------------------------------------------------------------- FU4


def scores(d, floor, ranges):
    """per game and rule: log10 of the lower of average and last iterate at the last step, over
    the payoff range, floored at `floor`"""
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()].copy()
    last["base"] = last.game.str.replace("+scale:1.0000000001", "", regex=False)
    rng = ranges.loc[last.base].values
    last["score"] = np.log10(np.maximum(np.minimum(last.nash_conv, last.nash_conv_last) / rng, floor))
    return last.pivot_table(index="base", columns="rule", values="score")


def pooled_within(x, y):
    """Spearman over games of the within-family percentile ranks (the +0.25 topic 07 quoted for
    all 192: families ranked separately, then pooled)"""
    m = x.notna() & y.notna()
    df = pd.DataFrame({"x": x[m], "y": y[m]})
    df["family"] = family(df.index)
    r = df.groupby("family")[["x", "y"]].rank(pct=True)
    return spearmanr(r.x, r.y)[0], int(m.sum())


def fu4(out):
    e = read("f07-errweight.csv").set_index("game")
    f = read("features.csv").set_index("game")
    ranges = f["range"]
    old = read("t07-runs.csv")
    old = old[old.steps <= 1000]
    new = read("f07-p1-runs.csv")
    sources = {"recorded (t07, plain)": old[old.rule.isin(["plus", "pcfr+"])],
               "fixed, unscaled (precise)": new[~new.game.str.contains("scale")],
               "fixed, scaled 1.0000000001 (precise)": new[new.game.str.contains("scale")]}
    A, B = halves()
    G = {"A": A, "B": B, "all 192": mixed()}
    out.append("## Follow-up 4: opponent coupling weighted by where the error is\n")
    out.append("Measures at CFR's 100-iteration average (experiments/f07_errweight.py, results/f07-errweight.csv): "
               "`O_reach` is topic 07's reach-weighted opponent coupling (recomputed; it matches "
               f"results/t07-coupling.csv's cfr100_O to {((e.O_reach - read('t07-coupling.csv').set_index('game').cfr100_O).abs() / e.O_reach).max():.0e} relative), "
               "`O_err` weights each infoset by delta_I, its share of the best-response gain (the "
               "performance-difference term; the shares sum to the profile's NashConv to "
               f"{(e.delta_check - 1).abs().max():.0e}). Outcome: prediction's gain log10 NashConv(plus) / "
               "NashConv(pcfr+) at 1,000 full-pass iterations, each run's lower of average and last iterate over "
               "the payoff range, floored. Pooled within-family rho: Spearman over the games of their percentile "
               "ranks within their family (computed within the half); this is the definition that gives topic "
               "07's +0.25 on all 192.\n")
    gains = {}
    for sname, d in sources.items():
        for fl, fv in FLOORS.items():
            p = scores(d, fv, ranges)
            gains[(sname, fl)] = p["plus"] - p["pcfr+"]
    # topic 07's own number, reproduced
    p_old = scores(sources["recorded (t07, plain)"], 1e-15, ranges)
    y_old = p_old["plus"] - p_old["pcfr+"]
    r0, n0 = pooled_within(e.O_reach, y_old)
    out.append(f"Check: O_reach, recorded runs, 1e-15 floor, all 192: pooled within-family rho {r0:+.3f} ({n0} games); "
               "topic 07 quoted +0.25.\n")
    out.append("| Outcome runs | floor | measure | pooled within-family: A | B | all 192 | plain Spearman: A | B |")
    out.append("|---|---|---|---|---|---|---|---|")
    for (sname, fl), y in gains.items():
        for meas in ("O_reach", "O_err", "S_err"):
            cells = []
            for h in ("A", "B", "all 192"):
                g = [x for x in G[h] if x in y.index]
                cells.append(f"{pooled_within(e.loc[g, meas], y.loc[g])[0]:+.2f}")
            for h in ("A", "B"):
                g = [x for x in G[h] if x in y.index]
                m = y.loc[g].notna()
                cells.append(f"{spearmanr(e.loc[g, meas][m], y.loc[g][m])[0]:+.2f}")
            out.append(f"| {sname} | {fl} | {meas} | " + " | ".join(cells) + " |")
    out.append("")
    # per family, half B, the deciding source
    y = gains[("fixed, unscaled (precise)", "rel2")]
    out.append("Per family (fixed binary, unscaled, rel2 floor), Spearman of each measure with the gain, all 192 and half B:\n")
    out.append("| Family | games (B) | O_reach: all | O_err: all | O_reach: B | O_err: B |")
    out.append("|---|---|---|---|---|---|")
    fam = family(e.index)
    for fname in sorted(set(fam)):
        gall = [x for x in e.index[fam == fname]]
        gb = [x for x in gall if x in set(B)]
        if len(gall) < 5:
            continue
        cells = [str(len(gb))]
        for gg in (gall, gb):
            for meas in ("O_reach", "O_err"):
                cells.append(f"{spearmanr(e.loc[gg, meas], y.loc[gg])[0]:+.2f}" if len(gg) >= 5 else "")
        out.append(f"| {fname} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} |")
    out.append("")
    # copy-to-copy agreement of the gain
    a = gains[("fixed, unscaled (precise)", "rel2")]
    b = gains[("fixed, scaled 1.0000000001 (precise)", "rel2")]
    c = gains[("recorded (t07, plain)", "rel2")]
    out.append(f"The gain across copies (rel2 floor): fixed unscaled against scaled, |difference| > 0.1 orders on "
               f"{int(((a - b).abs() > 0.1).sum())} of {len(a)} games (max {(a - b).abs().max():.2f}); recorded against fixed "
               f"unscaled, {int(((a - c).abs() > 0.1).sum())} (max {(a - c).abs().max():.2f}). Concentration: the median game "
               f"has half its best-response gain on {e.half_gain_infosets.median():.1f} infosets (of a median "
               f"{e.infosets_used.median():.0f} reached). O_err / O_reach: median {(e.O_err / e.O_reach).median():.2f}.\n")


# ---------------------------------------------------------------- FU3


def fu3(out):
    d = read("f07-pair.csv")
    est = read("f07-pair-est.csv")
    out.append("## Follow-up 3: fast against slow feedback in the pair model\n")
    out.append("experiments/f07_fastslow.py, results/f07-pair.csv: passes to NashConv <= 1e-12 of the range within "
               "30,000 (else the NashConv reached). `fs`: the scale theta*(g_fast, h_slow) from P2's table, held to "
               "[0, 1]; `fs4`: the same up to 4; `g0`: theta*(0, h) (no self term); gainp, theta 1 and theta 0 as "
               "topic 07's `Pair`.\n")
    p = d.set_index(["game", "rule"]).passes.unstack()
    nc = d.set_index(["game", "rule"]).final_nash_conv.unstack()
    rules = ["gainp", "theta 1", "theta 0", "fs", "fs4", "g0"]

    def cell(g, r):
        v = p.at[g, r]
        return f"{int(v):,}" if pd.notna(v) else f"> 30,000 ({nc.at[g, r]:.0e})"
    out.append("| Game | " + " | ".join(rules) + " |")
    out.append("|---|" + "---|" * len(rules))
    for g in ["rare", "skew", "rare2"]:
        out.append(f"| {g} | " + " | ".join(cell(g, r) for r in rules) + " |")
    out.append("")
    rnd = p[p.index.str.startswith("rand")]
    fill = rnd.fillna(30001)
    out.append(f"30 random 2x2 zero-sum games with an interior equilibrium (seeded; gainp stalls on "
               f"{int(rnd.gainp.isna().sum())}): passes over gainp's (a stall counted as 30,001).\n")
    out.append("| Rule | stalls | geo. mean over gainp | median | more than 1.5x gainp's passes |")
    out.append("|---|---|---|---|---|")
    for r in ["theta 1", "fs", "fs4", "g0"]:
        q = fill[r] / fill["gainp"]
        out.append(f"| {r} | {int(rnd[r].isna().sum())} | {np.exp(np.log(q).mean()):.3g} | {q.median():.3g} | {int((q > 1.5).sum())} of {len(q)} |")
    out.append("")
    # what the rule reads: g_fast, h_slow, and the theory g_fast ~ h_I h_J (1 + theta_J)
    out.append("What `fs` reads (passes 101-400 and every 50th after, median per player): g = k_fast / S, h = c_slow / S, "
               "the scale, and g / (h_I h_J (1 + theta_J)), J's latest h and scale.\n")
    out.append("| Game | player | g | h | scale | g / (h_I h_J (1 + theta_J)) |")
    out.append("|---|---|---|---|---|---|")
    for g in ["rare", "skew", "rare2"]:
        x = est[(est.game == g) & (est.rule == "fs")].sort_values("pass")
        x = x.assign(hJ=np.nan, thJ=np.nan)
        lastJ = {0: (np.nan, np.nan), 1: (np.nan, np.nan)}
        hJ, thJ = [], []
        for _, r in x.iterrows():
            o = 1 - int(r.player)
            hJ.append(lastJ[o][0])
            thJ.append(lastJ[o][1])
            lastJ[int(r.player)] = (r.h, r.scale)
        x["hJ"], x["thJ"] = hJ, thJ
        x = x[x["pass"] > 100]
        for pl in (0, 1):
            y = x[x.player == pl]
            theory = y.g / (y.h * y.hJ * (1 + y.thJ))
            out.append(f"| {g} | P{pl + 1} | {y.g.median():.3g} | {y.h.median():.3g} | {y.scale.median():.3g} | {theory.median():.3g} |")
    out.append("")


# ---------------------------------------------------------------- FU5


def p8_parts(x):
    """first-shrink runs and baseline passes (passes without a shrink at infosets that have a
    first shrink in the same window: t07's p8 summary, the infoset set taken per window), with
    rises of 0 left out of the logs"""
    ok = x.opp_rise.notna() & x.own_rise.notna() & (x.own_rise > 0) & (x.opp_rise > 0)
    ev = x[(x.event == "first shrink") & ok]
    keys = set(zip(x[x.event != "none"].window, x[x.event != "none"].infoset))
    b = x[(x.event == "none") & ok & pd.Series([k in keys for k in zip(x.window, x.infoset)], index=x.index)]
    return ev, b


def p8_summary(x):
    ev, b = p8_parts(x)
    if ev.empty or b.empty:
        return None
    lr = np.log(ev.opp_rise / ev.own_rise)
    lb = np.log(b.opp_rise / b.own_rise)
    return {"runs": f"{len(ev)} of {int((x.event == 'first shrink').sum())}", "opp_gt_own": int((ev.opp_rise > ev.own_rise).sum()), "own": float(np.exp(np.log(ev.own_rise).mean())),
            "opp": float(np.exp(np.log(ev.opp_rise).mean())), "ratio": float(np.exp(lr.mean())), "base_n": len(b),
            "base_share": float((b.opp_rise > b.own_rise).mean()), "base": float(np.exp(lb.mean())), "R": float(np.exp(lr.mean() - lb.mean()))}


def p8_band(x, draws=20000, seed=7):
    """5-95% of R over windows drawn with replacement (per-window sums of the logs)"""
    ev, b = p8_parts(x)
    wins = sorted(set(x.window))
    agg = np.array([[np.log(ev[ev.window == w].opp_rise / ev[ev.window == w].own_rise).sum(), (ev.window == w).sum(),
                     np.log(b[b.window == w].opp_rise / b[b.window == w].own_rise).sum(), (b.window == w).sum()] for w in wins])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(wins), (draws, len(wins)))
    s = agg[pick].sum(axis=1)
    keep = (s[:, 1] > 0) & (s[:, 3] > 0)
    R = np.exp(s[keep, 0] / s[keep, 1] - s[keep, 2] / s[keep, 3])
    return np.percentile(R, [5, 95]) if len(R) else (np.nan, np.nan)


def fu5(out):
    w = read("f07-windows.csv")
    m = read("f07-match.csv")
    o = read("f07-oldmatch.csv")
    d = read("f07-p8.csv")
    out.append("## Follow-up 5: P8 on 400-pass windows with the fixed `lab cycle`\n")
    out.append("experiments/f07_windows.py. UNDO (E19's rule) on `leduc:bets=2-2` and `duel:seed=24`, the unscaled game and a "
               "copy scaled by 1.0000000001; 400-pass `lab cycle` windows inside stretches without a restart "
               "(results/f07-windows.csv; restarts from results/f07-undo-events.csv).\n")
    ev = read("f07-undo-events.csv")
    rs = ev[ev.kind.isin(["average", "extrapolated", "trend"])].groupby("game").step.apply(lambda v: ", ".join(f"{int(s):,}" for s in v if s <= 50000))
    out.append("UNDO's restarts to 50,000 (fixed binary): " + "; ".join(f"`{g}`: {v}" for g, v in rs.items()) + ".\n")
    # matching
    out.append("**Each window against its run** (results/f07-match.csv): the last iterate's NashConv over the range that "
               "`lab cycle` prints (4 significant digits) at the window's first and last pass, against `lab run`'s at the "
               "matching checkpoint (iterations plus the restart checks made by then), and at the checkpoints one budget "
               "unit before and after.\n")
    out.append("| Game | windows | ends matching | neighbours matching (before, after) |")
    out.append("|---|---|---|---|")
    for g, x in m.groupby("game"):
        out.append(f"| `{g}` | {x['T'].nunique()} | {int(x.run_match.sum())} of {len(x)} | {int(x.before_match.sum())}, {int(x.after_match.sum())} of {len(x)} each |")
    out.append("")
    out.append("**The old records, pass for pass** (results/f07-oldmatch.csv; first 100 passes of each):\n")
    out.append("| Window | first | second | passes | identical | first differing pass | max abs diff, sigma | regret sum |")
    out.append("|---|---|---|---|---|---|---|---|")
    for _, r in o.iterrows():
        fd = "" if pd.isna(r.first_differing_step) else f"{int(r.first_differing_step):,}"
        out.append(f"| {r.window} | {r['first']} | {r['second']} | {int(r.common_passes)} | {'yes' if r.identical else 'no'} | {fd} | {r.max_dsigma:.1e} | {r.max_dregret:.1e} |")
    out.append("")
    # P8
    out.append("**P8's measure** (results/f07-p8.csv): per first pass of a run of shrinks with 20 passes either side inside the "
               "window, the sum of |dr|^2 over the 20 passes after over the 20 before, at the shrunk infoset (own) and summed "
               "over the other player's infosets below it (opponent); baseline: the same at the same infosets' passes "
               "without a shrink. Runs: usable (both rises above 0; an infoset with no opponent infoset below it has none) of all first shrinks. R = geometric mean of opponent/own at the shrinks over the baseline's; its 5-95% band "
               "draws windows with replacement (20,000 draws).\n")
    out.append("| Game | copy | windows | runs | opponent rise > own | own rise | opponent rise | opponent / own | baseline: opponent > own | baseline opponent / own | R | R, 5-95% |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    d["tag"] = d.window.str.split("-").str[0]
    sets = [("bets", "unscaled", "long stretches"), ("bets", "-s", "long stretches"), ("d24", "unscaled", "long stretches"),
            ("d24", "-s", "long stretches"), ("d24", "unscaled", "early stretches"), ("d24", "-s", "early stretches")]
    nwin = w.groupby(["tag", "copy", "set"]).size()
    for tag, copy, wset in sets:
        x = d[(d.tag == tag) & (d["copy"] == copy) & (d["set"] == wset)]
        label = f"`{read_game(tag)}` | {'unscaled' if copy == 'unscaled' else 'scaled'}, {wset}"
        r = p8_summary(x) if len(x) else None
        n = int(nwin.get((tag, copy, wset), 0))
        if r is None:
            out.append(f"| {label} | {n} | 0 | | | | | | | | |")
            continue
        lo, hi = p8_band(x)
        out.append(f"| {label} | {n} | {r['runs']} | {r['opp_gt_own']} | {r['own']:.2f} | {r['opp']:.2f} | {r['ratio']:.2f} | "
                   f"{r['base_share']:.0%} | {r['base']:.2f} | {r['R']:.2f} | {lo:.2f}-{hi:.2f} |")
    allx = d.copy()
    r = p8_summary(allx)
    lo, hi = p8_band(allx)
    out.append(f"| all windows | | {w.shape[0]} | {r['runs']} | {r['opp_gt_own']} | {r['own']:.2f} | {r['opp']:.2f} | {r['ratio']:.2f} | "
               f"{r['base_share']:.0%} | {r['base']:.2f} | {r['R']:.2f} | {lo:.2f}-{hi:.2f} |")
    for label, wins in (("`leduc:bets=2-2`, unscaled: topic 07's three windows (1,500, 3,000, 10,000)", ["bets-1500", "bets-3000", "bets-10000"]),
                        ("`leduc:bets=2-2`, unscaled: 5,000-15,000", ["bets-5000", "bets-7500", "bets-10000", "bets-15000"]),
                        ("`leduc:bets=2-2`, unscaled: 20,000-40,000", ["bets-20000", "bets-25000", "bets-30000", "bets-40000"])):
        x = d[d.window.isin(wins)]
        r = p8_summary(x)
        lo, hi = p8_band(x)
        out.append(f"| {label} | | {len(wins)} | {r['runs']} | {r['opp_gt_own']} | {r['own']:.2f} | {r['opp']:.2f} | {r['ratio']:.2f} | "
                   f"{r['base_share']:.0%} | {r['base']:.2f} | {r['R']:.2f} | {lo:.2f}-{hi:.2f} |")
    out.append("")
    # per window, the follow-up's set
    out.append("Per window (`leduc:bets=2-2`, unscaled): runs, opponent / own at the shrinks, baseline, R.\n")
    cells = []
    for wn in sorted(d[(d.tag == "bets") & (d["copy"] == "unscaled")].window.unique(), key=lambda v: int(v.split("-")[-1])):
        r = p8_summary(d[d.window == wn])
        if r is not None:
            cells.append(f"{wn.split('-')[-1]}: {r['runs']}, {r['ratio']:.2f}, {r['base']:.2f}, {r['R']:.2f}")
    out.append("; ".join(cells) + ".\n")


def read_game(tag):
    return {"bets": "leduc:bets=2-2", "d24": "duel:seed=24"}[tag]


# ---------------------------------------------------------------- FU2

ARMS = ["ucf", "uc", "ucf+mass", "uc+mass"]
ARM_LABEL = {"ucf": "UCF", "uc": "UC (no FREE)", "ucf+mass": "UCF + MASS", "uc+mass": "UC + MASS (no FREE)"}
CRAWL = lambda x: x[(x.g_median < 1e-3) & (x.move > 0.01)]  # noqa: E731  (t07's crawl)


def arm(label):
    name = "ucf" if "pacecap:100:0.001" in label else "uc"
    return name + ("+mass" if ":mass" in label else "")


def pair_band(a, b, picks=20000, seed=11):
    """10^(a - b) over all pairs of copies (min, median, max) and the 5-95% band of 20,000 picks
    of one copy per rule"""
    pairs = (a[:, None] - b[None, :]).ravel()
    rng = np.random.default_rng(seed)
    r = a[rng.integers(0, len(a), picks)] - b[rng.integers(0, len(b), picks)]
    return [10 ** v for v in (pairs.min(), np.median(pairs), pairs.max(), np.percentile(r, 5), np.percentile(r, 95))]


def fu2(out):
    out.append("## Follow-up 2: a lift at 2098 (`leduc:ranks=9+mistake:10:0.5`)\n")
    c = read("f07-cluster.csv")
    out.append("**The cluster on the fixed binary** (results/f07-cluster.csv): UNDO's 50-pass `lab cycle` windows at 1,000 and "
               "4,000 on the game and two copies scaled by 1 +- 1e-10, run through topic 07's partner attribution "
               "(experiments/t07_coupling.py `record_analysis`). Crawl infosets: median g below 1e-3 and mean movement above "
               "0.01 a pass. The unscaled 1,000 window equals E19's record on all 50 passes (results/f07-cluster-e19.txt).\n")
    out.append("| Window | moving infosets | crawl (player 1, player 2) | player-2 crawlers led by 2098 | 2098: movement | 2098: median g | 2098's partner (R^2) |")
    out.append("|---|---|---|---|---|---|---|")
    for rec, x in c.groupby("record", sort=False):
        cr = CRAWL(x)
        p2 = cr[cr.player == 1]
        i = x[x.infoset == 2098]
        cell = "not moving" if i.empty else f"{i.move.iloc[0]:.4f} | {i.g_median.iloc[0]:.2f} | {int(i.partner.iloc[0])} ({i.partner_r2.iloc[0]:.2f})"
        out.append(f"| {rec} | {len(x)} | {len(cr)} ({(cr.player == 0).sum()}, {len(p2)}) | {(p2.partner == 2098).sum()} of {len(p2)} | {cell} |")
    out.append("")
    f = read("f07-floor.csv")
    out.append("**Topic 10's floor at 2098** (results/f07-floor.csv): its median reading g = k/S over the window against what "
               "the per-pass fit reads on an infoset moved only by an outside push with the same lag-1 and lag-2 "
               "autocorrelations (topic 10's `push_reading`; the push is 2098's instant regret centred over actions, which "
               "its own strategy does not enter), at its median scale.\n")
    out.append("| Window | median g | median scale | push lag-1, lag-2 | floor reading | g / floor | movement a pass |")
    out.append("|---|---|---|---|---|---|---|")
    for _, r in f.iterrows():
        out.append(f"| {r.record} | {r.g_median:.2f} | {r.scale_median:.2f} | {r.c1:+.3f}, {r.c2:+.3f} | {r.floor_formula:.2f} | {r.g_median / r.floor_formula:.2f} | {r.move:.4f} |")
    out.append("")
    d = read("f07-lift.csv")
    d["arm"] = d.rule.map(arm)
    rng = float(d.range.iloc[0])
    out.append(f"**Scores** (results/f07-lift.csv): 50,000 iterations, five rounding copies per rule (examples/audit_shift.rs "
               f"`chaos`: payoffs shifted by 0, 1e-13, 0.0371, -0.2917 and 0.618 x the range; plain scoring, as audit_shift "
               f"records it). Score: log10 of min(average, last iterate) NashConv; floors 2e-15 x range "
               f"({np.log10(2e-15 * rng):.2f}) and 1e-15 x range ({np.log10(1e-15 * rng):.2f}).\n")
    for fl, lo in (("2e-15 x range", 2e-15 * rng), ("1e-15 x range", 1e-15 * rng)):
        out.append(f"Floor {fl}:\n")
        out.append("| Rule | shift 0 | 1e-13 | 0.0371 | -0.2917 | 0.618 | median | rule / UCF: all copy pairs (min, median, max) | 5-95% band |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        S = {}
        for a in ARMS:
            x = d[d.arm == a].sort_values("shift")
            v = np.log10(np.maximum(np.minimum(x.nash_conv, x.nash_conv_last), lo)).values
            S[a] = v
        for a in ARMS:
            v = S[a]
            if a == "ucf":
                tail = "| |"
            else:
                mn, md, mx, b5, b95 = pair_band(v, S["ucf"])
                tail = f"{mn:.3g}, {md:.3g}, {mx:.3g} | {b5:.3g}-{b95:.3g} |"
            out.append(f"| {ARM_LABEL[a]} | " + " | ".join(f"{z:.2f}" for z in v) + f" | {np.median(v):.2f} | " + tail)
        out.append("")
    t14 = read("rep-t14.csv")
    t14 = t14[t14.game == "leduc:ranks=9+mistake:10:0.5"]
    u = d[d.arm == "ucf"].sort_values("shift")
    old = t14[t14.rule == "ucf"].sort_values("shift")
    same = np.allclose(u.nash_conv.values, old.nash_conv.values, rtol=0, atol=0) and np.allclose(u.nash_conv_last.values, old.nash_conv_last.values, rtol=0, atol=0)
    out.append(f"UCF's five copies {'equal' if same else 'differ from'} results/rep-t14.csv's (the lab's rounding re-check) "
               f"{'bit for bit' if same else ''}.\n")
    try:
        m = read("f07-lift-cycle.csv")
    except FileNotFoundError:
        return
    out.append("**What the lift does** (results/f07-lift-cycle.csv): 50-pass `lab cycle` windows of each rule at 1,000, 2,000, "
               "4,000 and 7,000 on the unscaled game. Jumps: passes where an infoset's positive regret sum grew by more than "
               "its positive instant regrets could add (a MASS lift; a pace undo or a restart does it too, which the rules "
               "without MASS show). The crawl set is the unscaled UNDO windows' crawl infosets.\n")
    out.append("| Rule | T | NashConv / range at T | 2098: median g | median scale | movement | jumps | all jumps (infosets) | crawl: median g | above 1e-3 | still crawling |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in m.iterrows():
        out.append(f"| {ARM_LABEL[r.rule]} | {int(r['T']):,} | {r.nc_T:.2e} | {r.i2098_g_median:.2f} | {r.i2098_scale_median:.2f} | "
                   f"{r.i2098_move:.4f} | {int(r.i2098_jumps)} | {int(r.jumps_all)} ({int(r.infosets_jumping)}) | {r.crawl_g_median:.2g} | "
                   f"{int(r['crawl_above_1e-3'])} of {int(r.crawl_n)} | {int(r.crawl_crawling)} |")
    out.append("")


def main():
    out = ["# Topic 07 follow-ups\n", "Written by analysis/f07_tables.py from results/f07-*.csv (experiments/f07_*.py).\n"]
    for part in (fu4, fu3, fu5, fu2):
        try:
            part(out)
        except FileNotFoundError as exc:
            out.append(f"({part.__name__}: missing {exc})\n")
    (RESULTS / "f07-tables.md").write_text("\n".join(out), encoding="utf-8")
    for name in RAW:
        raw = RESULTS / name
        if raw.exists():
            packed = RESULTS / f"{name}.gz"
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "f07-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
