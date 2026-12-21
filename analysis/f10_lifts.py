"""Topic 10 follow-up 2: is E18's "g about 2 at theta = 0" on signal:seed=9 the fit's floor?

    python analysis/f10_lifts.py extract   from the raw windows on F: (experiments/f10_cycle.py e18 pmu)
                                           -> results/f10-e18-repro.csv, f10-e18-infosets.csv,
                                              f10-pmu-lifts.csv, f10-pmu-infosets.csv
    python analysis/f10_lifts.py           the tables from those files (.csv.gz) -> results/f10-lifts.md

E18's evidence was `lab cycle` windows of signal:seed=9 at 20,000 + 100 under gainp and UNDO
(cycle-pace, on F:/claude-hdd-scratch/rust_mc_cfr-lab/e18/). E18 logged no lift events: its lifts
(PMU's `mass`) were counted, not recorded. So:
  1. the e18 window is recorded again with the current binary and compared with E18's file row by
     row (sigma, instant, regret);
  2. on it, the moving infosets with theta = 0 (the ones E18 described): the running clipped k over
     S (g_run; E18: about 2), the unclipped pooled fit over S (white-push floor at theta 0: 1; any
     period-two motion, the infoset's own cycle or a neighbour's: 2), and the floor with each
     infoset's own lag autocorrelations (analysis/f10_common.py);
  3. new PMU windows (pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo + T) at 2,000, 10,000 and 20,000
     (+ 100), unscaled and x1.0000000001. A lift at pass t is a pass where the infoset's positive
     regret sum rose above what the pass could add, S_t > S_pre(t) (1 + 1e-9) with S_pre(t) the sum of
     max(R(t-1) + r(t), 0) over its actions, and its k / S_t equals 2C = 1.2 (PMU lifts to exactly
     that). L = S_t / S_pre(t); the reading before the lift is k_t / S_pre(t) = 1.2 L. At every pass the
     "pre-lift reading" is k_t / S_pre(t), the g the rule compared with 1.2.
     Per lift with 20 passes on both sides inside the window (follow-up 2's test): before = median
     pre-lift reading over the 20 passes before, after = the same over the 20 after; "returns" when
     after / before is within 20% of 1. A self-caused k does not change with S, so after / before
     would be about 1 / L (times what else moved). Most PMU lifts are small (L near 1.03), where the
     two outcomes cannot be told apart, so the share is also given for lifts with L >= 1.5.
     Per lifted infoset and window: the lifts' product, and the slope of log k on log S over the
     window's passes (1: k grows with S, as on a push the infoset doesn't cause; 0: k is the
     infoset's own response); with its pooled fit and floors as in 2.
Prediction (follow-up 2): k / S returns to within 20% of its value before the lift in at least 70%
of lifts, and the pooled fit over S is near 1. Against: k / S falls by about the lift factor in most
lifts (a genuine marginal cycle).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("f10_common", HERE / "f10_common.py")
c = importlib.util.module_from_spec(_s)
_s.loader.exec_module(c)

T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
GAINP = f"pdcfr+/gainp:10:0.6{T}"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
PMU = f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo{T}"
E18 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/e18/cycle-pace.csv.gz")
WINDOWS = [(cp, s) for cp in ("", "-s") for s in (2000, 10000, 20000)]


def extract_e18():
    old = pd.read_csv(E18)
    old = old[old.game == "signal:seed=9"]
    a, i = c.load_window("e18-sig9-20000")
    rows = []
    for rule, key in ((GAINP, "gainp"), (UNDO, "UNDO")):
        x = old[old.rule == rule].set_index(["step", "infoset", "action"]).sort_index()
        y = a[a.rule == rule].set_index(["step", "infoset", "action"]).sort_index()
        common = x.index.intersection(y.index)
        d = (x.loc[common, ["sigma", "instant", "regret"]] - y.loc[common, ["sigma", "instant", "regret"]]).abs().to_numpy().max()
        rows.append(dict(rule=key, rows_e18=len(x), rows_new=len(y), rows_common=len(common), max_abs_diff=float(d)))
    pd.DataFrame(rows).to_csv(c.RESULTS / "f10-e18-repro.csv", index=False)
    d = c.per_infoset(a, i)
    d["rule"] = d.rule.map({GAINP: "gainp", UNDO: "UNDO"})
    d.to_csv(c.RESULTS / "f10-e18-infosets.csv", index=False)
    for n in ("f10-e18-repro.csv", "f10-e18-infosets.csv"):
        c.gz(n)


def lift_table(a, i):
    """per (infoset, step): S, S_pre, k, the lift flag and L"""
    a = a.sort_values(["infoset", "action", "step"]).copy()
    a["prev"] = a.groupby(["infoset", "action"]).regret.shift()
    a["pre"] = (a.prev + a.instant).clip(lower=0)
    a["p"] = a.regret.clip(lower=0)
    t = a.groupby(["infoset", "step"])[["p", "pre"]].sum(min_count=1)
    first = a.step.min()
    t = t[t.index.get_level_values(1) > first].copy()
    ii = i.set_index(["infoset", "step"])
    t["k"] = ii.k
    t["scale"] = ii.scale
    t["player"] = ii.player
    t["g"] = t.k / t.p
    t["L"] = t.p / t.pre
    t["lift"] = ((t.g - 1.2).abs() < 1e-9) & (t.L > 1 + 1e-9)
    t["read"] = t.k / t.pre
    return t


def extract_pmu():
    lifts, infos = [], []
    for cp, s in WINDOWS:
        stem = f"pmu-sig9{cp}-{s}"
        copy = "unscaled" if cp == "" else "x1.0000000001"
        a, i = c.load_window(stem, PMU)
        t = lift_table(a, i)
        per = c.per_infoset(a, i).set_index("infoset")
        for I, x in t.groupby(level=0):
            x = x.droplevel(0)
            steps = x.index.to_numpy()
            read = x.read.to_numpy()
            lifted = x.index[x.lift.to_numpy()]
            if len(lifted) == 0:
                continue
            for st in lifted:
                j = int(np.searchsorted(steps, st))
                if j < 20 or j + 20 >= len(steps):
                    ok = False
                    before = after = np.nan
                else:
                    ok = True
                    before = float(np.median(read[j - 20:j]))
                    after = float(np.median(read[j + 1:j + 21]))
                lifts.append(dict(copy=copy, window=s, infoset=int(I), step=int(st), L=float(x.L.loc[st]), g_pre=float(x.read.loc[st]),
                                  inside=ok, before=before, after=after))
            good = (x.k > 0) & (x.p > 0)
            slope = np.polyfit(np.log(x.p[good]), np.log(x.k[good]), 1)[0] if good.sum() >= 10 and np.log(x.p[good]).std() > 1e-6 else np.nan
            r = per.loc[I] if I in per.index else None
            infos.append(dict(copy=copy, window=s, infoset=int(I), player=int(x.player.iloc[0]) + 1, lifts=int(x.lift.sum()),
                              lift_product=float(x.L[x.lift].prod()), S_range=float(x.p.max() / x.p[x.p > 0].min()),
                              slope_logk_logS=float(slope), theta=float(x.scale.median()),
                              g_run=float(r.g_run) if r is not None else np.nan,
                              pooled_over_S=float(r.pooled_over_S) if r is not None else np.nan,
                              push=float(r.push) if r is not None else np.nan, c1=float(r.c1) if r is not None else np.nan,
                              moving_passes=int(r.passes) if r is not None else 0))
        print(f"  {stem}: {sum(1 for q in lifts if q['window'] == s and q['copy'] == copy)} lifts", flush=True)
    pd.DataFrame(lifts).to_csv(c.RESULTS / "f10-pmu-lifts.csv", index=False)
    pd.DataFrame(infos).to_csv(c.RESULTS / "f10-pmu-infosets.csv", index=False)
    for n in ("f10-pmu-lifts.csv", "f10-pmu-infosets.csv"):
        c.gz(n)


def tables():
    rep = pd.read_csv(c.source("f10-e18-repro.csv"))
    e = pd.read_csv(c.source("f10-e18-infosets.csv"))
    L = pd.read_csv(c.source("f10-pmu-lifts.csv"))
    P = pd.read_csv(c.source("f10-pmu-infosets.csv"))
    out = ["# Topic 10 follow-up 2: E18's g about 2 at theta 0 on signal:seed=9", "",
           "Written by `analysis/f10_lifts.py` (definitions in its docstring) from `results/f10-e18-repro.csv.gz`, `f10-e18-infosets.csv.gz`, "
           "`f10-pmu-lifts.csv.gz` and `f10-pmu-infosets.csv.gz`.", "",
           "## E18's window reproduced", "", "| rule | rows (E18) | rows (now) | in common | largest difference |", "|---|---|---|---|---|"]
    for _, r in rep.iterrows():
        out.append(f"| {r.rule} | {r.rows_e18} | {r.rows_new} | {r.rows_common} | {r.max_abs_diff:g} |")
    out += ["", "## E18's moving infosets (20,000 + 100)", "",
            "| rule | theta | infosets | g_run (running clipped k / S), median (IQR) | pooled fit / S, median (IQR) | push floor, median | "
            "c1, median | pooled within 25% of 1 | pooled within 25% of 2 |", "|---|---|---|---|---|---|---|---|---|"]
    for rule in ("gainp", "UNDO"):
        for lbl, sel in (("0", lambda x: x.theta < 1e-9), ("above 0", lambda x: x.theta >= 1e-9)):
            x = e[(e.rule == rule) & sel(e)]
            if len(x) == 0:
                continue
            q = lambda v: f"{np.median(v):.3g} ({np.quantile(v, 0.25):.3g} to {np.quantile(v, 0.75):.3g})"  # noqa: E731
            out.append(f"| {rule} | {lbl} | {len(x)} | {q(x.g_run)} | {q(x.pooled_over_S)} | {np.nanmedian(x.push):.3g} | {np.nanmedian(x.c1):.2f} | "
                       f"{(np.abs(x.pooled_over_S - 1) <= 0.25).mean():.0%} | {(np.abs(x.pooled_over_S - 2) <= 0.5).mean():.0%} |")
    out += ["", "Topic 10's model (`results/t10-noise.csv`, white push, theta 0): running clipped k / S 1.93 to 2.02, pooled 1.00 to 1.14.", ""]
    out += ["## PMU's lifts (new windows, 100 passes each)", "",
            "| copy | window | lifts | lifted infosets | lifts per lifted infoset, median (max) | L, median (90th pct) | lifts with L >= 1.5 |",
            "|---|---|---|---|---|---|---|"]
    for (cp, w), x in L.groupby(["copy", "window"], sort=False):
        per = x.groupby("infoset").size()
        out.append(f"| {cp} | {w} | {len(x)} | {per.size} | {per.median():.0f} ({per.max()}) | {x.L.median():.3f} ({x.L.quantile(0.9):.3f}) | {(x.L >= 1.5).sum()} |")
    ins = L[L.inside].copy()
    ins["ratio"] = ins.after / ins.before
    ins["returns"] = (ins.ratio - 1).abs() <= 0.2
    big = ins[ins.L >= 1.5]
    out += ["", "**Follow-up 2's test** (lifts with 20 passes on both sides in the window): after / before within 20% of 1 in "
            f"{ins.returns.mean():.0%} of {len(ins)} lifts (median after / before {ins.ratio.median():.3f}; median 1 / L {np.median(1 / ins.L):.3f}). "
            f"Lifts with L >= 1.5: {big.returns.mean() if len(big) else float('nan'):.0%} of {len(big)} return "
            f"(median after / before {big.ratio.median() if len(big) else float('nan'):.3f}, median 1 / L {np.median(1 / big.L) if len(big) else float('nan'):.3f}).", ""]
    big = big.assign(after_g=big.after / big.g_pre)
    out += [f"For the lifts with L >= 1.5, the reading after over the reading that triggered the lift (g_pre = 1.2 L): median {big.after_g.median():.3f}, "
            f"against 1 / L {np.median(1 / big.L):.3f}; the reading after itself: median {big.after.median():.3f} (IQR {big.after.quantile(0.25):.3f} to "
            f"{big.after.quantile(0.75):.3f}); the reading before: median {big.before.median():.3f}, zero in {(big.before == 0).mean():.0%} "
            "(the infoset's k was 0 over most of the 20 passes before: it had not moved).", ""]
    out += ["| copy | window | lifts tested | returns | median after / before | median 1 / L | L >= 1.5: tested, return |", "|---|---|---|---|---|---|---|"]
    for (cp, w), x in ins.groupby(["copy", "window"], sort=False):
        b = x[x.L >= 1.5]
        out.append(f"| {cp} | {w} | {len(x)} | {x.returns.mean():.0%} | {x.ratio.median():.3f} | {np.median(1 / x.L):.3f} | {len(b)}, "
                   f"{b.returns.mean() if len(b) else float('nan'):.0%} |")
    out += ["", "## Per lifted infoset: does k grow with S?", "",
            "Slope of log k on log S over each window's 100 passes, for infosets lifted at least 3 times with S spanning at least 1.2x "
            "(1: k proportional to S, the floor; 0: k independent of S). theta = 0: the median scale below 1e-9. Moving: the strategy "
            "moved more than 1e-9 on 10 or more passes.", "",
            "| copy | window | infosets | of them moving | slope, median (IQR) | slope above 0.5 | pooled fit / S, median (moving) | push floor, median (moving) | theta = 0 |",
            "|---|---|---|---|---|---|---|---|---|"]
    sel = P[(P.lifts >= 3) & (P.S_range >= 1.2)]
    for (cp, w), x in sel.groupby(["copy", "window"], sort=False):
        s = x.slope_logk_logS.dropna()
        mv = x[x.moving_passes >= 10]
        out.append(f"| {cp} | {w} | {len(x)} | {len(mv)} | {s.median():.2f} ({s.quantile(0.25):.2f} to {s.quantile(0.75):.2f}) | {(s > 0.5).mean():.0%} | "
                   f"{mv.pooled_over_S.median() if len(mv) else float('nan'):.3g} | {mv.push.median() if len(mv) else float('nan'):.3g} | {(x.theta < 1e-9).mean():.0%} |")
    s = sel.slope_logk_logS.dropna()
    mv = sel[sel.moving_passes >= 10]
    out += ["", f"Moving ones only: {len(mv)} infoset-windows, slope median {mv.slope_logk_logS.median():.2f}, above 0.5 in {(mv.slope_logk_logS > 0.5).mean():.0%}.", ""]
    out += ["", f"All windows: {len(sel)} infoset-windows, slope median {s.median():.2f}, above 0.5 in {(s > 0.5).mean():.0%}; pooled fit / S median "
            f"{np.nanmedian(sel.pooled_over_S):.3g} (all lifted infoset-windows: {np.nanmedian(P.pooled_over_S):.3g}).", ""]
    (c.RESULTS / "f10-lifts.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract_e18()
        extract_pmu()
    else:
        tables()
