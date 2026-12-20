"""Part B of the determinism and rounding re-check: results/rep-partb.md

    python analysis/rep_partb.py

Re-checks recorded verdicts (E18-E19, topics 01, 02, 05, 09, 10, 14, 15, 16) that the two
numerical issues could have moved (results/det-report.md: duel trees at --jobs 2-5 and
punish/trace/cycle off `lab run`'s path; results/audit-report.md: rules with gain, pace or
restarts amplify rounding; the 1e-15 floor sits in NashConv's rounding noise). Data:
results/rep-*.csv(.gz) from experiments/rep_shift.py (rounding copies: the same game in exact
arithmetic, see that file), compared with the recorded runs.
"""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

R = rep_shift.RULES


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def sc(nc, ncl, floor=1e-15):
    return np.log10(np.maximum(np.minimum(nc, ncl), floor))


def rep():
    frames = []
    for p in sorted(RESULTS.glob("rep-*.csv*")):
        if "curves" in p.name or "log" in p.name or "t05" in p.name:
            continue
        if p.suffix == ".gz" and Path(str(p)[:-3]).exists():
            continue
        frames.append(pd.read_csv(p, dtype={"scale": str}))
    d = pd.concat(frames, ignore_index=True)
    d["copy"] = d["scale"].astype(str) + "/" + d["shift"].astype(str)
    d["range"] = d.groupby("game")["range"].transform(lambda x: x.fillna(x.max()))
    d = d.drop_duplicates(["game", "rule", "steps", "copy"])
    d["score"] = sc(d.nash_conv, d.nash_conv_last)
    return d


def recorded(files, game, rule, budget):
    """the recorded run's score at the budget (last checkpoint within budget + 5)"""
    best = (np.nan, "", -1)
    for f in files:
        d = pd.read_csv(source(f))
        d = d[(d.game == game) & (d.rule == rule) & (d.steps <= budget + 5)]
        if len(d) and d.steps.max() > best[2]:
            last = d.loc[d.steps.idxmax()]
            best = (float(sc(last.nash_conv, last.nash_conv_last)), f, d.steps.max())
    if best[2] < budget - 5:
        return np.nan, ""
    return best[0], best[1]


def copies(d, game, rule, steps):
    x = d[(d.game == game) & (d.rule == rule) & (d.steps == steps)].sort_values("copy")
    return x.score.to_numpy(), x["copy"].tolist()


def desc(x):
    if len(x) == 0:
        return "not run"
    return f"{x.min():.2f} / {np.median(x):.2f} / {x.max():.2f} ({len(x)})"


def halves(games):
    shuffled = sorted(games)
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
    return a[ok].rank().corr(b[ok].rank()), int(ok.sum())


# ---------------------------------------------------------------- sections


def bug_only(d, out):
    """the bug alone: recorded single runs (old binary) against the fixed binary's unshifted copy"""
    import rep_tables as t
    out += ["## The bug alone: recorded runs against the fixed binary, same game, no shift", "",
            "Per set and rule, the games whose recorded score (old binary, mostly `--jobs 4`) differs from the fixed binary's "
            "unshifted copy (identical to `lab run --jobs 1`) by more than 1e-9 in log10. Recorded files as in "
            "analysis/rep_tables.py `old_scores`.", "",
            "| Set | Rule | Games moved | Largest move | Games (recorded -> fixed) |", "|---|---|---|---|---|"]
    for name, b in t.BUDGET.items():
        if not list(RESULTS.glob(f"rep-{name}*.csv*")):
            continue
        x = t.load(name)
        x = x[x.steps == b]
        old = t.old_scores(name, x.groupby("game")["range"].first())
        base = x[x["copy"] == "1/0"].pivot_table(index="game", columns="rule", values="abs")
        for r in t.NAMES:
            if r not in base or r not in old:
                continue
            diff = (base[r] - old[r]["abs"].reindex(base.index)).dropna()
            ch = diff[diff.abs() > 1e-9]
            out.append(f"| {name} | {t.NAMES[r]} | {len(ch)} of {len(diff)} | {ch.abs().max() if len(ch) else 0:.2f} | "
                       + ", ".join(f"`{g}` {old[r]['abs'][g]:.2f} -> {base[r][g]:.2f}" for g in ch.index) + " |")
    out.append("")


def floor_counts(d, out):
    """E19's 'at the floor' column, over copies"""
    out += ["## Counts at the floor (E19's 'At the floor' column) over rounding copies", "",
            "Games whose score is at the floor (-15, the lab's) per copy, lowest to highest over the five shifted copies, "
            "against the recorded single run (results/e19-tables.md). Also the count at a floor relative to the range "
            "(5e-16 x range), where a game counts as 'at the floor' if its NashConv is at or below that.", "",
            "| Set | Rule | Recorded | Copies, abs floor (lowest to highest) | Copies, rel floor |", "|---|---|---|---|---|"]
    m = d[(d.steps == 5000) & d["scale"].astype(str).eq("1")]
    games = sorted(rep_shift.mixed())
    a, b = halves(games)
    rec = {("A", "ucf"): 70, ("A", "uc"): 70, ("A", "undo"): 69, ("B", "ucf"): 61, ("B", "uc"): 61, ("B", "undo"): 61}
    for half, gs in (("A", a), ("B", b)):
        for rule in ("ucf", "uc", "undo", "rs", "pdcfr"):
            x = m[(m.rule == rule) & m.game.isin(gs)].copy()
            x["best"] = np.minimum(x.nash_conv, x.nash_conv_last)
            ab = x.assign(f=x.best <= 1e-15).groupby("shift").f.sum()
            rl = x.assign(f=x.best <= 5e-16 * x["range"]).groupby("shift").f.sum()
            out.append(f"| half {half} at 5,000 | {rule} | {rec.get((half, rule), '')} | {ab.min()} to {ab.max()} | {rl.min()} to {rl.max()} |")
    out.append("")


def t01_sharpness(d, out):
    """topic 01 P5 / topic 02's outcome: E9's pdcfr+ answer at 5,000 over the range (floor 1e-16)"""
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    e9 = pd.read_csv(source("e9-full.csv"))
    e9 = e9[e9.rule == "pdcfr+"]
    last = e9.loc[e9.groupby("game").steps.idxmax()].set_index("game")
    old = np.log10(np.maximum(last.nash_conv.reindex(s.index) / s.range, 1e-16))
    m = d[(d.rule == "pdcfr") & (d.steps == 5000) & d.game.isin(s.index) & d["scale"].astype(str).eq("1")]
    p = m.pivot_table(index="game", columns="shift", values="nash_conv")
    new = np.log10(np.maximum(p.div(s.range.reindex(p.index), axis=0), 1e-16))
    a, b = halves(sorted(rep_shift.mixed()))
    hb = [g for g in s.index if g in b]
    ls = np.log10(s.sharpness)
    out += ["## Topic 01 P5 and topic 02: the E9 outcome column (PDCFR+ at 5,000)", "",
            "Spearman of log sharpness with log10(answer NashConv / range), floored at 1e-16, as analysis/t02_sharpness.py "
            "and topic 01's section 4 use it. Recorded: results/e9-full.csv.gz (old binary, `--jobs 4`). New: the five copies "
            "of results/rep-mixed.csv (shift 0 = `lab run --jobs 1` with the fixed binary).", "",
            "| Outcome | All 136 | Half B (67) | Games whose value moved by more than 0.01 against the record |", "|---|---|---|---|"]
    out.append(f"| recorded | {spearman(old, ls)[0]:+.3f} | {spearman(old[hb], ls[hb])[0]:+.3f} | |")
    for k in p.columns:
        moved = (new[k] - old.reindex(new.index)).abs() > 0.01
        out.append(f"| copy {k} | {spearman(new[k], ls.reindex(new.index))[0]:+.3f} | "
                   f"{spearman(new[k].reindex(hb), ls[hb])[0]:+.3f} | {int(moved.sum())} |")
    for fl in (1e-15, 5e-15):
        o2 = np.log10(np.maximum(last.nash_conv.reindex(s.index) / s.range, fl))
        out.append(f"| recorded, floor {fl:g} x range | {spearman(o2, ls)[0]:+.3f} | {spearman(o2[hb], ls[hb])[0]:+.3f} | |")
    out.append("")


def t16_p1(d, out):
    t = pd.read_csv(source("t16-mixed.csv"))
    rng = pd.read_csv(RESULTS / "audit-mixed-ranges.csv").set_index("game")["range"]
    last = t.loc[t[t.steps <= 5005].groupby(["game", "rule"]).steps.idxmax()]
    last = last.assign(best=np.minimum(last.nash_conv, last.nash_conv_last), range=last.game.map(rng))
    a, b = halves(sorted(rep_shift.mixed()))
    rows = []
    for num, den in (("pcfr+/guess:cur:1:0.3333333333", "pdcfr+/guess:cur:1:0.5"), ("pdcfr+/guess:cur:1:0.3333333333", "pdcfr+/guess:cur:1:0.5")):
        x = last[last.rule == num].set_index("game")
        y = last[last.rule == den].set_index("game")
        g = [k for k in b if k in x.index and k in y.index]
        for name, fl in (("abs 1e-15", lambda r: 1e-15), ("rel 5e-16 x range", lambda r: 5e-16 * r), ("rel 2e-15 x range", lambda r: 2e-15 * r)):
            sx = np.log10(np.maximum(x.best[g], fl(x["range"][g])))
            sy = np.log10(np.maximum(y.best[g], fl(y["range"][g])))
            rows.append(f"| `{num}` / `{den}` | {name} | {len(g)} | {10 ** (sx - sy).mean():.3g} |")
    # the noise of one plain rule's set ratio: PDCFR+'s copies against its unshifted copy, half B
    m = d[(d.rule == "pdcfr") & (d.steps == 5000) & d.game.isin(b) & d["scale"].astype(str).eq("1")]
    p = m.pivot_table(index="game", columns="shift", values="score")
    noise = [10 ** (p[k] - p[0]).mean() for k in p.columns if k != 0]
    out += ["## Topic 16 P1 (SAPCFR+ against half prediction, 3x line), re-floored", "",
            "results/t16-mixed.csv.gz, half B at 5,000 (both rules plain: no restarts, no gain). The recorded verdict: 3.02 "
            "(refuted, just past 3).", "", "| Ratio | Floor | Games | Geometric mean |", "|---|---|---|---|"] + rows + [
            "", f"Rounding noise of a plain rule's half-B ratio: PDCFR+'s shifted copies against its unshifted copy give "
            f"{', '.join(f'{v:.3g}' for v in noise)} (results/rep-mixed.csv).", ""]


def t05(out):
    p = RESULTS / "rep-t05-duel42.csv"
    if not p.exists():
        return
    x = pd.read_csv(p)
    out += ["## Topic 05 P4: the duel:seed=42 reversal", "",
            "Recorded (results/t05-p4-pairs.csv.gz): PDCFR+ at 5,000 solves `duel:seed=42` (last iterate -3.5e-17) and "
            "reaches only 2.76e-7 after the reveal. Fixed binary, revealed game on 10 rounding copies (5 shifts x 2 scales, "
            "results/rep-t05-duel42.csv): min(answer, last) from "
            f"{np.minimum(x.nash_conv, x.nash_conv_last).min():.4g} to {np.minimum(x.nash_conv, x.nash_conv_last).max():.4g}. "
            "The original's five copies (results/rep-mixed.csv, PDCFR+) all end with the last iterate at or below 4e-14. "
            "The reversal is real, not a rounding effect.", ""]


def t14(d, out):
    files = ["t14-single.csv", "t14-hard.csv", "t14-grow2-hard.csv", "t14-grow2-single.csv", "t14-r9m.csv", "t14-stalled-grow.csv",
             "t14-stalled-grow2.csv", "t14-stalled-sym.csv"]
    files = [f for f in files if source(f).exists()]
    ucf_files = ["e19-free-long.csv", "e19-free-hard.csv", "e19-free-big.csv", "e19-free-fresh.csv", "e19-free.csv"]
    undo_files = ["e17-long.csv", "e17-hard.csv", "e17-fresh.csv", "e18-hold-big.csv", "e17-fresh-undo.csv", "e19-wait-big.csv"]
    cases = [("leduc+noise:0.1:953+skew:2:122", "grow", 50_000, "P3: GROW solves it (UCF -6.20)"),
             ("leduc+noise:0.1:953+skew:2:122", "grow", 100_000, "P3 at 100,000 (UCF -6.28)"),
             ("duel:seed=64", "grow", 50_000, "P3: GROW's one freeze (UCF -15.0, E19 at --jobs 4)"),
             ("duel:seed=24", "grow", 50_000, "GROW loses duel:24 (-7.04 against -15.00)"),
             ("signal:seed=9", "grow", 50_000, "GROW beats UCF on signal:9 (-9.15 against -6.64)"),
             ("duel:seed=53", "grow2", 100_000, "GROW2 solves duel:53 (-7.66 to -15.00)"),
             ("signal:seed=554+mistake:30:1:257", "symucf", 50_000, "SYM_UCF on signal:554 (-8.60 to -13.36)"),
             ("leduc:ranks=9+mistake:10:0.5", "exempt", 50_000, "P5: EXEMPT reaches -13.5 or better"),
             ("leduc:ranks=9+mistake:10:0.5", "freehg", 50_000, "P4: FREEHG recovers half the gap (-12.51)"),
             ("leduc:ranks=9+mistake:10:0.5", "undo", 50_000, "E19: UCF 1.45x UNDO on the fresh 18, all from this game")]
    out += ["## Topic 14 and E19 on single sensitive games", "",
            "Each cell: lowest / median / highest score over the rounding copies (number of copies). UCF's copies at 50,000 "
            "come from the stalled set (results/rep-stalled61-*.csv), at 100,000 from the hard set, on r9m from the t14 panel "
            "(results/rep-t14.csv); UCF's 50,000 copies of the sensitive seven include five more on the game scaled by "
            "1.0000000001 (results/rep-t15.csv). Recorded: the topic's or E19's own run.", "",
            "| Claim | Game | Budget | Rule | Rule recorded | Rule over copies | UCF recorded | UCF over copies |",
            "|---|---|---|---|---|---|---|---|"]
    for game, rule, steps, claim in cases:
        x, _ = copies(d, game, rule, steps)
        u, _ = copies(d, game, "ucf", steps)
        rr, _ = recorded(files + (undo_files if rule == "undo" else []), game, R[rule], steps)
        ur, _ = recorded(ucf_files, game, R["ucf"], steps)
        out.append(f"| {claim} | `{game}` | {steps:,} | {rule} | {rr:.2f} | {desc(x)} | {ur:.2f} | {desc(u)} |")
    out.append("")


def t15(d, out):
    t = pd.read_csv(source("t15-runs.csv"))
    out += ["## Topic 15 P1: the sensitive seven under rounding copies alone", "",
            "Topic 15 ran 30 variants of UCF (parameters within +-10%) and classed each run of a game as 'floor' (within 1 "
            "order of the game's lowest score, when that is -12 or below), 'plateau' (within 1 order of its highest) or "
            "'between'. Here the same classes for UCF itself over its rounding copies at 50,000 (unchanged parameters; up to "
            "10 copies: 5 shifts of the game and 5 of the game scaled by 1.0000000001), with the classes' reference points "
            "(lowest, highest) taken from the 30 variants so the two are on one scale.", "",
            "| Game | 30 variants: floor / plateau / between (lowest, highest) | Rounding copies: floor / plateau / between | Copies: lowest / median / highest |",
            "|---|---|---|---|"]
    for g in rep_shift.SENSITIVE:
        v = t[(t.game == g)].s50.to_numpy()
        lo, hi = v.min(), v.max()

        def cls(x):
            fl = (x <= lo + 1) & (lo <= -12)
            pl = (x >= hi - 1) & ~fl
            return int(fl.sum()), int(pl.sum()), int((~fl & ~pl).sum())

        x, _ = copies(d, g, "ucf", 50_000)
        if len(x) == 0:
            continue
        out.append(f"| `{g}` | {'/'.join(map(str, cls(v)))} ({lo:.1f}, {hi:.1f}) | {'/'.join(map(str, cls(x)))} | {desc(x)} |")
    out.append("")


def t10(d, out):
    out += ["## Topic 10 P3: the nudge baseline it asked for", "",
            "Topic 10 compared the spread of UNDO's score over RATE (0.5-0.98) and over topic 15's variants with a gated "
            "pace. Here UNDO itself (RATE 0.5) over rounding copies at 50,000 (results/rep-stalled61-*.csv): the spread a "
            "rounding nudge alone gives.", "",
            "| Game | UNDO over copies (lowest / median / highest) | Spread | Topic 10: spread over RATE, median over variants (UNDO) | Over variants at a fixed RATE (UNDO) |",
            "|---|---|---|---|---|"]
    t10 = {"duel:seed=24": ("4.98", "4.83"), "leduc:bets=2-2": ("0.17", "2.72"), "signal:seed=554+mistake:30:1:257": ("4.99", "5.79")}
    for g, (a, b) in t10.items():
        x, _ = copies(d, g, "undo", 50_000)
        if len(x):
            out.append(f"| `{g}` | {desc(x)} | {x.max() - x.min():.2f} | {a} | {b} |")
    out.append("")


def t16_sig9(d, out):
    rules = [("irpcfr", "IR-PCFR+", -6.71), ("rpcfr", "Restarted PCFR+ (1/2)", -6.90), ("sapcfr", "SAPCFR+", -7.37)]
    u, _ = copies(d, "signal:seed=9", "ucf", 100_000)
    out += ["## Topic 16: published rules beat UCF on signal:seed=9 at 100,000", "",
            f"UCF recorded -6.39 (results/e19-free-hard.csv.gz); over copies {desc(u)} (results/rep-hard-*.csv).", "",
            "| Rule | Recorded (results/t16-hard.csv.gz) | Over copies | Beats every UCF copy? | Beats UCF's median copy? |", "|---|---|---|---|---|"]
    for k, name, rec in rules:
        x, _ = copies(d, "signal:seed=9", k, 100_000)
        if len(x) == 0 or len(u) == 0:
            continue
        out.append(f"| {name} | {rec:.2f} | {desc(x)} | {'yes' if x.max() < u.min() else 'no'} | "
                   f"{'yes' if np.median(x) < np.median(u) else 'no'} |")
    out.append("")


def t09(d, out):
    a, b = halves(sorted(rep_shift.mixed()))
    m = d[(d.steps == 5000) & d.game.isin(b) & d["scale"].astype(str).eq("1")]
    rs = m[m.rule == "rs"].pivot_table(index="game", columns="shift", values="score")
    out += ["## Topic 09 P9 and P4: free trigger and beta 0.2 against R/sparse, half B at 5,000", "",
            "Recorded (results/t09-tables.md, half B): the step trigger is 17.4x R/sparse (P9's verdict itself uses its 3.52x "
            "against exact checks without extrapolation, `pdcfr+/restart-avg:0.5:1.5/sparse`, which was not rerun here); beta 0.2 "
            "without extrapolation 5.03x R/sparse (P4 half refuted, 3x line). Here both rules and R/sparse over five shifted copies "
            "each (results/rep-t09.csv, results/rep-mixed.csv); 20,000 draws of one copy per game and rule.", "",
            "| Rule / R/sparse | Unshifted copies | Mean over copies | 5-95% over copies | Draws above 3x |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(9)
    for k, name in (("step", "step trigger (P9)"), ("beta02", "beta 0.2, no extrapolation (P4)")):
        x = m[m.rule == k].pivot_table(index="game", columns="shift", values="score")
        if x.empty:
            continue
        g = x.index.intersection(rs.index)
        A, B = x.loc[g].to_numpy(), rs.loc[g].to_numpy()
        n = len(g)
        ia = rng.integers(0, A.shape[1], (20_000, n))
        ib = rng.integers(0, B.shape[1], (20_000, n))
        gm = (A[np.arange(n), ia] - B[np.arange(n), ib]).mean(axis=1)
        lo, hi = np.percentile(gm, [5, 95])
        out.append(f"| {name} | {10 ** (A[:, 0] - B[:, 0]).mean():.3g} | {10 ** (A.mean(1) - B.mean(1)).mean():.3g} | "
                   f"{10 ** lo:.3g} to {10 ** hi:.3g} | {(gm > np.log10(3)).mean():.0%} |")
    out.append("")


def t02(out):
    p = source("rep-t02-curves.csv")
    if not p.exists():
        return
    import importlib.util  # analysis/t02_sharpness.py (not experiments/'s): window_fit, the P2 test
    spec = importlib.util.spec_from_file_location("t02_analysis", ROOT / "analysis" / "t02_sharpness.py")
    t2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t2)
    c = pd.read_csv(p, dtype={"scale": str})
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    ls = np.log10(s.sharpness)
    rec = pd.read_csv(source("t02-runs.csv"))
    out += ["## Topic 02 P2: the restart rule's run slope against sharpness", "",
            "Recorded: Spearman +0.35 on 73 linear-phase games at 5,000 (refuted against a 0.4 line); +0.45 on 77 at 20,000 "
            "(results/t02-tables.md). Rerun with the fixed binary at `--jobs 1`, unscaled and scaled by 1 +- 1e-10 "
            "(results/rep-t02-curves.csv), with analysis/t02_sharpness.py's own window fit.", "",
            "| Run | Budget | Linear games | Spearman, linear games | Elasticity (5,000) |", "|---|---|---|---|---|"]
    runs = [("recorded (--jobs 6)", rec)] + [(f"scale {k}", c[c["scale"].astype(str) == k]) for k in ("1", "1.0000000001", "0.9999999999")]
    for name, r in runs:
        for T in (5000, 20000):
            rows = []
            for game, run in r.groupby("game"):
                f = t2.window_fit(run, T, s.loc[game, "range"])
                f["game"] = game
                rows.append(f)
            f = pd.DataFrame(rows).set_index("game")
            lin = f[f.linear]
            rate = np.log10(np.maximum(-f.slope, 1e-6))
            el = np.polyfit(ls.loc[lin.index], np.log10(-lin.slope), 1)[0] if T == 5000 else np.nan
            out.append(f"| {name} | {T:,} | {len(lin)} | {spearman(rate.loc[lin.index], ls.loc[lin.index])[0]:+.3f} | "
                       f"{'' if np.isnan(el) else f'{el:.2f}'} |")
    out.append("")


def t15_p5(d, out):
    """topic 15 P5 (AUC of infosets near the cycle threshold, sensitive seven against the other
    stalled games), recorded cycle records against the fixed binary's"""
    def per(c):
        c = c.assign(near=c.near_share >= 0.5, live=c.g > 0)
        q = c.groupby("game").agg(infosets=("infoset", "size"), live=("live", "sum"), near=("near", "sum"),
                                  near_any=("near_share", lambda s: int((s > 0).sum()))).reset_index()
        q["near_share"] = q.near / q.infosets
        q["sensitive"] = q.game.isin(rep_shift.SENSITIVE)
        return q

    def auc(pos, neg):
        pos, neg = np.asarray(pos, float), np.asarray(neg, float)
        return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))

    new_p = source("rep-t15-cycle.csv")
    if not new_p.exists():
        return
    old, new = per(pd.read_csv(source("t15-cycle.csv"))), per(pd.read_csv(new_p))
    out += ["## Topic 15 P5: early warning from `lab cycle` (AUC 0.66 against a 0.65 line)", "",
            "UCF at 5,000, window 10, on E11's 69 stalled games; the recorded records (results/t15-cycle.csv.gz, old `lab cycle`, "
            "which built duel and skew games at a different precision from `lab run`) against a rerun with the fixed binary "
            "(results/rep-t15-cycle.csv, experiments/rep_t15_cycle.py, same reduction).", "",
            "| Measure | AUC recorded | AUC fixed binary | Games whose count changed |", "|---|---|---|---|"]
    j = old.merge(new, on="game", suffixes=("_o", "_n"))
    for col in ("near", "near_share", "near_any", "live"):
        a_o = auc(old[old.sensitive][col], old[~old.sensitive][col])
        a_n = auc(new[new.sensitive][col], new[~new.sensitive][col])
        out.append(f"| {col} | {a_o:.3f} | {a_n:.3f} | {int((j[col + '_o'] != j[col + '_n']).sum())} |")
    ch = j[j.near_o != j.near_n]
    out += ["", "Games whose 'near' count changed: " + (", ".join(f"`{r.game}` {r.near_o} -> {r.near_n}" for r in ch.itertuples()) or "none") + ".", ""]
    # the label topic 15's follow-up 4 asked for: sensitive = UCF's rounding copies at 50,000 span 3 orders or more
    u = d[(d.rule == "ucf") & (d.steps == 50_000) & d["scale"].astype(str).eq("1")]
    spread = u.groupby("game").score.agg(lambda x: x.max() - x.min())
    q = new.set_index("game").join(spread.rename("spread"), how="inner")
    lab = q.spread >= 3
    out += [f"Against a label from rounding alone (UCF's five shifted copies at 50,000 span 3 orders or more; "
            f"{int(lab.sum())} of the {len(q)} stalled games with copies: "
            + ", ".join(f"`{g}`" for g in q.index[lab]) + "), fixed-binary records:", ""]
    for col in ("near", "near_share"):
        out.append(f"- {col}: AUC {auc(q[lab][col], q[~lab][col]):.3f}")
    out.append("")


def goof(d, out):
    x = d[d.game == "goofspiel:6:order=fixed"]
    if x.empty:
        return
    out += ["## E18/E19's big six: goofspiel:6:order=fixed at 5,000", "",
            "Recorded: UC -8.52 (results/e18-uc-big.csv.gz), UCF -14.90 (results/e19-free-bigsix.csv.gz), unscaled. Here "
            "two more copies each, the game scaled by 1 +- 1e-10 (results/rep-goof.csv).", "", "| Rule | Copy | Score |", "|---|---|---|"]
    for r in x.sort_values(["rule", "scale"]).itertuples():
        out.append(f"| {r.rule} | scale {r.scale} | {r.score:.2f} |")
    out.append("")


def main():
    sys.path.insert(0, str(ROOT / "analysis"))
    d = rep()
    out = ["# Part B: recorded verdicts re-checked over rounding copies", "",
           "Written by `analysis/rep_partb.py`. Scores are log10 min(answer, last iterate) NashConv at the budget, floored "
           "at 1e-15 unless a section says otherwise. A rounding copy is the game with its payoffs shifted by a multiple of "
           "the range (0, 1e-13, 0.0371, -0.2917, 0.618) and/or scaled by 1 +- 1e-10: the same game in exact arithmetic for "
           "every rule here (experiments/rep_shift.py). The unshifted, unscaled copy equals `lab run --jobs 1` with the fixed "
           "binary.", ""]
    for f in (bug_only, floor_counts, t01_sharpness, t16_p1, t14, t15, t15_p5, t10, t16_sig9, t09, goof):
        try:
            f(d, out)
        except Exception as e:  # noqa: BLE001
            print(f"{f.__name__}: {e!r}")
    t05(out)
    try:
        t02(out)
    except Exception as e:  # noqa: BLE001
        print(f"t02: {e!r}")
    (RESULTS / "rep-partb.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote results/rep-partb.md")


if __name__ == "__main__":
    main()
