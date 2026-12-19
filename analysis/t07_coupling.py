"""Topic 07 analysis: coupling between infosets, and when prediction helps

    python analysis/t07_coupling.py

Reads results/t07-*.csv (or .csv.gz) from experiments/t07_coupling.py, writes
results/t07-tables.md and gzips the raw result files.

P1  the coupling measures against prediction's gain at 1,000 full-pass iterations on the 192
    mixed games (Spearman, half A and half B, E9's split)
P2  the linear pair model: the best prediction scale by self term g and cross term h
P3  gainp with a coupling-based cap on the scale, 136 LP games, 5,000 iterations
P4  Leduc 3 to 6 ranks
P5  the floor-crawl infosets' partners (E19's records)
P6  the pair under the lab's rules, with sums held small and with one shrink
P7  a cross-gain FREE, judged offline on the records' shrinks
P8  after a shrink: the change in regrets at the shrunk infoset and at the other player's
    infosets below it
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e10  # noqa: E402  (E9's half split)

RESULTS = HERE.parent / "results"
FLOOR = -15.0
RAW = ["t07-runs.csv", "t07-coupling.csv", "t07-leduc.csv", "t07-leduc-runs.csv", "t07-pair-linear.csv", "t07-pair-sim.csv",
       "t07-partners.csv", "t07-p8.csv", "t07-scale.csv", "t07-scale-lab.csv", "t07-scale-seeds.csv"]


def read(name):
    path = RESULTS / name
    return pd.read_csv(path if path.exists() else f"{path}.gz")


def mixed():
    t = read("e4-targets.csv")
    d = t.groupby("game").degenerate.first()
    return sorted(d[~d.astype(bool)].index)


def halves():
    return e10.halves(mixed())


def ratio(x):
    return f"{10 ** x:.3g}"


def rho(x, y):
    m = x.notna() & y.notna()
    return spearmanr(x[m], y[m])[0], int(m.sum())


def partial(df, a, b, ctrl):
    """Spearman partial correlation of a and b given ctrl (ranks, linear residuals)"""
    R = df[[a, b] + ctrl].dropna().rank()
    Z = np.c_[np.ones(len(R)), R[ctrl].values]
    ra = R[a] - Z @ np.linalg.lstsq(Z, R[a], rcond=None)[0]
    rb = R[b] - Z @ np.linalg.lstsq(Z, R[b], rcond=None)[0]
    return float(np.corrcoef(ra, rb)[0, 1])


def outcomes():
    """log10 NashConv ratios at 1,000 iterations (each run's lower of average and last
    iterate, over the payoff range, floored at 1e-15): positive = prediction ahead"""
    d = read("t07-runs.csv")
    f = read("features.csv").set_index("game")
    d = d[d.steps <= 1000]
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()].copy()
    rng_ = f.loc[last.game, "range"].values
    last["score"] = np.log10(np.maximum(np.minimum(last.nash_conv, last.nash_conv_last) / rng_, 10 ** FLOOR))
    p = last.pivot_table(index="game", columns="rule", values="score")
    return p, {"plus / pcfr+": p["plus"] - p["pcfr+"], "plus / plus+predict": p["plus"] - p["plus/predict"],
               "dcfr+ / pdcfr+": p["dcfr+"] - p["pdcfr+"]}


def p1(out):
    p, ys = outcomes()
    c = read("t07-coupling.csv").set_index("game")
    f = read("features.csv").set_index("game")
    A, B = halves()
    out.append("## P1: coupling against prediction's gain (192 mixed games, 1,000 iterations)\n")
    out.append("Prediction's gain is log10 NashConv(rule without prediction) / NashConv(rule with it), each run's "
               "lower of average and last iterate over the payoff range, floored at 1e-15. Geometric means of the "
               "ratio over the 192: " + ", ".join(f"{k} {ratio(v.mean())}" for k, v in ys.items()) + ". "
               f"`pcfr+` is at the floor on {int((p['pcfr+'] <= FLOOR + 1e-9).sum())} games, `plus` on "
               f"{int((p['plus'] <= FLOOR + 1e-9).sum())}.\n")
    names = {"cfr100_O": "opponent coupling O (CFR's average at 100)", "cfr100_S": "self coupling S (same)",
             "cfr100_ratio": "O / (O + S), game level (same)", "cfr100_oshare": "O / (O + S), per infoset, mean (same)",
             "rot_share": "rotation share (RM+ iterates 51-100)", "star_O": "O at sigma* (136 LP games)",
             "star_ratio": "O / (O + S) at sigma* (136 LP games)"}
    out.append("| Measure | " + " | ".join(f"{k}: A | {k}: B" for k in ys) + " |")
    out.append("|---|" + "---|---|" * len(ys))
    for m, label in names.items():
        cells = []
        for v in ys.values():
            for G in (A, B):
                r, n = rho(c.loc[G, m], v.loc[G])
                cells.append(f"{r:+.2f} ({n})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")
    X = pd.DataFrame({"y": ys["plus / pcfr+"], "O": c.cfr100_O, "log_sequences": np.log10(c.sequences),
                      "cfr_nc_100": np.log10(f.loc[c.index, "cfr_nc_100"] / f.loc[c.index, "range"]),
                      "chance_share": f.loc[c.index, "chance_share"], "plus": p["plus"]})
    out.append("Controls (plus / pcfr+): Spearman of the gain with each control, of O with it, and O's partial "
               "correlation with the gain given it.\n")
    out.append("| Control | gain vs control A, B | O vs control A, B | partial (O, gain) A, B |")
    out.append("|---|---|---|---|")
    for ctrl in ["log_sequences", "cfr_nc_100", "chance_share", "plus"]:
        cells = []
        for a, b in [("y", ctrl), ("O", ctrl)]:
            cells.append(", ".join(f"{rho(X.loc[G, a], X.loc[G, b])[0]:+.2f}" for G in (A, B)))
        cells.append(", ".join(f"{partial(X.loc[G], 'O', 'y', [ctrl]):+.2f}" for G in (A, B)))
        out.append(f"| {ctrl} | " + " | ".join(cells) + " |")
    out.append("")
    fam = X.assign(family=X.index.str.split(r"[:+]", regex=True).str[0]).groupby("family").agg(
        games=("y", "size"), gain_median=("y", "median"), O_median=("O", "median"))
    out.append("By family (median log10 gain, median O): " + "; ".join(
        f"{k} {int(r.games)} games, {r.gain_median:.1f}, {r.O_median:.3f}" for k, r in fam.iterrows()) + ".\n")


def p2(out):
    d = read("t07-pair-linear.csv")
    out.append("## P2: the linear pair model\n")
    out.append("Spectral radius per iteration of the linearised pair (self term g, cross term h; alternating "
               "passes), minimised over the prediction scale theta in [0, 4] (step 0.005). Cells: best theta "
               "(radius at it; radius at theta 0). `edge` marks a best theta at the grid's end.\n")
    a = d[d.alternating]
    hs = sorted(a.h.unique())
    out.append("| g \\ h | " + " | ".join(f"{h:g}" for h in hs) + " |")
    out.append("|---|" + "---|" * len(hs))
    for g, x in a.groupby("g"):
        cells = []
        for h in hs:
            r = x[x.h == h]
            if r.empty:
                cells.append("")
                continue
            r = r.iloc[0]
            edge = " edge" if r.theta_at_edge else ""
            cells.append(f"{r.best_theta:.2f}{edge} ({r.radius_best:.3f}; {r.radius_0:.3f})")
        out.append(f"| {g:g} | " + " | ".join(cells) + " |")
    out.append("")


def p3(out):
    d = read("t07-scale.csv")
    p = d.pivot_table(index="game", columns="rule", values="score")
    cs = d.pivot_table(index="game", columns="rule", values="capped_share")
    lab = read("t07-scale-lab.csv")
    f = read("features.csv").set_index("game")
    lab = lab[lab.steps == 5000].set_index("game")
    ls = np.log10(np.maximum(np.minimum(lab.nash_conv, lab.nash_conv_last) / f.loc[lab.index, "range"], 10 ** FLOOR))
    A, B = halves()
    out.append("## P3: gainp with a coupling cap (136 LP games, 5,000 iterations)\n")
    out.append("The cap at each infoset is clip((rho_I - a) / (1 - a), 0, 1) with rho_I = O_I / (O_I + S_I) at CFR's "
               "average after 100 iterations; the scale is min(gainp's, cap). Ratios are NashConv(capped) / "
               "NashConv(gainp), the Python engine for both (its gainp matches `lab run` to 7 digits for 56 "
               "iterations on Leduc and then parts, as chaotic runs do).\n")
    out.append("| Rule | Half A: geo. mean | ahead, behind (>2%) | Half B: geo. mean | ahead, behind | median, B | infosets capped below 1 (median) |")
    out.append("|---|---|---|---|---|---|---|")
    for r in [c for c in p.columns if c != "gainp"]:
        cells = []
        for G in (A, B):
            G = [g for g in G if g in p.index]
            dl = p.loc[G, r] - p.loc[G, "gainp"]
            cells += [ratio(dl.mean()), f"{int((dl < -0.0086).sum())}, {int((dl > 0.0086).sum())}"]
        Gb = [g for g in B if g in p.index]
        cells.append(ratio((p.loc[Gb, r] - p.loc[Gb, "gainp"]).median()))
        cells.append(f"{cs[r].median():.0%}")
        out.append(f"| `{r}` | " + " | ".join(cells) + " |")
    out.append("")
    noise = []
    for name, G in (("A", A), ("B", B)):
        G = [g for g in G if g in p.index]
        dl = p.loc[G, "gainp"] - ls.loc[G]
        noise.append(f"half {name} {ratio(dl.mean())} ({int((dl.abs() > 0.0086).sum())} of {len(G)} games more than 2% apart)")
    out.append("Noise between two runs of one rule: the Python gainp over `lab run`'s gainp, geometric mean, "
               + "; ".join(noise) + ".\n")
    try:
        s = read("t07-scale-seeds.csv")
    except FileNotFoundError:
        return
    m = s.groupby(["game", "rule"]).score.mean().unstack()
    sd = s.groupby(["game", "rule"]).score.std().unstack()
    out.append("With four nudged starts per rule (first pass's regrets times 1 + 1e-10 N(0,1)); per game the mean of "
               "the four log10 scores:\n")
    out.append("| Set | games | share>0.5 / gainp, geo. mean | ahead, behind (>2%) | median | games whose seeds spread over 2x (gainp) |")
    out.append("|---|---|---|---|---|---|")
    for name, G in (("Half A", A), ("Half B", B)):
        G = [g for g in G if g in m.index]
        dl = m.loc[G, "share>0.5"] - m.loc[G, "gainp"]
        out.append(f"| {name} | {len(G)} | {ratio(dl.mean())} | {int((dl < -0.0086).sum())}, {int((dl > 0.0086).sum())} | "
                   f"{ratio(dl.median())} | {int((s[s.game.isin(G) & (s.rule == 'gainp')].groupby('game').score.agg(lambda v: v.max() - v.min()) > 0.301).sum())} |")
    out.append("")


def p4(out):
    c = read("t07-leduc.csv").set_index("game")
    r = read("t07-leduc-runs.csv")
    out.append("## P4: Leduc with 3 to 6 ranks\n")
    out.append("| Game | O (cfr100) | S | O/(O+S) | O at sigma* | S at sigma* | O/(O+S) at sigma* | rotation share | plus / pcfr+ at 1,000 | at 5,000 | dcfr / pdcfr+ at 1,000 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    r["best"] = np.minimum(r.nash_conv, r.nash_conv_last)
    for g, x in c.iterrows():
        q = {s: r[(r.game == g) & (r.steps == s)].set_index("rule").best for s in (1000, 5000)}
        out.append(f"| {g} | {x.cfr100_O:.4f} | {x.cfr100_S:.4f} | {x.cfr100_ratio:.3f} | {x.star_O:.4f} | {x.star_S:.4f} | "
                   f"{x.star_ratio:.3f} | {x.rot_share:.4f} | {q[1000]['plus'] / q[1000]['pcfr+']:.2f} | "
                   f"{q[5000]['plus'] / q[5000]['pcfr+']:.2f} | {q[1000]['dcfr'] / q[1000]['pdcfr+']:.2f} |")
    out.append("")


def crawl(d):
    return d[(d.g_median < 1e-3) & (d.move > 0.01) & d.record.str.startswith("r9m")]


def p5(out):
    d = read("t07-partners.csv")
    c = crawl(d)
    out.append("## P5: the floor-crawl infosets' partners (leduc:ranks=9+mistake:10:0.5, UNDO)\n")
    out.append("Floor crawl: g below 1e-3 on the window's median pass and a mean movement above 0.01 (the change in "
               "sigma summed over actions, per pass). For each, the recorded regret change dr(t) is split exactly into "
               "its own (downstream) part and a part per opponent infoset J (only J's strategy changed); R^2(J) = 1 - "
               "sum |dr - delta_J|^2 / sum |dr|^2. The literal test is P5's: I's regret change on its most variable "
               "action against J's strategy change on its most variable action, lag 0 or 1, |r| >= 0.9.\n")
    out.append("| Window | Player | Infoset | move | g (median) | product | own share of dr | best partner | R^2 | second R^2 | literal: partners with abs(r) >= 0.9 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, x in c.sort_values(["record", "player", "infoset"]).iterrows():
        out.append(f"| {x.record} | P{int(x.player) + 1} | {int(x.infoset)} | {x.move:.3f} | {x.g_median:.1e} | {x['product']:.1e} | "
                   f"{x.own_share:.1e} | {int(x.partner)} (P{2 - int(x.player)}) | {x.partner_r2:.2f} | {x.second_r2:.2f} | "
                   f"{int(x['literal_n_over_0.9'])} |")
    out.append("")
    allm = d[d.record.str.startswith("r9m") & (d.move > 0.01)]
    out.append(f"Single partner (R^2 >= 0.81): {int((c.partner_r2 >= 0.81).sum())} of {len(c)}; median R^2 "
               f"{c.partner_r2.median():.2f}. Over all {len(allm)} infoset-windows moving more than 0.01 a pass in the "
               f"three r9m windows, the own share of dr is at most {allm.own_share.max():.3f} (median "
               f"{allm.own_share.median():.1e}), and the literal test finds a median of "
               f"{allm['literal_n_over_0.9'].median():.0f} opponent infosets with |r| >= 0.9.\n")


def p6(out):
    d = read("t07-pair-sim.csv")
    out.append("## P6: the pair under the lab's rules\n")
    out.append("Three 2x2 zero-sum games, alternating passes, regret sums floored, no discount; passes to NashConv "
               "<= 1e-12 of the range within 30,000 (or the NashConv reached).\n")

    def cell(x):
        return f"{int(x.passes)}" if pd.notna(x.passes) else f"> 30,000 ({x.final_nash_conv:.0e})"
    r = d[d.experiment == "rules"]
    out.append("| Game | " + " | ".join(r.rule.unique()) + " | g at P1, P2 after 300 (gainp) |")
    out.append("|---|" + "---|" * (len(r.rule.unique()) + 1))
    for g, x in r.groupby("game", sort=False):
        gp = x[x.rule == "gainp"].iloc[0]
        out.append(f"| {g} | " + " | ".join(cell(y) for _, y in x.iterrows()) + f" | {gp.g0_300:.2f}, {gp.g1_300:.2f} |")
    out.append("")
    m = d[d.experiment != "rules"]
    out.append("| Game | Rule | sums held at 100, 10, 3, 1 passes' regret | one shrink at 30 by 0.1, 0.01, 1e-4 | at 100 |")
    out.append("|---|---|---|---|---|")
    for (g, rl), x in m.groupby(["game", "rule"], sort=False):
        parts = []
        for e in ("memory", "shrink at 30", "shrink at 100"):
            parts.append(", ".join(cell(y) for _, y in x[x.experiment == e].iterrows()))
        out.append(f"| {g} | {rl} | " + " | ".join(parts) + " |")
    out.append("")


def p7(out):
    d = read("t07-partners.csv")
    sh = read("e19-shrinks.csv")
    out.append("## P7: a cross-gain FREE, judged offline on E19's shrinks\n")
    out.append("Cross gain: the RMS of I's regret change attributed to its best partner J over the RMS of J's "
               "strategy change (window-pooled). It would free a shrink when cross gain >= 10 x self gain k (the "
               "lab's running k at the window's end, or its median over the window); UCF frees where g < 0.001 "
               "(here the window's median g).\n")
    out.append("| Record | shrinks (infosets) | freed by g < 0.001 | by cross >= 10 k (k at end) | (k median) |")
    out.append("|---|---|---|---|---|")
    for rec in ["r9m-1000", "r9m-4000", "r9m-7000", "bets-1500", "bets-10000", "d24-3000"]:
        x = sh[sh.record == rec].merge(d, on=["record", "infoset"], how="inner")
        if x.empty:
            continue
        cells = [f"{len(x)} ({x.infoset.nunique()})", f"{(x.g_median < 1e-3).mean():.0%}",
                 f"{(x.cross_k >= 10 * x.k_record).mean():.0%}", f"{(x.cross_k >= 10 * x.k_median).mean():.0%}"]
        out.append(f"| {rec} | " + " | ".join(cells) + " |")
    out.append("")
    u = sh.merge(d, on=["record", "infoset"]).drop_duplicates(["record", "infoset"])
    u = u[u.record.isin(["bets-1500", "bets-10000", "d24-3000", "r9m-7000"])]
    out.append("Cross gain over k at the shrunk infosets of the sensitive games and of r9m at 7,000 (k at end; k median): "
               + "; ".join(f"{r.record} {int(r.infoset)} {r.cross_k / r.k_record:.2g}; {r.cross_k / r.k_median:.2g}"
                           for _, r in u.iterrows()) + ".\n")


def p8(out):
    d = read("t07-p8.csv")
    d["game"] = d.record.str.split("-").str[0]
    d["window"] = np.where(d.record.str.endswith("w400"), "400", "100")
    out.append("## P8: after a shrink, where do the regrets move?\n")
    out.append("Per run of shrinks (its first pass), with 20 passes before and after inside the window: the sum of "
               "|dr|^2 (pass to pass, recorded regrets) over the 20 after over the 20 before, at the shrunk infoset "
               "(own) and summed over the other player's infosets below it (opponent). Baseline: the same ratios at "
               "the same infosets' passes without a shrink.\n")
    out.append("| Game | window | runs | opponent rise > own | own rise, geo. mean | opponent rise | opponent / own, geo. mean | baseline: opponent > own | baseline opponent / own |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for (g, w), x in d.groupby(["game", "window"]):
        ev = x[(x.event == "first shrink") & x.opp_rise.notna() & x.own_rise.notna()]
        if ev.empty:
            continue
        inf = set(x[x.event != "none"].infoset)
        b = x[(x.event == "none") & x.infoset.isin(inf) & x.opp_rise.notna() & x.own_rise.notna() & (x.own_rise > 0) & (x.opp_rise > 0)]
        gm = lambda v: float(np.exp(np.log(v).mean()))  # noqa: E731
        out.append(f"| {g} | {w} | {len(ev)} | {int((ev.opp_rise > ev.own_rise).sum())} | {gm(ev.own_rise):.2f} | {gm(ev.opp_rise):.2f} | "
                   f"{gm(ev.opp_rise / ev.own_rise):.2f} | {(b.opp_rise > b.own_rise).mean():.0%} | {gm(b.opp_rise / b.own_rise):.2f} |")
    out.append("")


def main():
    out = ["# Topic 07: coupling between infosets, and when prediction helps\n",
           "Written by analysis/t07_coupling.py from results/t07-*.csv (experiments/t07_coupling.py).\n"]
    for part in (p1, p2, p3, p4, p5, p6, p7, p8):
        part(out)
    (RESULTS / "t07-tables.md").write_text("\n".join(out), encoding="utf-8")
    for name in RAW:
        raw = RESULTS / name
        if raw.exists():
            packed = RESULTS / f"{name}.gz"
            # gzip stores a time, so rewriting unchanged data would change the file
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "t07-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
