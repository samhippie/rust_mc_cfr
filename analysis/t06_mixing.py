"""Topic 06's tables: python analysis/t06_mixing.py

Reads results/t06-traits.csv, t06-full.csv and t06-sampled.csv (or their .gz copies; see
experiments/t06_mixing.py), writes results/t06-tables.md and gzips the raw CSVs.

Scores: the average strategy's NashConv over the payoff range (`lab run`'s nash_conv), at
5,000 iterations with full passes and at 1e8 nodes under sampling (the median over seeds of
log10), floored at 1e-15. A game's best gamma is the mean of the gammas in {0, 1, 2, 4}
whose score is within 0.01 (log10) of the best, so exact ties (both at the floor, say)
count as their middle. Halves: E9's split of the 192 (analysis/e10.py `halves`); traits
from the LP exist for the 136 only (69 on half A, 67 on half B).
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e10  # noqa: E402

RESULTS = ROOT / "results"
PACKED = ["t06-traits.csv", "t06-full.csv", "t06-sampled.csv"]
FLOOR = -15.0
TIE = 0.01
GAMMAS = [0, 1, 2, 4]
ALPHAS = ["1", "1.5", "3"]
BETAS = ["0", "0.5", "1"]
DEFAULT = "dcfr:1.5:0:2"  # the lab's fixed DCFR (`dcfr`)
PRED = "dcfr:2.3:-:{g}+/predict"  # `pdcfr+`'s family; its own gamma is 5


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def sp(a, b):
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna()
    if ok.sum() < 5 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return np.nan
    return spearmanr(a[ok], b[ok]).statistic


def boot_ci(a, b, n=2000, seed=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i])) > 1 and len(set(b[i])) > 1:
            vals.append(spearmanr(a[i], b[i]).statistic)
    return np.percentile(vals, [5, 95])


def f2(x):
    return "n/a" if pd.isna(x) else f"{x:+.2f}"


def ratio(delta):
    return f"{10 ** delta:.3g}"


def sets():
    t = pd.read_csv(RESULTS / "e4-targets.csv")
    deg = t.groupby("game").degenerate.first().astype(bool)
    mixed = sorted(deg[~deg].index)
    a, b = e10.halves(mixed)
    lp = set(pd.read_csv(RESULTS / "sharpness.csv").game)
    corpus = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game")
    span = corpus.payoff_max - corpus.payoff_min
    return dict(mixed=mixed, deg=sorted(deg[deg].index), A=a, B=b, lp=lp,
                A_lp=[g for g in a if g in lp], B_lp=[g for g in b if g in lp], span=span, family=corpus.family)


def full_scores(S):
    d = pd.read_csv(source("t06-full.csv"))
    d = d[d.steps == 5000]
    d = d.drop_duplicates(["game", "rule"], keep="last")
    # `lab run` names rules that equal a preset by the preset
    d["rule"] = d.rule.replace({"dcfr": "dcfr:1.5:0:2", "linear": "dcfr:1:1:1", "pdcfr+": "dcfr:2.3:-:5+/predict"})
    span = d.game.map(S["span"])
    d["avg"] = np.log10(np.maximum(d.nash_conv / span, 10 ** FLOOR))
    d["last"] = np.log10(np.maximum(d.nash_conv_last / span, 10 ** FLOOR))
    return d.pivot_table(index="game", columns="rule", values="avg"), d.pivot_table(index="game", columns="rule", values="last")


def best_gamma(frame, rules):
    """the mean gamma among the near-best, per game; frame columns as `rules` (gamma order)"""
    v = frame[rules].to_numpy()
    best = v.min(axis=1, keepdims=True)
    near = v <= best + TIE
    g = np.array(GAMMAS, float)
    return pd.Series((near * g).sum(axis=1) / near.sum(axis=1), index=frame.index)


def cells():
    out = [(f"a{a} b{b}", [f"dcfr:{a}:{b}:{g}" for g in GAMMAS]) for a in ALPHAS for b in BETAS]
    out.append(("pdcfr+ family", [PRED.format(g=g) for g in GAMMAS]))
    return out


def main():
    S = sets()
    out = ["# Topic 06: how much mixing decides how much to forget", ""]
    tr = pd.read_csv(source("t06-traits.csv"))
    T = {p: g.set_index("game") for p, g in tr.groupby("profile")}
    star, si = T["star"], T["star_int"]
    avg, last = full_scores(S)
    # keep to the games the runs hold (all of them once the grid is done)
    for k in ["A_lp", "B_lp"]:
        S[k] = [g for g in S[k] if g in avg.index]
    star, si = star.loc[[g for g in star.index if g in avg.index]], si.loc[[g for g in si.index if g in avg.index]]
    T = {p: f.loc[[g for g in f.index if g in avg.index]] for p, f in T.items()}
    out += [f"Sets: {len(S['mixed'])} mixed games (half A {len(S['A'])}, half B {len(S['B'])}), {len(S['deg'])} degenerate; "
            f"LP traits on {len(S['lp'])} (half A {len(S['A_lp'])}, half B {len(S['B_lp'])}). Full passes: "
            f"{avg.shape[1]} rules on {avg.shape[0]} games at 5,000 iterations.", ""]

    # ------------------------------------------------ traits
    out += ["## Mixing traits of the 136 (LP equilibria)", "",
            "| Trait | Profile | Median | Quartiles | Spearman with pure_w at star_int (136) |", "|---|---|---|---|---|"]
    base = si.pure_w
    for col in ["pure_w", "pure999_w", "entropy_w", "support_w", "mix_share", "min_mixed", "delta_b", "pure_nc", "mixed_reach_max"]:
        for prof in ["star_int", "star", "cfr1000", "pdcfr100"]:
            if col not in T[prof] or T[prof][col].isna().all():
                continue
            s = T[prof][col]
            out.append(f"| {col} | {prof} | {s.median():.3g} | {s.quantile(.25):.3g} to {s.quantile(.75):.3g} | {f2(sp(s, base.reindex(s.index)))} |")
    pure_games = sorted(set(star.index[star.pure_nc < 1e-9]) | set(si.index[si.pure_nc < 1e-9]))
    out += ["", f"Games among the 136 with a pure equilibrium inside an LP equilibrium's support (the local search's "
            f"pure profile has relative NashConv below 1e-9): {len(pure_games)}: " + ", ".join(f"`{g}`" for g in pure_games) + ".",
            f"The LP vertex is pure (mixes nowhere) on {int((star.mixed == 0).sum())}.", ""]

    # ------------------------------------------------ the grid: overview
    mixed = [g for g in S["mixed"] if g in avg.index]
    deg = [g for g in S["deg"] if g in avg.index]
    out += ["## The full-pass grid: which gamma wins", "",
            "Best gamma per game (mean of the near-best), by alpha/beta cell; mixed games and degenerate games. "
            "`gain 4 vs 0`: median over games of log10 NashConv at gamma 0 minus at gamma 4 (positive: gamma 4 better).", "",
            "| Cell | Mixed: best gamma 0 / 1 / 2 / 4 / tie (games) | Mixed: gain 4 vs 0 | Degenerate: best gamma 0 / 1 / 2 / 4 / tie | Degenerate: gain 4 vs 0 |",
            "|---|---|---|---|---|"]

    def hist(bg):
        return " / ".join(str(int((bg == g).sum())) for g in GAMMAS) + f" / {int((~bg.isin(GAMMAS)).sum())}"

    for name, rules in cells():
        bm, bd = best_gamma(avg.loc[mixed], rules), best_gamma(avg.loc[deg], rules)
        gm = (avg.loc[mixed, rules[0]] - avg.loc[mixed, rules[-1]]).median()
        gd = (avg.loc[deg, rules[0]] - avg.loc[deg, rules[-1]]).median()
        out.append(f"| {name} | {hist(bm)} | {gm:+.2f} | {hist(bd)} | {gd:+.2f} |")
    # best single rules
    np_rules = [f"dcfr:{a}:{b}:{g}" for a in ALPHAS for b in BETAS for g in GAMMAS]
    out += ["", "Geometric mean of each rule's NashConv over plain CFR's (log10 mean of differences), mixed half A / half B / degenerate; "
            "the ten best on half A, the default and the pdcfr+ family:", "",
            "| Rule | Mixed half A | Mixed half B | Degenerate |", "|---|---|---|---|"]
    rel = avg.sub(avg["cfr"], axis=0)
    order = rel.loc[[g for g in S["A"] if g in rel.index], np_rules].mean().sort_values()
    show = list(order.index[:10]) + [DEFAULT] + [PRED.format(g=g) for g in [0, 1, 2, 4, 5]]
    for r in dict.fromkeys(show):
        out.append(f"| `{r}` | {ratio(rel.loc[[g for g in S['A'] if g in rel.index], r].mean())} | "
                   f"{ratio(rel.loc[[g for g in S['B'] if g in rel.index], r].mean())} | {ratio(rel.loc[deg, r].mean())} |")
    best_fixed = order.index[0]
    out += ["", f"Best fixed rule of the 36 on half A: `{best_fixed}`.", ""]

    # ------------------------------------------------ P1
    out += ["## P1: best gamma against the reach-weighted pure share (full passes)", "",
            "Spearman of the best gamma with each trait at star_int (the relative-interior equilibrium) and at the vertex "
            "(star), per alpha/beta cell, on half B of the 136 (67 games) and half A (69). `pref 0-4`: the same against the "
            "continuous preference log10 NC(gamma 0) - log10 NC(gamma 4); `pref 1-4`: gamma 1 against gamma 4.", "",
            "| Cell | pure_w (int), B | pure_w (int), A | pure_w (vertex), B | pref 0-4 vs pure_w (int), B | pref 1-4 vs pure_w (int), B | entropy_w (int), B | min_mixed (int), B | pure_nc (int), B |",
            "|---|---|---|---|---|---|---|---|---|"]
    A, B = S["A_lp"], S["B_lp"]
    p1 = {}
    for name, rules in cells():
        bg = best_gamma(avg, rules)
        pref = avg[rules[0]] - avg[rules[-1]]
        pref14 = avg[rules[1]] - avg[rules[-1]]
        p1[name] = (sp(bg[B], si.pure_w[B]), bg)
        out.append(f"| {name} | {f2(sp(bg[B], si.pure_w[B]))} | {f2(sp(bg[A], si.pure_w[A]))} | {f2(sp(bg[B], star.pure_w[B]))} | "
                   f"{f2(sp(pref[B], si.pure_w[B]))} | {f2(sp(pref14[B], si.pure_w[B]))} | {f2(sp(bg[B], si.entropy_w[B]))} | {f2(sp(bg[B], si.min_mixed[B]))} | "
                   f"{f2(sp(bg[B], si.pure_nc[B]))} |")
    dname = "a1.5 b0"
    rho = p1[dname][0]
    lo, hi = boot_ci(p1[dname][1][B], si.pure_w[B])
    out += ["", f"Deciding number (cell alpha 1.5, beta 0, `dcfr`'s own): Spearman {rho:+.2f} on half B (90% bootstrap "
            f"{lo:+.2f} to {hi:+.2f}); P1 needs at least +0.4.", ""]
    dr = [f"dcfr:1.5:0:{g}" for g in GAMMAS]
    level = avg[dr].min(axis=1)
    pref = avg[dr[0]] - avg[dr[-1]]
    lastlvl = last[dr[2]]
    out += [f"Is the preference a convergence-speed effect? On half B, cell 1.5/0: Spearman of pref 0-4 with the best "
            f"log10 NashConv over gamma {f2(sp(pref[B], level[B]))}, with the last iterate's log10 NashConv (gamma 2's run) "
            f"{f2(sp(pref[B], lastlvl[B]))}; of pure_w (int) with the best log10 NashConv {f2(sp(si.pure_w[B], level[B]))}, "
            f"with the last iterate's {f2(sp(si.pure_w[B], lastlvl[B]))}. Best gamma against the last iterate's log10 "
            f"NashConv: {f2(sp(p1[dname][1][B], lastlvl[B]))} (B), {f2(sp(p1[dname][1][A], lastlvl[A]))} (A); on all 192: "
            f"{f2(sp(p1[dname][1][mixed], lastlvl[mixed]))}.", ""]
    cheap = {"cfr1000": np.log10(T["cfr1000"].nash_conv.clip(lower=1e-16)), "pdcfr100": np.log10(T["pdcfr100"].nash_conv.clip(lower=1e-16))}
    out += ["Best gamma (cell 1.5/0) against the rough profiles' own log10 relative NashConv (how far a cheap run gets): "
            + "; ".join(f"{k} {f2(sp(p1[dname][1][B], v[B]))} (B), {f2(sp(p1[dname][1][A], v[A]))} (A)" for k, v in cheap.items())
            + ". Same for the pdcfr+ family's best gamma: "
            + "; ".join(f"{k} {f2(sp(p1['pdcfr+ family'][1][B], v[B]))} (B), {f2(sp(p1['pdcfr+ family'][1][A], v[A]))} (A)" for k, v in cheap.items())
            + ".", ""]
    out += ["The least mixed probability (min_mixed) against the best gamma, per cell, half B / half A:", "",
            "| Cell | star_int | star (vertex) | pdcfr100 | cfr1000 | delta_b (star_int) |", "|---|---|---|---|---|---|"]
    for name, rules in cells():
        bg = best_gamma(avg, rules)
        out.append(f"| {name} | " + " | ".join(f"{f2(sp(bg[B], T[pr][c][B]))} / {f2(sp(bg[A], T[pr][c][A]))}"
                                          for pr, c in [("star_int", "min_mixed"), ("star", "min_mixed"), ("pdcfr100", "min_mixed"),
                                                        ("cfr1000", "min_mixed"), ("star_int", "delta_b")]) + " |")
    out.append("")
    # all 192 with lab features' mix share (unweighted, from a 2,000-iteration pdcfr+ solve)
    feat = pd.read_csv(RESULTS / "features.csv").set_index("game")
    Bm = [g for g in S["B"] if g in avg.index]
    Am = [g for g in S["A"] if g in avg.index]
    out += ["On all 96 games of each half, with `lab features`' solved strategy (1 - mix_share as the pure share, "
            "unweighted; and its reach-weighted entropy):", "",
            "| Cell | 1 - mix_share, B (96) | 1 - mix_share, A (96) | entropy, B | entropy, A |", "|---|---|---|---|---|"]
    for name, rules in cells():
        bg = best_gamma(avg, rules)
        out.append(f"| {name} | {f2(sp(bg[Bm], 1 - feat.mix_share[Bm]))} | {f2(sp(bg[Am], 1 - feat.mix_share[Am]))} | "
                   f"{f2(sp(bg[Bm], feat.entropy[Bm]))} | {f2(sp(bg[Am], feat.entropy[Am]))} |")
    # does the best alpha/beta move with the pure share?
    out += ["", "The best (alpha, beta) per game over the 36 rules, against the pure share at star_int (half B / A):", ""]
    best_rule = avg[np_rules].idxmin(axis=1)
    ba = best_rule.map(lambda r: float(r.split(":")[1]))
    bb = best_rule.map(lambda r: float(r.split(":")[2]))
    bgg = best_rule.map(lambda r: float(r.split(":")[3]))
    out += [f"- alpha: {f2(sp(ba[B], si.pure_w[B]))} / {f2(sp(ba[A], si.pure_w[A]))}; beta: {f2(sp(bb[B], si.pure_w[B]))} / "
            f"{f2(sp(bb[A], si.pure_w[A]))}; gamma of the best rule: {f2(sp(bgg[B], si.pure_w[B]))} / {f2(sp(bgg[A], si.pure_w[A]))}.",
            f"- Best rule's alpha on the 192: " + ", ".join(f"{a}: {int((ba[mixed] == float(a)).sum())}" for a in ALPHAS)
            + "; beta: " + ", ".join(f"{b}: {int((bb[mixed] == float(b)).sum())}" for b in BETAS)
            + "; gamma: " + ", ".join(f"{g}: {int((bgg[mixed] == g).sum())}" for g in GAMMAS) + ".", ""]
    # how much does gamma matter at all on mixed games?
    spread = avg[[f"dcfr:1.5:0:{g}" for g in GAMMAS]].max(axis=1) - avg[[f"dcfr:1.5:0:{g}" for g in GAMMAS]].min(axis=1)
    gain_best = avg[DEFAULT] - avg[[f"dcfr:1.5:0:{g}" for g in GAMMAS]].min(axis=1)
    out += [f"How much gamma matters at alpha 1.5, beta 0: the median spread over gamma (worst / best) is "
            f"{ratio(spread[mixed].median())}x on the mixed games and {ratio(spread[deg].median())}x on the degenerate; "
            f"the per-game best gamma beats gamma 2 by {ratio(gain_best[mixed].mean())}x (geometric mean, mixed) and "
            f"{ratio(gain_best[deg].mean())}x (degenerate).", ""]

    # ------------------------------------------------ P2
    adv = {r: avg["cfr"] - avg[r] for r in [DEFAULT, "dcfr:1.5:0:4", "dcfr:3:0:4"]}
    adv["best of 36"] = avg["cfr"] - avg[np_rules].min(axis=1)
    qual_v = sorted(g for g in star.index if star.mixed_reach_max[g] < 0.01)
    qual_i = sorted(g for g in si.index if si.mixed_reach_max[g] < 0.01)
    loose = sorted(g for g in star.index if 0.01 <= star.mixed_reach_max[g] < 0.05)
    out += ["## P2: games that mix only where reach is under 1%", "",
            f"Qualifying games (every infoset where the equilibrium mixes has total reach under 0.01): {len(qual_v)} at the "
            f"LP vertex ({', '.join(f'`{g}`' for g in qual_v)}; all mix nowhere, a pure equilibrium), {len(qual_i)} at the "
            f"relative-interior equilibrium. With 5% instead of 1% the vertex adds {len(loose)}: "
            + ", ".join(f"`{g}`" for g in loose) + ".", "",
            "Discounted rules' advantage over plain CFR (log10 NashConv of `cfr` minus the rule's; shown as the ratio):", "",
            "| Rule | Degenerate median (84) | Mixed median (192) | Mixed, not qualifying (median) | Qualifying (vertex), each | 5% set, each |",
            "|---|---|---|---|---|---|"]
    rest = [g for g in mixed if g not in qual_v]
    for r, a in adv.items():
        out.append(f"| {r} | {ratio(a[deg].median())} | {ratio(a[mixed].median())} | {ratio(a[rest].median())} | "
                   + ", ".join(ratio(a[g]) for g in qual_v) + " | " + ", ".join(ratio(a[g]) for g in loose) + " |")
    out += ["", "Last iterates of plain CFR on the qualifying games (relative NashConv at 5,000; degenerate games reach 1e-12): "
            + ", ".join(f"`{g}` {10 ** last.loc[g, 'cfr']:.1e}" for g in qual_v) + ".", ""]
    # continuous version on the 136
    out += [f"Over the 192: Spearman of the `dcfr` advantage with plain CFR's last-iterate log10 NashConv at 5,000 "
            f"{f2(sp(adv[DEFAULT][mixed], last.loc[mixed, 'cfr']))}, with `dcfr`'s own last iterate "
            f"{f2(sp(adv[DEFAULT][mixed], last.loc[mixed, DEFAULT]))}.", ""]
    out += [f"Over the 136: Spearman of the `dcfr` advantage with the vertex's mixed_reach_max {f2(sp(adv[DEFAULT][list(star.index)], star.mixed_reach_max))}, "
            f"with pure_w (interior) {f2(sp(adv[DEFAULT][list(si.index)], si.pure_w))}, with pure_nc (interior) "
            f"{f2(sp(adv[DEFAULT][list(si.index)], si.pure_nc))}, with min_mixed (vertex) {f2(sp(adv[DEFAULT][list(star.index)], star.min_mixed))}.", ""]

    # ------------------------------------------------ P3
    sp_path = source("t06-sampled.csv")
    if sp_path.exists():
        d = pd.read_csv(sp_path)
        d = d.loc[d.groupby(["game", "rule", "seed"]).touches.idxmax()]
        d["log"] = np.log10(np.maximum(d.nash_conv / d.game.map(S["span"]), 10 ** FLOOR))
        med = d.groupby(["game", "rule"]).log.median().unstack()
        srules = [f"dcfr:2:0.5:{g}" for g in GAMMAS]
        med = med[srules]
        med = med.loc[[g for g in med.index if g in avg.index]]
        games = list(med.index)
        bgs = best_gamma(med, srules)
        nseeds = d.groupby(["game", "rule"]).seed.nunique().min()
        # is the best gamma distinguishable? bootstrap over seeds: share of resamples choosing the same best
        rng = np.random.default_rng(6)
        stable = {}
        piv = d.pivot_table(index=["game", "seed"], columns="rule", values="log")[srules]
        for g in games:
            x = piv.loc[g].to_numpy()
            pick = []
            for _ in range(200):
                i = rng.integers(0, len(x), len(x))
                pick.append(int(np.argmin(np.median(x[i], axis=0))))
            stable[g] = np.bincount(pick, minlength=4).max() / 200
        stable = pd.Series(stable)
        hB = [g for g in games if g in set(S["B_lp"])]
        hA = [g for g in games if g in set(S["A_lp"])]
        sp_spread = med.max(axis=1) - med.min(axis=1)
        out += ["## P3: best gamma under outcome sampling", "",
                f"dcfr:2:0.5:G, G in {{0, 1, 2, 4}}, os:0.6/predict, clock 1,000, 1e8 nodes, {nseeds} seeds; "
                f"{len(hB)} games of half B (and {len(hA)} of half A) of the 136. Score: median over seeds of log10 relative NashConv.", "",
                "Best gamma: " + " / ".join(f"{g}: {int((bgs == g).sum())}" for g in GAMMAS) + f" / tie {int((~bgs.isin(GAMMAS)).sum())}. "
                f"Median spread over gamma (worst / best): {ratio(sp_spread.median())}x; games where 80% of seed resamples pick the same "
                f"best gamma: {int((stable >= 0.8).sum())} of {len(stable)}.", "",
                "Geometric mean over games of each gamma's NashConv relative to gamma 1 (E4's default `dcfr:2:0.5:1`): "
                + ", ".join(f"G {g}: {ratio((med[r] - med['dcfr:2:0.5:1']).mean())}" for g, r in zip(GAMMAS, srules)) + ".", "",
                "| Trait (star_int unless said) | Spearman with sampled best gamma, B | A | pref (log NC G0 - G4), B | Full passes (cell 1.5/0) on the same games, B |",
                "|---|---|---|---|---|"]
        pref_s = med[srules[0]] - med[srules[-1]]
        bg_full = p1[dname][1]
        for col, src in [("pure_w", si), ("entropy_w", si), ("min_mixed", si), ("pure_nc", si), ("pure_w (vertex)", star)]:
            c = col.split(" ")[0]
            out.append(f"| {col} | {f2(sp(bgs[hB], src[c][hB]))} | {f2(sp(bgs[hA], src[c][hA])) if hA else 'n/a'} | "
                       f"{f2(sp(pref_s[hB], src[c][hB]))} | {f2(sp(bg_full[hB], src[c][hB]))} |")
        rho3 = sp(bgs[hB], si.pure_w[hB])
        lo3, hi3 = boot_ci(bgs[hB], si.pure_w[hB])
        out += ["", f"Deciding number: Spearman {rho3:+.2f} (90% bootstrap {lo3:+.2f} to {hi3:+.2f}) on {len(hB)} games of half B; "
                "P3 says under 0.2 in absolute value.", "",
                f"Sampled best gamma against full-pass best gamma (cell 1.5/0) on these games: Spearman "
                f"{f2(sp(bgs[games], bg_full[games]))}; against the sampled spread's size: games where gamma matters "
                f"at least 1.5x: {int((sp_spread > np.log10(1.5)).sum())}.", ""]
        slevel = med.min(axis=1)
        out += [f"Convergence-speed check: sampled best gamma against the best sampled log10 NashConv {f2(sp(bgs[hB], slevel[hB]))} (B), "
                f"{f2(sp(bgs[hA], slevel[hA])) if hA else 'n/a'} (A); entropy_w against that level {f2(sp(si.entropy_w[hB], slevel[hB]))} (B). "
                f"Restricted to the games whose best gamma is stable (80% of resamples): Spearman with pure_w "
                f"{f2(sp(bgs[[g for g in hB + hA if stable[g] >= 0.8]], si.pure_w[[g for g in hB + hA if stable[g] >= 0.8]]))}, with entropy_w "
                f"{f2(sp(bgs[[g for g in hB + hA if stable[g] >= 0.8]], si.entropy_w[[g for g in hB + hA if stable[g] >= 0.8]]))} "
                f"({sum(stable[g] >= 0.8 for g in hB + hA)} games, both halves).", ""]
        if hA:
            both = hA + hB
            lo4, hi4 = boot_ci(bgs[both], si.pure_w[both])
            lo5, hi5 = boot_ci(bgs[both], si.entropy_w[both])
            out += [f"On both halves together ({len(both)} games): Spearman with pure_w {f2(sp(bgs[both], si.pure_w[both]))} "
                    f"(90% bootstrap {lo4:+.2f} to {hi4:+.2f}); with entropy_w {f2(sp(bgs[both], si.entropy_w[both]))} "
                    f"({lo5:+.2f} to {hi5:+.2f}); full passes' best gamma (cell 1.5/0) on the same games: pure_w "
                    f"{f2(sp(bg_full[both], si.pure_w[both]))}, entropy_w {f2(sp(bg_full[both], si.entropy_w[both]))}.", ""]

    # ------------------------------------------------ P4
    out += ["## P4: gamma set from the pure share of a rough profile", "",
            "Rule: alpha 1.5, beta 0 (as `dcfr`), gamma = G_lo where the pure share at the rough profile is below tau, "
            "else G_hi; (tau, G_lo, G_hi) chosen on half A of the 136 by the geometric mean against `dcfr` (gamma 2), "
            "reported on half B. A second form fits the predictive family's gamma (against `pdcfr+`, gamma 5) the same way.", "",
            "| Profile and trait | Family | Fitted (tau, G_lo, G_hi) | Half A gain | Half B: vs default | B: losses (>1.01x) | "
            "B: best fixed gamma (from A) vs default | B: rule vs best fixed |", "|---|---|---|---|---|---|---|---|"]
    fams = [("dcfr", [f"dcfr:1.5:0:{g}" for g in GAMMAS], DEFAULT),
            ("pdcfr+", [PRED.format(g=g) for g in GAMMAS] + [PRED.format(g=5)], PRED.format(g=5))]
    p4 = {}
    for prof, col in [("cfr1000", "pure_w"), ("cfr1000", "pure999_w"), ("pdcfr100", "pure_w"), ("star_int", "pure_w"),
                      ("cfr1000", "nash_conv"), ("pdcfr100", "nash_conv"),
                      ("star_int", "min_mixed"), ("pdcfr100", "min_mixed"), ("cfr1000", "min_mixed")]:
        trait = T[prof][col]
        for fam, rules, ref in fams:
            gs = GAMMAS if fam == "dcfr" else GAMMAS + [5]
            rel_a = avg.loc[A, rules].sub(avg.loc[A, ref], axis=0)
            rel_b = avg.loc[B, rules].sub(avg.loc[B, ref], axis=0)
            fixed = rel_a.mean().idxmin()
            best = (np.inf, None)
            for tau in np.unique(np.concatenate([trait[A].to_numpy(), [-1, 2]])):
                hi_ = trait[A] >= tau
                for lo_r in rules:
                    for hi_r in rules:
                        v = np.nanmean(np.where(hi_, rel_a[hi_r], rel_a[lo_r]))
                        if v < best[0] - 1e-12:
                            best = (v, (tau, lo_r, hi_r))
            v_a, (tau, lo_r, hi_r) = best
            pick_b = np.where(trait[B] >= tau, rel_b[hi_r], rel_b[lo_r])
            gain_b = np.nanmean(pick_b)
            losses = int((pick_b > np.log10(1.01)).sum())
            fx_b = rel_b[fixed].mean()
            gname = lambda r: r.split(":")[3].rstrip("+/predict")  # noqa: E731
            p4[(prof, col, fam)] = (gain_b, losses, fx_b)
            out.append(f"| {prof} {col} | {fam} | ({tau:.3g}, {gname(lo_r)}, {gname(hi_r)}) | {ratio(-v_a)}x | "
                       f"{ratio(-gain_b)}x | {losses} of {len(B)} | {ratio(-fx_b)}x (G {gname(fixed)}) | {ratio(-(gain_b - fx_b))}x |")
    orc_b = (avg.loc[B, [f"dcfr:1.5:0:{g}" for g in GAMMAS]].min(axis=1) - avg.loc[B, DEFAULT]).mean()
    orc_p = (avg.loc[B, [PRED.format(g=g) for g in GAMMAS + [5]]].min(axis=1) - avg.loc[B, PRED.format(g=5)]).mean()
    out += ["", "Gains are the default's NashConv over the rule's (above 1 is better). The deciding row is cfr1000 pure_w, dcfr. "
            "The nash_conv and min_mixed rows are exploratory (not a prediction): gamma from how far the rough profile is from "
            "equilibrium, or from its least mixed probability.",
            f"The oracle (each game's best gamma, chosen after the fact) gains {ratio(-orc_b)}x over `dcfr` on half B's 67 and "
            f"{ratio(-orc_p)}x over `pdcfr+` in its family.", ""]

    (RESULTS / "t06-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "t06-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
