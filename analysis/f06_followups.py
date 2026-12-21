"""Topic 06's follow-ups: python analysis/f06_followups.py

Reads results/f06-runs.csv (experiments/f06_runs.py: `dcfr`'s gamma cell, `pdcfr+` and the rest of
topic 06's grid on rounding copies), f06-cfr.csv (plain CFR on all 276 games, five copies),
f06-pure.csv and f06-pure-control.csv (experiments/f06_pure.py), topic 06's own results
(t06-full.csv: one run per game and rule, pre-fix binary, plain scoring; t06-traits.csv) and
topic 03's (t03-runs.csv), and writes results/f06-tables.md (and gzips the f06 CSVs).

Scores: the average's NashConv over the payoff range at 5,000 iterations (`lab run`'s nash_conv),
log10, floored at 2e-15 (the README's floor; `f2`) and at 1e-15 (topic 06's; `f1`). A game's best
gamma is topic 06's: the mean of the gammas whose score is within TIE of the best (TIE 0.01 log10
as topic 06, and log10 1.25 = 0.097 as the rounding re-check's tie for plain rules). Copies: `old`
is topic 06's run; `1`, `up` and `down` are the fixed binary's runs on the game as it is and scaled
by 1 +- 1e-10. Bands: 20,000 draws, each picking one copy per game and rule at random; the 5-95%
range of the set's geometric mean (analysis/rep_tables.py's method).
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t06_mixing as t06  # noqa: E402  (analysis/t06_mixing.py: sets and helpers)

RESULTS = ROOT / "results"
UP, DOWN = "1.0000000001", "0.9999999999"
CNAME = {"1": "1", UP: "up", DOWN: "down", "1.0000000003": "up3", "0.9999999997": "down3"}
NEW = ["1", "up", "down"]
FLOORS = {"f2": 2e-15, "f1": 1e-15}
TIE = 0.01
TIE125 = float(np.log10(1.25))
GAMMAS = [0, 1, 2, 4]
CELL = [f"dcfr:1.5:0:{g}" for g in GAMMAS]
PDCFR = "dcfr:2.3:-:5+/predict"
DEFAULT = "dcfr:1.5:0:2"
DCFR36 = [f"dcfr:{a}:{b}:{g}" for a in t06.ALPHAS for b in t06.BETAS for g in GAMMAS]
PRED5 = [f"dcfr:2.3:-:{g}+/predict" for g in [0, 1, 2, 4, 5]]
ALL41 = DCFR36 + PRED5
DRAWS = 20_000
PRESET = {"dcfr": "dcfr:1.5:0:2", "linear": "dcfr:1:1:1", "pdcfr+": PDCFR}
PACKED = ["f06-runs.csv", "f06-cfr.csv", "f06-pure.csv", "f06-pure-seqs.csv", "f06-pure-control.csv",
          "f06-pure-control-seqs.csv", "f06-fu3.csv"]


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def f2(x):
    return "n/a" if pd.isna(x) else f"{x:+.2f}"


def r3(delta):
    return f"{10 ** delta:.3g}"


def sp(a, b):
    return t06.sp(a, b)


def split(d):
    base = d.game.str.split("+scale:", regex=False).str[0]
    k = d.game.str.split("+scale:", regex=False).str[1].fillna("1")
    d = d.assign(base=base, copy=k.map(CNAME))
    d["rule"] = d.rule.replace(PRESET)
    return d


def scores(d, span, column="nash_conv"):
    """{floor: {copy: frame game x rule}} of log10 relative NashConv"""
    out = {}
    rel = d[column] / d.base.map(span)
    for f, lo in FLOORS.items():
        x = d.assign(L=np.log10(np.maximum(rel, lo)))
        out[f] = {c: g.pivot_table(index="base", columns="rule", values="L") for c, g in x.groupby("copy")}
    return out


def load(S):
    new = split(pd.read_csv(source("f06-runs.csv")))
    new5 = new[new.steps == 5000].drop_duplicates(["base", "copy", "rule"], keep="last")
    old = pd.read_csv(source("t06-full.csv"))
    old = old[old.steps == 5000].drop_duplicates(["game", "rule"], keep="last").assign(base=lambda x: x.game, copy="old")
    old["rule"] = old.rule.replace(PRESET)
    both = pd.concat([new5, old], ignore_index=True)
    return new, scores(both, S["span"]), scores(both, S["span"], "nash_conv_last")


def best_gamma(frame, rules, tie=TIE):
    v = frame[rules].to_numpy()
    best = v.min(axis=1, keepdims=True)
    near = v <= best + tie
    g = np.array(GAMMAS, float)
    return pd.Series((near * g).sum(axis=1) / near.sum(axis=1), index=frame.index)


def stack(L, games, rule, copies):
    return np.column_stack([L[c].loc[games, rule].to_numpy() for c in copies])


def band(L, games, a, b, copies, seed=6):
    """mean over copies of the set's mean log difference a - b, and the 5-95% band over draws"""
    A, B = stack(L, games, a, copies), stack(L, games, b, copies)
    rng = np.random.default_rng(seed)
    n = len(games)
    ia = rng.integers(0, A.shape[1], size=(DRAWS, n))
    ib = rng.integers(0, B.shape[1], size=(DRAWS, n))
    gm = (A[np.arange(n), ia] - B[np.arange(n), ib]).mean(axis=1)
    lo, hi = np.percentile(gm, [5, 95])
    return (A.mean(axis=1) - B.mean(axis=1)).mean(), lo, hi


def oracle_band(L, games, rules, fixed, copies, seed=6):
    """in-sample oracle gain (fixed over each game's best rule) over draws of one copy per game and rule"""
    X = np.stack([stack(L, games, r, copies) for r in rules], axis=1)  # n x R x k
    n, R, k = X.shape
    rng = np.random.default_rng(seed)
    fi = rules.index(fixed)
    out = []
    for _ in range(DRAWS // 2000):
        idx = rng.integers(0, k, size=(2000, n, R))
        V = np.take_along_axis(X[None, :, :, :], idx[..., None], axis=3)[..., 0]  # draws x n x R
        out.append((V[:, :, fi] - V.min(axis=2)).mean(axis=1))
    out = np.concatenate(out)
    return np.percentile(out, [5, 50, 95])


def partial(x, y, controls):
    """Pearson correlation of rank residuals after least squares on the controls' ranks"""
    df = pd.concat([pd.Series(x, name="x"), pd.Series(y, name="y")] + [pd.Series(c, name=f"c{i}") for i, c in enumerate(controls)],
                   axis=1).dropna()
    if len(df) < 6:
        return np.nan, len(df)
    rx, ry = rankdata(df.x), rankdata(df.y)
    if not controls:
        return spearmanr(df.x, df.y).statistic, len(df)
    C = np.column_stack([np.ones(len(df))] + [rankdata(df[f"c{i}"]) for i in range(len(controls))])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    return pearsonr(ex, ey).statistic, len(df)


def partial_boot(x, y, controls, n=2000, seed=6):
    df = pd.concat([pd.Series(x, name="x"), pd.Series(y, name="y")] + [pd.Series(c, name=f"c{i}") for i, c in enumerate(controls)],
                   axis=1).dropna()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(df), len(df))
        s = df.iloc[i]
        if s.x.nunique() < 3 or s.y.nunique() < 3:
            continue
        v, _ = partial(s.x.reset_index(drop=True), s.y.reset_index(drop=True),
                       [s[f"c{j}"].reset_index(drop=True) for j in range(len(controls))])
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, [5, 95])


def fit_threshold(trait, rel, A, gam_rules, extra=None):
    """t06's P4 fit: gamma = lo below tau, hi at or above; rel = log NC minus the default's, by rule;
    `extra`: games given their own rule (chosen on A as the best fixed one among them)"""
    keepA = [g for g in A if g in trait.index and pd.notna(trait[g]) and (extra is None or g not in extra)]
    best = (np.inf, None)
    for tau in np.unique(np.concatenate([trait[keepA].to_numpy(), [-np.inf, np.inf]])):
        hi_ = trait[keepA] >= tau
        for lo_r in gam_rules:
            for hi_r in gam_rules:
                v = np.where(hi_, rel.loc[keepA, hi_r], rel.loc[keepA, lo_r]).mean()
                if v < best[0] - 1e-12:
                    best = (v, (tau, lo_r, hi_r))
    out = {"tau": best[1][0], "lo": best[1][1], "hi": best[1][2], "fit_A": best[0]}
    if extra is not None:
        eA = [g for g in A if g in extra]
        out["extra"] = rel.loc[eA, gam_rules].mean().idxmin() if eA else DEFAULT
    return out


def apply_threshold(fit, trait, rel, games, extra=None):
    picks = []
    for g in games:
        if extra is not None and g in extra:
            picks.append(rel.loc[g, fit["extra"]])
        else:
            picks.append(rel.loc[g, fit["hi"] if trait[g] >= fit["tau"] else fit["lo"]])
    return np.array(picks)


def gname(r):
    return r.split(":")[3].replace("+/predict", "")


# ---------------------------------------------------------------- follow-up 1


def fu1(S, L, LL, T, out):
    mixed = S["mixed"]
    A, B = [g for g in S["A"]], [g for g in S["B"]]
    out += ["## Follow-up 1: the close calls on rounding copies", "",
            "`dcfr`'s cell dcfr:1.5:0:G (G 0, 1, 2, 4) and `pdcfr+` on the 192 mixed games at 5,000 iterations, full passes. "
            "Copies: `1`, `up`, `down` (fixed binary, precise scoring); `old` is topic 06's run (pre-fix binary, `--jobs N`, plain scoring).", ""]
    rules5 = CELL + [PDCFR]
    for f in ("f2", "f1"):
        Lf = L[f]
        out += [f"### Agreement across copies (floor {f})", "",
                "| Rule | Games | New copies within 0.01 (log10) | within log10 1.25 | largest spread over new copies (game) | `1` vs `old` within 0.01 | within log10 1.25 |",
                "|---|---|---|---|---|---|---|"]
        tot = tot_n = tot_old = 0
        for r in rules5:
            X = stack(Lf, mixed, r, NEW)
            s = X.max(axis=1) - X.min(axis=1)
            o = np.abs(Lf["1"].loc[mixed, r].to_numpy() - Lf["old"].loc[mixed, r].to_numpy())
            tot += (s <= TIE).sum()
            tot_old += (o <= TIE).sum()
            tot_n += len(s)
            out.append(f"| `{r}` | {len(s)} | {(s <= TIE).sum()} ({(s <= TIE).mean():.0%}) | {(s <= TIE125).sum()} ({(s <= TIE125).mean():.0%}) | "
                       f"{s.max():.2f} ({mixed[int(np.argmax(s))]}) | {(o <= TIE).sum()} ({(o <= TIE).mean():.0%}) | {(o <= TIE125).sum()} |")
        mx = max(float(np.abs(Lf["1"].loc[mixed, r] - Lf["old"].loc[mixed, r]).max()) for r in rules5)
        out += ["", f"All five rules: {tot} of {tot_n} game-rule pairs ({tot / tot_n:.1%}) agree to 0.01 over the three new copies; "
                f"{tot_old} ({tot_old / tot_n:.1%}) between copy `1` and topic 06's run (largest difference {mx:.2g} in log10). "
                "The prediction asks for 95%.", ""]
    Lf = L["f2"]
    X = np.stack([stack(Lf, mixed, r, NEW) for r in CELL[1:]], axis=0)
    moved = pd.Series((X.max(axis=2) - X.min(axis=2)).max(axis=0) > TIE, index=mixed)
    fam = pd.Series([g.split(":")[0].split("+")[0] for g in mixed], index=mixed)
    out += ["Games where any of dcfr:1.5:0:{1,2,4} moves by more than 0.01 over the new copies (f2), by family: "
            + ", ".join(f"{k} {int(moved[fam == k].sum())} of {int((fam == k).sum())}" for k in sorted(fam.unique())) + ".", ""]
    # best gamma
    out += ["### The per-game best gamma (cell 1.5/0, floor f2)", "",
            "| Tie rule | Copy | Changed against topic 06's run (192) | Half A | Half B |", "|---|---|---|---|---|"]
    changed = {}
    for tname, tie in (("0.01 (topic 06's)", TIE), ("log10 1.25", TIE125)):
        bo = best_gamma(Lf["old"].loc[mixed], CELL, tie)
        for c in NEW:
            bc = best_gamma(Lf[c].loc[mixed], CELL, tie)
            ch = bc != bo
            changed[(tname, c)] = ch
            out.append(f"| {tname} | {c} | {ch.sum()} ({ch.mean():.0%}) | {ch[A].sum()} | {ch[B].sum()} |")
        allc = pd.concat([best_gamma(Lf[c].loc[mixed], CELL, tie) for c in NEW], axis=1)
        diff = allc.nunique(axis=1) > 1
        out.append(f"| {tname} | the three new copies disagree | {diff.sum()} ({diff.mean():.0%}) | {diff[A].sum()} | {diff[B].sum()} |")
    out += ["", "The prediction allows the best gamma to change on at most 5% of games (against: more than 10%).", ""]
    hist = lambda bg: " / ".join(str(int((bg == g).sum())) for g in GAMMAS) + f" / {int((~bg.isin(GAMMAS)).sum())}"  # noqa: E731
    out += ["Best gamma 0 / 1 / 2 / 4 / tie on the 192, by copy (tie 0.01): "
            + "; ".join(f"{c} {hist(best_gamma(Lf[c].loc[mixed], CELL))}" for c in ["old"] + NEW)
            + ". With tie log10 1.25: "
            + "; ".join(f"{c} {hist(best_gamma(Lf[c].loc[mixed], CELL, TIE125))}" for c in ["old"] + NEW) + ".", ""]
    # gamma 2 against gamma 4
    out += ["### Gamma 2 against gamma 4 under `dcfr`'s alpha/beta", "",
            "Geometric mean of NashConv(dcfr:1.5:0:4) / NashConv(dcfr:1.5:0:2); below 1: gamma 4 better.", "",
            "| Floor | Set | `old` | `1` | `up` | `down` | Mean over new copies | 5-95% band (new copies) |", "|---|---|---|---|---|---|---|---|"]
    g24 = {}
    for f in ("f2", "f1"):
        for name, games in (("half A (96)", A), ("half B (96)", B), ("all 192", mixed)):
            vals = [(L[f][c].loc[games, "dcfr:1.5:0:4"] - L[f][c].loc[games, DEFAULT]).mean() for c in ["old"] + NEW]
            m, lo, hi = band(L[f], games, "dcfr:1.5:0:4", DEFAULT, NEW)
            g24[(f, name)] = (m, lo, hi)
            out.append(f"| {f} | {name} | " + " | ".join(r3(v) for v in vals) + f" | {r3(m)} | {r3(lo)} to {r3(hi)} |")
    out += ["", "Topic 06 recorded 0.0131 / 0.0139 of plain CFR's NashConv on half A (gamma 4 ahead, ratio 0.94) and 0.0242 / 0.0216 "
            "on half B (gamma 2 ahead, ratio 1.12).", ""]
    # P1's and min_mixed's correlations per copy
    si, star = T["star_int"], T["star"]
    Al, Bl = S["A_lp"], S["B_lp"]
    out += ["### P1's deciding number and min_mixed's correlation, per copy (cell 1.5/0, tie 0.01, floor f2)", "",
            "| Copy | best gamma vs pure_w (star_int), half B (67) | half A (69) | vs min_mixed (star_int), B | A | vs min_mixed (pdcfr100), B | A |",
            "|---|---|---|---|---|---|---|"]
    for c in ["old"] + NEW:
        bg = best_gamma(Lf[c], CELL)
        out.append(f"| {c} | {f2(sp(bg[Bl], si.pure_w[Bl]))} | {f2(sp(bg[Al], si.pure_w[Al]))} | {f2(sp(bg[Bl], si.min_mixed[Bl]))} | "
                   f"{f2(sp(bg[Al], si.min_mixed[Al]))} | {f2(sp(bg[Bl], T['pdcfr100'].min_mixed[Bl]))} | {f2(sp(bg[Al], T['pdcfr100'].min_mixed[Al]))} |")
    out.append("")
    # P4 per copy
    out += ["### P4's rule and the oracle ceiling, per copy (floor f2)", "",
            "P4's rule as topic 06 fitted it: alpha 1.5, beta 0, gamma by a threshold on cfr1000's pure_w, (tau, G_lo, G_hi) chosen on "
            "half A of the 136 (69) by the geometric mean against `dcfr`, reported on half B (67). `fit old`: fitted on topic 06's run "
            "and applied to each copy; `fit same`: fitted and reported on the same copy. Oracle: each game's best gamma of the four, "
            "against `dcfr`, on half B's 67; `cross`: the gamma chosen on another copy (each ordered pair of new copies, averaged).", "",
            "| Copy | fit old: half-B gain over `dcfr` | losses > 1.01x / > 1.25x (of 67) | fit same: rule | half-B gain | losses > 1.01x | oracle (in-sample) | oracle (cross-copy) |",
            "|---|---|---|---|---|---|---|---|"]
    trait = T["cfr1000"].pure_w
    rel_old = Lf["old"][CELL].sub(Lf["old"][DEFAULT], axis=0)
    fit_old = fit_threshold(trait, rel_old, Al, CELL)
    p4 = {}
    for c in ["old"] + NEW:
        rel = Lf[c][CELL].sub(Lf[c][DEFAULT], axis=0)
        pick = apply_threshold(fit_old, trait, rel, Bl)
        fs = fit_threshold(trait, rel, Al, CELL)
        pick_s = apply_threshold(fs, trait, rel, Bl)
        orc = (rel.loc[Bl, CELL].min(axis=1)).mean()
        if c in NEW:
            cr = []
            for c2 in NEW:
                if c2 == c:
                    continue
                choose = Lf[c2].loc[Bl, CELL].idxmin(axis=1)
                cr.append(np.mean([rel.loc[g, choose[g]] for g in Bl]))
            cross = np.mean(cr)
        else:
            cross = np.nan
        p4[c] = (pick.mean(), orc, cross)
        out.append(f"| {c} | {r3(-pick.mean())}x | {(pick > np.log10(1.01)).sum()} / {(pick > TIE125).sum()} | "
                   f"({fs['tau']:.3g}, {gname(fs['lo'])}, {gname(fs['hi'])}) | {r3(-pick_s.mean())}x | {(pick_s > np.log10(1.01)).sum()} | "
                   f"{r3(-orc)}x | {'n/a' if pd.isna(cross) else r3(-cross) + 'x'} |")
    out += ["", f"Topic 06's fit (on its own run): tau {fit_old['tau']:.3g}, gamma {gname(fit_old['lo'])} below, {gname(fit_old['hi'])} at or above. "
            "Topic 06 recorded 0.91x for the rule and 1.34x for the oracle.", ""]
    return {"changed": changed, "g24": g24, "p4": p4}


def p2_copies(S, L, out):
    """P2's per-game advantages of `dcfr` over plain CFR on the four qualifying games, per copy"""
    if not source("f06-cfr.csv").exists():
        return
    c = split(pd.read_csv(source("f06-cfr.csv")))
    c = c[c.steps == 5000].drop_duplicates(["base", "copy"], keep="last")
    rel = c.nash_conv / c.base.map(S["span"])
    c = c.assign(L=np.log10(np.maximum(rel, FLOORS["f2"])))
    cf = c.pivot_table(index="base", columns="copy", values="L")
    q = ["liars-dice:sides=2:dice=1-1:wild=0", "signal:seed=27", "signal:seed=38", "signal:seed=45"]
    out += ["### P2's qualifying games, per copy (floor f2)", "",
            "`dcfr`'s advantage over plain CFR (NashConv of `cfr` over `dcfr`'s, averages at 5,000), and dcfr:1.5:0:4's. "
            "Topic 06's degenerate median (its own run) was 3.9e6 for `dcfr` and 5.4e10 for dcfr:1.5:0:4; within 10x needs 3.9e5 and 5.4e9.", "",
            "| Game | `dcfr`: old | 1 | up | down | dcfr:1.5:0:4: old | 1 | up | down |", "|---|---|---|---|---|---|---|---|---|"]
    old = L["f2"]["old"]
    for g in q:
        a = [old.loc[g, "cfr"] - old.loc[g, DEFAULT]] + [cf.loc[g, k] - L["f2"][k].loc[g, DEFAULT] for k in NEW]
        b = [old.loc[g, "cfr"] - old.loc[g, "dcfr:1.5:0:4"]] + [cf.loc[g, k] - L["f2"][k].loc[g, "dcfr:1.5:0:4"] for k in NEW]
        out.append(f"| `{g}` | " + " | ".join(f"{10 ** v:.3g}" for v in a) + " | " + " | ".join(f"{10 ** v:.3g}" for v in b) + " |")
    out.append("")


# ---------------------------------------------------------------- follow-up 2


def fu2(S, L, out):
    A, B = S["A"], S["B"]
    out += ["## Follow-up 2: the joint oracle ceiling", "",
            "Rules: the 36 dcfr:A:B:G cells and the predictive family dcfr:2.3:-:G+/predict, G in {0, 1, 2, 4, 5} (G 5 is `pdcfr+`): 41. "
            "The best fixed rule is chosen on half A of the mixed games from topic 06's run (the only copy of all 41 on half A); gains are "
            "the fixed rule's NashConv over the oracle's (each game's best rule), geometric mean over half B's 96. Copies of all 41 on half B: "
            "`old`, `up`, `down`. In-sample: the oracle chooses and is scored on the same copy. Cross-copy: it chooses on one copy and is "
            "scored on another (the honest ceiling, free of rounding luck). Band: in-sample oracle over draws of one copy per game and rule.", ""]
    res = {}
    for f in ("f2", "f1"):
        Lf = L[f]
        for name, rules in (("all 41", ALL41), ("the 36 dcfr cells", DCFR36), ("predictive family (5)", PRED5)):
            fixedA = Lf["old"].loc[A, rules].mean().sort_values()
            fixed = fixedA.index[0]
            copies = ["old", "up", "down"]
            ins = {c: (Lf[c].loc[B, fixed] - Lf[c].loc[B, rules].min(axis=1)).mean() for c in copies}
            cross = {}
            for c1 in copies:
                choose = Lf[c1].loc[B, rules].idxmin(axis=1)
                for c2 in copies:
                    if c1 == c2:
                        continue
                    cross[(c1, c2)] = np.mean([Lf[c2].loc[g, fixed] - Lf[c2].loc[g, choose[g]] for g in B])
            lo, med, hi = oracle_band(Lf, B, rules, fixed, copies)
            # how many games' chosen rule agrees across copies
            ch = pd.concat([Lf[c].loc[B, rules].idxmin(axis=1) for c in copies], axis=1)
            agree = (ch.nunique(axis=1) == 1).sum()
            fixedB = {c: Lf[c].loc[B, rules].mean().idxmin() for c in copies}
            if name == "the 36 dcfr cells":
                res[(f, "pdcfr+ over the 36's oracle")] = {c: (Lf[c].loc[B, PDCFR] - Lf[c].loc[B, rules].min(axis=1)).mean() for c in copies}
            res[(f, name)] = dict(fixed=fixed, ins=ins, cross=cross, band=(lo, med, hi), agree=agree,
                                  second=(fixedA.index[1], fixedA.iloc[1] - fixedA.iloc[0]), fixedB=fixedB)
        out += [f"### Floor {f}", "",
                "| Rules | Best fixed on half A (next, gap in log10) | In-sample: old / up / down | Band of the in-sample oracle (5%, median, 95%) | "
                "Cross-copy: mean (lowest to highest of the 6 pairs) | Games whose oracle rule is the same in all three copies | Best fixed on half B per copy |",
                "|---|---|---|---|---|---|---|"]
        for name in ("all 41", "the 36 dcfr cells", "predictive family (5)"):
            r = res[(f, name)]
            cv = np.array(list(r["cross"].values()))
            out.append(f"| {name} | `{r['fixed']}` (`{r['second'][0]}`, +{r['second'][1]:.2f}) | "
                       + " / ".join(f"{r3(r['ins'][c])}x" for c in ["old", "up", "down"])
                       + f" | {r3(r['band'][0])}x, {r3(r['band'][1])}x, {r3(r['band'][2])}x | {r3(cv.mean())}x ({r3(cv.min())}x to {r3(cv.max())}x) | "
                       f"{r['agree']} of {len(B)} | " + ", ".join(f"{c} `{r['fixedB'][c]}`" for c in ["old", "up", "down"]) + " |")
        v = res[(f, "pdcfr+ over the 36's oracle")]
        out += ["", "`pdcfr+` against the oracle over the 36 dcfr cells, half B (geometric mean of NashConv(pdcfr+) / NashConv(oracle)): "
                + ", ".join(f"{c} {r3(v[c])}" for c in ["old", "up", "down"]) + ".", ""]
    out += ["The prediction: the joint oracle (all 41) gains at most 2x over the best fixed rule on half B; against: more than 3x.", ""]
    # topic 06's first surprise (the alpha/beta cell sets the best gamma) on the copies
    out += ["Topic 06's first surprise on the copies: best gamma 0 / 1 / 2 / 4 / tie per alpha/beta cell on half B's 96 (tie 0.01, floor f2).", "",
            "| Cell | old | up | down |", "|---|---|---|---|"]
    hist = lambda bg: " / ".join(str(int((bg == g).sum())) for g in GAMMAS) + f" / {int((~bg.isin(GAMMAS)).sum())}"  # noqa: E731
    for a in t06.ALPHAS:
        for b in t06.BETAS:
            rules = [f"dcfr:{a}:{b}:{g}" for g in GAMMAS]
            out.append(f"| {a}/{b} | " + " | ".join(hist(best_gamma(L["f2"][c].loc[B], rules)) for c in ["old", "up", "down"]) + " |")
    rules = [f"dcfr:2.3:-:{g}+/predict" for g in GAMMAS]
    out += [f"| predictive (G 0-4) | " + " | ".join(hist(best_gamma(L["f2"][c].loc[B], rules)) for c in ["old", "up", "down"]) + " |", ""]
    return res


# ---------------------------------------------------------------- follow-up 3


def fu3(S, new, L, out):
    A, B = S["A"], S["B"]
    span = S["span"]
    p = new[(new.rule == PDCFR) & (new.steps >= 100) & (new.steps <= 1000)].drop_duplicates(["base", "copy", "steps"], keep="last")
    rows = []
    for (g, c), x in p.groupby(["base", "copy"]):
        x = x.sort_values("steps")
        t = x.steps.to_numpy(float)
        rel = x.nash_conv_last.to_numpy() / span[g]
        row = {"game": g, "copy": c, "points": len(t), "nc100": rel[0], "nc1000": rel[-1]}
        for f, lo in FLOORS.items():
            y = np.log10(np.maximum(rel, lo))
            row[f"slope_{f}"] = np.polyfit(np.log10(t), y, 1)[0]
            row[f"linslope_{f}"] = np.polyfit(t / 1000, y, 1)[0]  # decades per 1,000 iterations
            above = rel > lo
            # up to the first checkpoint at the floor (at least 3 points), as a check
            k = int(np.argmin(above)) if not above.all() else len(t)
            row[f"slope_pre_{f}"] = np.polyfit(np.log10(t[:k]), y[:k], 1)[0] if k >= 3 else np.nan
            row[f"floor100_{f}"] = rel[0] <= lo
        rows.append(row)
    tr = pd.DataFrame(rows)
    tr.to_csv(RESULTS / "f06-fu3.csv", index=False, float_format="%.6g")
    out += ["## Follow-up 3: a dynamics trait for gamma", "",
            "`pdcfr+`'s last iterate (`lab run`'s nash_conv_last) at its checkpoints from 100 to 1,000 (16 a decade, 17 points), on each "
            "new copy; the trait is the least-squares slope of log10 relative NashConv against log10 iterations (floored as the scores), "
            "and alongside it the slope against iterations (decades per 1,000 iterations). Games at the floor by 100 are left out of the "
            "correlations. Outcome: the best gamma in `dcfr`'s cell (1.5/0) on the same copy; the threshold rule (topic 06's P4 fit, "
            "with the floor-by-100 games given their own gamma, also chosen on half A) is scored against `dcfr` on half B. "
            "Per-game data: results/f06-fu3.csv.", ""]
    res = {}
    for f in ("f2", "f1"):
        Lf = L[f]
        out += [f"### Floor {f}", "",
                "| Copy | At the floor by 100 (A / B) | Spearman, log-log slope vs best gamma: half A | half B | log-linear slope: A | B | "
                "slope up to the floor: A | B | NC at 100: A | B | rule (tau, lo, hi; floor games) | half-B gain over `dcfr` | losses > 1.01x / > 1.25x (of 96) | oracle |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in NEW:
            x = tr[tr["copy"] == c].set_index("game")
            bg = best_gamma(Lf[c], CELL)
            fl = x[f"floor100_{f}"].astype(bool)
            Ak = [g for g in A if not fl[g]]
            Bk = [g for g in B if not fl[g]]
            s = x[f"slope_{f}"]
            ls = x[f"linslope_{f}"]
            pre = x[f"slope_pre_{f}"]
            n100 = np.log10(x.nc100.clip(lower=FLOORS[f]))
            rel = Lf[c][CELL].sub(Lf[c][DEFAULT], axis=0)
            extra = set(fl.index[fl])
            fit = fit_threshold(s, rel, A, CELL, extra=extra)
            pick = apply_threshold(fit, s, rel, B, extra=extra)
            orc = rel.loc[B, CELL].min(axis=1).mean()
            res[(f, c)] = dict(rA=sp(bg[Ak], s[Ak]), rB=sp(bg[Bk], s[Bk]), gain=pick.mean(), loss=(pick > np.log10(1.01)).sum(),
                               loss125=(pick > TIE125).sum(), fit=fit, nA=len(Ak), nB=len(Bk), lA=sp(bg[Ak], ls[Ak]), lB=sp(bg[Bk], ls[Bk]))
            out.append(f"| {c} | {fl[A].sum()} / {fl[B].sum()} | {f2(sp(bg[Ak], s[Ak]))} (n {len(Ak)}) | {f2(sp(bg[Bk], s[Bk]))} (n {len(Bk)}) | "
                       f"{f2(sp(bg[Ak], ls[Ak]))} | {f2(sp(bg[Bk], ls[Bk]))} | {f2(sp(bg[Ak], pre[Ak]))} | {f2(sp(bg[Bk], pre[Bk]))} | "
                       f"{f2(sp(bg[Ak], n100[Ak]))} | {f2(sp(bg[Bk], n100[Bk]))} | "
                       f"({fit['tau']:.3g}, {gname(fit['lo'])}, {gname(fit['hi'])}; {gname(fit['extra'])}) | {r3(-pick.mean())}x | "
                       f"{(pick > np.log10(1.01)).sum()} / {(pick > TIE125).sum()} | {r3(-orc)}x |")
        out.append("")
    # robust version: slope averaged over copies, best gamma from the mean score over copies
    out += ["Over the copies (floor f2): the slope averaged over the three copies, the best gamma from the mean of the three copies' scores "
            "(tie 0.01, and log10 1.25), games at the floor by 100 in any copy left out:", ""]
    Lf = L["f2"]
    mean_L = sum(Lf[c][CELL] for c in NEW) / 3
    s = tr.groupby("game").slope_f2.mean()
    ls = tr.groupby("game").linslope_f2.mean()
    fl = tr.groupby("game").floor100_f2.any()
    for tname, tie in (("0.01", TIE), ("log10 1.25", TIE125)):
        bg = best_gamma(mean_L, CELL, tie)
        Ak = [g for g in A if not fl[g]]
        Bk = [g for g in B if not fl[g]]
        lo, hi = t06.boot_ci(bg[Bk], s[Bk])
        out.append(f"- tie {tname}: log-log slope {f2(sp(bg[Ak], s[Ak]))} (A, n {len(Ak)}), {f2(sp(bg[Bk], s[Bk]))} (B, n {len(Bk)}; "
                   f"90% bootstrap {lo:+.2f} to {hi:+.2f}); log-linear slope {f2(sp(bg[Ak], ls[Ak]))} (A), {f2(sp(bg[Bk], ls[Bk]))} (B).")
        res[("mean", tname)] = (sp(bg[Ak], s[Ak]), sp(bg[Bk], s[Bk]), lo, hi)
    f1000 = tr.assign(at=tr.nc1000 <= FLOORS["f2"]).groupby("copy").at.sum()
    out += ["", "Games whose `pdcfr+` last iterate is at the floor (f2) by 1,000: " + ", ".join(f"{c} {int(f1000[c])}" for c in NEW)
            + " of 192."]
    sl = s[[g for g in S["mixed"] if not fl[g]]]
    out += ["", f"Slopes (log-log, f2, mean over copies, games not at the floor by 100): median {sl.median():+.2f}, quartiles "
            f"{sl.quantile(.25):+.2f} to {sl.quantile(.75):+.2f}; spread over copies (max - min) median "
            f"{(tr.groupby('game').slope_f2.max() - tr.groupby('game').slope_f2.min()).median():.3f}.", "",
            "The prediction: Spearman at least 0.4 on both halves, and the threshold rule gains at least 1.1x over `dcfr` on half B "
            "with losses on under a quarter of games (24 of 96); against: under 0.2.", ""]
    return res, tr


# ---------------------------------------------------------------- follow-up 5


def fu5(S, L, LL, T, out):
    t3 = pd.read_csv(source("t03-runs.csv"))
    t3 = t3[t3.rule == "pdcfr+"].set_index("game")
    lp = set(S["lp"])
    ov = sorted(g for g in t3.index if g in lp)
    settled = [g for g in ov if t3.t_settle[g] <= t3.iterations[g] * 2 / 3]
    si = T["star_int"]
    Lf, LLf = L["f2"], LL["f2"]
    mean_L = sum(Lf[c][CELL] for c in NEW) / 3
    bg_mean = best_gamma(mean_L, CELL)
    last_mean = sum(LLf[c][DEFAULT] for c in NEW) / 3  # dcfr's last iterate, log10, mean over copies
    logT = np.log10(t3.t_settle.clip(lower=1))
    out += ["## Follow-up 5: is min_mixed a proxy for settling time?", "",
            f"Games in both the 136 and topic 03's 58 LP-solvable stalled games: {len(ov)}; of them settled under `pdcfr+` "
            f"(topic 03's T_settle at most 2/3 of the run, as topic 03's follow-up 6): {len(settled)}. Best gamma: cell 1.5/0, tie 0.01, "
            "from the mean of the three new copies' scores (and per copy). Controls: `dcfr`'s last-iterate log10 relative NashConv "
            "at 5,000 (mean over the copies) and topic 03's log10 T_settle (`pdcfr+`, results/t03-runs.csv). Partial correlations "
            "are Pearson correlations of rank residuals after least squares on the controls' ranks (topic 03's follow-up 6).", ""]
    res = {}

    def block(games, label, bg, mm_name="min_mixed (star_int)", mm=si.min_mixed):
        rows = []
        for cname, controls in (("nothing", []), ("dcfr's last iterate", [last_mean]), ("log T_settle", [logT]),
                                ("both", [last_mean, logT])):
            v, n = partial(bg.reindex(games).reset_index(drop=True), mm.reindex(games).reset_index(drop=True),
                           [c.reindex(games).reset_index(drop=True) for c in controls])
            lo, hi = partial_boot(bg.reindex(games).reset_index(drop=True), mm.reindex(games).reset_index(drop=True),
                                  [c.reindex(games).reset_index(drop=True) for c in controls])
            rows.append((cname, v, n, lo, hi))
        return rows

    out += ["| Games | Best gamma from | min_mixed at | controlling for nothing | dcfr's last iterate | log T_settle | both |", "|---|---|---|---|---|---|---|"]
    sets = [("settled overlap", settled), ("all overlap (T_settle censored for unsettled)", ov),
            ("all overlap without signal:seed=30", [g for g in ov if g != "signal:seed=30"])]
    for label, games in sets:
        for bname, bg in [("mean of copies", bg_mean)] + [(f"copy {c}", best_gamma(Lf[c], CELL)) for c in NEW] + [("topic 06's run", best_gamma(Lf["old"], CELL))]:
            for mname, mm in (("star_int", si.min_mixed), ("pdcfr100", T["pdcfr100"].min_mixed)):
                if bname != "mean of copies" and mname != "star_int":
                    continue
                rows = block(games, label, bg, mm=mm)
                res[(label, bname, mname)] = rows
                out.append(f"| {label} (n {rows[0][2]}) | {bname} | {mname} | "
                           + " | ".join(f"{v:+.2f} ({lo:+.2f} to {hi:+.2f})" for _, v, n, lo, hi in rows) + " |")
    # the other way round: settling time with the best gamma, given min_mixed
    rev = []
    for label, games in sets[:2]:
        v, n = partial(bg_mean.reindex(games).reset_index(drop=True), logT.reindex(games).reset_index(drop=True),
                       [si.min_mixed.reindex(games).reset_index(drop=True)])
        lo, hi = partial_boot(bg_mean.reindex(games).reset_index(drop=True), logT.reindex(games).reset_index(drop=True),
                              [si.min_mixed.reindex(games).reset_index(drop=True)])
        v0, _ = partial(bg_mean.reindex(games).reset_index(drop=True), logT.reindex(games).reset_index(drop=True), [])
        rev.append(f"{label} (n {n}): {v0:+.2f} plain, {v:+.2f} given min_mixed ({lo:+.2f} to {hi:+.2f})")
        res[("rev", label)] = (v0, v, lo, hi, n)
    out += ["", "The other way round, log T_settle with the best gamma (mean of copies): " + "; ".join(rev) + ".",
            f"signal:seed=30 is in the overlap but not settled (T_settle {int(t3.t_settle['signal:seed=30'])} of "
            f"{int(t3.iterations['signal:seed=30'])}).", ""]
    # on all 136: control for dcfr's last iterate only
    out += ["", "On the 136 (and per half), controlling for `dcfr`'s last iterate only (best gamma from the mean of the copies):", "",
            "| Games | n | min_mixed (star_int) with best gamma | controlling for dcfr's last iterate | min_mixed with dcfr's last iterate | best gamma with dcfr's last iterate |",
            "|---|---|---|---|---|---|"]
    for label, games in (("the 136", sorted(lp & set(S["mixed"]))), ("half A (69)", S["A_lp"]), ("half B (67)", S["B_lp"])):
        v0, n = partial(bg_mean.reindex(games).reset_index(drop=True), si.min_mixed.reindex(games).reset_index(drop=True), [])
        v1, _ = partial(bg_mean.reindex(games).reset_index(drop=True), si.min_mixed.reindex(games).reset_index(drop=True),
                        [last_mean.reindex(games).reset_index(drop=True)])
        lo, hi = partial_boot(bg_mean.reindex(games).reset_index(drop=True), si.min_mixed.reindex(games).reset_index(drop=True),
                              [last_mean.reindex(games).reset_index(drop=True)])
        res[("lp", label)] = (v0, v1, lo, hi, n)
        out.append(f"| {label} | {n} | {v0:+.2f} | {v1:+.2f} ({lo:+.2f} to {hi:+.2f}) | {f2(sp(si.min_mixed[games], last_mean[games]))} | "
                   f"{f2(sp(bg_mean[games], last_mean[games]))} |")
    # how min_mixed relates to T_settle and delta_b
    out += ["", f"On the settled overlap ({len(settled)}): Spearman of min_mixed (star_int) with log T_settle {f2(sp(np.log10(si.min_mixed[settled]), logT[settled]))}, "
            f"with topic 03's delta_b {f2(sp(si.min_mixed[settled], t3.delta_b[settled]))}; best gamma (mean of copies) with log T_settle "
            f"{f2(sp(bg_mean[settled], logT[settled]))}, with dcfr's last iterate {f2(sp(bg_mean[settled], last_mean[settled]))}; "
            f"log T_settle with dcfr's last iterate {f2(sp(logT[settled], last_mean[settled]))}. "
            f"Best gamma (mean of copies) 0 / 1 / 2 / 4 / tie on the settled overlap: "
            + " / ".join(str(int((bg_mean[settled] == g).sum())) for g in GAMMAS) + f" / {int((~bg_mean[settled].isin(GAMMAS)).sum())}.", "",
            "The prediction: min_mixed's correlation (about -0.4) weakens to between -0.2 and 0 once settling is controlled for; "
            "against: it stays at -0.35 or stronger.", ""]
    return res, settled


# ---------------------------------------------------------------- follow-up 4


def fu4(S, out):
    six = pd.read_csv(source("f06-pure.csv"))
    ctl = pd.read_csv(source("f06-pure-control.csv"))
    ctl = ctl[ctl.pure_from != "none"].copy()
    seqs = pd.read_csv(source("f06-pure-seqs.csv"))
    cseqs = pd.read_csv(source("f06-pure-control-seqs.csv"))
    for d, s in ((six, seqs), (ctl, cseqs)):
        w = (s.hi - s.lo)
        wide3 = s.assign(w=w)[w > 1e-3].groupby("game").size()
        d["free3"] = d.game.map(wide3).fillna(0).astype(int)
        d["fam"] = d.game.str.split(":").str[0]
    out += ["## Follow-up 4: why the six pure-equilibrium games don't lock in", "",
            "experiments/f06_pure.py: the pure point from topic 06's local search; each sequence's range over the player's equilibrium "
            "set (value held within 1e-9 x range); topic 03's counterfactual gaps at the pure point (ties: gap at most 1e-11 x range, "
            "at infosets the point reaches by its own play; `live`: the infoset's opponent-and-chance reach at the point is above 1e-9); "
            "plain CFR (topic 03's engine) for 5,000 iterations. Control: the degenerate games with at most 200 sequences a player "
            f"({len(ctl)} with a pure point found by the same search; `goofspiel:4:info=winners+depth:6` has none found).", "",
            "| Game | Free sequences (range > 1e-6) P1 / P2 | of them > 1e-3 | Dimension, lower bound, P1 / P2 | Unplayed reached actions | "
            "exact ties (live) | smallest live gap above a tie | CFR last iterate at 5,000: NashConv / L1 to the equilibrium set / L1 to the pure point | "
            "lab `cfr` (topic 06's run) last iterate |",
            "|---|---|---|---|---|---|---|---|---|"]
    for _, r in six.iterrows():
        out.append(f"| `{r.game}` | {r.free_p1} / {r.free_p2} | {r.free3} | {r.dim_lb_p1} / {r.dim_lb_p2} | {r.unplayed_p1 + r.unplayed_p2} | "
                   f"{r.ties} ({r.ties_live}) | {np.nanmin([r.min_gap_live_above_tie_p1, r.min_gap_live_above_tie_p2]):.3g} | "
                   f"{r.cfr_last_nc:.2g} / {r.cfr_last_dist_eq:.3g} / {r.cfr_last_dist_pure:.3g} | {r.t06_cfr_last_nc:.2g} |")
    if source("f06-cfr.csv").exists():
        c = split(pd.read_csv(source("f06-cfr.csv")))
        c = c[(c.steps == 5000) & c.base.isin(six.game)]
        c["rel"] = c.nash_conv_last / c.base.map(S["span"])
        P = c.pivot_table(index="base", columns="copy", values="rel")
        out += ["", "Lab `cfr`'s last iterate at 5,000 on the five copies of results/f06-cfr.csv (relative NashConv; copies below 1e-12):", ""]
        for g in six.game:
            v = P.loc[g]
            out.append(f"- `{g}`: {v.min():.2g} to {v.max():.2g}; {int((v < 1e-12).sum())} of {len(v)} copies below 1e-12.")
    iso6 = int(six.isolated.astype(bool).sum())
    tie6 = int((six.ties_live > 0).sum())
    cond6 = int(((~six.isolated.astype(bool)) | (six.min_gap <= 1e-6)).sum())
    out += ["", f"The six: isolated {iso6} of 6; an exact tie at a live infoset on {tie6} of 6; the prediction's condition (not isolated, "
            f"or an unplayed action with gap under 1e-6) on {cond6} of 6.", "",
            "Control (degenerate games, plain CFR's last iterate locks in), by family:", "",
            "| Family | Games | Not isolated (range > 1e-6) | Not isolated (range > 1e-3) | Exact tie at a live infoset | Prediction's condition holds |",
            "|---|---|---|---|---|---|"]
    for fam, g in list(ctl.groupby("fam")) + [("all", ctl)]:
        ni = (~g.isolated.astype(bool))
        ni3 = g.free3 > 0
        cond = ni | (g.min_gap <= 1e-6)
        out.append(f"| {fam} | {len(g)} | {ni.sum()} | {ni3.sum()} | {(g.ties_live > 0).sum()} | {cond.sum()} |")
    sig = ctl[ctl.fam == "signal"]
    out += ["", f"Same families as the six: signal {len(sig)} degenerate games, not isolated on {(~sig.isolated.astype(bool)).sum()}, live tie on "
            f"{(sig.ties_live > 0).sum()}; liars-dice {int((ctl.fam == 'liars-dice').sum())}, not isolated on "
            f"{int((~ctl[ctl.fam == 'liars-dice'].isolated.astype(bool)).sum())}.", ""]
    return six, ctl


def cfr_copies(S, out):
    """E4's degenerate test (plain CFR's last iterate below 1e-12 x range at 5,000) on the copies"""
    if not source("f06-cfr.csv").exists():
        return None
    c = split(pd.read_csv(source("f06-cfr.csv")))
    c = c[c.steps == 5000].drop_duplicates(["base", "copy"], keep="last")
    c["rel"] = c.nash_conv_last / c.base.map(S["span"])
    P = c.pivot_table(index="base", columns="copy", values="rel")
    deg0 = pd.Series(False, index=P.index)
    deg0[S["deg"]] = True
    D = P < 1e-12
    copies = [k for k in ["1", "up", "down", "up3", "down3"] if k in D.columns]
    n_deg = D[copies].sum(axis=1)
    flip = (n_deg > 0) & (n_deg < len(copies))
    vs_e4 = D[copies].ne(deg0, axis=0).any(axis=1)
    out += ["## E4's degenerate test on rounding copies", "",
            f"Plain `cfr`, 5,000 iterations, full passes, all {len(P)} games, copies {', '.join(copies)} (results/f06-cfr.csv). A game is "
            "degenerate when the last iterate's relative NashConv is below 1e-12 (analysis/e4.py).", "",
            "| Copy | Degenerate | Differs from E4's split |", "|---|---|---|"]
    for k in copies:
        out.append(f"| {k} | {int(D[k].sum())} | {int((D[k] != deg0).sum())} |")
    out += ["", f"Games whose class depends on the copy: {int(flip.sum())}; games where some copy differs from E4's split: {int(vs_e4.sum())}.", ""]
    if vs_e4.any():
        out += ["| Game | E4's class | Copies degenerate | Last iterate per copy |", "|---|---|---|---|"]
        for g in P.index[vs_e4]:
            out.append(f"| `{g}` | {'degenerate' if deg0[g] else 'mixed'} | {int(n_deg[g])} of {len(copies)} | "
                       + ", ".join(f"{k} {P.loc[g, k]:.2g}" for k in copies) + " |")
        out.append("")
    return dict(flip=int(flip.sum()), vs_e4=int(vs_e4.sum()), games=list(P.index[vs_e4]), n=len(P))


def main():
    S = t06.sets()
    tr = pd.read_csv(source("t06-traits.csv"))
    T = {p: g.set_index("game") for p, g in tr.groupby("profile")}
    new, L, LL = load(S)
    out = ["# Topic 06 follow-ups", "", "Written by analysis/f06_followups.py. " + __doc__.split("\n\n", 2)[2].replace("\n", " "), ""]
    fu1(S, L, LL, T, out)
    p2_copies(S, L, out)
    have_grid = all(set(ALL41) <= set(L["f2"][c].columns) and set(S["B"]) <= set(L["f2"][c].index)
                    and not L["f2"][c].loc[S["B"], ALL41].isna().any().any() for c in ("up", "down"))
    if not have_grid:
        out += ["(Follow-up 2's copies are not complete yet.)", ""]
    if have_grid:
        fu2(S, L, out)
    fu3(S, new, L, out)
    fu5(S, L, LL, T, out)
    fu4(S, out)
    cfr_copies(S, out)
    (RESULTS / "f06-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "f06-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
