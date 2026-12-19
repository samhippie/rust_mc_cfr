"""Topic 05's tables: is relevant hidden information the source of difficulty?

    python analysis/t05_hidden.py

Reads results/t05-{lp,full,sampled,p4,p4-runs,p4-checks,p5}.csv (experiments/t05_hidden.py),
topic 04's results/t04-{reveal,infosets}.csv, topic 02's results/t02-infosets.csv,
results/sharpness.csv and E9's results/e9-full.csv.gz. Writes results/t05-tables.md,
results/t05-levels.csv (P1's ladder table) and gzips the raw CSVs.

Definitions fixed before any result was looked at:
- P1. A ladder's outcome is monotone if, along its levels, at most one step goes the wrong
  way by more than a factor of 2 (0.3 decades), and the last level is at least 10 times
  better than the first. NashConv values at or below 1e-13 of the range count as solved and
  equal (E12's floor). Sharpness should rise, NashConv fall. A family is monotone if its
  primary instance is monotone in both sharpness and `pdcfr+`'s NashConv; P1 holds if 4 of
  the 5 families are. NashConv is the better of the average and the last iterate, over the
  range, after 5,000 iterations (the sampled runs: geometric mean over 8 seeds at 10^8
  nodes). The strict version allows no wrong-way step beyond 0.3 decades.
- P2. Per game, the reach-weighted mean local EVPI(I) at the interior equilibrium (topic
  04's per-infoset EVPI, infosets with two or more actions reached above 1e-9, weighted by
  their reach), over the range. Partial Spearman with log sharpness given log(total
  sequences): Spearman of the residuals after regressing both ranks on the size's rank.
- P3. Per game, topic 02's infosets with a defined punishability (at least one direction
  that leaves the equilibrium set) and a local EVPI (the opponent reaches them). The least
  punishable 10% (rounded up) "have higher relevance than the median infoset" when their
  median EVPI is above the median EVPI over all those infosets.
- P4. A game "keeps its mixing" when the revealed version is not degenerate (E4's test:
  `cfr`'s last iterate above 1e-12 of the range at 5,000) and its sharpness is within 3
  times the original's. P4 holds if that is true of at least two thirds of the games with
  private state.
- P5. The penalty is removed if plain MCCFR's NashConv at every refine level is no worse
  than on Leduc (geometric-mean ratio at most 1.1), where reveal:0.1 to 0.9 are worse; the gain
  is kept if `dcfr:2:0.5:1`'s ratio to plain MCCFR falls below Leduc's at the refine levels.
"""

import gzip
import importlib.util
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402

_spec = importlib.util.spec_from_file_location("t05_experiment", ROOT / "experiments" / "t05_hidden.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)

SOLVED = 1e-13
TOL = 0.3  # decades
RAW = ["t05-gcheck.csv", "t05-margins.csv", "t05-lp.csv", "t05-full.csv", "t05-sampled.csv", "t05-p4.csv", "t05-p4-runs.csv", "t05-p4-checks.csv",
       "t05-p5.csv", "t05-levels.csv"]


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def read(name):
    p = source(name)
    return pd.read_csv(p) if p.exists() else None


def spearman(a, b):
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    ok = a.notna() & b.notna()
    if ok.sum() < 4:
        return np.nan, int(ok.sum())
    return float(spearmanr(a[ok], b[ok])[0]), int(ok.sum())


def partial(x, y, z):
    """Spearman of x and y given z: the ranks' residuals after regressing on z's rank"""
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float), "z": np.asarray(z, float)}).dropna().rank()
    if len(d) < 5:
        return np.nan, len(d)
    res = {}
    for c in ("x", "y"):
        A = np.column_stack([np.ones(len(d)), d.z])
        beta = np.linalg.lstsq(A, d[c], rcond=None)[0]
        res[c] = d[c] - A @ beta
    return float(np.corrcoef(res["x"], res["y"])[0, 1]), len(d)


def f2(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}"


def e(v, digits=1):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}e}"


def corpus():
    """The 136 games with sharpness, size, E9's pdcfr+ outcome, family and half"""
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    d = pd.read_csv(RESULTS / "e9-full.csv.gz")
    d = d[d.rule == "pdcfr+"]
    last = d.loc[d.groupby("game").steps.idxmax()].set_index("game")
    s["avg"] = np.log10(np.maximum(last.nash_conv / s.range, 1e-16))
    s["log_sharp"] = np.log10(s.sharpness)
    s["log_size"] = np.log10(s.sequences_p1 + s.sequences_p2)
    t = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    s["family"] = s.index.map(t)
    A, B = e10.halves(sorted(d.game.unique()))  # E9's split of its games, restricted to the 136 (69 / 67)
    s["half"] = ["A" if g in set(A) else "B" if g in set(B) else "?" for g in s.index]
    return s


# ---------------------------------------------------------------- P1


def monotone(values, up, solved=None):
    """(wrong-way steps beyond TOL, net change in decades in the right direction)"""
    v = np.asarray(values, float)
    if solved is not None:
        v = np.maximum(v, solved)  # also catches exact zeros and rounding below zero
    v = np.log10(v)
    sign = 1.0 if up else -1.0
    steps = sign * np.diff(v)
    return int((steps < -TOL).sum()), float(sign * (v[-1] - v[0]))


def verdict(values, up, solved=None):
    values = np.asarray(values, float)
    if np.isnan(values).any():
        values = values[~np.isnan(values)]
        if len(values) < 3:
            return "missing", np.nan, np.nan
    if solved is not None and values[0] <= solved:
        return "floor", 0, 0.0  # already solved at level 0: NashConv can't fall, untestable
    bad, net = monotone(values, up, solved)
    ok = bad <= 1 and net >= 1.0
    strict = bad == 0 and net >= 1.0
    return ("strict" if strict else "yes" if ok else "no"), bad, net


def level_table():
    lv = X.levels()
    lp = read("t05-lp.csv")
    full = read("t05-full.csv")
    samp = read("t05-sampled.csv")
    if lp is not None:
        lv = lv.merge(lp.drop_duplicates("game", keep="last"), on="game", how="left")
    if full is not None:
        f = full.sort_values("steps").groupby(["game", "rule"]).tail(1).copy()
        f["best"] = f[["nash_conv", "nash_conv_last"]].min(axis=1)
        for rule, tag in [("pdcfr+", "pdcfr"), (X.RSPARSE, "rsparse"), ("cfr", "cfr")]:
            sub = f[f.rule == rule].set_index("game")
            lv[f"{tag}_best"] = lv.game.map(sub.best)
            lv[f"{tag}_avg"] = lv.game.map(sub.nash_conv)
            lv[f"{tag}_last"] = lv.game.map(sub.nash_conv_last)
    if samp is not None:
        s = samp.sort_values("touches").groupby(["game", "seed"]).tail(1).copy()
        s["best"] = s[["nash_conv", "nash_conv_last"]].min(axis=1)
        s = s[s.touches >= X.TOUCHES * 0.999]
        g = s.groupby("game").best.agg(lambda x: float(np.exp(np.log(np.maximum(x, 1e-300)).mean())))
        lv["sampled"] = lv.game.map(g)
        lv["sampled_seeds"] = lv.game.map(s.groupby("game").size())
    if "range" in lv:
        for c in ("pdcfr_best", "pdcfr_avg", "pdcfr_last", "rsparse_best", "cfr_last", "sampled"):
            if c in lv:
                lv[c] = lv[c] / lv["range"]
        lv["degenerate"] = (lv["cfr_last"] < 1e-12) if "cfr_last" in lv else np.nan
        g_cols = [c for c in lv.columns if c.startswith("G_min_p") and c.endswith("_0")]
        lv["G_root"] = lv[g_cols].sum(axis=1, min_count=1) if g_cols else np.nan
        e_cols = [c for c in lv.columns if c.startswith("G_min_p") and c.endswith("_e1")]
        lv["G_e1"] = lv[e_cols].sum(axis=1, min_count=1) if e_cols else np.nan
    lv.to_csv(RESULTS / "t05-levels.csv", index=False)
    return lv


def p1(out, lv):
    out += ["## P1. Dose-response along information ladders", "",
            "Each ladder is a chain of levels, each refining the one before for both players (same tree, finer "
            "infosets). Level 0 is the original game. Columns: total sequences; sharpness (analysis/sharpness.py); "
            "E12's margin (smallest shortfall of an unplayed action at the LP vertex; ties within 1e-11 counted); G "
            "at the root (G_min, WHAT = all, both players summed) and at the last decisions (e1; players with one "
            "decision a path left out); reach-weighted local EVPI at star_int; share of mixed reached infosets at "
            "star_int; degenerate = `cfr`'s last iterate below 1e-12 at 5,000 (E4); NashConv over the range, better "
            "of average and last iterate, at 5,000 iterations for `pdcfr+` and R/sparse; the sampled default with "
            "/predict (geometric mean over 8 seeds at 1e8 nodes).", ""]
    if "sharpness" not in lv:
        out += ["(no LP results yet)", ""]
        return pd.DataFrame()
    verdicts = []
    for (family, inst), sub in lv.groupby(["family", "instance"], sort=False):
        sub = sub.sort_values("level")
        primary = bool(sub.primary.iloc[0])
        out += [f"### {family}: `{inst}`" + (" (primary)" if primary else " (replicate)"), "",
                "| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | "
                "`pdcfr+` | R/sparse | Sampled |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            name = r.game.replace(inst, "…", 1) if r.level > 0 and r.game.startswith(inst) else r.game
            seqs = int(r.seqs_p1 + r.seqs_p2) if pd.notna(r.get("seqs_p1")) else "–"
            ties = int(r.margin_ties) if pd.notna(r.get("margin_ties")) else "–"
            out.append(f"| {r.level} | `{name}` | {seqs} | {e(r.get('sharpness'))} | {e(r.get('margin'))} ({ties}) | "
                       f"{e(r.get('G_root'), 2)} | {e(r.get('G_e1'), 2)} | {e(r.get('evpi_rw'), 2)} | "
                       f"{r.get('mixed_share', np.nan):.2f} | {'yes' if r.get('degenerate') is True else 'no'} | "
                       f"{e(r.get('pdcfr_best'))} | {e(r.get('rsparse_best'))} | {e(r.get('sampled'))} |")
        row = {"family": family, "instance": inst, "primary": primary}
        for col, up, solved, tag in [("sharpness", True, None, "sharp"), ("pdcfr_best", False, SOLVED, "pdcfr"),
                                     ("rsparse_best", False, SOLVED, "rsparse"), ("sampled", False, SOLVED, "sampled"),
                                     ("margin", True, None, "margin"), ("G_root", False, None, "G")]:
            if col not in sub:
                continue
            vals = sub[col].to_numpy(float)
            if col == "G_root":  # G falls to 0 at perfect information: compare with a floor
                vals = np.maximum(vals, 1e-12)
            v, bad, net = verdict(vals, up, solved)
            row[tag] = v
            row[f"{tag}_bad"] = bad
            row[f"{tag}_net"] = net
            rho, _ = spearman(sub.level, np.maximum(vals, solved or -np.inf))
            row[f"{tag}_rho"] = rho
            # without the perfect-information end
            v2, bad2, net2 = verdict(vals[:-1], up, solved)
            row[f"{tag}_noend"] = v2
            row[f"{tag}_noend_net"] = net2
        verdicts.append(row)
        out.append("")
    v = pd.DataFrame(verdicts)
    out += ["### Verdicts per ladder", "",
            "Monotone: at most one wrong-way step beyond 0.3 decades and a net change of at least 1 decade the right "
            "way (strict: no wrong-way step). NashConv at or below 1e-13 of the range counts as solved (values "
            "clamped there); 'floor' = already solved at level 0, so NashConv cannot fall (untestable). Net change "
            "in decades in brackets; Spearman of level against the outcome after it. 'Without the end' drops the last "
            "(perfect-information) level.", "",
            "| Family | Instance | Sharpness | `pdcfr+` | R/sparse | Sampled | Sharpness, without the end | `pdcfr+`, without the end | "
            "G falls | Margin rises |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        cell = lambda t: f"{r.get(t, '–')} ({r.get(t + '_net', np.nan):+.1f}; ρ {f2(r.get(t + '_rho'))})"  # noqa: E731
        out.append(f"| {r.family} | `{r.instance}`{' (primary)' if r.primary else ''} | {cell('sharp')} | {cell('pdcfr')} | "
                   f"{cell('rsparse')} | {cell('sampled')} | {r.get('sharp_noend')} ({r.get('sharp_noend_net', np.nan):+.1f}) | "
                   f"{r.get('pdcfr_noend')} ({r.get('pdcfr_noend_net', np.nan):+.1f}) | {cell('G')} | {cell('margin')} |")
    prim = v[v.primary]
    both = prim[prim.sharp.isin(["yes", "strict"]) & prim.pdcfr.isin(["yes", "strict"])]
    rep = v[~v.primary]
    both_r = rep[rep.sharp.isin(["yes", "strict"]) & rep.pdcfr.isin(["yes", "strict"])]
    out += ["", f"**Primary instances monotone in both sharpness and `pdcfr+`: {len(both)} of {len(prim)} families** "
            f"({', '.join(both.family) or 'none'}). Replicates: {len(both_r)} of {len(rep)} "
            f"({', '.join(both_r.family) or 'none'}).", ""]
    for tag, name in [("sharp", "sharpness"), ("pdcfr", "`pdcfr+`"), ("rsparse", "R/sparse"), ("sampled", "sampled")]:
        c = prim[tag].value_counts().to_dict()
        out.append(f"- {name}, primary instances: " + ", ".join(f"{k} {n}" for k, n in sorted(c.items())))
    out.append("")
    # degenerate levels before perfect information, and sharpness at degenerate levels
    deg = lv[lv.degenerate.astype(bool)]
    first = lv[lv.degenerate.astype(bool)].groupby("instance")["level"].min()
    last = lv.groupby("instance")["level"].max()
    out += ["**Where each ladder turns degenerate** (first level with a pure equilibrium by E4's test; the last level "
            "is perfect information):", ""]
    for inst in lv.instance.unique():
        out.append(f"- `{inst}`: level {first.get(inst, '–')} of {last[inst]}")
    # the mixed levels only: does the outcome move before the ladder turns degenerate?
    out += ["", "**Along the mixed levels only** (levels before the first degenerate one; log10 change from level 0 to "
            "the last mixed level, and the number of wrong-way steps beyond 0.3 decades):", "",
            "| Instance | Mixed levels | Sharpness | `pdcfr+` | Sampled | G root |", "|---|---|---|---|---|---|"]
    for inst, sub in lv.groupby("instance", sort=False):
        sub = sub.sort_values("level")
        stop = first.get(inst, sub.level.max() + 1)
        m_ = sub[sub.level < stop]
        if len(m_) < 2:
            out.append(f"| `{inst}` | {len(m_)} | – | – | – | – |")
            continue
        cells = []
        for col, up, solved in [("sharpness", True, None), ("pdcfr_best", False, SOLVED), ("sampled", False, SOLVED),
                                ("G_root", False, 1e-12)]:
            w_ = np.asarray(m_[col], float)
            if solved is not None:
                w_ = np.maximum(w_, solved)
            lg = np.log10(w_)
            sign = 1 if up else -1
            bad = int((sign * np.diff(lg) < -TOL).sum())
            cells.append(f"{lg[-1] - lg[0]:+.2f} ({bad})")
        out.append(f"| `{inst}` | {len(m_)} | " + " | ".join(cells) + " |")
    mixed_lv = lv[~lv.degenerate.astype(bool)]
    r_m, n_m = spearman(np.log10(mixed_lv.sharpness), np.log10(np.maximum(mixed_lv.sampled, SOLVED)))
    r_d, n_d = spearman(np.log10(deg.sharpness), np.log10(np.maximum(deg.sampled, SOLVED)))
    out += ["", f"Pooled over all levels: Spearman of log sharpness with the sampled default's log NashConv is "
            f"{f2(r_m)} on the {n_m} mixed levels and {f2(r_d)} on the {n_d} degenerate ones. Median sharpness: mixed "
            f"levels {mixed_lv.sharpness.median():.1e}, degenerate levels {deg.sharpness.median():.1e}.", ""]
    v.to_csv(RESULTS / "t05-verdicts.csv", index=False)
    return v


# ---------------------------------------------------------------- P2


def p2(out, s):
    inf = pd.read_csv(source("t04-infosets.csv"))
    inf = inf[(inf.actions > 1) & (inf.reach > 1e-9)]
    for prof in ("star_int", "star"):
        sub = inf[inf.profile == prof].copy()
        sub["w"] = sub.reach * sub.evpi
        g = sub.groupby("game")
        s[f"evpi_rw_{prof}"] = g.w.sum() / g.reach.sum()
    rv = pd.read_csv(source("t04-reveal.csv"))
    root = rv[(rv.when.astype(str) == "0") & (rv.what == "all")]
    s["G_root"] = root.groupby("game").G_min.sum()
    s["G_root_vertex"] = root.groupby("game").G_star.sum()
    # private state only: G at the root from `chance`/`past`
    for what in ("chance", "past"):
        r = rv[(rv.when.astype(str) == "0") & (rv.what == what)]
        s[f"G_root_{what}"] = r.groupby("game").G_min.sum()
    out += ["## P2. Relevant hidden information against sharpness, across the 136", "",
            "Per game: the reach-weighted mean local EVPI at the interior equilibrium (P2's measure), at the LP "
            "vertex, and topic 04's G_min at the root (WHAT = all, both players summed), all over the range. "
            "Spearman with log sharpness, and partial Spearman given log total sequences (size). Also against E9's "
            "`pdcfr+` NashConv at 5,000 (lower is better, so a predictor of difficulty correlates negatively with "
            "sharpness and positively with NashConv).", "",
            "| Measure | Set | Games | ρ with log sharpness | Partial (size) | ρ with `pdcfr+` | Partial (size) | ρ with size |",
            "|---|---|---|---|---|---|---|---|"]
    rows = []
    for col, name in [("evpi_rw_star_int", "EVPI, reach-weighted, star_int (P2)"), ("evpi_rw_star", "EVPI, reach-weighted, vertex"),
                      ("G_root", "G_min at the root, both players"), ("G_root_chance", "G_min at the root, `chance` only"),
                      ("G_root_past", "G_min at the root, `past` only")]:
        for label, sub in [("all 136", s), ("half A", s[s.half == "A"]), ("half B", s[s.half == "B"])]:
            r1, n = spearman(sub[col], sub.log_sharp)
            p1_, _ = partial(sub[col], sub.log_sharp, sub.log_size)
            r2, _ = spearman(sub[col], sub.avg)
            p2_, _ = partial(sub[col], sub.avg, sub.log_size)
            r3, _ = spearman(sub[col], sub.log_size)
            rows.append({"measure": col, "set": label, "rho": r1, "partial": p1_, "rho_out": r2, "partial_out": p2_})
            out.append(f"| {name} | {label} | {n} | {f2(r1)} | {f2(p1_)} | {f2(r2)} | {f2(p2_)} | {f2(r3)} |")
    out += ["", "**By family** (EVPI at star_int against log sharpness; partial given size):", "",
            "| Family | Games | ρ | Partial |", "|---|---|---|---|"]
    for fam, sub in s.groupby("family"):
        r1, n = spearman(sub.evpi_rw_star_int, sub.log_sharp)
        p, _ = partial(sub.evpi_rw_star_int, sub.log_sharp, sub.log_size)
        out.append(f"| {fam} | {n} | {f2(r1)} | {f2(p)} |")
    # within families: percentiles inside each family (families with >= 5 games), pooled
    big = s[s.family.map(s.family.value_counts()) >= 5].copy()
    for c in ("evpi_rw_star_int", "log_sharp", "log_size", "avg", "G_root"):
        big[c + "_pct"] = big.groupby("family")[c].rank(pct=True)
    out += ["", "**Within families** (percentiles inside each family with ≥ 5 games, pooled; family composition removed):", ""]
    for label, sub in [("all", big), ("half B", big[big.half == "B"])]:
        r1, n = spearman(sub.evpi_rw_star_int_pct, sub.log_sharp_pct)
        p, _ = partial(sub.evpi_rw_star_int_pct, sub.log_sharp_pct, sub.log_size_pct)
        r2, _ = spearman(sub.evpi_rw_star_int_pct, sub.avg_pct)
        rg, _ = spearman(sub.G_root_pct, sub.log_sharp_pct)
        out.append(f"- {label} ({n} games): EVPI with log sharpness {f2(r1)}, partial given size {f2(p)}; with `pdcfr+` "
                   f"{f2(r2)}; G_min at the root with log sharpness {f2(rg)}")
    fam = s.groupby("family").agg(games=("avg", "size"), evpi=("evpi_rw_star_int", "median"),
                                  sharp=("log_sharp", "median"), avg=("avg", "median"))
    out += ["", "| Family | Games | Median EVPI | Median log10 sharpness | Median log10 `pdcfr+` NashConv |", "|---|---|---|---|---|"]
    for f_, r in fam.iterrows():
        out.append(f"| {f_} | {int(r.games)} | {r.evpi:.2e} | {r.sharp:.2f} | {r.avg:.1f} |")
    # does EVPI add to sharpness for the outcome?
    out += ["", "**Beyond sharpness:** partial Spearman of EVPI (star_int) with `pdcfr+`'s NashConv given log sharpness "
            "and size (ranks regressed on both):", ""]
    for label, sub in [("all 136", s), ("half B", s[s.half == "B"])]:
        d = sub[["evpi_rw_star_int", "avg", "log_sharp", "log_size"]].dropna().rank()
        A = np.column_stack([np.ones(len(d)), d.log_sharp, d.log_size])
        rx = d.evpi_rw_star_int - A @ np.linalg.lstsq(A, d.evpi_rw_star_int, rcond=None)[0]
        ry = d.avg - A @ np.linalg.lstsq(A, d.avg, rcond=None)[0]
        out.append(f"- {label}: {np.corrcoef(rx, ry)[0, 1]:+.2f} ({len(d)} games)")
    # the near-tie margin (E12's definition, on all 136: experiments/t05_hidden.py margins)
    m = read("t05-margins.csv")
    if m is not None:
        m = m.set_index("game")
        s["log_margin"] = np.log10(m.smallest)
        out += ["", "**The near-tie margin** (E12's: smallest shortfall above 1e-11 of an unplayed action at the LP "
                f"vertex, over the range; {int(s.log_margin.isna().sum())} games have none and are left out):", "",
                "| Measure | Set | Games | ρ with log margin | Partial (size) | Margin with log sharpness |", "|---|---|---|---|---|---|"]
        for col, name in [("evpi_rw_star_int", "EVPI, star_int"), ("G_root", "G_min at the root")]:
            for label, sub in [("all 136", s), ("half B", s[s.half == "B"])]:
                r1, n = spearman(sub[col], sub.log_margin)
                p_, _ = partial(sub[col], sub.log_margin, sub.log_size)
                r2, _ = spearman(sub.log_margin, sub.log_sharp)
                out.append(f"| {name} | {label} | {n} | {f2(r1)} | {f2(p_)} | {f2(r2)} |")
    out.append("")
    s.to_csv(RESULTS / "t05-p2.csv")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- P3


def p3(out):
    a = pd.read_csv(source("t02-infosets.csv"))
    a = a[(a.profile == "star_int") & (a.actions > 1)]
    b = pd.read_csv(source("t04-infosets.csv"))
    b = b[b.profile == "star_int"][["game", "player", "infoset", "evpi", "histories", "reach"]]
    m = a.merge(b, on=["game", "player", "infoset"], how="left")
    n_all, n_free, n_noevpi = len(m), int(m.punish.isna().sum()), int(m.evpi.isna().sum())
    rows = []
    for game, sub in m.groupby("game"):
        for variant in ("defined", "free as flattest"):
            d = sub.dropna(subset=["evpi"]).copy()
            if variant == "defined":
                d = d[d.punish.notna() & (d.punish > 0)]
            else:
                d["punish"] = d.punish.fillna(0.0)
            n = len(d)
            if n == 0:
                continue
            k = ceil(0.1 * n)
            low = d.nsmallest(k, "punish")
            med_low, med_all = float(low.evpi.median()), float(d.evpi.median())
            rho, _ = spearman(d.punish, d.evpi) if n >= 4 else (np.nan, n)
            rows.append({"game": game, "variant": variant, "n": n, "k": k, "med_low": med_low, "med_all": med_all,
                         "higher": med_low > med_all + 1e-12, "equal": abs(med_low - med_all) <= 1e-12,
                         "rho": rho, "zero_share": float((d.evpi < 1e-9).mean())})
    r = pd.DataFrame(rows)
    out += ["## P3. Is flatness where the information matters?", "",
            f"Topic 02's infosets at star_int with two or more actions: {n_all}; {n_free} have only free directions "
            f"(no punishability), {n_noevpi} have no local EVPI (the opponent never reaches them). Per game: the least "
            "punishable 10% (rounded up) against all, by median local EVPI (topic 04, star_int). 'Higher' needs "
            "the low group's median above the overall median by more than 1e-12; ties counted apart. ρ: Spearman of "
            "punishability with EVPI within the game (negative = flatter infosets have more relevance).", "",
            "| Infosets | Set | Games | Higher | Equal | Lower | Median ρ (games with ≥ 10) | Median share with EVPI = 0 |",
            "|---|---|---|---|---|---|---|---|"]
    s = corpus()
    for variant in ("defined", "free as flattest"):
        for label, sel in [("all", lambda x: x), ("≥ 10 infosets", lambda x: x[x.n >= 10]),
                           ("half B", lambda x: x[x.game.map(s.half) == "B"])]:
            d = sel(r[r.variant == variant])
            out.append(f"| {variant} | {label} | {len(d)} | {d.higher.mean():.0%} ({int(d.higher.sum())}) | "
                       f"{d.equal.mean():.0%} | {(~d.higher & ~d.equal).mean():.0%} | {d[d.n >= 10].rho.median():+.2f} | "
                       f"{d.zero_share.median():.2f} |")
    # by quarter of sharpness, as topic 02
    d = r[r.variant == "defined"].set_index("game").join(s[["log_sharp"]])
    d["quarter"] = pd.qcut(d.log_sharp, 4, labels=["flattest", "second", "third", "sharpest"])
    out += ["", "| Quarter of sharpness (defined) | Games | Higher | Equal | Median ρ |", "|---|---|---|---|---|"]
    for q, sub in d.groupby("quarter", observed=True):
        out.append(f"| {q} | {len(sub)} | {sub.higher.mean():.0%} | {sub.equal.mean():.0%} | {sub.rho.median():+.2f} |")
    # pooled within-game percentile view
    m2 = m.dropna(subset=["evpi"])
    m2 = m2[m2.punish.notna() & (m2.punish > 0)].copy()
    m2["p_pct"] = m2.groupby("game").punish.rank(pct=True)
    m2["e_pct"] = m2.groupby("game").evpi.rank(pct=True)
    rho, n = spearman(m2.p_pct, m2.e_pct)
    out += ["", f"Pooled within-game percentiles (punishability against EVPI): Spearman {rho:+.2f} over {n} infosets.", ""]
    r.to_csv(RESULTS / "t05-p3.csv", index=False)
    return r


# ---------------------------------------------------------------- P4


def p4(out):
    t = read("t05-p4.csv")
    runs = read("t05-p4-runs.csv")
    if t is None or runs is None:
        out += ["## P4", "", "(no results yet)", ""]
        return None
    t = t.drop_duplicates("game", keep="last")
    f = runs.sort_values("steps").groupby(["game", "rule"]).tail(1).copy()
    f["best"] = f[["nash_conv", "nash_conv_last"]].min(axis=1)
    t["cfr_last"] = t.game.map(f[f.rule == "cfr"].set_index("game").nash_conv_last) / t.range
    t["pdcfr"] = t.game.map(f[f.rule == "pdcfr+"].set_index("game").best) / t.range
    o = t[t.version == "original"].set_index("original")
    r = t[t.version == "revealed"].set_index("original")
    d = o.add_suffix("_o").join(r.add_suffix("_r"))
    d["private"] = d.infosets_r > d.infosets_o
    d["degenerate_o"] = d.cfr_last_o < 1e-12
    d["degenerate_r"] = d.cfr_last_r < 1e-12
    d["ratio"] = d.sharpness_r / d.sharpness_o
    d["keeps"] = ~d.degenerate_r & (d.ratio <= 3) & (d.ratio >= 1 / 3)
    out += ["## P4. Simultaneity against private state", "",
            "Games with private state and simultaneous moves: the 136's duels and Goofspiels with info=winners, plus "
            "goofspiel:4:info=winners. Revealed: GAME+refine:1:0:all+refine:2:0:past (all private state to both "
            "players, simultaneity kept; see experiments/t05_hidden.py). Every decision in these games is "
            "simultaneous, so all of their mixing is at simultaneous decisions. Games where the revealed partition "
            "equals the original have no private state and are left out of the summary.", ""]
    ch = read("t05-p4-checks.csv")
    if ch is not None:
        out += [f"Partition checks (revealed against info=bids / see=1 with types shown): {int(ch.same_partition.sum())} of "
                f"{len(ch)} identical.", ""]
    out += ["| Game | Infosets (orig → revealed) | Mixed infosets at star_int (orig → revealed) | Degenerate (orig, revealed) | "
            "Sharpness (orig → revealed) | Ratio | `pdcfr+` (orig → revealed) |", "|---|---|---|---|---|---|---|"]
    for g, x in d.iterrows():
        out.append(f"| `{g}` | {int(x.infosets_o)} → {int(x.infosets_r)} | {int(x.mixed_infosets_o)} of {int(x.reached_o)} → "
                   f"{int(x.mixed_infosets_r)} of {int(x.reached_r)} | {'yes' if x.degenerate_o else 'no'}, "
                   f"{'yes' if x.degenerate_r else 'no'} | {e(x.sharpness_o)} → {e(x.sharpness_r)} | {x.ratio:.2f} | "
                   f"{e(x.pdcfr_o)} → {e(x.pdcfr_r)} |")
    p = d[d.private & ~d.degenerate_o]
    out += ["", f"**Of {len(p)} mixed games with private state:** {int((~p.degenerate_r).sum())} stay mixed after the "
            f"reveal; sharpness ratio median {p.ratio.median():.2f} (10–90%: {p.ratio.quantile(0.1):.2f}–"
            f"{p.ratio.quantile(0.9):.2f}); within 3× in {int(((p.ratio <= 3) & (p.ratio >= 1 / 3)).sum())}; "
            f"both (P4's condition) in {int(p.keeps.sum())} ({p.keeps.mean():.0%}). "
            f"No private state: {int((~d.private).sum())} games.", ""]
    hard = p[p.pdcfr_o > SOLVED]
    out += [f"**`pdcfr+` at 5,000:** {len(hard)} of the {len(p)} are short of 1e-13 in the original; after the reveal "
            f"{int((hard.pdcfr_r <= SOLVED).sum())} of those reach it (median log10 change "
            f"{np.median(np.log10(np.maximum(hard.pdcfr_r, 1e-16) / hard.pdcfr_o)):+.1f}). Among those {len(hard)}, the "
            f"sharpness ratio is within 3× in {int(((hard.ratio <= 3) & (hard.ratio >= 1 / 3)).sum())}. Sharper after the "
            f"reveal (ratio > 1.1): {int((p.ratio > 1.1).sum())}; flatter (< 0.9): {int((p.ratio < 0.9).sum())}.", ""]
    d.to_csv(RESULTS / "t05-p4-pairs.csv")
    return d


# ---------------------------------------------------------------- P5


def p5(out, lv):
    t = read("t05-p5.csv")
    if t is None:
        out += ["## P5", "", "(no results yet)", ""]
        return None
    t = t.sort_values("touches").groupby(["game", "rule", "batch", "seed"]).tail(1).copy()
    t = t[t.touches >= X.TOUCHES * 0.999]
    # payoff ranges from `lab info`: leduc -13..13, leduc:cap=1 -7..7 (reveal and refine keep them)
    rng = t.game.map(lambda g: 26.0 if g.split("+")[0] == "leduc" else 14.0)
    t["nc"] = t.nash_conv / rng  # the average, as E3 scored it
    t["best"] = t[["nash_conv", "nash_conv_last"]].min(axis=1) / rng
    out += ["## P5. refine against reveal:P under outcome sampling", "",
            "E3's sampled setting: plain MCCFR (`cfr`, batch 1) and `dcfr:2:0.5:1` (batch 1,000), os:0.6/predict, "
            "1e8 nodes, seeds 1–8; NashConv of the average over the range (E3's score), geometric mean over seeds, "
            "with a 95% bootstrap interval for plain MCCFR's ratio to the base game (paired by seed). 'G left' is "
            "the remaining clairvoyant gain at the root (both players, G_min) over the base game's: 1 − P for "
            "reveal:P, measured for refine. 'Infosets' is the tree's count (`lab info`).", ""]
    lp = read("t05-lp.csv")
    G = {}
    if lp is not None:
        lp = lp.drop_duplicates("game", keep="last").set_index("game")
        cols = [c for c in lp.columns if c.startswith("G_min_p") and c.endswith("_0")]
        for g in lp.index:
            G[g] = lp.loc[g, cols].sum()
    rows = []
    rngs = np.random.default_rng(0)
    gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    e3 = {"leduc": (0.0131, 0.67), "leduc+reveal:0.1": (0.0294, 0.37), "leduc+reveal:0.3": (0.027, 0.32),
          "leduc+reveal:0.5": (0.025, 0.29), "leduc+reveal:0.7": (0.0226, 0.26), "leduc+reveal:0.9": (0.0191, 0.18)}
    import subprocess
    for base in ("leduc", "leduc:cap=1"):
        games = [g for g in X.P5_GAMES if g.split("+")[0] == base]
        out += [f"### `{base}`", "", "| Game | Kind | Infosets | G left | Plain MCCFR | × base (95%) | `dcfr:2:0.5:1` | "
                "dcfr / plain | E3's plain MCCFR | E3's ratio |", "|---|---|---|---|---|---|---|---|---|---|"]
        b = t[(t.game == base) & (t.rule == "cfr")].set_index("seed").nc
        for g in games:
            c = t[(t.game == g) & (t.rule == "cfr")].set_index("seed").nc
            dd = t[(t.game == g) & (t.rule == "dcfr:2:0.5:1")].set_index("seed").nc
            if len(c) == 0:
                continue
            j = pd.concat([c, b], axis=1, join="inner").to_numpy()
            lr = np.log(j[:, 0] / j[:, 1])
            boot = [np.exp(rngs.choice(lr, len(lr)).mean()) for _ in range(2000)]
            kind = "reveal" if "reveal" in g else "refine" if "refine" in g else "base"
            if kind == "reveal":
                left = 1 - float(g.split("reveal:")[1])
            elif kind == "base":
                left = 1.0
            elif base in G and g in G and G[base] > 0:
                left = G[g] / G[base]
            else:
                left = np.nan
            info = subprocess.run([X.LAB, "info", g], capture_output=True, text=True).stdout.strip().splitlines()[-1].split(",")
            n_inf = int(info[4]) + int(info[5])
            row = {"base": base, "game": g, "kind": kind, "infosets": n_inf, "G_left": left, "plain": gm(c),
                   "ratio": np.exp(lr.mean()), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
                   "dcfr": gm(dd) if len(dd) else np.nan, "plain_best": gm(t[(t.game == g) & (t.rule == "cfr")].best)}
            row["dcfr_ratio"] = row["dcfr"] / row["plain"]
            rows.append(row)
            ref = e3.get(g)
            name = g.replace(base, "…", 1) if g != base else g
            out.append(f"| `{name}` | {kind} | {n_inf} | {left:.2f} | {e(row['plain'], 2)} | {row['ratio']:.2f} "
                       f"({row['lo']:.2f}–{row['hi']:.2f}) | {e(row['dcfr'], 2)} | {row['dcfr_ratio']:.2f} | "
                       f"{e(ref[0] / 26 if ref else np.nan, 2)} | {ref[1] if ref else '–'} |")
        out.append("")
    # a sample-allocation account of reveal:P: its two branches are separate subgames, so
    # NashConv = (1 - P) NashConv(hidden branch) + P NashConv(revealed branch), and each branch
    # gets its share of the nodes. Predict from the curves of leduc and leduc+reveal:1 (the
    # revealed branch alone): geometric mean over seeds at each checkpoint, log-log interpolated.
    gc = read("t05-gcheck.csv")
    if gc is not None:
        gsum = gc.groupby("game").G_min.sum()
        out += [f"G_min at the root, both players: Leduc {gsum['leduc']:.4f}, leduc+reveal:0.5 {gsum['leduc+reveal:0.5']:.4f} "
                f"(ratio {gsum['leduc+reveal:0.5'] / gsum['leduc']:.4f}; `gcheck`).", ""]
    raw = read("t05-p5.csv")
    raw = raw[raw.rule == "cfr"].copy()
    raw["nc"] = raw.nash_conv / 26.0
    raw["decade"] = np.round(np.log10(raw.touches) * 6) / 6  # the checkpoints (6 a decade)

    def curve(g):
        c = raw[raw.game == g].groupby("decade").agg(t=("touches", "median"), nc=("nc", lambda x: np.exp(np.log(x).mean())))
        return np.log(c.t.to_numpy()), np.log(c.nc.to_numpy())

    hx, hy = curve("leduc")
    px, py = curve("leduc+reveal:1")
    at = lambda x, y, n: float(np.exp(np.interp(np.log(n), x, y)))  # noqa: E731
    out += ["**Sample allocation in reveal:P** (Leduc, plain MCCFR): the reveal games' NashConv predicted from the "
            "hidden branch (Leduc) at (1 − P) × 1e8 nodes and the revealed branch (leduc+reveal:1) at P × 1e8 nodes, "
            "weighted (1 − P) and P, against the measured value.", "",
            "| P | Predicted | Measured | Measured / predicted | Revealed branch's share of the predicted NashConv |",
            "|---|---|---|---|---|"]
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        hid, rev = (1 - p) * at(hx, hy, (1 - p) * 1e8), p * at(px, py, p * 1e8)
        meas = [x for x in rows if x["game"] == f"leduc+reveal:{p}"]
        if meas:
            m = meas[0]["plain"]
            out.append(f"| {p} | {e(hid + rev, 2)} | {e(m, 2)} | {m / (hid + rev):.2f} | {rev / (hid + rev):.0%} |")
    out.append("")
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "t05-p5-summary.csv", index=False)
    return r


def pack():
    for name in RAW + ["t05-verdicts.csv", "t05-p2.csv", "t05-p3.csv", "t05-p4-pairs.csv", "t05-p5-summary.csv"]:
        raw = RESULTS / name
        if not raw.exists():
            continue
        packed = RESULTS / (name + ".gz")
        data = raw.read_bytes()
        if packed.exists():
            with gzip.open(packed, "rb") as old:
                if old.read() == data:
                    continue
        with gzip.GzipFile(packed, "wb", mtime=0) as dst:
            dst.write(data)


def main():
    out = ["# Topic 05: is relevant hidden information the source of difficulty?", "",
           "Written by analysis/t05_hidden.py from experiments/t05_hidden.py's results. Definitions in the module "
           "docstring, fixed before the results were looked at.", ""]
    s = corpus()
    lv = level_table()
    p1(out, lv)
    p2(out, s)
    p3(out)
    p4(out)
    p5(out, lv)
    (RESULTS / "t05-tables.md").write_text("\n".join(out), encoding="utf-8")
    pack()
    print("\n".join(out))


if __name__ == "__main__":
    main()
