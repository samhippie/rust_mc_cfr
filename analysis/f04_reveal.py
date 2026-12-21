"""Topic 04 follow-ups: tables. results/f04-tables.md

    python analysis/f04_reveal.py

Reads topic 04's results/t04-reveal.csv (G at four profiles, G_min, dv per refinement) and
experiments/f04_reveal.py's results/f04-vertices.csv, f04-change.csv, f04-determinized.csv.
Values are over the payoff range. Halves: E9's split restricted to the 136 (analysis/
t04_reveal.py `halves`); nothing here is chosen on half A, half B is shown as a check, as
topic 04 did. Floors: loss and G values at or below 2e-15 of the range count as 2e-15 (the
1e-15 floor is reported alongside where it could matter). Gzips the f04 CSVs.
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import t04_reveal as t04a  # noqa: E402

RESULTS = ROOT / "results"
PACKED = ["f04-vertices.csv", "f04-change.csv", "f04-change-infosets.csv", "f04-determinized.csv"]
TOL = 1e-6        # of the range: G or dv below this is nil (topic 04's)
BOUND_TOL = 1e-7  # slack on "below dv" and "above c x G_min" (topic 04's bound tolerance)
FLOOR, FLOOR_OLD = 2e-15, 1e-15
CHANGE_MIN = 1e-6  # o's total change below this: nothing to split
PICKED = [("kuhn", 1), ("leduc", 1), ("leduc", 2), ("signal:seed=42", 2), ("signal:seed=36", 2),
          ("signal:seed=15", 2), ("duel:seed=65", 2), ("duel:seed=57", 1), ("duel:seed=69", 2),
          ("leduc:rounds=1", 1), ("leduc:bets=2-2", 1)]
f, table, spearman = t04a.f, t04a.table, t04a.spearman


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def load_reveal():
    d, _, _, fam = t04a.load()
    return d, fam


def band(m, x):
    """shares: within [dv, 1.2 G_min], above 1.5 G_min, below dv; median and 10-90% of m/G_min"""
    q = m / x.G_min
    within = (m >= x.dv - BOUND_TOL) & (m <= 1.2 * x.G_min + BOUND_TOL)
    return [len(x), within.mean(), (m > 1.5 * x.G_min + BOUND_TOL).mean(), (m < x.dv - BOUND_TOL).mean(),
            q.median(), q.quantile(0.1), q.quantile(0.9)]


HEAD1 = ["(game, player)", "within [dv, 1.2 G_min]", "above 1.5 G_min", "below dv", "median min/G_min", "10%", "90%"]


# ---------------------------------------------------------------- follow-up 1


def followup1(out, d, half_b, fam):
    out += ["## Follow-up 1: the minimum of G over profiles against G_min and dv", ""]
    a = d[(d.what == "all") & (d.G_min > TOL)].copy()
    root = a[a.when == "0"]
    sets = [("star, star_int, cfr100, pdcfr100 (as posed)", ["G_star", "G_star_int", "G_cfr100", "G_pdcfr100"]),
            ("cfr100, pdcfr100 (cheap only)", ["G_cfr100", "G_pdcfr100"]),
            ("star, star_int (two exact equilibria)", ["G_star", "G_star_int"]),
            ("star (LP vertex)", ["G_star"]), ("star_int", ["G_star_int"]), ("cfr100", ["G_cfr100"]),
            ("pdcfr100", ["G_pdcfr100"])]
    rows = []
    for label, games in (("all 136", None), ("half B", half_b)):
        x = root if games is None else root[root.game.isin(games)]
        for slabel, cols in sets:
            rows.append([label, slabel] + band(x[cols].min(axis=1), x))
    out += ["Root (WHEN = 0, WHAT = all), (game, player) with G_min > 1e-6, from `results/t04-reveal.csv`. "
            f"Tolerance {BOUND_TOL:g} of the range on 'below dv' and on the multiples of G_min.", ""]
    out += table(["Games", "Minimum over"] + HEAD1, rows)
    # where the equilibrium set matters: G at the vertex above 1.01 G_min
    s = root[root.G_star > 1.01 * root.G_min]
    rows = [[slabel] + band(s[cols].min(axis=1), s) for slabel, cols in sets]
    out += [f"Root, only where the LP vertex's G exceeds G_min by more than 1% ({len(s)} (game, player); "
            "elsewhere the opponent's equilibrium set gives one G):", ""]
    out += table(["Minimum over"] + HEAD1, rows)
    # below dv: which
    m4 = root[sets[0][1]].min(axis=1)
    low = root[m4 < root.dv - BOUND_TOL].copy()
    low["family"] = low.game.map(fam)
    out += [f"Root cases where the minimum over the four falls below dv ({len(low)}), all through a rough profile:", ""]
    out += table(["Game", "Player", "family", "dv", "G_min", "G star", "G star_int", "G cfr100", "G pdcfr100"],
                 [[r.game, int(r.player), r.family, r.dv, r.G_min, r.G_star, r.G_star_int, r.G_cfr100, r.G_pdcfr100]
                  for _, r in low.iterrows()])
    # every later refinement
    late = a[a.when != "0"]
    rows = []
    for label, x in (("WHEN = 1.. (from a later own decision)", late[~late.when.str.startswith("e")]),
                     ("eH (last H decisions)", late[late.when.str.startswith("e")]),
                     ("e1 only", late[late.when == "e1"])):
        rows.append([label] + band(x[sets[0][1]].min(axis=1), x))
        rows.append([label + ", cheap only"] + band(x[sets[1][1]].min(axis=1), x))
    out += ["Later refinements (WHAT = all), G_min > 1e-6, minimum over the four profiles (and over the two cheap ones):", ""]
    out += table(["Refinements"] + HEAD1, rows)
    # random vertices of the opponent's equilibrium set, and their mean
    path = source("f04-vertices.csv")
    if not path.exists():
        return
    v = pd.read_csv(path)
    v["when"] = v.when.astype(str)
    v = v[v.get("skipped", pd.Series(False, index=v.index)).fillna(False) != True]  # noqa: E712
    j = v.merge(d[d.what == "all"][["game", "player", "when", "dv", "G_min", "G_star"]].rename(columns={"G_star": "G_star_t04"}), on=["game", "player", "when"])
    j = j[j.G_min > TOL]
    vcols = [f"G_v{k}" for k in range(8)]
    out += ["### Random vertices of the opponent's equilibrium set (`results/f04-vertices.csv`)", "",
            "Each vertex minimises a random linear objective over the opponent's equilibrium set (slack 1e-9 of the range). "
            "'mean of 8' is G at the average of the 8 vertices' plans (G is convex on the equilibrium set, so this is at most "
            "the vertices' mean G). cfr1000 = plain CFR's average after 1000 iterations, pdcfr1000 = pdcfr+'s last iterate after 1000.", ""]
    for when in ("0", "e1"):
        x = j[j.when == when]
        if not len(x):
            continue
        sub = x[x.G_star > 1.01 * x.G_min]
        rows = []
        for label, y in (("all", x), ("vertex G > 1.01 G_min", sub)):
            for k in (1, 2, 4, 8):
                rows.append([label, f"min over {k} vertices"] + band(y[vcols[:k]].min(axis=1), y))
            rows.append([label, "mean of 8 vertices"] + band(y.G_vmean, y))
            rows.append([label, "min over 8 vertices and their mean"] + band(y[vcols + ["G_vmean"]].min(axis=1), y))
            rows.append([label, "star_int (t01's interior equilibrium)"] + band(y.G_star_int, y))
            rows.append([label, "cfr1000"] + band(y.G_cfr1000, y))
            rows.append([label, "pdcfr1000"] + band(y.G_pdcfr1000, y))
            rows.append([label, "min over cfr100, pdcfr100, cfr1000, pdcfr1000"] +
                        band(y[["G_cfr100", "G_pdcfr100", "G_cfr1000", "G_pdcfr1000"]].min(axis=1), y))
        out += [f"WHEN = {when}:", ""]
        out += table(["Pairs", "G at"] + HEAD1, rows)
    gaps = v[[f"gap_v{k}" for k in range(8)]].max(axis=1).max()
    r0 = j[j.when == "0"]
    spread = r0[vcols].max(axis=1) / r0[vcols].min(axis=1).clip(lower=1e-300)
    spread_share, spread_n = (spread > 1.01).mean(), len(r0)
    out += [f"Check: the vertices' best-response gap in the original game is at most {gaps:.2g} of the range (the slack is 1e-9). "
            f"The 8 vertices' G differ by more than 1% (max over min) in {spread_share:.0%} of the {spread_n} root pairs with "
            f"G_min > 1e-6 (`distinct_vertices` in the CSV counts plans distinct at 1e-9 rounding, so it also counts "
            f"wiggles within the slack; it is not used). "
            f"NashConv at cfr1000: median {v.nc_cfr1000.median():.2g}; at pdcfr1000: median {v.nc_pdcfr1000.median():.2g} of the range.", ""]


# ---------------------------------------------------------------- follow-up 2


def followup2(out, d, half_a, half_b, fam):
    out += ["## Follow-up 2: where the opponent changes when the state is revealed", ""]
    path = source("f04-change.csv")
    if not path.exists():
        return
    c = pd.read_csv(path)
    c["when"] = c.when.astype(str)
    if "error" in c:
        errs = c[c.error.notna()]
        if len(errs):
            out += [f"Errors: {len(errs)} rows ({', '.join(sorted(errs.game.unique())[:8])}).", ""]
        c = c[c.error.isna()]
    if "skipped" in c:
        c = c[c.skipped != True]  # noqa: E712
    c["share_before"] = c.before / (c.before + c.after)
    c["opp_before"] = c.reach_before / (c.reach_before + c.reach_after)
    k = ["game", "player", "when"]
    r = d[d.what == "all"][k + ["dv", "G_min"]]
    c = c.merge(r, on=k, how="left")
    c["ratio"] = c.dv / c.G_min
    c["family"] = c.game.map(fam)
    c["half"] = np.where(c.game.isin(half_b), "B", np.where(c.game.isin(half_a), "A", "?"))
    out += ["o's equilibrium in the refined game closest to its equilibrium in the original game (local, reach-weighted L1 "
            "change of behaviour; see experiments/f04_reveal.py). 'before' = the change at o's infosets above every shown p "
            "decision on the path; 'opportunity before' = the share of o's own reach (old plan) at those infosets. "
            "Primary: variant `pair`, weights `own`.", ""]
    checks = c[["check_new", "check_old"]].abs().max()
    out += [f"Checks: the new plan's best-response gap in the refined game is at most {checks.check_new:.2g}, the old plan's in the "
            f"original at most {checks.check_old:.2g} of the range (slack 1e-9). Rows: {len(c)}.", ""]
    prim = c[(c.variant == "pair") & (c.weights == "own")]
    mixed = prim[prim.infosets_mixed > 0]
    inf = pd.read_csv(source("f04-change-infosets.csv"))
    inf["when"] = inf.when.astype(str)
    inf["mixed"] = (inf.after_share > 1e-12) & (inf.after_share < 1 - 1e-12)
    share_mixed = inf.groupby(["game", "player", "when"]).apply(
        lambda g: (g.change * g.mixed).sum() / max(g.change.sum(), 1e-300), include_groups=False)
    out += [f"Mixed o infosets (histories both before and after a shown p decision; their change is split by the chance × "
            f"uniform-p weight of the histories): in {len(mixed)} of {len(prim)} refinements, all in games with the `drop` "
            f"transform ({', '.join(sorted(mixed.game.unique()))}). They carry over 10% of o's change in "
            f"{int((share_mixed > 0.1).sum())} refinements.", ""]
    piv = prim.pivot_table(index=["game", "player"], columns="when",
                           values=["share_before", "opp_before", "total", "ratio", "G_min", "infosets_after", "infosets_o",
                                   "infosets_mixed"])
    # the picked eleven
    rows = []
    for g, p in PICKED:
        if (g, p) not in piv.index:
            rows.append([g, p] + [np.nan] * 9)
            continue
        x = piv.loc[(g, p)]
        rows.append([g, p, x[("ratio", "0")], x[("ratio", "e1")], x[("total", "0")], x[("total", "e1")],
                     x[("share_before", "0")], x[("share_before", "e1")], x[("opp_before", "e1")],
                     f"{int(x[('infosets_after', 'e1')])} / {int(x[('infosets_o', 'e1')])}",
                     int(x[("infosets_mixed", "e1")])])
    out += ["The picked games (topic 04's list: Kuhn, Leduc, the three signal, duel and classic (game, player) pairs with "
            "the largest drop from the root's dv/G_min to e1's, D ≥ 2):", ""]
    out += table(["Game", "p", "dv/G_min root", "dv/G_min e1", "change root", "change e1", "before root", "before e1",
                  "opportunity before e1", "o infosets after / all (e1)", "mixed (e1)"], rows)
    # all eligible pairs
    elig = piv[(piv[("G_min", "0")] > TOL) & (piv[("G_min", "e1")] > TOL) & (piv[("total", "e1")] > CHANGE_MIN) &
               (piv[("total", "0")] > CHANGE_MIN)]
    rows = []
    for label, games in (("all 136", None), ("half A", half_a), ("half B", half_b)):
        x = elig if games is None else elig[elig.index.get_level_values(0).isin(games)]
        sb, ob = x[("share_before", "e1")], x[("opp_before", "e1")]
        open_ = x[x[("infosets_after", "e1")] > 0]
        rows.append([label, len(x), sb.median(), (sb >= 0.5).mean(), ob.median(), (sb - ob).median(),
                     (sb > ob + 1e-9).mean(), (sb < ob - 1e-9).mean(), len(open_),
                     open_[("share_before", "e1")].median() if len(open_) else np.nan,
                     (open_[("share_before", "e1")] >= 0.5).mean() if len(open_) else np.nan,
                     x[("share_before", "0")].median()])
    out += [f"Every (game, player) with D ≥ 2, G_min > 1e-6 at the root and at e1, and a change above {CHANGE_MIN:g} at both:", ""]
    out += table(["Games", "pairs", "median before (e1)", "share ≥ 0.5", "median opportunity before (e1)",
                  "median before − opportunity", "before > opportunity", "before < opportunity",
                  "pairs with o infosets after (e1)", "their median before", "their share ≥ 0.5", "median before (root)"], rows)
    # where the late ratio is the looser one
    looser = elig[elig[("ratio", "e1")] < elig[("ratio", "0")] - 1e-9]
    out += [f"Where e1's dv/G_min is below the root's ({len(looser)} pairs): median before at e1 "
            f"{looser[('share_before', 'e1')].median():.3g}, opportunity {looser[('opp_before', 'e1')].median():.3g}; "
            f"Spearman of before-share (e1) with the drop in dv/G_min from root to e1, over all {len(elig)}: "
            f"{spearman(elig[('share_before', 'e1')], elig[('ratio', '0')] - elig[('ratio', 'e1')]):+.2f}.", ""]
    # where o has play after the shown decisions: is the change denser before than after?
    rows = []
    for label, games in (("all 136", None), ("half A", half_a), ("half B", half_b)):
        x = elig if games is None else elig[elig.index.get_level_values(0).isin(games)]
        x = x[(x[("infosets_after", "e1")] > 0) & (x[("opp_before", "e1")] < 1 - 1e-9)]
        sb, ob = x[("share_before", "e1")], x[("opp_before", "e1")]
        # change per unit of o's reach, before against after (> 1: denser before)
        dens = (sb / ob) / ((1 - sb) / (1 - ob)).replace(0, np.nan)
        rows.append([label, len(x), sb.median(), ob.median(), (sb - ob).median(), (sb > ob + 1e-9).mean(),
                     (sb < ob - 1e-9).mean(), (sb > 1 - 1e-9).mean(), dens.median()])
    out += ["Pairs where o has reach after the shown decisions at e1 (opportunity before < 1):", ""]
    out += table(["Games", "pairs", "median before", "median opportunity before", "median before − opportunity",
                  "before > opportunity", "before < opportunity", "all change before", "median density ratio (where finite)"], rows)
    size = elig[("total", "e1")] / elig[("total", "0")]
    out += [f"Size of the change (own weights, sum over o's infosets of reach × L1 change): e1's over the root's, median "
            f"{size.median():.3g} (10–90%: {size.quantile(0.1):.3g}–{size.quantile(0.9):.3g}); e1 needs more change than the root in "
            f"{(size > 1).mean():.0%} of the {len(elig)} pairs, though its G_min is lower in "
            f"{(elig[('G_min', 'e1')] < elig[('G_min', '0')] - 1e-12).mean():.0%}.", ""]
    # by family
    rows = []
    fam_idx = elig.index.get_level_values(0).map(fam)
    for fname, x in elig.groupby(fam_idx):
        rows.append([fname, len(x), x[("share_before", "e1")].median(), x[("opp_before", "e1")].median(),
                     (x[("infosets_after", "e1")] > 0).mean(), x[("ratio", "0")].median(), x[("ratio", "e1")].median()])
    out += ["By family (all 136):", ""]
    out += table(["Family", "pairs", "median before (e1)", "median opportunity before (e1)", "share with o infosets after",
                  "median dv/G_min root", "median dv/G_min e1"], rows)
    # robustness over variants and weights
    rows = []
    for (w, var), x in c.groupby(["weights", "variant"]):
        x = x.set_index(["game", "player"])
        x = x[x.index.isin(elig.index)]
        e1 = x[x.when == "e1"]
        r0 = x[x.when == "0"]
        rows.append([w, var, len(e1), e1.share_before.median(), (e1.share_before >= 0.5).mean(), e1.opp_before.median(),
                     r0.share_before.median(), e1.objective.median(), (e1.rounds).median()])
    out += ["Variants (same eligible pairs): `pair` alternates to the closest pair of equilibria; `int` and `vertex` measure the "
            "change from star_int or the LP vertex. Weights `chance` multiply each infoset's change by its chance × uniform-p reach.", ""]
    out += table(["Weights", "Variant", "pairs", "median before (e1)", "share ≥ 0.5 (e1)", "median opportunity (e1)",
                  "median before (root)", "median objective (e1)", "median rounds"], rows)


# ---------------------------------------------------------------- follow-up 3


def followup3(out, d, half_b, fam):
    out += ["## Follow-up 3: does G predict the loss of determinized play?", ""]
    path = source("f04-determinized.csv")
    if not path.exists():
        return
    x = pd.read_csv(path)
    if "error" in x:
        x = x[x.error.isna()]
    root = d[(d.what == "all") & (d.when == "0")][["game", "player", "dv", "G_min", "G_star", "G_star_int", "G_cfr100"]]
    x = x.merge(root, on=["game", "player"], how="left")
    x["family"] = x.game.map(fam)
    for col in ("loss_fixed", "loss_br", "G_min", "G_star", "G_cfr100", "dv"):
        x[col + "_f"] = x[col].clip(lower=FLOOR)
        x[col + "_f1"] = x[col].clip(lower=FLOOR_OLD)
    out += ["Determinized policy for player p (perfect-information values per world, belief-weighted under σ*; see "
            "experiments/f04_reveal.py). `loss_fixed` = v_p − u_p(det, σ*_o), `loss_br` = v_p − min_y u_p(det, y), over the range. "
            f"Root G from `results/t04-reveal.csv` (WHAT = all, WHEN = 0). Floor {FLOOR:g} (and {FLOOR_OLD:g}).", ""]
    rows = []
    for (prof, ties), y in x.groupby(["profile", "ties"], sort=False):
        for label, games in (("all 136", None), ("half B", half_b)):
            z = y if games is None else y[y.game.isin(games)]
            small = z[z.G_min < 1e-3]
            rows.append([prof, ties, label, len(z), spearman(z.loss_fixed_f, z.G_min_f), spearman(z.loss_fixed_f1, z.G_min_f1),
                         spearman(z.loss_fixed_f, z.G_star_f), spearman(z.loss_fixed_f, z.G_cfr100_f),
                         len(small), (small.loss_fixed < 1e-3).mean(), z.loss_fixed.median(), (z.loss_fixed > 1e-3).mean()])
    out += ["Loss against σ*_o and root G (Spearman over (game, player)):", ""]
    out += table(["σ*", "ties", "Games", "pairs", "Spearman with G_min", "(1e-15 floor)", "with G (vertex)", "with G (cfr100)",
                  "pairs G_min < 1e-3", "of them loss < 1e-3", "median loss", "share loss > 1e-3"], rows)
    prim = x[(x.profile == "star_int") & (x.ties == "uniform")]
    rows = []
    for fname, y in prim.groupby("family"):
        rows.append([fname, len(y), y.G_min.median(), y.loss_fixed.median(), (y.loss_fixed > 1e-3).mean(),
                     y.loss_br.median(), spearman(y.loss_fixed_f, y.G_min_f), spearman(y.loss_br_f, y.G_min_f)])
    out += ["By family (σ* = star_int, ties uniform):", ""]
    out += table(["Family", "pairs", "median G_min", "median loss vs σ*", "share loss vs σ* > 1e-3", "median loss vs BR",
                  "Spearman loss vs σ* / G_min", "Spearman loss vs BR / G_min"], rows)
    # against a best responder: matrix games and duels
    rows = []
    for (prof, ties), y in x.groupby(["profile", "ties"], sort=False):
        q = y.loss_br.quantile(0.75)
        top = y[y.loss_br >= q]
        md = y.family.isin(["matrix", "duel"])
        rows.append([prof, ties, len(y), md.mean(), top.family.isin(["matrix", "duel"]).mean(),
                     y[md].loss_br.median(), y[~md].loss_br.median(),
                     spearman(y[md].loss_br_f, y[md].G_min_f), spearman(y[~md].loss_br_f, y[~md].G_min_f),
                     spearman(y.loss_br_f, y.G_min_f)])
    out += ["Loss against a best responder: is it dominated by matrix games and duels, whatever their G? (top quartile by loss_br)", ""]
    out += table(["σ*", "ties", "pairs", "matrix+duel share of pairs", "their share of the top quartile",
                  "median loss_br matrix+duel", "median loss_br others", "Spearman loss_br/G_min matrix+duel",
                  "Spearman others", "Spearman all"], rows)
    # exploratory, found after looking at the largest losses on all 136 (not chosen on half A): the opponent's G
    g0 = root.set_index(["game", "player"]).G_min
    later = d[(d.what == "all") & (d.when == "1")].set_index(["game", "player"]).G_min
    rows = []
    for (prof, ties), y in x.groupby(["profile", "ties"], sort=False):
        if ties not in ("uniform", "first"):
            continue
        y = y.copy()
        idx = list(zip(y.game, y.player))
        y["G_o"] = [g0.get((g, 3 - p), np.nan) for g, p in idx]
        y["G_p1"] = [later.get((g, p), 0.0) for g, p in idx]  # G_min shown from p's second decision (0 if D = 1)
        for col in ("G_o", "G_p1"):
            y[col + "_f"] = y[col].clip(lower=FLOOR)
        y["sum_f"] = (y.G_min + y.G_o).clip(lower=FLOOR)
        y["max_f"] = np.maximum(y.G_min, y.G_o).clip(lower=FLOOR)
        for label, games in (("all 136", None), ("half A", t04a.halves()[0]), ("half B", half_b)):
            z = y if games is None else y[y.game.isin(games)]
            small = z[z.G_o < 1e-3]
            rows.append([prof, ties, label, len(z), spearman(z.loss_fixed_f, z.G_min_f), spearman(z.loss_fixed_f, z.G_o_f),
                         spearman(z.loss_fixed_f, z.G_p1_f), spearman(z.loss_fixed_f, z.sum_f),
                         f"{int((small.loss_fixed < 1e-3).sum())} / {len(small)}",
                         (z[z.G_o >= 1e-3].loss_fixed > 1e-3).mean(),
                         spearman(z.loss_br_f, z.G_min_f), spearman(z.loss_br_f, z.G_o_f), spearman(z.loss_br_f, z.sum_f),
                         spearman(z.loss_br_f, z.max_f)])
    out += ["Exploratory (found after looking at the largest losses on all 136, so not chosen on half A): the perfect-information "
            "values let the *opponent* see p's private information, so p's loss may follow the opponent's root G_min (G_o, "
            "o shown everything at the root) rather than p's own. G_p(1): p's G_min shown from its second decision on.", ""]
    out += table(["σ*", "ties", "Games", "pairs", "loss vs σ*: Spearman G_p", "G_o", "G_p(1)", "G_p + G_o",
                  "loss < 1e-3 where G_o < 1e-3", "share loss > 1e-3 where G_o ≥ 1e-3",
                  "loss vs BR: Spearman G_p", "G_o", "G_p + G_o", "max(G_p, G_o)"], rows)
    out += [f"Infosets where σ*_o never reaches (beliefs from chance × uniform o): {int(prim.fallback_infosets.sum())} of "
            f"{int(prim.infosets.sum())}. Mixed (tied) determinized infosets with uniform ties: {int(prim.mixed_infosets.sum())}.", ""]
    # worst cases
    w = prim.sort_values("loss_fixed", ascending=False).head(12)
    out += ["Largest losses against σ*_o (star_int, uniform ties):", ""]
    out += table(["Game", "p", "family", "G_min", "dv", "loss vs σ*", "loss vs BR"],
                 [[r.game, int(r.player), r.family, r.G_min, r.dv, r.loss_fixed, r.loss_br] for _, r in w.iterrows()])
    return prim


def main():
    d, fam = load_reveal()
    half_a, half_b = t04a.halves()
    out = ["# Topic 04 follow-up tables", "", "Written by `analysis/f04_reveal.py`. " + " ".join(__doc__.split("\n\n", 2)[2].split()), "",
           f"Half A: {len(half_a)}, half B: {len(half_b)} of the 136 games.", ""]
    followup1(out, d, half_b, fam)
    followup2(out, d, half_a, half_b, fam)
    followup3(out, d, half_b, fam)
    (RESULTS / "f04-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "f04-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
