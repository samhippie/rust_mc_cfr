"""Topic 04 tables: the value of revealing hidden information and its clairvoyant bound.
results/t04-tables.md

    python analysis/t04_reveal.py

Reads experiments/t04_reveal.py's results: t04-cases.csv (test cases), t04-reveal.csv,
t04-infosets.csv and t04-games.csv (the 136 LP games), t04-extra-*.csv (P4's extra games).
All values are over the game's payoff range except in the test-case table (the game's own
units). "Shown" means `refine:PLAYER:WHEN:WHAT`; WHEN = 0 is the root, eH the player's last
H decisions. G > 0 means G_min above TOL. Halves: E9's split (analysis/e10.py `halves`)
restricted to the 136, as topics 01 and 02 took them. Gzips the CSVs.
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402  (E9's half split)

RESULTS = ROOT / "results"
PACKED = ["t04-cases.csv", "t04-reveal.csv", "t04-infosets.csv", "t04-games.csv",
          "t04-extra-reveal.csv", "t04-extra-infosets.csv", "t04-extra-games.csv"]
TOL = 1e-6        # of the range: a G or dv below this counts as nil
BOUND_TOL = 1e-7  # of the range: a bound violation beyond this would be a bug
ON_PATH = 1e-9    # topic 01's: an infoset the profile reaches
EVPI_ZERO = 1e-6  # P5's threshold, of the range
POKER = ("kuhn", "leduc", "signal", "ocp")


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def spearman(a, b):
    ok = a.notna() & b.notna()
    return a[ok].rank().corr(b[ok].rank())


def f(x, digits=3):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f"{x:.{digits}g}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(f(x) for x in r) + " |" for r in rows]
    return out + [""]


def base(name):
    return name.split("+")[0].split(":")[0]


def halves():
    d = pd.read_csv(RESULTS / "e9-full.csv.gz")
    d = d[d.rule == "pdcfr+"]
    games = set(pd.read_csv(RESULTS / "sharpness.csv").game)
    a, b = e10.halves(sorted(d.game.unique()))
    return [g for g in a if g in games], [g for g in b if g in games]


def load():
    d = pd.read_csv(source("t04-reveal.csv"))
    d["when"] = d.when.astype(str)
    fam = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    d["family"] = d.game.map(fam)
    games = pd.read_csv(source("t04-games.csv")).set_index("game")
    info = pd.read_csv(source("t04-infosets.csv"))
    return d, games, info, fam


# ---------------------------------------------------------------- sections


def cases(out):
    c = pd.read_csv(source("t04-cases.csv"))
    out += ["## Test cases", "",
            "In each game's own units. Shown everything at the root (WHAT = all; `chance` for the repeated games, where P1 is "
            "shown the state and P2's moves stay simultaneous). `G_published` is G against the published equilibrium's P2 "
            "(call when the hand's level, (b + 1/2)/n, is above 2/5).", ""]
    rows = []
    for _, r in c.iterrows():
        rows.append([r.case, int(r.player), r.value, r.dv, r.G_min, r.G_star, r.G_star_int, r.get("G_published", np.nan),
                     r.dv / r.G_min if r.G_min > 1e-12 else np.nan])
    out += table(["Game", "Shown to", "v (P1)", "dv", "G_min", "G (vertex)", "G (interior)", "G (published P2)", "dv / G_min"], rows)
    # Aumann & Maschler: u(p) and its concave hull at 1/2
    am = {"am1": [np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 1.0]])],
          "am2": [np.array([[4.0, 0.0, 2.0], [4.0, 0.0, -2.0]]), np.array([[0.0, 4.0, -2.0], [0.0, 4.0, 2.0]])]}
    grid = np.linspace(0, 1, 201)
    lines = []
    for label, (a1, a2) in am.items():
        u = np.array([matrix_value(p * a1 + (1 - p) * a2) for p in grid])
        cav = concave_hull(grid, u)
        k = 100
        lines.append(f"- {label}: u(1/2) = {u[k]:.4g}, cav u(1/2) = {cav[k]:.4g}, so cav u − u = {cav[k] - u[k]:.4g} at p = 1/2.")
    out += ["Aumann–Maschler repeated games (P1 shown the state): the long-game limit of dv is cav u − u at the prior "
            "(computed here on a grid of 201 priors):", ""] + lines + [""]


def matrix_value(A):
    m, n = A.shape
    # max v s.t. x^T A >= v, sum x = 1
    c = np.zeros(m + 1)
    c[-1] = -1
    A_ub = np.hstack([-A.T, np.ones((n, 1))])
    r = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=np.hstack([np.ones((1, m)), [[0]]]), b_eq=[1],
                bounds=[(0, None)] * m + [(None, None)], method="highs")
    return -r.fun


def concave_hull(x, y):
    hull = []
    for i in range(len(x)):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (y2 - y1) * (x[i] - x1) <= (y[i] - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append((x[i], y[i]))
    hx, hy = zip(*hull)
    return np.interp(x, hx, hy)


def bound(out, d, extra):
    both = pd.concat([d, extra])
    out += ["## P1: the bound 0 ≤ dv ≤ G_min ≤ G(σ*)", ""]
    rows = []
    for label, x in (("136 LP games", d), ("extra games", extra)):
        rows.append([label, len(x), x.game.nunique(), int((x.dv < -BOUND_TOL).sum()), int((x.dv > x.G_min + BOUND_TOL).sum()),
                     int((x.G_min > x.G_star + BOUND_TOL).sum()), int((x.G_min > x.G_star_int + BOUND_TOL).sum()),
                     float((x.dv - x.G_min).max()), float(x.check_pi.abs().max())])
    out += table(["Set", "Refinements", "Games", "dv < 0", "dv > G_min", "G_min > G(vertex)", "G_min > G(interior)",
                  "max dv − G_min", "max |check_pi|"], rows)
    out += [f"Violations count beyond {BOUND_TOL:g} of the range. `check_pi`: the clairvoyant best response at WHEN = 0 "
            "(all) computed directly on the original tree minus the one on the Rust-refined tree. The opponent's "
            f"sequences mapped one to one in every refinement: {bool(both.opp_identity.all())}.", ""]
    # monotone in WHEN (a check: showing from later on is a coarser refinement)
    a = d[(d.what == "all") & ~d.when.str.startswith("e")].copy()
    a["w"] = a.when.astype(int)
    a = a.sort_values(["game", "player", "w"])
    steps = a.groupby(["game", "player"])[["G_min", "dv", "G_star"]].diff()
    out += [f"Monotone in depth (a check): of {steps.G_min.notna().sum()} steps WHEN = d → d+1, G_min rose in "
            f"{int((steps.G_min > BOUND_TOL).sum())}, dv in {int((steps.dv > BOUND_TOL).sum())}, G(vertex) in "
            f"{int((steps.G_star > BOUND_TOL).sum())}.", ""]


def ratios(x, gcol="G_min"):
    ok = x[gcol] > TOL
    return (x.dv / x[gcol])[ok]


def tightness(out, d, half_b):
    out += ["## P3: tightness dv / G by when the state is shown", ""]
    a = d[d.what == "all"]
    k = ["game", "player"]
    root = a[a.when == "0"].set_index(k)
    rows = []
    for label, games in (("all 136", None), ("half B", half_b)):
        r = root if games is None else root[root.index.get_level_values(0).isin(games)]
        for gcol in ("G_min", "G_star"):
            q = ratios(r, gcol)
            rows.append([label, f"root, {gcol}", len(r), len(q), q.median(), (q >= 0.8).mean(), (q < 0.5).mean(), (q > 1 - 1e-6).mean()])
    out += table(["Games", "Shown at, bound", "(game, player)", "G > 0", "median dv/G", "share ≥ 0.8", "share < 0.5", "share = 1"], rows)
    # paired: root against the last decisions, where the player makes two or more decisions
    e = a[a.when.str.startswith("e")].copy()
    e["h"] = e.when.str[1:].astype(int)
    e = e[e.G_min > TOL].sort_values("h").groupby(k).first()  # the latest showing that is worth anything
    e1 = a[a.when == "e1"].set_index(k)
    rows = []
    for label, games in (("all 136", None), ("half B", half_b)):
        for gcol in ("G_min", "G_star"):
            for late_label, late in (("e1 (last decision)", e1), ("latest eH with G > 0", e)):
                j = root.join(late, how="inner", suffixes=("", "_late"))
                if games is not None:
                    j = j[j.index.get_level_values(0).isin(games)]
                j = j[(j[gcol] > TOL) & (j[f"{gcol}_late"] > TOL)]
                r0, r1 = j.dv / j[gcol], j.dv_late / j[f"{gcol}_late"]
                p = wilcoxon(r1, r0).pvalue if len(j) > 5 else np.nan
                rows.append([label, gcol, late_label, len(j), r0.median(), r1.median(), (r1 >= 0.8).mean(), (r0 < 0.5).mean(),
                             (r1 > r0 + 1e-9).mean(), (r1 < r0 - 1e-9).mean(), p])
    out += ["Paired, where the player makes at least two decisions on some path and both G's are positive:", ""]
    out += table(["Games", "Bound", "Late showing", "(game, player)", "median dv/G root", "median dv/G late", "late ≥ 0.8",
                  "root < 0.5", "late tighter", "late looser", "Wilcoxon p"], rows)
    j = root.join(e1, how="inner", suffixes=("", "_late"))
    j = j[j.G_min > TOL]
    out += [f"Where D ≥ 2: G_min(e1)/G_min(root), the share of the clairvoyant gain that showing the state only at the "
            f"last decisions keeps: median {(j.G_min_late / j.G_min).median():.2f} over {len(j)} (game, player); "
            f"dv(e1)/dv(root): median {(j.dv_late / j.dv)[j.dv > TOL].median():.2f}.", ""]
    # by depth from the start, relative position
    s = a[~a.when.str.startswith("e") & (a.depth >= 2)].copy()
    s["pos"] = s.when.astype(int) / s.depth
    s = s[s.G_min > TOL]
    s["ratio"] = s.dv / s.G_min
    by = s.groupby(pd.cut(s.pos, [-0.01, 0.0, 0.34, 0.5, 0.67, 1.0])).ratio.agg(["count", "median", "mean"])
    out += ["dv / G_min against WHEN = d over the player's longest path D (WHEN = d, rows with G_min > 0, D ≥ 2):", ""]
    out += table(["d / D", "rows", "median", "mean"], [[str(i), int(r["count"]), r["median"], r["mean"]] for i, r in by.iterrows()])
    # by family at the root
    fam_rows = []
    for fam_name, x in root.groupby("family"):
        q = ratios(x)
        fam_rows.append([fam_name, len(x), len(q), q.median() if len(q) else np.nan, x.dv.median(), x.G_min.median()])
    out += ["At the root, by family (all 136):", ""]
    out += table(["Family", "(game, player)", "G > 0", "median dv/G_min", "median dv", "median G_min"], fam_rows)


def profiles(out, d, half_b):
    out += ["## P2: G(d) by depth, by family", ""]
    a = d[(d.what == "all") & ~d.when.str.startswith("e") & (d.depth >= 2)].copy()
    a["w"] = a.when.astype(int)
    k = ["game", "player"]
    g0 = a[a.w == 0].set_index(k).G_min
    a = a.join(g0.rename("G0"), on=k)
    a = a[a.G0 > TOL]
    a["rel"] = a.G_min / a.G0
    a["dvrel"] = a.dv / a.join(a[a.w == 0].set_index(k).dv.rename("dv0"), on=k).dv0
    # per (game, player): the share of G(0) left after one own decision, the mean over the ladder
    per = a.groupby(k).apply(lambda x: pd.Series({
        "D": x.depth.iloc[0], "family": x.family.iloc[0],
        "left1": x[x.w == 1].rel.iloc[0] if (x.w == 1).any() else np.nan,
        "auc": x.sort_values("w").rel.mean(),
        "flat_steps": int((x.sort_values("w").G_min.diff().abs() < TOL).sum()),
        "rel_last": x.sort_values("w").rel.iloc[-1]}), include_groups=False)
    info = pd.read_csv(source("t01-games.csv")).set_index("game")
    multi = info.multi_history_infosets.replace(0, np.nan)
    info["revealing_share"] = (info.infosets_revealing + info.infosets_both) / multi
    info["hidden_share"] = (info.infosets_hidden + info.infosets_both) / multi
    per = per.join(info[["revealing_share", "hidden_share", "infosets_star_reveals"]], on="game")
    rows = []
    for fam_name, x in per.groupby("family"):
        rows.append([fam_name, len(x), x.D.median(), x.left1.median(), x.auc.median(), x.rel_last.median(), (x.left1 > 1 - 1e-6).mean(),
                     x.revealing_share.median()])
    out += ["Per (game, player) with D ≥ 2 (D = the most own decisions on a path) and G_min(0) > 0. `left after 1`: "
            "G_min(1)/G_min(0), the share of the root's clairvoyant gain still there when the state is shown only from "
            "the player's second decision; `mean G(d)/G(0)`: over d = 0..D−1; `left at D−1`: from the last level.", ""]
    out += table(["Family", "(game, player)", "median D", "median left after 1", "median mean G(d)/G(0)", "median left at D−1",
                  "share none lost at d = 1", "median revealing share"], rows)
    for label, games in (("all", None), ("half B", half_b)):
        x = per if games is None else per[per.index.get_level_values(0).isin(games)]
        out += [f"Spearman over (game, player), {label} (n = {len(x)}): `left after 1` against the share of multi-history "
                f"infosets whose histories differ in what the opponent saw (topic 01's 'revealing' + 'both'): "
                f"{spearman(x.left1, x.revealing_share):+.2f}; against the share with hidden opponent actions: "
                f"{spearman(x.left1, x.hidden_share):+.2f}.", ""]
    # dv's profile next to G's
    dv = a[a.w == 1].dvrel
    out += [f"dv(1)/dv(0) over the same rows where dv(0) > 0: median {dv[np.isfinite(dv)].median():.3g}.", ""]
    return per


def poker_vs_goofspiel(out, d, extra):
    out += ["## P4: shown the other player's private state at the root: poker against Goofspiel info=winners", ""]
    x = pd.concat([d.assign(source="136"), extra.assign(source="extra")])
    x = x[x.when == "0"]
    x["base"] = x.game.map(base)

    def group(g):
        if g.startswith("goofspiel") and "info=winners" in g:
            return "goofspiel info=winners"
        if g.startswith("goofspiel"):
            return "goofspiel info=bids"
        if base(g) in POKER:
            return "poker (kuhn, leduc, signal)"
        if base(g) == "liars-dice":
            return "liar's dice"
        return None

    x["group"] = x.game.map(group)
    x = x[x.group.notna()].drop_duplicates(["game", "player", "what"])
    rows = []
    for (grp, what), y in x.groupby(["group", "what"]):
        for p in (1, 2):
            z = y[y.player == p]
            rows.append([grp, what, p, len(z), z.dv.median(), z.dv.max(), z.G_min.median(), (z.dv > TOL).mean()])
    out += table(["Group", "WHAT", "Shown to", "Games", "median dv", "max dv", "median G_min", "share dv > 0"], rows)
    gs = x[x.group.str.startswith("goofspiel")]
    out += ["Goofspiel rows:", ""]
    out += table(["Game", "Shown to", "WHAT", "dv", "G_min", "G (vertex)"],
                 [[r.game, int(r.player), r.what, r.dv, r.G_min, r.G_star] for _, r in gs.sort_values(["game", "player", "what"]).iterrows()])
    classic = x[x.game.isin(["kuhn", "leduc"]) & (x.what == "all")]
    out += table(["Game", "Shown to", "dv", "G_min", "G (vertex)"],
                 [[r.game, int(r.player), r.dv, r.G_min, r.G_star] for _, r in classic.iterrows()])


def modes(out, d):
    out += ["## What is shown: chance only, past moves, everything (root, 136 games)", ""]
    x = d[d.when == "0"].pivot_table(index=["game", "player", "family"], columns="what", values=["dv", "G_min"]).reset_index()
    rows = []
    for fam_name, y in x.groupby("family"):
        rows.append([fam_name, len(y), y[("dv", "chance")].median(), y[("dv", "past")].median(), y[("dv", "all")].median(),
                     (y[("G_min", "chance")] > TOL).mean(), (y[("G_min", "past")] > TOL).mean(), (y[("G_min", "all")] > TOL).mean()])
    out += table(["Family", "(game, player)", "median dv chance", "median dv past", "median dv all", "G>0 chance", "G>0 past", "G>0 all"], rows)


def purity(out, info, half_b):
    out += ["## P5: local clairvoyance gap EVPI(I) against purity", ""]
    rows = []
    for prof in ("star_int", "star"):
        x = info[(info.profile == prof) & (info.reach > ON_PATH) & (info.actions >= 2)]
        for label, games in (("all 136", None), ("half B", half_b)):
            y = x if games is None else x[x.game.isin(games)]
            spread = y[(y.histories > 1) & (y.belief_H > 1e-9)]
            point = y[(y.histories > 1) & (y.belief_H <= 1e-9)]
            for hl, z in (("all infosets", y), ("one history", y[y.histories == 1]), ("several, belief on one", point),
                          ("several, belief spread", spread)):
                zero = z[z.evpi < EVPI_ZERO]
                pos = z[z.evpi >= EVPI_ZERO]
                rows.append([prof, label, hl, len(z), len(zero), (zero.support == 1).mean() if len(zero) else np.nan,
                             len(pos), (pos.support > 1).mean() if len(pos) else np.nan])
    out += ["Infosets with two or more actions that the profile reaches (reach > 1e-9). Pure: one action above 1e-6 "
            "(at star_int, the interior equilibrium: pure there means pure in every equilibrium). EVPI over the range. "
            "'Belief on one': several histories, but the profile puts all the belief (chance and opponent reach) on one "
            "of them (entropy below 1e-9), so EVPI is nil by construction.", ""]
    out += table(["Profile", "Games", "Infosets", "n", f"EVPI < {EVPI_ZERO:g}", "share pure", f"EVPI ≥ {EVPI_ZERO:g}", "share mixed"], rows)
    # how concentrated the local value of information is: per game, the share of the summed reach x EVPI
    # in the top 10% of its infosets (by reach x EVPI)
    x = info[(info.profile == "star_int") & (info.reach > ON_PATH)].copy()
    x["w"] = x.reach * x.evpi
    def top(g):
        w = np.sort(g.w.values)[::-1]
        k = max(1, int(np.ceil(0.1 * len(w))))
        return w[:k].sum() / w.sum() if w.sum() > 0 else np.nan
    conc = x.groupby("game").apply(top, include_groups=False).dropna()
    fam = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    out += [f"Concentration: per game, the top 10% of reached infosets by reach × EVPI (at star_int) hold a median "
            f"{conc.median():.2f} of the game's summed reach × EVPI (10th–90th percentile {conc.quantile(0.1):.2f}–"
            f"{conc.quantile(0.9):.2f}, {len(conc)} games with any); by family: " +
            ", ".join(f"{k} {v:.2f}" for k, v in conc.groupby(conc.index.map(fam)).median().items()) + ".", ""]
    x = info[(info.profile == "star_int") & (info.reach > ON_PATH) & (info.actions >= 2) & (info.evpi < EVPI_ZERO) & (info.support > 1)]
    fam = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    by = x.assign(family=x.game.map(fam)).groupby("family").size()
    out += ["Mixed infosets with EVPI below the threshold at star_int, by family: " +
            ", ".join(f"{k} {v}" for k, v in by.items()) +
            f"; {int((x.histories == 1).sum())} of {len(x)} have one history, {int(((x.histories > 1) & (x.belief_H <= 1e-9)).sum())} "
            "several histories with the belief on one.", ""]


def rough(out, d, half_b):
    out += ["## G at a rough profile against G at σ* (root, all)", ""]
    r = d[(d.what == "all") & (d.when == "0")]
    rows = []
    for label, games in (("all 136", None), ("half B", half_b)):
        x = r if games is None else r[r.game.isin(games)]
        x = x[x.G_star > TOL]
        for prof in ("cfr100", "pdcfr100", "star_int"):
            q = x[f"G_{prof}"] / x.G_star
            rows.append([label, prof, len(x), spearman(x[f"G_{prof}"], x.G_star), spearman(x[f"G_{prof}"], x.G_min),
                         q.median(), q.quantile(0.1), q.quantile(0.9)])
    out += table(["Games", "Profile", "(game, player) with G(vertex) > 0", "Spearman with G(vertex)", "Spearman with G_min",
                  "median ratio to G(vertex)", "10%", "90%"], rows)


def theory(out, d, games, info):
    out += ["## Theory checks", ""]
    r = d[(d.what == "all") & (d.when == "0")].pivot_table(index="game", columns="player", values=["dv", "G_min"])
    r.columns = [f"{a}_{b}" for a, b in r.columns]
    g = games.join(r)
    g["dv_both"] = g.value_both - g.value
    lo = g.dv_both < -g.dv_2 - BOUND_TOL
    hi = g.dv_both > g.dv_1 + BOUND_TOL
    out += [f"Both players shown everything at the root (the perfect-information version), {g.value_both.notna().sum()} games: "
            f"v_both − v is positive in {int((g.dv_both > TOL).sum())}, negative in {int((g.dv_both < -TOL).sum())}, nil in "
            f"{int((g.dv_both.abs() <= TOL).sum())}. The sandwich −dv_2 ≤ v_both − v ≤ dv_1 (so −G_2 ≤ v_both − v ≤ G_1) "
            f"fails below in {int(lo.sum())} and above in {int(hi.sum())}.", ""]
    zero = g[(g.G_min_1 <= TOL) & (g.G_min_2 <= TOL)]
    x = info[(info.profile == "star_int") & (info.reach > ON_PATH) & (info.actions >= 2)]
    mixed = x[x.support > 1].groupby("game").size()
    out += [f"G_min(root) = 0 for both players in {len(zero)} games: v_both = v in "
            f"{int(((zero.value_both - zero.value).abs() <= TOL).sum())}; with no mixed reached infoset at the interior "
            f"equilibrium in {int(sum(mixed.get(k, 0) == 0 for k in zero.index))}." + (f" Games: {', '.join(zero.index[:12])}." if len(zero) else ""), ""]
    gs = g[(g.G_min_1 <= TOL) | (g.G_min_2 <= TOL)]
    out += [f"G_min(root) = 0 for at least one player in {len(gs)} games.", ""]


def main():
    d, games, info, fam = load()
    extra = pd.read_csv(source("t04-extra-reveal.csv"))
    extra["when"] = extra.when.astype(str)
    _, half_b = halves()
    out = ["# Topic 04 tables", "", "Written by `analysis/t04_reveal.py`. " + " ".join(__doc__.split("\n\n", 2)[2].split()), "",
           f"Half B: {len(half_b)} of the 136 games.", ""]
    cases(out)
    bound(out, d, extra)
    tightness(out, d, half_b)
    profiles(out, d, half_b)
    poker_vs_goofspiel(out, d, extra)
    modes(out, d)
    purity(out, info, half_b)
    rough(out, d, half_b)
    theory(out, d, games, info)
    (RESULTS / "t04-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print((RESULTS / "t04-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
