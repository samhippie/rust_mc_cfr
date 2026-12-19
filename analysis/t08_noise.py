"""Topic 08 tables: chance, luck and sampling noise from the tree. results/t08-tables.md

    python analysis/t08_noise.py

Reads experiments/t08_noise.py's results/t08-games.csv (284 games x profiles) and
results/t08-probe.csv, `lab probe`'s earlier records (results/probe-variance.csv, Phase 6;
results/e8-probe.csv, E8's ladder), E4's results (results/e4-targets.csv), E9's outcome on the
136 LP games (as analysis/t02_sharpness.py `load` takes it) and E5/E7's runs (as analysis/e8.py
takes them). Sets: E4's 192 mixed and 84 degenerate games kept apart; E6's ladder (15 games,
8 of them outside the corpus) reported on its own. Gzips the CSVs.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import e7  # noqa: E402
import e8  # noqa: E402

# analysis/t02_sharpness.py (experiments/ has a module of the same name)
_spec = importlib.util.spec_from_file_location("t02_analysis", ROOT / "analysis" / "t02_sharpness.py")
t02_sharpness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t02_sharpness)

RESULTS = ROOT / "results"
PACKED = ["t08-games.csv", "t08-probe.csv"]
VARIANTS = [("oracle", "oracle baseline (exact)"), ("os", "no baseline (exact)"), ("model", "modelled predictive baseline"),
            ("es", "external sampling, no baseline")]
PROFILES = ["uniform", "cfr100", "cfr100_cur"]
DICE = ["liars-dice:sides=5:dice=1-1:wild=1", "liars-dice:sides=6:dice=1-1:wild=1"]
KINDS = ("chance", "opp", "own")
DEFAULT, DEFAULT_ES = "dcfr:2:0.5:1 os:0.6/predict @1000", "dcfr:2:0.5:1 es/predict @1000"


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def spearman(a, b, idx=None):
    a, b = pd.Series(a), pd.Series(b)
    if idx is not None:
        a, b = a.reindex(idx), b.reindex(idx)
    ok = a.notna() & b.notna() & np.isfinite(a.astype(float)) & np.isfinite(b.astype(float))
    return a[ok].rank().corr(b[ok].rank()), int(ok.sum())


def fmt(rn):
    r, n = rn
    return f"{r:+.2f} ({n})" if n > 2 else "-"


def auc(score, positive):
    """P(a positive game scores above a negative one), ties counting half"""
    s = pd.Series(score).astype(float)
    pos, neg = s[positive].dropna().values, s[~positive].dropna().values
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def partial_spearman(x, y, controls):
    """Spearman of x and y after removing the controls' ranks from both by least squares"""
    d = pd.concat([x.rename("x"), y.rename("y")] + [c.rename(f"c{k}") for k, c in enumerate(controls)], axis=1).dropna()
    d = d[np.isfinite(d).all(axis=1)]
    r = d.rank()
    C = np.column_stack([np.ones(len(r))] + [r[f"c{k}"].values for k in range(len(controls))])
    res = {}
    for v in ("x", "y"):
        beta, *_ = np.linalg.lstsq(C, r[v].values, rcond=None)
        res[v] = r[v].values - C @ beta
    return float(np.corrcoef(res["x"], res["y"])[0, 1]), len(d)


def load():
    g = pd.read_csv(source("t08-games.csv"))
    for c, _ in VARIANTS:
        g["r_" + c] = g["var_" + c] / g.signal
    tot = g.var_os
    for pos in ("above", "below"):
        for k in KINDS:
            g[f"sh_{pos}_{k}"] = g[f"os_{pos}_{k}"] / tot
    g["sh_at_own"] = g.os_at / tot
    g["sh_chance"] = g.sh_above_chance + g.sh_below_chance
    g["sh_opp"] = g.sh_above_opp + g.sh_below_opp
    g["sh_own"] = g.sh_above_own + g.sh_at_own + g.sh_below_own
    g["chance_below_signal"] = g.os_below_chance / g.signal
    g["cost_ratio"] = (g.var_os * g.nodes_os) / (g.var_es * g.nodes_es)
    targets = pd.read_csv(RESULTS / "e4-targets.csv")
    info = targets.drop_duplicates("game").set_index("game")[["family", "degenerate"]]
    info["degenerate"] = info.degenerate.astype(bool)
    return g, info, targets


def probes():
    """E8's probe ratio (os:0.6/predict after 10,000 traversals, seed 1; the ladder's record
    wins, as analysis/e8.py has it), the same on seed 2, and Phase 6's at warm 0"""
    mine = pd.read_csv(source("t08-probe.csv"))
    old = pd.concat([pd.read_csv(RESULTS / "probe-variance.csv"), pd.read_csv(RESULTS / "e8-probe.csv")])
    old = old[old.estimator == "os:0.6/predict"]

    def ratio(p):
        p = p.drop_duplicates("game", keep="last").set_index("game")
        return p.variance / p.signal

    w10 = ratio(old[old.warm == 10_000])
    w10s2 = ratio(mine[(mine.estimator == "os:0.6/predict") & (mine.warm == 10_000)])
    w0 = ratio(pd.concat([old[old.warm == 0], mine[(mine.estimator == "os:0.6/predict") & (mine.warm == 0)]]))
    nb = mine[mine.estimator == "os:0.6"].set_index("game")
    return w10, w10s2, w0, nb


def section_checks(out, g, nb):
    u = g[g.profile == "uniform"].set_index("game")
    x = nb.variance / u.var_os.reindex(nb.index)
    q = x.quantile([0, 0.05, 0.5, 0.95, 1])
    worst = x.sort_values().head(3)
    out += ["## 0. The exact formula against the lab's sampling", "",
            f"`lab probe --est os:0.6 --warm 0 --samples 100000` (uniform play, no baseline) on all {len(x)} games, against "
            "the exact variance at uniform play: probe over exact, min "
            f"{q[0]:.3f}, 5% {q[0.05]:.3f}, median {q[0.5]:.4f}, 95% {q[0.95]:.3f}, max {q[1]:.3f}. Lowest: "
            + ", ".join(f"`{k}` {v:.3f}" for k, v in worst.items()) + " (heavy tails: a sample variance falls short of "
            "the variance until the rare paths are sampled). Signal over exact signal: "
            f"{(nb.signal / u.signal.reindex(nb.index)).min():.5f} to {(nb.signal / u.signal.reindex(nb.index)).max():.5f}; "
            f"nodes per traversal over exact: {(nb.nodes / u.nodes_os.reindex(nb.index)).min():.3f} to "
            f"{(nb.nodes / u.nodes_os.reindex(nb.index)).max():.3f} (the probe prints one decimal). The CFR average's "
            "NashConv at 100 iterations against `lab features`' cfr_nc_100: see the P1 section.", ""]
    big = pd.read_csv(source("t08-probe.csv"))
    big = big[big.samples == 1_000_000].set_index("game")
    out += ["**The predictive baseline with the strategy held, given time** (`lab probe --est os:0.6/predict --warm 0 "
            "--samples 1000000`, uniform play): variance against the exact no-baseline and oracle-baseline variances, and "
            "Phase 6's 10,000-sample probe of the same", "",
            "| Game | Probe, 1e6 samples | Probe, 1e4 samples (Phase 6) | Oracle (exact) | No baseline (exact) | Model, 1e4 window |",
            "|---|---|---|---|---|---|"]
    old = pd.read_csv(RESULTS / "probe-variance.csv")
    old = old[(old.estimator == "os:0.6/predict") & (old.warm == 0)].set_index("game")
    for game in big.index:
        out.append(f"| `{game}` | {big.loc[game, 'variance']:.4g} | {old.variance.get(game, np.nan):.4g} | {u.var_oracle[game]:.4g} | "
                   f"{u.var_os[game]:.4g} | {u.var_model[game]:.4g} |")
    out.append("")


def section_p1(out, g, info, w10, w10s2, w0):
    mixed = info.index[~info.degenerate]
    deg = info.index[info.degenerate]
    ladder = pd.read_csv(RESULTS / "e8-probe.csv").game.tolist()
    feats = pd.read_csv(RESULTS / "features.csv").set_index("game")
    c = g[g.profile == "cfr100"].set_index("game")
    rel = (c.nash_conv / feats.cfr_nc_100.reindex(c.index)).dropna()
    out += ["## 1. P1: the exact ratio against `lab probe`'s", "",
            f"Profile check: this CFR's 100-iteration average has NashConv within 1e-6 (relative) of `lab features`' "
            f"cfr_nc_100 on {int((abs(rel - 1) < 1e-6).sum())} of {len(rel)} corpus games, within 1% on "
            f"{int((abs(rel - 1) < 0.01).sum())}; ratio range {rel.min():.3f}-{rel.max():.3f} (the rest are topic 01's "
            "tie-order differences).", "",
            "**Spearman with E8's probe ratio** (os:0.6/predict after 10,000 traversals of sampled CFR, seed 1, as "
            "analysis/e8.py reads it). Exact ratio = variance / signal, both summed over every infoset and action of "
            "both players, as `lab probe` sums them.", "",
            "| Profile | Variant | Mixed | Degenerate | Ladder | All |", "|---|---|---|---|---|---|"]
    for prof in PROFILES:
        q = g[g.profile == prof].set_index("game")
        for v, label in VARIANTS:
            out.append(f"| {prof} | {label} | {fmt(spearman(w10, q['r_' + v], mixed))} | {fmt(spearman(w10, q['r_' + v], deg))} | "
                       f"{fmt(spearman(w10, q['r_' + v], ladder))} | {fmt(spearman(w10, q['r_' + v], w10.index))} |")
    out += ["", "**Ceilings and parts:**", "",
            f"- The probe against itself (seed 1 against seed 2, same convention): mixed {fmt(spearman(w10, w10s2, mixed))}, "
            f"degenerate {fmt(spearman(w10, w10s2, deg))}, ladder {fmt(spearman(w10, w10s2, ladder))}.",
            f"- Phase 6's probe at warm 0 (uniform play held, 10,000 samples, the baseline learning from zero) against "
            "the exact ratio at uniform: " + "; ".join(
                f"{label} mixed {fmt(spearman(w0, g[g.profile == 'uniform'].set_index('game')['r_' + v], mixed))}, degenerate "
                f"{fmt(spearman(w0, g[g.profile == 'uniform'].set_index('game')['r_' + v], deg))}"
                for v, label in VARIANTS[:3]) + "."]
    q = g[g.profile == "cfr100"].set_index("game")
    out += [f"- At cfr100, the signal alone (1 / signal) against the probe ratio: mixed {fmt(spearman(w10, 1 / q.signal, mixed))}; "
            f"the oracle variance alone: {fmt(spearman(w10, q.var_oracle, mixed))}.",
            f"- Warm 0 against warm 10,000 probe ratios (both the lab's): mixed {fmt(spearman(w0, w10, mixed))}.", ""]
    # levels on the selection games and the dice
    sel = e7.selection_games()
    rows = ["**Levels on E7's selection games** (E8's table, with the exact ratios beside it)", "",
            "| Game | Probe (E8) | Probe, seed 2 | Oracle at cfr100 | No baseline at cfr100 | Model at cfr100 | Model at cfr100_cur | Oracle at uniform |",
            "|---|---|---|---|---|---|---|---|"]
    u = g[g.profile == "uniform"].set_index("game")
    cur = g[g.profile == "cfr100_cur"].set_index("game")
    for game in sorted(sel, key=lambda x: w10.get(x, np.nan)):
        rows.append(f"| `{game}` | {w10.get(game, np.nan):.0f} | {w10s2.get(game, np.nan):.0f} | {q.r_oracle.get(game, np.nan):.0f} | "
                    f"{q.r_os.get(game, np.nan):.0f} | {q.r_model.get(game, np.nan):.0f} | {cur.r_model.get(game, np.nan):.0f} | "
                    f"{u.r_oracle.get(game, np.nan):.0f} |")
    out += rows + [""]
    # the ladder on 8 seeds
    mine = pd.read_csv(source("t08-probe.csv"))
    e8p = pd.read_csv(RESULTS / "e8-probe.csv")
    d = pd.concat([e8p, mine[(mine.estimator == "os:0.6/predict") & (mine.warm == 10_000)]])
    d = d[d.game.isin(ladder)].assign(ratio=lambda x: x.variance / x.signal)
    pr = d.pivot_table(index="game", columns="seed", values="ratio")
    med = pr.median(axis=1)
    out += ["**E6's ladder, E8's probe on 8 seeds** (seed 1 is E8's record; seeds 2-8 run here; the seed sets both the "
            "sampled CFR run that makes the profile and the probe's samples)", "",
            "| Game | Seed 1 | Median of 8 | Min | Max | Model at cfr100 | Model at cfr100_cur | Oracle at cfr100 |",
            "|---|---|---|---|---|---|---|---|"]
    for game in med.sort_values().index:
        out.append(f"| `{game}` | {pr.loc[game, 1]:.0f} | {med[game]:.0f} | {pr.loc[game].min():.0f} | {pr.loc[game].max():.0f} | "
                   f"{q.r_model.get(game):.0f} | {cur.r_model.get(game):.0f} | {q.r_oracle.get(game):.0f} |")
    out += ["", f"Spearman over the 15, the 8-seed median against: model at cfr100 {fmt(spearman(med, q.r_model))}, model at "
            f"cfr100_cur {fmt(spearman(med, cur.r_model))}, oracle at cfr100 {fmt(spearman(med, q.r_oracle))}; seed 1 alone against "
            f"the median {fmt(spearman(pr[1], med))}.", ""]


def section_decomposition(out, g, info):
    q = g[g.profile == "cfr100"].set_index("game")
    q = q.join(info, how="left")
    q["family"] = q.family.fillna("ladder (not in the corpus)")
    cols = [f"sh_above_{k}" for k in KINDS] + ["sh_at_own"] + [f"sh_below_{k}" for k in KINDS]
    names = ["above: chance", "above: opponent", "above: own", "at: own", "below: chance", "below: opponent", "below: own"]
    out += ["## 2. Where outcome sampling's noise comes from (no baseline, cfr100)", "",
            "Shares of the per-traversal regret variance, summed over slots: each node's between-children variance on the "
            "sampled path, by the node's kind and its place relative to the infoset (above: which history is reached, "
            "the oracle baseline's whole variance; at: the traverser's sampled action; below: the sampled value, which a "
            "perfect baseline removes). Medians over mixed games per family, then the two dice.", "",
            "| Set | Games | " + " | ".join(names) + " | Oracle / no baseline |", "|---|---|" + "---|" * (len(names) + 1)]
    q["oracle_share"] = q.var_oracle / q.var_os
    for fam, d in q[~q.degenerate.fillna(False).astype(bool)].groupby("family"):
        out.append(f"| {fam} | {len(d)} | " + " | ".join(f"{d[c].median():.2f}" for c in cols) + f" | {d.oracle_share.median():.2f} |")
    for game in DICE:
        out.append(f"| `{game}` | 1 | " + " | ".join(f"{q.loc[game, c]:.3f}" for c in cols) + f" | {q.loc[game, 'oracle_share']:.2f} |")
    by = q[q.degenerate.notna() & ~q.degenerate.fillna(False).astype(bool)]
    out += ["", f"Over E4's {len(by)} mixed games (median): chance {by.sh_chance.median():.2f}, opponent {by.sh_opp.median():.2f}, "
            f"own exploration {by.sh_own.median():.2f}; games where chance is the largest of the three: "
            f"{int(((by.sh_chance > by.sh_opp) & (by.sh_chance > by.sh_own)).sum())}, the opponent: "
            f"{int(((by.sh_opp > by.sh_chance) & (by.sh_opp > by.sh_own)).sum())}, own: "
            f"{int(((by.sh_own > by.sh_chance) & (by.sh_own > by.sh_opp)).sum())}. Games with no chance node below any "
            f"decision (chance-below share exactly 0): {int((by.os_below_chance == 0).sum())} of {len(by)}.", ""]


def pct(series, game, corpus):
    """Percentile of the game among E4's corpus, the game added if it is not in it"""
    s = series.reindex(sorted(set(corpus) | {game})).dropna()
    return (s < s[game]).mean() * 100 if game in s.index else np.nan


def section_p2(out, g, info):
    out += ["## 3. P2: chance below decisions and the dice", "",
            "Percentile of the 5- and 6-sided dice (one die each, wild ones) among E4's 276 games (100 = highest), at "
            "cfr100 (uniform in brackets). The 5-sided dice are in the corpus (a mixed game); the 6-sided are only on E6's "
            "ladder and are ranked as if added (277 games).", "",
            "| Measure | 5 sides | 6 sides | Corpus median |", "|---|---|---|---|"]
    q = g[g.profile == "cfr100"].set_index("game")
    u = g[g.profile == "uniform"].set_index("game")
    corpus = info.index
    measures = [("sh_below_chance", "chance below: share of the no-baseline variance"),
                ("chance_below_signal", "chance below / signal"),
                ("sh_above_chance", "chance above: share"),
                ("r_os", "no-baseline variance / signal"), ("r_oracle", "oracle variance / signal"), ("r_model", "model variance / signal"),
                ("sh_at_own", "at the infoset (own sampled action): share"),
                ("sh_below_opp", "opponent below: share"), ("sh_above_opp", "opponent above: share"),
                ("rare_max", "largest importance weight x payoff (rare_max)"), ("nodes_os", "nodes per OS traversal"),
                ("luck_chance", "luck share (chance only)")]
    for col, label in measures:
        cells = [f"{pct(q[col], d, corpus):.0f} ({pct(u[col], d, corpus):.0f})" for d in DICE]
        out.append(f"| {label} | {cells[0]} | {cells[1]} | {q[col].reindex(corpus).median():.3g} |")
    dq = q.loc[DICE]
    out += ["", "Values at cfr100: " + "; ".join(
        f"`{d}` chance-below share {dq.loc[d, 'sh_below_chance']:.3f}, chance-above share {dq.loc[d, 'sh_above_chance']:.4f}, "
        f"no-baseline ratio {dq.loc[d, 'r_os']:.0f}, oracle ratio {dq.loc[d, 'r_oracle']:.0f}" for d in DICE) + ".", ""]


def section_p3(out, g, info, targets):
    p = targets.pivot_table(index="game", columns="config", values="nc_1e+08")
    mixed = info.index[~info.degenerate]
    pos_default = (p[DEFAULT] / p[DEFAULT_ES]) >= 6
    pairs = [("cfr os:0.6/predict", "cfr es/predict"), (DEFAULT, DEFAULT_ES), ("dcfr os:0.6/predict @1000", "dcfr es/predict @1000"),
             ("plus os:0.6/predict", "plus es/predict")]
    pos_any = pd.concat([(p[a] / p[b]) >= 6 for a, b in pairs], axis=1).any(axis=1)
    pos_nb = (p["cfr os:0.6"] / p["cfr es"]) >= 6
    best_ratio = p[[c for c in p.columns if "os:" in c]].min(axis=1) / p[[c for c in p.columns if " es" in c]].min(axis=1)
    sets = [("default vs its ES twin >= 6x", pos_default), ("any predictive-baseline pair >= 6x", pos_any),
            ("`cfr os:0.6` vs `cfr es` >= 6x (no baselines)", pos_nb)]
    out += ["## 4. P3: rare large payoffs and where external sampling wins", "",
            "Positives among E4's 192 mixed games (NashConv at 1e8 nodes, median of 5 seeds): "
            + "; ".join(f"{name}: " + ", ".join(f"`{x}`" for x in sorted(s[s].index.intersection(mixed))) for name, s in sets)
            + f". The best outcome-sampling configuration is never 6x behind the best external-sampling one on a mixed game "
            f"(max {best_ratio.reindex(mixed).max():.1f}x); on degenerate games it is on "
            f"{int((best_ratio.reindex(info.index[info.degenerate]) >= 6).sum())} of 84.", "",
            "**AUC on the mixed games** (P3's measure is `rare_lit`: max over traversers and terminals of the terminal's reach "
            "under sigma over its outcome-sampling probability, times |payoff| over the range)", "",
            "| Measure | Profile | " + " | ".join(name for name, _ in sets) + " | Spearman with log(default / ES twin) |",
            "|---|---|" + "---|" * (len(sets) + 1)]
    lr = np.log10(p[DEFAULT] / p[DEFAULT_ES])
    measures = [("rare_lit", "rare large payoff (as defined)"), ("rare_max", "largest abs. payoff / sampling probability (unweighted)"),
                ("rare_conc", "largest terminal's share of E[Y^2]"), ("r_os", "no-baseline variance / signal"),
                ("r_model", "model variance / signal"), ("r_oracle", "oracle variance / signal"),
                ("cost_ratio", "OS / ES variance x nodes (no baselines)")]
    for col, label in measures:
        for prof in ("cfr100", "uniform"):
            q = g[g.profile == prof].set_index("game")[col].reindex(mixed)
            cells = [f"{auc(q, s.reindex(mixed).fillna(False).astype(bool)):.2f}" for _, s in sets]
            out.append(f"| {label} | {prof} | " + " | ".join(cells) + f" | {fmt(spearman(q, lr, mixed))} |")
    q = g[g.profile == "cfr100"].set_index("game").reindex(mixed)
    out += ["", "Ranks of the default's positives among the 192 (1 = highest), at cfr100: " + "; ".join(
        f"`{x}`: rare_lit {int(q.rare_lit.rank(ascending=False)[x])}, rare_max {int(q.rare_max.rank(ascending=False)[x])}, "
        f"r_os {int(q.r_os.rank(ascending=False)[x])}, cost ratio {int(q.cost_ratio.rank(ascending=False)[x])}"
        for x in sorted(pos_default[pos_default].index.intersection(mixed))) + "."]
    dice = [x for x in mixed if x.startswith("liars-dice")]
    out += ["", f"Within the {len(dice)} mixed games built on liar's dice, ranks (1 = highest) of rare_max: " + ", ".join(
        f"`{x}` {int(q.rare_max.reindex(dice).rank(ascending=False)[x])}" for x in sorted(dice)) + f"; rare_lit's AUC within them "
        f"(default set): {auc(q.rare_lit.reindex(dice), pos_default.reindex(dice).fillna(False).astype(bool)):.2f}, rare_max's "
        f"{auc(q.rare_max.reindex(dice), pos_default.reindex(dice).fillna(False).astype(bool)):.2f}. An indicator for "
        f"'built on liar's dice' alone has AUC {auc(pd.Series([float(x in dice) for x in mixed], index=mixed), pos_default.reindex(mixed).fillna(False).astype(bool)):.2f} on the 192.", ""]


def section_p4(out, g):
    s, A, B = t02_sharpness.load()
    lp = s.index
    out += ["## 5. P4 and luck: luck share against full-pass difficulty", "",
            "The 136 LP games; outcome: E9's `pdcfr+` average NashConv after 5,000 iterations over the range (log10, floor "
            f"1e-16), E9's half split restricted to the 136 ({len(A)} on A, {len(B)} on B). Controls: size (log total "
            "sequences, or log nodes) and sharpness (analysis/sharpness.py). Partial Spearman: ranks, controls' ranks "
            "removed by least squares from both.", "",
            "| Luck measure | Profile | Raw: A | Raw: B | Partial (sequences, sharpness): A | B | All | Partial (nodes, sharpness): B |",
            "|---|---|---|---|---|---|---|---|"]
    size = np.log10(s.sequences_p1 + s.sequences_p2)
    for col, label in [("luck_chance", "chance only"), ("mix_share", "mixing (P1 + P2)"), ("luck_mix_min", "mixing-too, lower of the two players"),
                       ("mix_asym", "P1 mixing minus P2 mixing, absolute")]:
        for prof in ("cfr100", "star", "uniform"):
            q = g[g.profile == prof].set_index("game")
            q = q.assign(mix_share=q.mix_p1 + q.mix_p2, luck_mix_min=np.minimum(q.luck_mix_p1, q.luck_mix_p2),
                         mix_asym=abs(q.mix_p1 - q.mix_p2))
            x = q[col].reindex(lp)
            nodes = np.log10(q.nodes.reindex(lp))
            cells = [fmt(spearman(x, s.avg, A)), fmt(spearman(x, s.avg, B))]
            for idx in (A, B, list(lp)):
                r, n = partial_spearman(x.loc[idx], s.avg.loc[idx], [size.loc[idx], s.log_sharp.loc[idx]])
                cells.append(f"{r:+.2f} ({n})")
            r, n = partial_spearman(x.loc[B], s.avg.loc[B], [nodes.loc[B], s.log_sharp.loc[B]])
            cells.append(f"{r:+.2f} ({n})")
            out.append(f"| {label} | {prof} | " + " | ".join(cells) + " |")
    q = g[g.profile == "cfr100"].set_index("game").reindex(lp)
    st = g[g.profile == "star"].set_index("game").reindex(lp)
    u = g[g.profile == "uniform"].set_index("game").reindex(lp)
    out += ["", f"Controls against the outcome (Spearman, half B): sharpness {fmt(spearman(s.log_sharp, s.avg, B))}, "
            f"log sequences {fmt(spearman(size, s.avg, B))}. Luck (chance only) at cfr100 against size: "
            f"{fmt(spearman(q.luck_chance, size, list(lp)))}, against sharpness {fmt(spearman(q.luck_chance, s.log_sharp, list(lp)))}. "
            f"Luck at cfr100 against luck at star: {fmt(spearman(q.luck_chance, st.luck_chance, list(lp)))}; at uniform against star: "
            f"{fmt(spearman(u.luck_chance, st.luck_chance, list(lp)))}.", ""]
    # descriptive, corpus
    g2 = g[g.profile.isin(["uniform", "cfr100"])].copy()
    info = pd.read_csv(RESULTS / "e4-targets.csv").drop_duplicates("game").set_index("game")[["family", "degenerate"]]
    g2 = g2.join(info, on="game")
    g2 = g2[g2.degenerate.notna()]
    g2["degenerate"] = g2.degenerate.astype(bool)
    out += ["**Luck shares over E4's corpus** (median; chance only, P1 mixing, P2 mixing; the mixing-too variant for player "
            "i is chance + the opponent's mixing; their mean over the two players is (1 + chance) / 2, so it ranks games as "
            "the chance-only share does)", "",
            "| Family | Set | Games | uniform: chance | cfr100: chance | cfr100: P1 mixing | cfr100: P2 mixing | cfr100: mixing-too, lower player |",
            "|---|---|---|---|---|---|---|---|"]
    for (fam, dg), d in g2.groupby(["family", "degenerate"]):
        du, dc = d[d.profile == "uniform"], d[d.profile == "cfr100"]
        out.append(f"| {fam} | {'degenerate' if dg else 'mixed'} | {len(dc)} | {du.luck_chance.median():.2f} | {dc.luck_chance.median():.2f} | "
                   f"{dc.mix_p1.median():.2f} | {dc.mix_p2.median():.2f} | {np.minimum(dc.luck_mix_p1, dc.luck_mix_p2).median():.2f} |")
    out.append("")


def section_p5(out, g):
    sel = e8.table(e7.selection_scores())[e8.NAMES]
    _, held = e5.panel_and_held_out()
    held = [x for x in held if x not in e7.selection_games()]
    test = e8.table(e5.scores(e7.source("e5-confirm.csv"), e7.REFERENCES, held, seeds=range(11, 16)))[e8.NAMES]
    choices = [("probe (E8)", e8.noise())]
    for prof, v in [("cfr100", "oracle"), ("cfr100", "model"), ("cfr100", "os"), ("cfr100_cur", "model"), ("uniform", "oracle")]:
        q = g[g.profile == prof].set_index("game")
        choices.append((f"exact: {v} at {prof}", np.log10(q["r_" + v])))
    out += ["## 6. P5: E8's rule with the exact ratio", "",
            f"E8's procedure (analysis/e8.py): threshold chosen by the lowest geometric mean on E7's {len(sel)} selection games "
            f"(seeds 1-5), tested on E5's {len(test)} held-out games (seeds 11-15); `/predict` below the threshold, "
            "`/guess:base:0.3` above. Only the noise measure changes; the runs are E5's and E7's.", "",
            "| Noise measure | Threshold | Held out: geo. mean | 95% interval | Worst | Picks `/predict` | Selection games | Rank corr. with `/predict` over `/guess`, selection | held out |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, vs in choices:
        s = sel[sel.index.isin(vs.index)]
        cuts = np.sort(vs.reindex(s.index).values)
        cand = np.concatenate([[cuts[0] - 1], (cuts[1:] + cuts[:-1]) / 2, [cuts[-1] + 1]])
        means = [e8.chosen(s, vs, t).mean() for t in cand]
        best = cand[int(np.argmin(means))]
        x = e8.chosen(test, vs, best)
        lo, hi = e8.boot(x)
        rs = (s.predict - s["guess:base:0.3"]).rank().corr(vs.reindex(s.index).rank())
        rt = (test.predict - test["guess:base:0.3"]).rank().corr(vs.reindex(test.index).rank())
        out.append(f"| {name} | {10 ** best:.0f} | {e8.ratio(x.mean())} | {e8.ratio(lo)}-{e8.ratio(hi)} | {e8.ratio(x.max())} | "
                   f"{int((vs.reindex(test.index) < best).sum())} of {len(test)} | {e8.ratio(e8.chosen(s, vs, best).mean())} | {rs:+.2f} | {rt:+.2f} |")
    for name, x in [("always `/predict`", test.predict), ("always `/guess:base:0.3`", test["guess:base:0.3"]),
                    ("the better of the two, afterwards", test[["predict", "guess:base:0.3"]].min(axis=1))]:
        lo, hi = e8.boot(x)
        out.append(f"| {name} | - | {e8.ratio(x.mean())} | {e8.ratio(lo)}-{e8.ratio(hi)} | {e8.ratio(x.max())} | - | - | - | - |")
    # threshold sensitivity for the main exact measure
    q = np.log10(g[g.profile == "cfr100"].set_index("game").r_oracle)
    out += ["", "**Other thresholds, oracle at cfr100** (geometric mean of the ratio to the default; held-out worst)", "",
            "| Threshold | Selection | Held out | Held out, worst |", "|---|---|---|---|"]
    for t in [10, 30, 100, 300, 1000, 3000, 10000, 30000]:
        x = e8.chosen(test, q, np.log10(t))
        out.append(f"| {t} | {e8.ratio(e8.chosen(sel, q, np.log10(t)).mean())} | {e8.ratio(x.mean())} | {e8.ratio(x.max())} |")
    out.append("")


def pack():
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.GzipFile(packed, "wb", mtime=0) as dst:
                shutil.copyfileobj(src, dst)


def main():
    g, info, targets = load()
    w10, w10s2, w0, nb = probes()
    out = ["# Topic 08: chance, luck and sampling noise from the tree", "",
           f"{g.game.nunique()} games (E4's 276 and E6's ladder); profiles uniform, `cfr100` (CFR's 100-iteration average), "
           "`cfr100_cur` (its current iterate) and, on the 136 LP games, `star` (the LP's vertex). Outcome sampling with "
           "epsilon 0.6, as `lab probe` and E4-E8 ran it. Ratios are variance / signal as `lab probe` reports them.", ""]
    section_checks(out, g, nb)
    section_p1(out, g, info, w10, w10s2, w0)
    section_decomposition(out, g, info)
    section_p2(out, g, info)
    section_p3(out, g, info, targets)
    section_p4(out, g)
    section_p5(out, g)
    (RESULTS / "t08-tables.md").write_text("\n".join(out), encoding="utf-8")
    pack()
    print("wrote results/t08-tables.md")


if __name__ == "__main__":
    main()
