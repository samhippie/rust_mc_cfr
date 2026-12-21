"""Topic 05's follow-ups: results/f05-tables.md

    python analysis/f05_hidden.py

Reads results/f05-*.csv (experiments/f05_hidden.py) and topic 05's results/t05-*.csv, writes
results/f05-tables.md and gzips the raw CSVs. Definitions, fixed before the results were
looked at (each follow-up's prediction is the topic file's):

Scores. NashConv is the better of the average and the last iterate at the budget, over the
payoff range (a copy scaled by K has range x K). Floors: rel2 = 2e-15 x range (primary) and
abs = 1e-15 (absolute, the lab's old floor), both reported. "Solved" is <= 1e-13 of the range
(topic 05's line). Over rounding copies, a game's score is the mean of its copies' log10
scores; a per-game outcome counts only if it holds in every copy.

Follow-up 1 (P4's pairs). The 24 mixed games with private state (results/t05-p4-pairs.csv,
`private` and not `degenerate_o`); "the 17" are those whose recorded pdcfr+ original was
above 1e-13. Confirmed if, under pdcfr+ and under UCF, at least 16 of the 17 reach 1e-13
after the reveal in every copy, and duel:seed=42's revealed run stays above 1e-10 in every
copy under both; against if 3 or more of the 17 fail under a rule, or the seed=42 reversal
vanishes.

Follow-up 2 (endgames). Confirmed if each fixed-team endgame's E17 NashConv (pokesim's, payoffs
in [-1, 1]) at 3,000 work is at most 1e-12; against if they plateau near 1e-6 like e10. Delta v
for P1 = the deal-weighted (6:3:2) exact value of the three fixed-team games minus e10's value
at its E17 solve, over topic 12's G for P1's team at the root (results/t12-g.csv).

Follow-up 3 (irrelevant splits). Per game, the mean over seeds 1-32 of log10 NashConv (the
sampled default, rel2 floor). A level's cost is its mean minus level 0's; a control's cost
the same. Judged at each instance's last mixed level (dice 2, Goofspiel 1, duel 3), the levels
where topic 05 found the sampled default worse: "as much" if |control cost - level cost| <=
0.1 decades, "less than a third" if control cost < level cost / 3. Bands: 5-95% over 20,000
bootstrap resamples of the seeds (each game resampled on its own).

Follow-up 4 (step account). Per ladder and rule, the level scores s_0..s_4 (mean over copies,
rel2 floor); step k's drop d_k = s_(k-1) - s_k; the total drop s_0 - s_4. The step account
holds for a ladder if its largest step carries at least 80% of the total drop and that step
leads into the level where the last private state is shown (poker and signal: 4; duels: 3)
or the first level E4 calls pure (cfr's last iterate below 1e-12 of the range). The prediction
holds if at least 3 of the 4 new ladders pass. Against: the drop spreads over the steps in
proportion to the fall in G (root G_min of both players summed): the Pearson correlation of
the per-step shares of the drop and of G's fall is reported with the largest share. Copies:
the share of 20,000 draws (one copy per level) in which the ladder passes.

Follow-up 5 (dial). Per dial and accuracy: pdcfr+ and UCF (mean over copies) and E4's purity.
The mixed range is the accuracies whose game is not pure. Confirmed if pdcfr+ moves by less than
1 decade (max - min of the level scores) over the mixed range and drops at the first pure
accuracy; against if it falls by several decades (2 or more) smoothly while mixed.
"""

import gzip
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SOLVED = 1e-13
DRAWS = 20_000
RAW = ["f05-p4.csv", "f05-split.csv", "f05-split-games.csv", "f05-stalled.csv", "f05-stalled-ladders.csv", "f05-glp.csv",
       "f05-dial.csv", "f05-dial-games.csv", "f05-endgames.csv"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load("f05_experiment", ROOT / "experiments" / "f05_hidden.py")


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def read(name, **kw):
    p = source(name)
    return pd.read_csv(p, **kw) if p.exists() else None


def e(v, digits=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return "0" if abs(v) < 1e-290 else f"{v:.{digits}e}"


def f2(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}"


def ranges():
    """payoff range per game string: topic 05's files, else the base game's (a transform list
    of refine, blind, see or hint changes no payoff)"""
    r = {}
    for name in ("t05-p4.csv", "t05-levels.csv", "t05-lp.csv"):
        d = read(name)
        if d is not None and "range" in d:
            r.update(d.dropna(subset=["range"]).drop_duplicates("game", keep="last").set_index("game").range.to_dict())
    s = read("sharpness.csv")
    r.update(s.set_index("game").range.to_dict())
    g = read("f05-glp.csv")
    if g is not None and "range" in g:
        r.update(g.dropna(subset=["range"]).set_index("game").range.to_dict())
    return r


RANGE = {}


def range_of(game):
    if not RANGE:
        RANGE.update(ranges())
    if game in RANGE:
        return RANGE[game]
    base = re.split(r"\+(?:refine|blind)", game)[0]
    base = re.sub(r":see=\d", "", base)
    base = re.sub(r":?hint[12]=[0-9.e-]+", "", base)
    if base.endswith(":"):
        base = base[:-1]
    if base in RANGE:
        return RANGE[base]
    raise KeyError(game)


def scored(d):
    """adds rel (NashConv over the range), the rel2 and abs log scores, per row"""
    d = d.copy()
    d["R"] = d.game.map(range_of) * d.scale.astype(float)
    best = d[["nash_conv", "nash_conv_last"]].min(axis=1)
    d["rel"] = best / d.R
    d["rel2"] = np.log10(np.maximum(d.rel, 2e-15))
    d["abs"] = np.log10(np.maximum(best, 1e-15) / d.R)
    return d


# ---------------------------------------------------------------- follow-up 1


def fu1(out):
    d = read("f05-p4.csv", dtype={"scale": str})
    if d is None:
        out += ["## Follow-up 1", "", "(no results yet)", ""]
        return
    d = scored(d)
    pairs = read("t05-p4-pairs.csv").set_index("original")
    X5 = X.t05()
    d["original"] = d.game.str.replace("+refine:1:0:all+refine:2:0:past", "", regex=False)
    d["version"] = np.where(d.game == d.original, "o", "r")
    agg = d.groupby(["original", "version", "rule_key"]).agg(lo=("rel", "min"), hi=("rel", "max"), n=("rel", "size"),
                                                              mean2=("rel2", "mean"), meanabs=("abs", "mean")).unstack(["version", "rule_key"])
    p = pairs[pairs.private & ~pairs.degenerate_o]
    seventeen = p[p.pdcfr_o > SOLVED].index.tolist()
    out += ["## Follow-up 1: P4's pairs on rounding copies, `pdcfr+` and UCF", "",
            f"Games: topic 05's P4 set ({len(pairs)} games, {len(p)} mixed with private state). Revealed: "
            "GAME+refine:1:0:all+refine:2:0:past. 5,000 iterations, five copies (scales 1, 1±1e-10, 1±2e-10) per rule, "
            "precise scoring. NashConv over the range; lo / hi = lowest / highest copy.", ""]
    rows = []
    for g in p.index:
        row = {"game": g, "recorded_o": pairs.loc[g, "pdcfr_o"], "recorded_r": pairs.loc[g, "pdcfr_r"], "in17": g in seventeen}
        for r in ("pdcfr", "ucf"):
            for v in ("o", "r"):
                row[f"{r}_{v}_lo"] = agg.loc[g, ("lo", v, r)]
                row[f"{r}_{v}_hi"] = agg.loc[g, ("hi", v, r)]
                row[f"{r}_{v}_rel2"] = agg.loc[g, ("mean2", v, r)]
                row[f"{r}_{v}_abs"] = agg.loc[g, ("meanabs", v, r)]
        rows.append(row)
    t = pd.DataFrame(rows).set_index("game")
    out += ["| Game | recorded `pdcfr+` (orig → rev) | `pdcfr+` orig lo–hi | `pdcfr+` rev lo–hi | UCF orig lo–hi | UCF rev lo–hi |",
            "|---|---|---|---|---|---|"]
    for g, x in t.iterrows():
        mark = " (17)" if x.in17 else ""
        out.append(f"| `{g}`{mark} | {e(x.recorded_o)} → {e(x.recorded_r)} | {e(x.pdcfr_o_lo)}–{e(x.pdcfr_o_hi)} | "
                   f"{e(x.pdcfr_r_lo)}–{e(x.pdcfr_r_hi)} | {e(x.ucf_o_lo)}–{e(x.ucf_o_hi)} | {e(x.ucf_r_lo)}–{e(x.ucf_r_hi)} |")
    out.append("")
    summary = []
    for r, name in (("pdcfr", "`pdcfr+`"), ("ucf", "UCF")):
        s17 = t.loc[seventeen]
        reach_all = int((s17[f"{r}_r_hi"] <= SOLVED).sum())
        reach_some = int((s17[f"{r}_r_lo"] <= SOLVED).sum())
        hard_all = t[t[f"{r}_o_lo"] > SOLVED]
        hard_some = t[t[f"{r}_o_hi"] > SOLVED]
        own_reach = int((hard_all[f"{r}_r_hi"] <= SOLVED).sum())
        change = np.median(hard_all[f"{r}_r_rel2"] - hard_all[f"{r}_o_rel2"]) if len(hard_all) else np.nan
        change_abs = np.median(hard_all[f"{r}_r_abs"] - hard_all[f"{r}_o_abs"]) if len(hard_all) else np.nan
        broke = t[(t[f"{r}_o_hi"] <= SOLVED) & (t[f"{r}_r_lo"] > SOLVED)]
        summary.append({"rule": r, "of17_reach_every": reach_all, "of17_reach_some": reach_some,
                        "hard_every": len(hard_all), "hard_some": len(hard_some), "hard_reach_every": own_reach,
                        "median_change_rel2": change, "median_change_abs": change_abs, "solved_then_unsolved_every": ";".join(broke.index)})
        out.append(f"- **{name}.** Of the 17, {reach_all} reach 1e-13 after the reveal in every copy ({reach_some} in some copy). "
                   f"Its own hard set (original above 1e-13 in every copy): {len(hard_all)} games ({len(hard_some)} in some copy); "
                   f"{own_reach} of them reach 1e-13 after the reveal in every copy, median change {change:+.1f} decades (rel2; {change_abs:+.1f} at the 1e-15 floor). "
                   f"Solved in every copy before and unsolved in every copy after: {', '.join(f'`{g}`' for g in broke.index) or 'none'}.")
    s42 = t.loc["duel:seed=42"]
    out += ["", f"- `duel:seed=42` revealed: `pdcfr+` {e(s42.pdcfr_r_lo, 3)}–{e(s42.pdcfr_r_hi, 3)}, UCF {e(s42.ucf_r_lo)}–{e(s42.ucf_r_hi)} "
            f"(original: `pdcfr+` up to {e(s42.pdcfr_o_hi)}, UCF up to {e(s42.ucf_o_hi)}).", ""]
    # the follow-up's list of games to recheck
    check = ["duel:seed=42", "goofspiel:4:info=winners+drop:0.5:821", "duel:seed=24", "duel:seed=56",
             "goofspiel:4:info=winners+drop:0.25:997", "duel:seed=62", "duel:seed=4", "duel:seed=31"]
    out += ["Rechecked games (the analysis session's list), `pdcfr+` orig / rev in every copy above or at most 1e-13:", ""]
    for g in check:
        x = t.loc[g]
        side = lambda lo, hi: "solved" if hi <= SOLVED else "unsolved" if lo > SOLVED else "depends"  # noqa: E731
        out.append(f"- `{g}`: `pdcfr+` {side(x.pdcfr_o_lo, x.pdcfr_o_hi)} → {side(x.pdcfr_r_lo, x.pdcfr_r_hi)}; "
                   f"UCF {side(x.ucf_o_lo, x.ucf_o_hi)} → {side(x.ucf_r_lo, x.ucf_r_hi)}")
    out.append("")
    pd.DataFrame(summary).to_csv(RESULTS / "f05-p4-summary.csv", index=False)
    t.to_csv(RESULTS / "f05-p4-pairs.csv")
    _ = X5


# ---------------------------------------------------------------- follow-up 3


def boot_mean(x, rng, draws=DRAWS):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    return x[idx].mean(axis=1)


def fu3(out):
    d = read("f05-split.csv")
    plan = read("f05-split-games.csv")
    if d is None or plan is None:
        out += ["## Follow-up 3", "", "(no results yet)", ""]
        return
    d["R"] = d.game.map(range_of)
    d["rel"] = d[["nash_conv", "nash_conv_last"]].min(axis=1) / d.R
    d["s"] = np.log10(np.maximum(d.rel, 2e-15))
    d = d[d.touches >= X.TOUCHES * 0.999]
    per = {g: x.sort_values("seed").s.to_numpy() for g, x in d.groupby("game")}
    rng = np.random.default_rng(5)
    boots = {g: boot_mean(v, rng) for g, v in per.items()}
    rows = []
    for inst, sub in plan.groupby("instance", sort=False):
        base = sub[sub.level == 0].game.iloc[0]
        for _, x in sub[sub.level > 0].iterrows():
            g = x.game
            cost = per[g].mean() - per[base].mean()
            band = np.percentile(boots[g] - boots[base], [5, 95])
            rows.append({"family": x.family, "instance": inst, "level": x.level, "kind": x.kind, "game": g, "p1": x.p1, "p2": x.p2,
                         "seeds": len(per[g]), "mean": per[g].mean(), "base_mean": per[base].mean(), "cost": cost,
                         "cost_lo": band[0], "cost_hi": band[1], "splits": x.get("splits", "")})
    r = pd.DataFrame(rows)
    # control minus ladder, per (instance, level)
    comp = []
    for (inst, level), sub in r.groupby(["instance", "level"], sort=False):
        lad = sub[sub.kind == "ladder"].iloc[0]
        con = sub[sub.kind == "control"].iloc[0]
        diff = boots[con.game] - boots[lad.game]
        band = np.percentile(diff, [5, 95])
        third = boots[con.game] - boots[plan[(plan.instance == inst) & (plan.level == 0)].game.iloc[0]]
        comp.append({"family": lad.family, "instance": inst, "level": level, "infosets_ladder": f"{lad.p1}/{lad.p2}",
                     "infosets_control": f"{con.p1}/{con.p2}", "splits": con.splits, "cost_ladder": lad.cost,
                     "ladder_lo": lad.cost_lo, "ladder_hi": lad.cost_hi, "cost_control": con.cost, "control_lo": con.cost_lo,
                     "control_hi": con.cost_hi, "gap": con.cost - lad.cost, "gap_lo": band[0], "gap_hi": band[1],
                     "within_0.1": abs(con.cost - lad.cost) <= 0.1, "under_third": con.cost < lad.cost / 3 if lad.cost > 0 else np.nan})
        _ = third
    c = pd.DataFrame(comp)
    last = {"ld-1-2": 2, "ld-2-1": 2, "goofspiel:4:info=winners": 1, "goofspiel:4:info=winners+drop:0.25:997": 1,
            "duel:seed=57": 3, "duel:seed=4": 3}
    c["judged"] = [last.get(i) == lv for i, lv in zip(c.instance, c.level)]
    c.to_csv(RESULTS / "f05-split-summary.csv", index=False)
    out += ["## Follow-up 3: payoff-irrelevant splits against the ladder levels (sampled default)", "",
            "The sampled default (dcfr:2:0.5:1/predict, os:0.6/predict, batch 1,000, 10^8 nodes), seeds 1–32. Cost = mean "
            "log10 NashConv (over the range, rel2 floor) minus level 0's; 5–95% bootstrap bands over seeds. Control: level 0 "
            "with `blind:K` shown by `refine:P:WHEN:c1`, K matched on the split player's infoset count.", "",
            "| Instance | Level | Infosets P1/P2 (ladder; control) | Control splits | Ladder cost | Control cost | Control − ladder | Judged |",
            "|---|---|---|---|---|---|---|---|"]
    for _, x in c.iterrows():
        out.append(f"| `{x.instance}` | {x.level} | {x.infosets_ladder}; {x.infosets_control} | {x.splits} | {f2(x.cost_ladder)} "
                   f"({f2(x.ladder_lo)} to {f2(x.ladder_hi)}) | {f2(x.cost_control)} ({f2(x.control_lo)} to {f2(x.control_hi)}) | "
                   f"{f2(x.gap)} ({f2(x.gap_lo)} to {f2(x.gap_hi)}) | {'yes' if x.judged else ''} |")
    j = c[c.judged]
    out += ["", f"At the judged levels ({len(j)} instances): control within 0.1 decades of the ladder level in "
            f"{int(j['within_0.1'].sum())}; control cost under a third of the ladder's in {int((j.under_third == True).sum())} "  # noqa: E712
            f"(ladder costs {', '.join(f2(v) for v in j.cost_ladder)}; control costs {', '.join(f2(v) for v in j.cost_control)}).", ""]
    # the topic's recorded 8-seed changes, for the seeds 9-16 recheck
    lv = read("t05-levels.csv")
    if lv is not None:
        out += ["Recheck of topic 05's sampled changes along the mixed levels (8 seeds, old binary) against seeds 1–32 here:", ""]
        for inst, level in last.items():
            g0 = plan[(plan.instance == inst) & (plan.level == 0)].game.iloc[0]
            gl = plan[(plan.instance == inst) & (plan.level == level) & (plan.kind == "ladder")].game.iloc[0]
            old = np.log10(lv.set_index("game").sampled[gl]) - np.log10(lv.set_index("game").sampled[g0])
            new = per[gl].mean() - per[g0].mean()
            band = np.percentile(boots[gl] - boots[g0], [5, 95])
            first8 = per[gl][:8].mean() - per[g0][:8].mean()
            out.append(f"- `{inst}` level {level}: recorded {f2(old)}; seeds 1–8 here {f2(first8)}; seeds 1–32 {f2(new)} "
                       f"({f2(band[0])} to {f2(band[1])})")
        out.append("")


# ---------------------------------------------------------------- follow-up 4


def last_private(family):
    return 3 if family == "duel" else 4


def step_stats(s, g, designated):
    """s: level scores (5); g: G per level (5) or None. Returns the max share, its step (1-4),
    whether it passes, and the correlation of drop shares with G-fall shares"""
    drops = -np.diff(s)
    total = s[0] - s[-1]
    if total <= 0:
        return np.nan, np.nan, False, np.nan, drops, total
    k = int(np.argmax(drops))
    share = drops[k] / total
    ok = share >= 0.8 and (k + 1) in designated
    corr = np.nan
    if g is not None and not np.isnan(g).any():
        gf = -np.diff(g)
        if np.abs(gf).sum() > 0 and gf.sum() != 0:
            corr = float(np.corrcoef(drops / total, gf / gf.sum())[0, 1]) if np.std(gf) > 0 else np.nan
    return share, k + 1, ok, corr, drops, total


def fu4(out):
    d = read("f05-stalled.csv", dtype={"scale": str})
    lad = read("f05-stalled-ladders.csv")
    if d is None or lad is None:
        out += ["## Follow-up 4", "", "(no results yet)", ""]
        return
    d = scored(d)
    glp = read("f05-glp.csv")
    lv5 = read("t05-levels.csv")
    G = {}
    if glp is not None:
        for _, x in glp.iterrows():
            G[x.game] = x.G_min_p1 + x.G_min_p2
    if lv5 is not None:
        for _, x in lv5.iterrows():
            G.setdefault(x.game, x.G_root)
    cfr = d[d.rule_key == "cfr"].set_index("game").rel
    rng = np.random.default_rng(4)
    out += ["## Follow-up 4: ladders on stalled bases (`pdcfr+` and UCF, five copies, 5,000 iterations)", "",
            "Level scores: mean over copies of log10 NashConv over the range (rel2 floor; abs floor in brackets where it "
            "differs). Pure: E4's test (cfr's last iterate below 1e-12 of the range). G: root G_min of both players summed "
            "(over the range). Share: the largest step's share of the total drop; it passes if ≥ 0.8 at a designated step "
            "(→ the last-private-state level or the first pure level).", ""]
    rows = []
    for (setname, inst), sub in lad.groupby(["set", "instance"], sort=False):
        sub = sub.sort_values("level")
        family = sub.family.iloc[0]
        games = sub.game.tolist()
        pure = [bool(d[(d.game == g) & (d.rule_key == "cfr")].nash_conv_last.iloc[0] / range_of(g) < 1e-12) for g in games]
        first_pure = next((i for i, p in enumerate(pure) if p), None)
        designated = {last_private(family)} | ({first_pure} if first_pure else set())
        gvals = np.array([0.0 if lvl == 4 else G.get(g, np.nan) for lvl, g in zip(sub.level, games)], float)
        for r in ("pdcfr", "ucf"):
            per = [d[(d.game == g) & (d.rule_key == r)].sort_values("scale") for g in games]
            s = np.array([x.rel2.mean() for x in per])
            sa = np.array([x["abs"].mean() for x in per])
            share, step, ok, corr, drops, total = step_stats(s, gvals, designated)
            share_abs, step_abs, ok_abs, _, _, total_abs = step_stats(sa, gvals, designated)
            # copies: one copy per level, 20,000 draws
            mat = np.array([x.rel2.to_numpy() for x in per])  # levels x copies
            pick = rng.integers(0, mat.shape[1], size=(DRAWS, mat.shape[0]))
            draws = mat[np.arange(mat.shape[0])[None, :], pick]
            dd = -np.diff(draws, axis=1)
            tot = draws[:, 0] - draws[:, -1]
            kk = dd.argmax(axis=1)
            shares = dd[np.arange(DRAWS), kk] / np.where(tot > 0, tot, np.nan)
            passes = (shares >= 0.8) & np.isin(kk + 1, list(designated))
            gf = -np.diff(gvals)
            floor = bool(s[0] <= np.log10(2e-15) + 1e-9)
            g_step = int(np.argmax(gf)) + 1 if not np.isnan(gf).any() else np.nan
            rows.append({"set": setname, "family": family, "instance": inst, "rule": r, "scores": s, "scores_abs": sa,
                         "floor": floor, "total": total, "g_step": g_step, "share_abs": share_abs, "step_abs": step_abs, "passes_abs": ok_abs,
                         "total_abs": total_abs, "concentrated": bool(share >= 0.8) if not floor else np.nan,
                         "at_designated": bool(step in designated) if not floor else np.nan,
                         "pure": pure, "G": gvals, "share": share, "step": step, "passes": ok, "corr_G": corr,
                         "g_share_at_step": (gf[step - 1] / gf.sum()) if step == step and gf.sum() > 0 else np.nan,
                         "copy_pass_rate": float(np.nanmean(passes)), "copy_share_lo": float(np.nanpercentile(shares, 5)),
                         "copy_share_hi": float(np.nanpercentile(shares, 95)), "designated": sorted(designated),
                         "spread": [float(x.rel2.max() - x.rel2.min()) for x in per]})
    t = pd.DataFrame(rows)
    out += ["| Set | Ladder | Rule | Level scores 0→4 | Pure | G root 0→4 | Total drop | Largest step: share (copies 5–95%) [abs floor] | Step / designated | "
            "Passes (copy draws) | Corr. with G's fall | G's share at that step | G's largest fall at step |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in t.iterrows():
        if x.floor:
            out.append(f"| {x.set} | `{x.instance}` | {x.rule} | {' / '.join(f'{v:.1f}' for v in x.scores)} | "
                       f"{''.join('P' if p else 'm' for p in x.pure)} | – | 0 | floor at level 0 (untestable) | – | – | – | – | – |")
            continue
        sc = " / ".join(f"{v:.1f}" for v in x.scores)
        gv = " / ".join("–" if np.isnan(v) else f"{v:.3f}" for v in x.G)
        pu = "".join("P" if p else "m" for p in x.pure)
        out.append(f"| {x.set} | `{x.instance}` | {x.rule} | {sc} | {pu} | {gv} | {x.total:.1f} | {x.share:.2f} ({x.copy_share_lo:.2f}–{x.copy_share_hi:.2f}) [{x.share_abs:.2f} at {x.step_abs:.0f}] | "
                   f"{x.step} / {x.designated} | {'yes' if x.passes else 'no'} ({x.copy_pass_rate:.0%}) | {f2(x.corr_G)} | "
                   f"{'–' if np.isnan(x.g_share_at_step) else f'{x.g_share_at_step:.2f}'} | {'–' if np.isnan(x.g_step) else int(x.g_step)} |")
    out.append("")
    for r in ("pdcfr", "ucf"):
        n = t[(t.set == "new") & (t.rule == r)]
        o = t[(t.set == "replicate") & (t.rule == r)]
        for name, z in (("new ladders", n), ("replicate set", o)):
            ok = z[~z.floor]
            out.append(f"- **{r}, {name}:** testable {len(ok)} of {len(z)} (the rest at the floor at level 0); one step carries ≥ 80% in "
                       f"{int(ok.concentrated.sum())}; that step is a designated one in {int(ok.at_designated.sum())}; both (passes) in "
                       f"{int(ok.passes.sum())}. Largest step: {', '.join(f'{int(v)}' for v in ok.step)}.")
    out.append("")
    # topic 05's P1 duel ladder verdicts (pdcfr+), recorded against copies
    lv = read("t05-levels.csv")
    T5 = _load("t05_analysis", ROOT / "analysis" / "t05_hidden.py")
    out += ["Topic 05's P1 `pdcfr+` verdicts on its duel ladders (`analysis/t05_hidden.py` `verdict`, solved line 1e-13), "
            "recorded single runs against the copies' geometric means:", ""]
    for inst in ("duel:seed=57", "duel:seed=4", "leduc", "leduc:cap=1"):
        games = lad[lad.instance == inst].sort_values("level").game.tolist()
        rec = lv.set_index("game").pdcfr_best.reindex(games).to_numpy()
        now = np.array([10 ** d[(d.game == g) & (d.rule_key == "pdcfr")].rel.clip(lower=1e-300).apply(np.log10).mean() for g in games])
        lo = np.array([d[(d.game == g) & (d.rule_key == "pdcfr")].rel.min() for g in games])
        hi = np.array([d[(d.game == g) & (d.rule_key == "pdcfr")].rel.max() for g in games])
        v_rec = T5.verdict(rec, up=False, solved=SOLVED)
        v_now = T5.verdict(now, up=False, solved=SOLVED)
        out.append(f"- `{inst}`: recorded {' → '.join(e(v) for v in rec)} ({v_rec[0]}); copies {' → '.join(e(v) for v in now)} "
                   f"({v_now[0]}); copy range per level {', '.join(f'{e(a)}–{e(b)}' for a, b in zip(lo, hi))}")
    out.append("")
    t.drop(columns=["scores", "scores_abs", "pure", "G", "spread", "designated"]).assign(
        scores=[";".join(f"{v:.3f}" for v in s) for s in t.scores], G=[";".join(f"{v:.4g}" for v in g) for g in t.G],
        pure=["".join("P" if p else "m" for p in x) for x in t.pure], spread=[";".join(f"{v:.2f}" for v in s) for s in t.spread]
    ).to_csv(RESULTS / "f05-stalled-summary.csv", index=False)
    _ = cfr


# ---------------------------------------------------------------- follow-up 5


def fu5(out):
    d = read("f05-dial.csv", dtype={"scale": str})
    games = read("f05-dial-games.csv")
    if d is None or games is None:
        out += ["## Follow-up 5", "", "(no results yet)", ""]
        return
    d = scored(d)
    out += ["## Follow-up 5: the precision dial (poker hints)", "",
            "`hint2=A`: P2 gets a signal of P1's rank right after the deal, right with probability A (each other rank "
            "(1−A)/(ranks−1)); `both`: hint1=A:hint2=A. Leduc (3 ranks) and signal:seed=48 (3 ranks). 5,000 iterations; "
            "`pdcfr+` and UCF, mean over five copies of log10 NashConv over the range (rel2 floor), lowest–highest copy in "
            "brackets; pure = E4's test.", ""]
    rows = []
    for (base, dial), sub in games.groupby(["base", "dial"], sort=False):
        if dial == "none":
            continue
        for _, x in sub.sort_values("t").iterrows():
            row = {"base": base, "dial": dial, "t": x.t, "A": x.A, "game": x.game}
            for r in ("pdcfr", "ucf"):
                y = d[(d.game == x.game) & (d.rule_key == r)]
                row[f"{r}"] = y.rel2.mean()
                row[f"{r}_lo"] = y.rel2.min()
                row[f"{r}_hi"] = y.rel2.max()
                row[f"{r}_abs"] = y["abs"].mean()
            c = d[(d.game == x.game) & (d.rule_key == "cfr")].iloc[0]
            row["pure"] = bool(c.nash_conv_last / c.R < 1e-12)
            row["cfr_last"] = c.nash_conv_last / c.R
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "f05-dial-summary.csv", index=False)
    summ = []
    for base in dict.fromkeys(t.base):
        parts = []
        for r, name in (("pdcfr", "`pdcfr+`"), ("ucf", "UCF")):
            y = d[(d.game == base) & (d.rule_key == r)]
            parts.append(f"{name} {y.rel2.mean():.2f} ({y.rel2.min():.2f} to {y.rel2.max():.2f})")
        out.append(f"- `{base}` with no hint: " + ", ".join(parts))
    out.append("")
    for (base, dial), sub in t.groupby(["base", "dial"], sort=False):
        out += [f"**`{base}` dial `{dial}`**", "", "| t | A | Pure | `pdcfr+` | UCF |", "|---|---|---|---|---|"]
        for _, x in sub.iterrows():
            out.append(f"| {x.t:g} | {x.A:.4g} | {'yes' if x.pure else 'no'} | {x.pdcfr:.2f} ({x.pdcfr_lo:.2f} to {x.pdcfr_hi:.2f}) | "
                       f"{x.ucf:.2f} ({x.ucf_lo:.2f} to {x.ucf_hi:.2f}) |")
        mixed = sub[~sub.pure]
        first_pure = sub[sub.pure].head(1)
        below = sub[sub.A < 1 - 1e-12]
        at1 = sub[sub.A >= 1 - 1e-12].iloc[0]
        for r in ("pdcfr", "ucf"):
            move = mixed[r].max() - mixed[r].min() if len(mixed) else np.nan
            drop = (mixed[r].iloc[-1] - first_pure[r].iloc[0]) if len(first_pure) and len(mixed) else np.nan
            summ.append({"base": base, "dial": dial, "rule": r, "mixed_levels": len(mixed), "move_while_mixed": move,
                         "first_pure_t": first_pure.t.iloc[0] if len(first_pure) else np.nan, "drop_at_pure": drop,
                         "below1_min": below[r].min(), "below1_max": below[r].max(), "below1_range": below[r].max() - below[r].min(),
                         "t0_to_t09985": below[r].iloc[-1] - below[r].iloc[0], "at1": at1[r], "pure_at1": bool(at1.pure),
                         "drop_at1": below[r].iloc[-1] - at1[r],
                         "spearman_below1": float(pd.Series(below.t.to_numpy()).corr(pd.Series(below[r].to_numpy()), method="spearman"))})
        out += ["", ""]
    s = pd.DataFrame(summ)
    s.to_csv(RESULTS / "f05-dial-verdicts.csv", index=False)
    out += ["| Base | Dial | Rule | Pure from | Over A < 1: min to max (range) | t = 0 → 0.9985 | Spearman with t (A < 1) | At A = 1 | Drop into A = 1 | "
            "Range over the mixed levels |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in s.iterrows():
        out.append(f"| `{x.base}` | {x.dial} | {x.rule} | {'never' if np.isnan(x.first_pure_t) else f't = {x.first_pure_t:g}'} | "
                   f"{x.below1_min:.2f} to {x.below1_max:.2f} ({x.below1_range:.2f}) | {x.t0_to_t09985:+.2f} | {x.spearman_below1:+.2f} | "
                   f"{x.at1:.2f}{' (pure)' if x.pure_at1 else ' (mixed)'} | {x.drop_at1:+.2f} | {x.move_while_mixed:.2f} |")
    out.append("")


# ---------------------------------------------------------------- follow-up 2


def fu2(out):
    d = read("f05-endgames.csv")
    if d is None:
        out += ["## Follow-up 2", "", "(no results yet)", ""]
        return
    out += ["## Follow-up 2: e10 with the hidden team made public (pokesim, 3,000 work)", "",
            "NashConv as pokesim reports it (payoffs in [−1, 1], range 2); best of the average, the last iterate and the "
            "last restart's answer.", "",
            "| Game | Rule | Threads | Nodes | Infosets | NashConv at 500 / 1,000 / 2,000 / 3,000 work | Over the range | Value (P1) | "
            "Exact value | Restarts | Train s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in d.iterrows():
        out.append(f"| {x.label} | {x.rule} | {x.threads} | {x.nodes:,} | {x.infosets:,} | {e(x.nc_at_500)} / {e(x.nc_at_1000)} / "
                   f"{e(x.nc_at_2000)} / {e(x.nash_conv_best)} | {e(x.nash_conv_best / 2)} | {x.value_p1:+.6f} | "
                   f"{'–' if np.isnan(x.exact_value) else f'{x.exact_value:+.6f}'} | {x.restarts} | {x.train_seconds:.0f} |")
    out.append("")
    w = d.dropna(subset=["weight"])
    w = w[(w.rule == "e17") & (w.threads == 2)]
    base = d[(d.label == "e10") & (d.rule == "e17")]
    if len(w) == 3 and len(base):
        mean_exact = (w.weight * w.exact_value).sum() / w.weight.sum()
        mean_solved = (w.weight * w.value_p1).sum() / w.weight.sum()
        v10 = base.value_p1.iloc[0]
        g12 = read("t12-g.csv")
        g = g12[(g12.game == "e10") & (g12.player == 1) & (g12.shown == "team") & (g12["when"].astype(str) == "0")].G.iloc[0]
        dv = mean_exact - v10
        out += [f"Deal-weighted value of the public-team game for P1 (weights 6:3:2): exact {mean_exact:+.6f} (solver {mean_solved:+.6f}); "
                f"e10's value at its best strategy {v10:+.6f}. Δv for P1 = {dv:+.6f} ({dv / 2:+.5f} of the range). Topic 12's "
                f"G for P1's team at the root {g:.5f} ({g / 2:.4f} of the range; results/t12-g.csv): Δv/G = {dv / g:.3f}.", ""]
        pd.DataFrame([{"mean_exact": mean_exact, "mean_solver": mean_solved, "v_e10": v10, "dv": dv, "dv_range": dv / 2, "G_t12": g,
                       "dv_over_G": dv / g}]).to_csv(RESULTS / "f05-endgames-dv.csv", index=False)


def pack():
    """gzips every results/f05-*.csv (the raw CSVs are git-ignored)"""
    for raw in sorted(RESULTS.glob("f05-*.csv")):
        name = raw.name
        packed = RESULTS / (name + ".gz")
        data = raw.read_bytes()
        if packed.exists():
            with gzip.open(packed, "rb") as old:
                if old.read() == data:
                    continue
        with gzip.GzipFile(packed, "wb", mtime=0) as dst:
            dst.write(data)


def main():
    out = ["# Topic 05's follow-ups", "",
           "Written by analysis/f05_hidden.py from experiments/f05_hidden.py's results. Definitions in the module docstring.", ""]
    fu1(out)
    fu3(out)
    fu4(out)
    fu5(out)
    fu2(out)
    (RESULTS / "f05-tables.md").write_text("\n".join(out), encoding="utf-8")
    pack()
    print("\n".join(out))


if __name__ == "__main__":
    main()
