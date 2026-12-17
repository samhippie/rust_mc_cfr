"""Tables for E12 (experiments/e12.py and analysis/e12_resist.py): results/e12-tables.md

    python analysis/e12.py

Each part is left out if its results aren't there yet.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import e12  # noqa: E402

spec = importlib.util.spec_from_file_location("analysis_e10", ROOT / "analysis" / "e10.py")
e10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e10)

RESULTS = ROOT / "results"
FLOOR = e10.FLOOR
CHOSEN = e12.CHOSEN
BASE = e12.BASE
SHORT = {"pdcfr+": "pdcfr+", "pcfr+": "pcfr+", BASE: "R", CHOSEN: "R/sparse"}


def read(name):
    path = RESULTS / name
    for p in (path, Path(str(path) + ".gz")):
        if p.exists():
            return pd.read_csv(p)
    return None


def log_score(d, budget):
    """log10 of the better of the average's (or restart point's) and the last iterate's NashConv
    at the last checkpoint within the budget, per (game, rule), floored at 1e-15"""
    d = d[d.steps <= budget + 5].reset_index(drop=True)
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
    best = np.minimum(last.nash_conv, last.nash_conv_last).clip(lower=10.0 ** FLOOR)
    return pd.Series(np.log10(best.values), index=pd.MultiIndex.from_frame(last[["game", "rule"]])).unstack()


def big(out):
    d = read("e12-big.csv")
    if d is None:
        return
    events = read("e12-big-events.csv")
    # the scaled predictions, run after the rest
    scaled = read("e12-bigscale.csv")
    if scaled is not None:
        d = pd.concat([d, scaled], ignore_index=True)
        scaled_events = read("e12-bigscale-events.csv")
        if scaled_events is not None:
            events = scaled_events if events is None else pd.concat([events, scaled_events], ignore_index=True)
    names = {**SHORT, e12.SCALED[0]: "R/sparse, quarter", e12.SCALED[1]: "R/sparse, half", e12.SCALED[2]: "pdcfr+, half"}
    out += ["## Big games, longer (Q2)", "",
            "E11's six games of 0.3 to 8.4 million nodes, 2.5 to 25 times longer than E11's 2,000 iterations (checks counted "
            "as iterations). log10 NashConv, the better of the average (or restart point) and the last iterate. "
            "\"Quarter\" and \"half\" scale the prediction (`/guess:cur:1:0.25`, `:0.5`).", ""]
    rules = ["pdcfr+", BASE, CHOSEN] + list(e12.SCALED)
    budgets = {}
    for _, group in e12.BIG:
        budgets.update(group)
    marks = [2000, 5000, 10_000, 20_000, 50_000]
    out += ["| Game | Rule | " + " | ".join(f"{m:,}" for m in marks) + " | Restarts | Hours |", "|---|---|" + "---|" * (len(marks) + 2)]
    for game in sorted(budgets, key=lambda g: budgets[g]):
        for rule in rules:
            x = d[(d.game == game) & (d.rule == rule)].sort_values("steps")
            if x.empty:
                continue
            cells = []
            for m in marks:
                if m > budgets[game] + 5:
                    cells.append("")
                    continue
                y = x[x.steps <= m + 5]
                if y.empty:
                    cells.append("")
                    continue
                r = y.iloc[-1]
                cells.append(f"{np.log10(max(min(r.nash_conv, r.nash_conv_last), 1e-15)):.2f}")
            restarts = ""
            if events is not None and "restart" in rule:
                ev = events[(events.game == game) & (events.rule == rule)]
                restarts = str(int(ev.kind.isin(["average", "extrapolated"]).sum()))
            out.append(f"| `{game}` | {names[rule]} | " + " | ".join(cells) + f" | {restarts} | {x.seconds.max() / 3600:.2f} |")
    out.append("")
    if scaled is not None:
        # each game's last checkpoint, and the ratios between rules there
        last = {}
        for game in budgets:
            for rule in rules:
                x = d[(d.game == game) & (d.rule == rule)].sort_values("steps")
                if not x.empty:
                    r = x.iloc[-1]
                    last[(game, rule)] = np.log10(max(min(r.nash_conv, r.nash_conv_last), 1e-15))
        out += ["**At each game's budget**, the ratio of NashConv as a geometric mean over the games both rules ran "
                "(in brackets: games ahead by 10 times or more, behind by 10 times or more)", "",
                "| Rule | Against | Ratio | Ahead | Behind |", "|---|---|---|---|---|"]
        for rule, against in [(e12.SCALED[0], CHOSEN), (e12.SCALED[0], "pdcfr+"), (e12.SCALED[1], CHOSEN), (e12.SCALED[0], e12.SCALED[1]),
                              (e12.SCALED[2], "pdcfr+"), (CHOSEN, "pdcfr+")]:
            diffs = [last[(g, rule)] - last[(g, against)] for g in budgets if (g, rule) in last and (g, against) in last]
            if diffs:
                out.append(f"| {names[rule]} | {names[against]} | {10 ** np.mean(diffs):.3g} | {sum(x <= -1 for x in diffs)} | "
                           f"{sum(x >= 1 for x in diffs)} |")
        out.append("")
    if events is not None:
        ev = events[events.kind.isin(["average", "extrapolated"])]
        for rule in [CHOSEN, e12.SCALED[0]]:
            if not (ev.rule == rule).any():
                continue
            out += [f"**When the restarts came** (iteration of each restart, {names[rule]})", ""]
            for game in sorted(budgets, key=lambda g: budgets[g]):
                steps = ev[(ev.game == game) & (ev.rule == rule)].step.tolist()
                out.append(f"- `{game}`: {len(steps)} restarts" + (f", at {', '.join(f'{s:,}' for s in steps[:12])}" + (" ..." if len(steps) > 12 else "") if steps else ""))
            out.append("")


def chaos(out):
    d = read("e12-chaos.csv")
    if d is None:
        return
    base = pd.concat([read("e9-full.csv"), read("e11-guards.csv")])
    base = base[base.rule.isin(["pdcfr+", CHOSEN])]
    p = log_score(pd.concat([d, base]), 5000)
    out += ["## How far a tiny perturbation moves a run (Q1)", "",
            "Each rule run five times per game: as is, and with its regrets scaled by 1 - k 10^-12 (k = 1 to 4) after the first "
            "iteration (`/initial:F`). Per game, the spread of log10 NashConv at 5,000 iterations over the five.", ""]
    sets = {"pdcfr+": ["pdcfr+"] + [f"pdcfr+/initial:{f}" for f in e12.PERTURBATIONS],
            # the lab writes /initial before the restart modifiers
            "R/sparse": [CHOSEN] + [CHOSEN.replace("pdcfr+", f"pdcfr+/initial:{f}", 1) for f in e12.PERTURBATIONS]}
    spread = pd.DataFrame({k: p[v].max(axis=1) - p[v].min(axis=1) for k, v in sets.items()})
    median = pd.DataFrame({k: p[v].median(axis=1) for k, v in sets.items()})
    out += ["| Rule | Games | Spread above 0.1 | Above 1 | Above 3 | Median spread | Largest |", "|---|---|---|---|---|---|---|"]
    for k in sets:
        s = spread[k].dropna()
        out.append(f"| {k} | {len(s)} | {(s > 0.1).mean():.0%} | {(s > 1).mean():.0%} | {(s > 3).mean():.0%} | {s.median():.2f} | {s.max():.1f} |")
    out.append("")
    # E11's losses against pdcfr+: within the noise or not
    loss = p[CHOSEN] - p["pdcfr+"]
    lost = loss[loss > 1].index
    out += [f"**The unperturbed runs where R/sparse ended 10 times or more behind `pdcfr+`** ({len(lost)} games): over the 25 pairings of "
            "the five runs of each, how often R/sparse is still 10 times behind, and the medians", "",
            "| Game | Unperturbed gap | Pairings still behind | R/sparse median | `pdcfr+` median | R/sparse spread | `pdcfr+` spread |", "|---|---|---|---|---|---|---|"]
    for g in lost:
        a, b = p.loc[g, sets["R/sparse"]].values, p.loc[g, sets["pdcfr+"]].values
        behind = np.mean([x - y > 1 for x in a for y in b])
        out.append(f"| `{g}` | {loss[g]:.1f} | {behind:.0%} | {np.median(a):.1f} | {np.median(b):.1f} | {spread.loc[g, 'R/sparse']:.1f} | {spread.loc[g, 'pdcfr+']:.1f} |")
    out.append("")
    gap = median["R/sparse"] - median["pdcfr+"]
    out += [f"Medians over the five runs: R/sparse behind `pdcfr+` by 10 times or more on {int((gap > 1).sum())} of {len(gap)} games "
            f"(unperturbed: {int((loss > 1).sum())}), ahead by 10 times or more on {int((gap < -1).sum())} (unperturbed: {int((loss < -1).sum())}).", ""]
    return p, spread


def caps(out):
    d = read("e12-caps.csv")
    events = read("e12-caps-events.csv")
    if d is None or events is None:
        return
    p = log_score(d, 5000)
    uncapped = p[CHOSEN]
    ev = events[(events.rule == CHOSEN) & events.kind.isin(["average", "extrapolated"])].copy()
    ev["k"] = ev.groupby("game").cumcount() + 1
    rows = []
    for _, e in ev.iterrows():
        before, after = f"{CHOSEN}/cap:{e.k - 1}", f"{CHOSEN}/cap:{e.k}"
        if before in p.columns and after in p.columns and not np.isnan(p.loc[e.game, before]) and not np.isnan(p.loc[e.game, after]):
            rows.append({**e.to_dict(), "effect": p.loc[e.game, after] - p.loc[e.game, before],
                         "without": p.loc[e.game, before], "with": p.loc[e.game, after], "uncapped": uncapped[e.game]})
    r = pd.DataFrame(rows)
    if r.empty:
        return
    r.to_csv(RESULTS / "e12-restart-labels.csv", index=False)
    out += ["## Each restart's own effect (Q1)", "",
            "R/sparse capped at K restarts against capped at K - 1, at 5,000 iterations: the change in log10 NashConv that "
            "restart K brings when it is the last (negative is better).", "",
            f"{len(r)} restarts on {r.game.nunique()} games.", "",
            "| Effect | Restarts | Share |", "|---|---|---|"]
    bins = [(-np.inf, -3, "better by 1,000 times or more"), (-3, -1, "better by 10 to 1,000 times"), (-1, -0.1, "better by 1.26 to 10 times"),
            (-0.1, 0.1, "within 1.26 times"), (0.1, 1, "worse by 1.26 to 10 times"), (1, 3, "worse by 10 to 1,000 times"), (3, np.inf, "worse by 1,000 times or more")]
    for lo, hi, name in bins:
        n = int(((r.effect > lo) & (r.effect <= hi)).sum())
        out.append(f"| {name} | {n} | {n / len(r):.0%} |")
    out.append("")
    return r


def predictors(out, r, spread):
    """Can a restart's effect be told beforehand from what its check saw? Each feature's power
    to tell the harmful restarts (10 times worse or more at 5,000 iterations) from the rest,
    and a depth-2 tree fit on half A's games, tested on half B's"""
    from sklearn.metrics import roc_auc_score
    from sklearn.tree import DecisionTreeClassifier
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    r = r.copy()
    # NashConv can be exactly 0 at a candidate: floor it at 1e-17 of the range for the logs
    floor = 1e-17 * f.loc[r.game, "range"].values
    r["candidate"] = np.maximum(np.where(r.kind == "extrapolated", r.extrapolated, r.average), floor)
    r["gain"] = np.log10(r.candidate / np.maximum(r.anchor, floor))
    r["edge"] = np.log10(r.candidate / np.maximum(r.iterate, floor))
    r["level"] = np.log10(r.candidate / f.loc[r.game, "range"].values)
    r["extrapolated_kind"] = (r.kind == "extrapolated").astype(float)
    r["log_spread"] = np.log10(r.spread.clip(lower=1))
    r["log_count"] = np.log10(r["count"])
    r["log_step"] = np.log10(r.step)
    r["chaos"] = spread.reindex(r.game).values
    r["harmful"] = r.effect > 1
    r["helpful"] = r.effect < -1
    features = ["gain", "edge", "level", "extrapolated_kind", "log_spread", "log_count", "log_step", "k", "distance", "added", "dropped", "flips"]
    a, b = e10.halves(e5.mixed_games().index)
    A, B = r[r.game.isin(a)], r[r.game.isin(b)]
    out += ["**Telling a restart's effect beforehand**", "",
            f"Harmful: 10 times worse or more at 5,000 iterations ({int(r.harmful.sum())} of {len(r)}); helpful: 10 times "
            f"better or more ({int(r.helpful.sum())}). In games whose five perturbed runs spread over more than a factor of "
            f"10, {r[r.chaos > 1].harmful.mean():.0%} of restarts are harmful and {r[r.chaos > 1].helpful.mean():.0%} helpful "
            f"({int((r.chaos > 1).sum())} restarts); elsewhere {r[r.chaos <= 1].harmful.mean():.0%} and "
            f"{r[r.chaos <= 1].helpful.mean():.0%} ({int((r.chaos <= 1).sum())}).", "",
            "Each feature's AUC for harmful against the rest (0.5 is chance; below 0.5 means the feature runs the other way):", "",
            "| Feature | Half A | Half B |", "|---|---|---|"]
    for x in features:
        cells = []
        for part in (A, B):
            ok = part[x].notna()
            y = part.harmful[ok]
            cells.append(f"{roc_auc_score(y, part[x][ok]):.2f}" if 0 < y.sum() < len(y) else "")
        out.append(f"| `{x}` | " + " | ".join(cells) + " |")
    out.append("")
    if 0 < A.harmful.sum() < len(A) and 0 < B.harmful.sum() < len(B):
        tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, class_weight="balanced", random_state=0)
        tree.fit(A[features].fillna(0), A.harmful)
        p = tree.predict_proba(B[features].fillna(0))[:, 1]
        flagged = p > 0.5
        out += [f"A depth-2 tree fit on half A: AUC on half B {roc_auc_score(B.harmful, p):.2f}; it flags {flagged.mean():.0%} of half B's "
                f"restarts, of which {B.harmful[flagged].mean() if flagged.any() else float('nan'):.0%} are harmful "
                f"(base rate {B.harmful.mean():.0%}) and {B.helpful[flagged].mean() if flagged.any() else float('nan'):.0%} helpful.", ""]
    return r


def triggers(out):
    d = read("e12-triggers.csv")
    if d is None:
        return
    ref = pd.concat([read("e9-full.csv"), read("e10-full.csv"), read("e11-guards.csv")])
    ref = ref[ref.rule.isin(["pdcfr+", CHOSEN])]
    p = log_score(pd.concat([d, ref]).drop_duplicates(["game", "rule", "steps"]), 5000)
    a, b = e10.halves(p.index)
    out += ["## Restarts without exact checks (Q3)", "",
            "Full passes, 192 mixed games, 5,000 iterations (exact checks counted as iterations; the cheap triggers make none). "
            "Ratios are of NashConv to `pdcfr+`'s, on half B.", "",
            "| Rule | Mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |", "|---|---|---|---|---|---|---|"]
    for rule in [CHOSEN] + e12.TRIGGERS + ["pdcfr+"]:
        if rule not in p.columns:
            continue
        delta = p.loc[b, rule] - p.loc[b, "pdcfr+"]
        out.append(f"| `{rule}` | {p.loc[b, rule].mean():.2f} | {e10.ratio(delta.mean())} | {(delta < -0.01).mean():.0%} | "
                   f"{(delta > 0.01).mean():.0%} | {e10.ratio(delta.max())} | {int((p.loc[b, rule] <= FLOOR).sum())} |")
    out.append("")
    return p


def rescale(out):
    """/rescale on the 192 mixed games at 5,000 iterations, and on the game a restart froze"""
    d = read("e12-rescale.csv")
    if d is None:
        return
    ref = pd.concat([read("e9-full.csv"), read("e11-guards.csv")])
    ref = ref[ref.rule.isin(["pdcfr+", CHOSEN])]
    q = log_score(pd.concat([d, ref]), 5000)
    res = CHOSEN + "/rescale"
    a, b = e10.halves(q.index)
    out += ["## Scaling the regrets down at a restart (`/rescale`)", "",
            "R/sparse with `/rescale` on the 192 mixed games at 5,000 iterations: NashConv ratios as geometric means.", "",
            "| Half | Against R/sparse | Ahead of it | Behind it | Against `pdcfr+` | At the floor (R/sparse) |", "|---|---|---|---|---|---|"]
    for part, games in (("A", a), ("B", b)):
        dl = q.loc[games, res] - q.loc[games, CHOSEN]
        dp = q.loc[games, res] - q.loc[games, "pdcfr+"]
        out.append(f"| {part} | {e10.ratio(dl.mean())} | {(dl < -0.01).mean():.0%} | {(dl > 0.01).mean():.0%} | {e10.ratio(dp.mean())} | "
                   f"{int((q.loc[games, res] <= FLOOR).sum())} ({int((q.loc[games, CHOSEN] <= FLOOR).sum())}) |")
    out.append("")
    frozen = read("e12-rescale-big.csv")
    if frozen is not None:
        game = "liars-dice:dice=2-1:sides=4"
        base = read("e12-big.csv")
        x = pd.concat([base[(base.game == game) & base.rule.isin(["pdcfr+", CHOSEN])], frozen])
        x = x[x.steps <= 20_005].copy()
        x["best"] = np.minimum(x.nash_conv, x.nash_conv_last)
        p = x.pivot_table(index="steps", columns="rule", values="best")
        out += [f"On `{game}` (NashConv, the better of the average's and the last iterate's):", "",
                "| Iterations | `pdcfr+` | R/sparse | R/sparse with `/rescale` |", "|---|---|---|---|"]
        for steps in [1000, 3162, 5623, 10000, 17783, 20000]:
            cells = []
            for rule in ["pdcfr+", CHOSEN, res]:
                y = p[rule].dropna() if rule in p.columns else pd.Series(dtype=float)
                y = y[y.index <= steps + 5]
                cells.append(f"{y.iloc[-1]:.1e}" if len(y) else "")
            out.append(f"| {steps:,} | " + " | ".join(cells) + " |")
        out.append("")


def sampled(out):
    d = read("e12-sampled.csv")
    if d is None:
        return
    d = d.loc[d.groupby(["game", "rule", "seed"]).touches.idxmax()]
    d["score"] = np.log10(np.minimum(d.nash_conv, d.nash_conv_last).clip(lower=1e-15))
    p = d.pivot_table(index=["game", "seed"], columns="rule", values="score")
    base = e12.SAMPLED_BASE
    from scipy.stats import wilcoxon
    out += ["## Restarts under sampling (Q3)", "",
            f"`{base}`, outcome sampling with the predictive baseline, batch 1,000; E5's 16-game panel, seeds 1-5, 10^8 nodes "
            "(exact checks cost two passes over the tree each, in the budget). Ratios are of NashConv to the rule without "
            "restarts, over games and seeds; the interval is a 95% bootstrap over games, the test a Wilcoxon signed-rank test "
            "over the 80 pairs.", "",
            "| Rule | Mean log10 | Geo. mean ratio | 95% interval | Wilcoxon p | Games ahead | Runs ahead | Behind | Worst | Best |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    games = p.index.get_level_values(0).unique()
    for rule in e12.SAMPLED:
        if rule not in p.columns:
            continue
        delta = p[rule] - p[base]
        if rule == base:
            out.append(f"| `{rule}` | {p[rule].mean():.2f} | 1 | | | | | | | |")
            continue
        per_game = delta.groupby(level=0).mean()
        boots = [per_game.loc[rng.choice(games, len(games))].mean() for _ in range(4000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append(f"| `{rule}` | {p[rule].mean():.2f} | {e10.ratio(delta.mean())} | {e10.ratio(lo)} to {e10.ratio(hi)} | "
                   f"{wilcoxon(delta).pvalue:.2f} | {int((per_game < 0).sum())} of {len(per_game)} | {(delta < -0.01).mean():.0%} | "
                   f"{(delta > 0.01).mean():.0%} | {e10.ratio(delta.max())} | {e10.ratio(delta.min())} |")
    out.append("")
    events = read("e12-sampled-events.csv")
    if events is not None:
        r = events[events.kind.isin(["average", "extrapolated"])].groupby(["rule", "game", "run_id"]).size()
        checks = events.groupby(["rule", "game", "run_id"]).size()
        def checked(rule):
            return "no exact checks" if "trigger" in rule else f"exact checks median {checks.loc[rule].median():.0f}"
        out += ["Restarts per run (the panel rerun for seed 1 with every check logged, which repeats the runs above exactly): " + "; ".join(
            f"`{rule}` median {r.loc[rule].median():.0f} (from {r.loc[rule].min()} to {r.loc[rule].max()}), {checked(rule)}"
            for rule in r.index.get_level_values(0).unique()), ""]
    return p


def resist(out):
    """Q4: what sets the 14 games that resist apart, and whether they converge in the end"""
    import warnings
    from scipy.stats import spearmanr
    sys.path.insert(0, str(ROOT / "analysis"))
    import e12_resist as er
    spec = importlib.util.spec_from_file_location("trace_sharpness", ROOT / "analysis" / "trace_sharpness.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    s = er.stalled()
    s["hard"] = (s["R/sparse"] > 1e-13) & (s["R"] > 1e-13)
    out += ["## Why some stalled games resist restarts (Q4)", "",
            f"E11's 69 stalled games, scored by NashConv over the payoff range at 50,000 iterations; 1e-13 or less counts as "
            f"solved (the solver's own floor is 1e-15 of the range). {int(s.hard.sum())} games are short of it under both "
            "restart rules (\"hard\").", "",
            "| Rule | Solved at 50,000, of 69 |", "|---|---|"]
    for rule in ["R/sparse", "R", "pdcfr+", "pcfr+"]:
        out.append(f"| {rule} | {int((s[rule] <= 1e-13).sum())} |")
    out.append("")
    m = read("e12-margins.csv")
    sh = read("e12-sharpness.csv")
    lp = read("sharpness.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stand = ts.traces().groupby("game").apply(ts.stand_in)
    d = s[["hard", "sequences", "pdcfr+", "R/sparse"]].copy()
    if m is not None:
        d = d.join(m.set_index("game")[["smallest", "ties", "lp_nash_conv"]])
    if sh is not None:
        d = d.join(sh.set_index("game")[["sharpness"]].rename(columns={"sharpness": "visited"}))
    d = d.join(lp.set_index("game")[["sharpness"]].rename(columns={"sharpness": "lp"}))
    d = d.join(10 ** stand[["stand_in"]])
    names = {"smallest": "Smallest margin (LP equilibrium; this round)", "visited": "Sharpness at the points PDCFR+ visits (this round)",
             "lp": "Sharpness from the LP's near-optimal ranges (E9)", "stand_in": "Sharpness stand-in from a 1,000-iteration trace (E10)"}
    out += ["**What sets the hard games apart.** Each measure over the payoff range; the last column counts the solved games "
            "at or below the hardest game's value (fewer is a cleaner split).", "",
            "| Measure | Games | Hard: median, largest | Solved: median | Solved at or below the hard games' largest |", "|---|---|---|---|---|"]
    for col, name in names.items():
        if col not in d:
            continue
        x = d.dropna(subset=[col])
        h, e = x[x.hard][col], x[~x.hard][col]
        out.append(f"| {name} | {len(x)} ({len(h)} hard) | {h.median():.1e}, {h.max():.1e} | {e.median():.1e} | {int((e <= h.max()).sum())} of {len(e)} |")
    out.append("")
    if "smallest" in d:
        x = d[d.hard].dropna(subset=["smallest"])
        ratio = x["R/sparse"] / x.smallest
        out += [f"The margin is how far the closest unplayed action falls short of the best, in counterfactual value with a best "
                f"response below it, at the LP's equilibrium (exact there: the LP solutions' NashConv is at most "
                f"{d.lp_nash_conv.max():.0e} of the range); actions within 1e-11 count as ties, not margins. At 50,000 iterations "
                f"R/sparse is at {ratio.min():.2f} to {ratio.max():.1f} times the margin on the hard games (median {ratio.median():.2f}).", ""]
    long = read("e12-long.csv")
    if long is not None:
        f = pd.read_csv(RESULTS / "features.csv").set_index("game")
        long["rel"] = np.minimum(long.nash_conv, long.nash_conv_last) / f.loc[long.game, "range"].values
        long["name"] = long.rule.map(lambda r: "R/sparse" if "restart" in r else r)
        marks = [50_000, 100_000, 200_000, 500_000, 1_000_000]
        out += ["**They converge in the end.** The 14 hard games run to a million iterations: log10 NashConv over the payoff range, "
                "and the first checkpoint at 1e-13 or less (checkpoints are a factor 1.78 apart).", "",
                "| Game | Margin | Rule | " + " | ".join(f"{m:,}" for m in marks) + " | Solved by |", "|---|---|---|" + "---|" * (len(marks) + 1)]
        solved_at = {}
        for game in s[s.hard].sort_values("sequences").index:
            for rule in ["pdcfr+", "R/sparse"]:
                x = long[(long.game == game) & (long.name == rule)].sort_values("steps")
                if x.empty:
                    continue
                cells = []
                for mk in marks:
                    y = x[x.steps <= mk + 5]
                    cells.append(f"{np.log10(max(y.rel.iloc[-1], 1e-17)):.1f}" if len(y) and x.steps.max() >= mk else "")
                hit = x[x.rel <= 1e-13]
                at = int(hit.steps.iloc[0]) if len(hit) else None
                solved_at[(game, rule)] = at
                margin = f"{d.loc[game, 'smallest']:.1e}" if "smallest" in d and not np.isnan(d.loc[game, "smallest"]) else ""
                out.append(f"| `{game}` | {margin if rule == 'pdcfr+' else ''} | {rule} | " + " | ".join(cells) + f" | {f'{at:,}' if at else 'not yet'} |")
        out.append("")
        both = [(g, solved_at.get((g, "pdcfr+")), solved_at.get((g, "R/sparse"))) for g in s[s.hard].index]
        done = [(g, a, b) for g, a, b in both if a and b]
        if done:
            ratios = np.array([b / a for _, a, b in done])
            out += [f"Where both have converged ({len(done)} games), R/sparse gets there at {ratios.min():.2f} to {ratios.max():.2f} times "
                    f"`pdcfr+`'s iterations (median {np.median(ratios):.2f}). Solved by a million iterations: "
                    f"{sum(1 for g, a, _ in both if a)} games under `pdcfr+`, {sum(1 for g, _, b in both if b)} under R/sparse.", ""]
        if "smallest" in d:
            from scipy.stats import kendalltau
            # a run that hasn't converged by a million iterations ranks after every one that has
            first = pd.Series({g: min(a or 2e6, b or 2e6) for g, a, b in both})
            out += ["Within the hard games, nothing measured predicts how long the plateau lasts: Kendall's tau of the first "
                    "iteration either rule reaches 1e-13 (not yet counts as last) with", ""]
            for col in ["smallest", "visited", "lp", "stand_in", "sequences"]:
                if col in d:
                    y = d.loc[first.index, col]
                    ok = y.notna()
                    if ok.sum() >= 5:
                        tau = kendalltau(first[ok], y[ok])
                        label = names.get(col, "Sequences per player")
                        out.append(f"- {label[0].lower() + label[1:]}: {tau.statistic:+.2f} (p {tau.pvalue:.2f}, {int(ok.sum())} games)")
            out.append("")
    settled = read("e12-settle.csv")
    if settled is not None:
        out += ["**The plateau ends when the support settles.** PDCFR+ in the prototype until its last iterate is at 1e-13 of the "
                "range: at 16 checkpoints a decade, the sequences it plays (behaviour probability above 1e-9) where its final "
                "iterate doesn't, or the reverse, at infosets the final iterate reaches, and its L1 distance to the final plans.", "",
                "| Game | Collapse | Support last changes | Wrong sequences at 1,000, at half the collapse | Distance at 1,000, at half the collapse | Last iterate's NashConv at half the collapse |",
                "|---|---|---|---|---|---|"]
        for game, x in settled.groupby("game", sort=False):
            x = x.sort_values("t")
            clean = np.flip(np.cumprod(np.flip(x.wrong.to_numpy() == 0))).astype(bool)
            settle_at = int(x.t[clean].min()) if clean[-1] else None
            collapse = x.collapsed.iloc[0]
            if np.isnan(collapse):
                out.append(f"| `{game}` | not by {int(x.t.max()):,} | | | | |")
                continue
            early = x[x.t <= 1000].iloc[-1]
            half = x[x.t <= collapse / 2].iloc[-1]
            out.append(f"| `{game}` | {int(collapse):,} | {settle_at:,} | {int(early.wrong)}, {int(half.wrong)} | {early.distance:.2f}, "
                       f"{half.distance:.2f} | {half['last']:.1e} |")
        out.append("")
    oracle = read("e12-oracle.csv")
    if oracle is not None:
        out += ["**Given the support, PDCFR+ needs no plateau, where that can be tested.** PDCFR+ on the game cut down to the "
                "actions the LP's equilibrium plays or ties (at the infosets it reaches), and on that game with the equilibrium's "
                "play fixed where the other player's equilibrium play doesn't reach; NashConv in the full game, 20,000 iterations "
                "at most:", "", "| Game | Full game | Cut down | Cut down, unreached play fixed |", "|---|---|---|---|"]
        for game, x in oracle.groupby("game", sort=False):
            cells = []
            for kind in ["full", "support", "support+unreached"]:
                y = x[x.kind == kind].sort_values("t")
                best = np.minimum(y["last"], y["average"])
                cells.append(f"{best.iloc[-1]:.1e} at {int(y.t.iloc[-1]):,}")
            out.append(f"| `{game}` | " + " | ".join(cells) + " |")
        out += ["", "Where the cut-down runs stall, the cut-down game has equilibria the full game doesn't: these games' equilibria "
                "aren't unique (by the LP's ranges), and without the actions taken out the other player's strategy is free to move "
                "where those actions would have punished it. Only where taking actions out leaves the equilibrium in place does the "
                "test say anything.", ""]
    r = read("e12-resist.csv")
    if r is not None:
        r = r.set_index("game").join(s[["hard"]])
        osc = r.last / r.midpoint
        out += [f"At 5,000 iterations (prototype, {len(r)} games of up to {int(r.sequences.max())} sequences) the midpoint of the last two "
                f"iterates beats the last iterate by 10 times or more on {int((osc[r.hard] >= 10).sum())} of {int(r.hard.sum())} hard games "
                f"and {int((osc[~r.hard] >= 10).sum())} of {int((~r.hard).sum())} solved ones: early on, cycling isn't confined to them.", ""]
    return d


def cycles(out):
    """Q4, continued: the plateau as a cycle of the last iterate, why restarts don't break it, and what does"""
    sys.path.insert(0, str(ROOT / "analysis"))
    import e12_resist as er
    s = er.stalled()
    hard = list(s[(s["R/sparse"] > 1e-13) & (s["R"] > 1e-13)].sort_values("sequences").index)
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    c = read("e12-cycle.csv")
    if c is not None:
        c = c.drop_duplicates("game", keep="last").set_index("game")
        c["kind"] = np.where(c.move2 < c.move1 / 5, "cycle", "drift")
        out += ["## The plateau: a cycle or a drift (Q4)", "",
                f"PDCFR+ in the prototype for {int(c['T'].iloc[0]):,} iterations, then NashConv over the range of the iterates at T and "
                "T+1, of their midpoint and of the average up to T (weighted by iteration), and how far the realisation plans move "
                "(L1) from T in one iteration and in two. A cycle of period two moves far in one and comes back in two.", "",
                "| Game | Last iterate (T, T+1) | Midpoint | Average | Moves in one, in two | Kind |", "|---|---|---|---|---|---|"]
        for game in [g for g in hard if g in c.index]:
            x = c.loc[game]
            out.append(f"| `{game}` | {x['last']:.1e}, {x['next']:.1e} | {x.midpoint:.1e} | {x.average:.1e} | {x.move1:.1e}, {x.move2:.1e} | {x.kind} |")
        cyc = c[c.kind == "cycle"]
        gain = np.minimum(cyc["last"], cyc["next"]) / cyc.midpoint
        out += ["", f"{len(cyc)} of {len(c)} cycle: the midpoint beats the better of the two iterates by {gain.min():.0f} to {gain.max():.0f} times.", ""]
        modes = read("e12-cycle-modes.csv")
        if modes is not None:
            modes = pd.concat([c.loc[c.index.isin(set(modes.game))].reset_index().assign(mode="last"), modes.drop_duplicates(["game", "mode"], keep="last")])
            modes["kind"] = np.where(modes.move2 < modes.move1 / 5, "cycle", "drift")
            names = {"last": "as published", "theta:0.5": "half", "none": "none"}
            out += ["The same check with other predictions (`MODE=... check`): the model of one infoset says half the prediction still "
                    "cycles where the regret's sensitivity over the regret sum is above 1, and no prediction only above 2.", "",
                    "| Game | Prediction | Last iterate (T, T+1) | Midpoint | Moves in one, in two | Kind |", "|---|---|---|---|---|---|"]
            for _, x in modes.sort_values(["game", "mode"]).iterrows():
                out.append(f"| `{x.game}` | {names.get(x['mode'], x['mode'])} | {x['last']:.1e}, {x['next']:.1e} | {x.midpoint:.1e} | "
                           f"{x.move1:.1e}, {x.move2:.1e} | {x.kind} |")
            out.append("")
    e11 = read("e11-long.csv")
    if e11 is not None:
        e11 = e11[e11.rule == "pdcfr+"].copy()
        rng = f.loc[e11.game, "range"].values
        e11["avg"], e11["lst"] = e11.nash_conv / rng, e11.nash_conv_last / rng
        out += ["The last iterate lags the average far more often on the hard games (E11's runs of `pdcfr+` on the 69 stalled games; "
                "games already within 1e-11 of the range left out):", "",
                "| Iterations | Hard: median last / average, at least 100 times | Solved: median, at least 100 times |", "|---|---|---|"]
        for mark in [1000, 3162, 10000]:
            y = e11[e11.steps <= mark + 5].sort_values("steps").groupby("game").tail(1).set_index("game")
            y = y[(y.avg > 1e-11) & (y.lst > 1e-11)]
            ratio = y.lst / y.avg
            h, e = ratio[ratio.index.isin(hard)], ratio[~ratio.index.isin(hard)]
            out.append(f"| {mark:,} | {h.median():.0f}, {int((h >= 100).sum())} of {len(h)} | {e.median():.0f}, {int((e >= 100).sum())} of {len(e)} |")
        out.append("")
    rs = read("e12-cycle-restart.csv")
    if rs is not None:
        # each run carries on from the same point, so the second's "carry on" repeats the first's
        rs = rs.drop_duplicates(["game", "T", "kind", "after"])
        offsets = [0, 1, 3, 10, 100, 1000, 3000]
        out += ["**A restart doesn't break the cycle; a larger regret sum at the restart can.** PDCFR+ to 20,000 iterations, then a restart "
                "as the restart rule makes it (each infoset's regret sum shared out in the target's proportions, prediction dropped), "
                "from the average since the start or from the midpoint of the last two iterates, the regret sum times K: the last "
                "iterate's NashConv over the range that many iterations later.", "",
                "| Game | From | " + " | ".join(f"+{k:,}" for k in offsets) + " |", "|---|---|" + "---|" * len(offsets)]
        for (game, kind), x in rs.groupby(["game", "kind"], sort=False):
            x = x.set_index("after")["last"]
            out.append(f"| `{game}` | {kind} | " + " | ".join(f"{x.get(k, np.nan):.1e}" for k in offsets) + " |")
        out.append("")
    pr = read("e12-predict.csv")
    if pr is not None:
        names = {"last": "as published", "theta:0.5": "half", "mean2": "mean of the last two", "none": "none"}
        out += ["**The prediction's part.** PDCFR+ in the prototype with other predictions, to 100,000 iterations: the iteration the "
                "better of the last iterate and the average reaches 1e-13 of the range, or the last iterate's and the average's "
                "NashConv at the end.", "", "| Game | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
        for game in [g for g in hard if g in set(pr.game)]:
            cells = []
            for mode in names:
                x = pr[(pr.game == game) & (pr["mode"] == mode)].sort_values("t")
                if x.empty:
                    cells.append("")
                elif x.converged.notna().any():
                    cells.append(f"at {int(x.converged.iloc[0]):,}")
                else:
                    cells.append(f"{x['last'].iloc[-1]:.0e}, {x.average.iloc[-1]:.0e}")
            out.append(f"| `{game}` | " + " | ".join(cells) + " |")
        out.append("")
    frames = [read(n) for n in ["e12-long.csv", "e12-unfloored.csv", "e12-mass-hard.csv", "e12-mass-cond-hard.csv", "e12-halfpredict-hard.csv",
                                "e12-combined-hard.csv", "e12-quarter-hard.csv"]]
    frames = [x for x in frames if x is not None]
    if len(frames) > 1:
        lab = pd.concat(frames)
        lab = lab[lab.steps <= 100_005].copy()
        lab["rel"] = np.minimum(lab.nash_conv, lab.nash_conv_last) / f.loc[lab.game, "range"].values
        labels = {"pdcfr+": "`pdcfr+`", CHOSEN: "R/sparse", "dcfr:2.3:-:5/predict": "no floor (β none)", "dcfr:2.3:0:5/predict": "no floor (β 0)",
                  "pdcfr+/guess:cur:1:0.5": "half prediction", "pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse": "R/sparse, half prediction",
                  CHOSEN + "/mass:1.5": "R/sparse `/mass:1.5`", CHOSEN + "/mass:3": "R/sparse `/mass:3`", CHOSEN + "/mass:3:100": "R/sparse `/mass:3:100`",
                  CHOSEN + "/mass:10:100": "R/sparse `/mass:10:100`", CHOSEN + "/mass:3:30": "R/sparse `/mass:3:30`",
                  "pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:100": "R/sparse, half prediction, `/mass:3:100`",
                  "pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse": "R/sparse, quarter prediction"}
        rules = [r for r in labels if r in set(lab.rule)]
        out += ["**In the lab, to 100,000 iterations.** log10 NashConv over the range at 100,000 (the better of the average or restart "
                "point and the last iterate), on the 14 hard games:", "",
                "| Game | " + " | ".join(labels[r] for r in rules) + " |", "|---|" + "---|" * len(rules)]
        table = {}
        for game in hard:
            cells = []
            for rule in rules:
                x = lab[(lab.game == game) & (lab.rule == rule)].sort_values("steps")
                v = np.log10(max(x.rel.iloc[-1], 1e-17)) if len(x) and x.steps.max() >= 99_995 else np.nan
                table[(game, rule)] = v
                cells.append("" if np.isnan(v) else f"{v:.1f}")
            out.append(f"| `{game}` | " + " | ".join(cells) + " |")
        solved = [sum(1 for g in hard if table.get((g, r), np.nan) <= -13) for r in rules]
        out += ["| Solved (1e-13) | " + " | ".join(str(n) for n in solved) + " |", ""]
    broad = [(n, r) for n, r in [("e12-mass.csv", CHOSEN + "/mass:3"), ("e12-mass-cond.csv", None), ("e12-halfpredict.csv", None),
                                 ("e12-combined.csv", None)] if read(n) is not None]
    if broad:
        ref = pd.concat([read("e9-full.csv"), read("e11-guards.csv")])
        ref = ref[ref.rule.isin(["pdcfr+", CHOSEN])]
        out += ["On the 192 mixed games at 5,000 iterations (NashConv ratios as geometric means):", "",
                "| Rule | Half | Against R/sparse | Ahead of it | Behind it | Against `pdcfr+` | At the floor (R/sparse) |", "|---|---|---|---|---|---|---|"]
        for name, _ in broad:
            d = read(name)
            q = log_score(pd.concat([d, ref]), 5000)
            for rule in sorted(set(d.rule)):
                a, b = e10.halves(q.index)
                for part, games in (("A", a), ("B", b)):
                    dl = q.loc[games, rule] - q.loc[games, CHOSEN]
                    dp = q.loc[games, rule] - q.loc[games, "pdcfr+"]
                    out.append(f"| `{rule}` | {part} | {e10.ratio(dl.mean())} | {(dl < -0.01).mean():.0%} | {(dl > 0.01).mean():.0%} | "
                               f"{e10.ratio(dp.mean())} | {int((q.loc[games, rule] <= FLOOR).sum())} ({int((q.loc[games, CHOSEN] <= FLOOR).sum())}) |")
        out.append("")


def halfpredict(out):
    """Half the prediction under the restart rule: which scale, and whether it holds at 50,000 iterations"""
    rules = {CHOSEN: "1 (R/sparse)"}
    for k in ("0.75", "0.5", "0.25", "0.125", "0"):
        rules[f"pdcfr+/guess:cur:1:{k}/restart-avg:0.5:1.5/extrapolate:10:10/sparse"] = k
    frames = [read(n) for n in ["e12-halfpredict.csv", "e12-halfscale.csv"]]
    if all(x is not None for x in frames):
        ref = pd.concat([read("e9-full.csv"), read("e11-guards.csv")])
        ref = ref[ref.rule.isin(["pdcfr+", CHOSEN])]
        q = log_score(pd.concat(frames + [ref]), 5000)
        a, b = e10.halves(q.index)
        out += ["## Half the prediction (Q4, continued)", "",
                "**Which scale.** The restart rule with PDCFR+'s prediction (the last iteration's regrets) times a scale, on the 192 "
                "mixed games at 5,000 iterations; half A chooses, half B reports. NashConv ratios are geometric means.", "",
                "| Scale | Half | Mean log10 | Against R/sparse | Ahead of it | Behind it | Against `pdcfr+` | At the floor |",
                "|---|---|---|---|---|---|---|---|"]
        for rule, name in rules.items():
            if rule not in q:
                continue
            for part, games in (("A", a), ("B", b)):
                dl = q.loc[games, rule] - q.loc[games, CHOSEN]
                dp = q.loc[games, rule] - q.loc[games, "pdcfr+"]
                out.append(f"| {name} | {part} | {q.loc[games, rule].mean():.2f} | {e10.ratio(dl.mean())} | {(dl < -0.01).mean():.0%} | "
                           f"{(dl > 0.01).mean():.0%} | {e10.ratio(dp.mean())} | {int((q.loc[games, rule] <= FLOOR).sum())} |")
        chosen = min((r for r in rules if r in q), key=lambda r: q.loc[a, r].mean())
        dl = q.loc[b, chosen] - q.loc[b, CHOSEN]
        worst = dl.sort_values(ascending=False)
        out += ["", f"Half A chooses {rules[chosen]}; on half B it has {e10.ratio(dl.mean())} times R/sparse's NashConv. Its largest losses "
                "there (log10 NashConv, rule then R/sparse): " + ", ".join(f"`{g}` {q.loc[g, chosen]:.1f} against {q.loc[g, CHOSEN]:.1f}"
                                                                         for g in worst.index[:4] if worst[g] > 0.01) + ".", ""]
        plain = read("e12-scale-plain.csv")
        if plain is not None:
            q = log_score(pd.concat(frames + [plain, ref]), 5000)
            out += ["**Without restarts.** `pdcfr+` with its prediction scaled the same way:", "",
                    "| Scale | Half | Mean log10 | Against `pdcfr+` | Ahead of it | Behind it | At the floor |", "|---|---|---|---|---|---|---|"]
            for rule, name in [("pdcfr+", "1 (`pdcfr+`)")] + [(f"pdcfr+/guess:cur:1:{k}", k) for k in ("0.5", "0.25", "0")]:
                if rule not in q:
                    continue
                for part, games in (("A", a), ("B", b)):
                    dp = q.loc[games, rule] - q.loc[games, "pdcfr+"]
                    out.append(f"| {name} | {part} | {q.loc[games, rule].mean():.2f} | {e10.ratio(dp.mean())} | {(dp < -0.01).mean():.0%} | "
                               f"{(dp > 0.01).mean():.0%} | {int((q.loc[games, rule] <= FLOOR).sum())} |")
            out.append("")
    long_runs = read("e12-halflong.csv")
    if long_runs is not None and read("e12-quarterlong.csv") is not None:
        long_runs = pd.concat([long_runs, read("e12-quarterlong.csv")], ignore_index=True)
    if long_runs is not None:
        d = pd.concat([read("e11-long.csv"), long_runs], ignore_index=True)
        half_rules = ["pdcfr+/guess:cur:1:0.5", "pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse",
                      "pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse"]
        rules = ["pdcfr+", CHOSEN] + [r for r in half_rules if r in set(long_runs.rule)]
        names = {"pdcfr+": "`pdcfr+`", CHOSEN: "R/sparse", half_rules[0]: "half prediction", half_rules[1]: "R/sparse, half prediction",
                 half_rules[2]: "R/sparse, quarter prediction"}
        budgets = [5000, 10000, 17783, 31623, 50000]
        at = {n: e10.scores(d, n) for n in budgets}
        games = sorted(set(long_runs.game))
        _, b = e10.halves(e10.scores(read("e9-full.csv"), 5000).index)
        out += [f"**At 50,000 iterations.** E11's {len(games)} stalled games (where `pdcfr+` stops short of the floor at 5,000): games at "
                "the floor, and the NashConv ratio against `pdcfr+` and against R/sparse at the same budget (geometric means; half B "
                "only in brackets).", "",
                "| Rule | " + " | ".join(f"At the floor, {n:,}" for n in budgets) + " | Against `pdcfr+`, 50,000 | Against R/sparse, 50,000 |",
                "|---|" + "---|" * (len(budgets) + 2)]
        for rule in rules:
            p = at[50000].loc[games]
            hb = [g for g in games if g in b]
            vp = f"{e10.ratio((p[rule] - p['pdcfr+']).mean())} ({e10.ratio((p.loc[hb, rule] - p.loc[hb, 'pdcfr+']).mean())})"
            vr = f"{e10.ratio((p[rule] - p[CHOSEN]).mean())} ({e10.ratio((p.loc[hb, rule] - p.loc[hb, CHOSEN]).mean())})"
            out.append(f"| {names[rule]} | " + " | ".join(str(int((at[n].loc[games, rule] <= FLOOR).sum())) for n in budgets) + f" | {vp} | {vr} |")
        p = at[50000].loc[games]
        for rule in half_rules[1:]:
            if rule not in p:
                continue
            dl = (p[rule] - p[CHOSEN]).sort_values(ascending=False)
            out += ["", f"{names[rule]} against R/sparse at 50,000: ahead on {int((dl < -0.01).sum())}, behind on {int((dl > 0.01).sum())}; "
                    "its largest losses (log10 NashConv, rule then R/sparse): "
                    + ", ".join(f"`{g}` {p.loc[g, rule]:.1f} against {p.loc[g, CHOSEN]:.1f}" for g in dl.index[:4] if dl[g] > 0.01) + "."]
        out.append("")


def main():
    out = ["# E12 tables", ""]
    big(out)
    found = chaos(out)
    labels = caps(out)
    if found is not None and labels is not None:
        predictors(out, labels, found[1]["R/sparse"])
    for part in (triggers, rescale, sampled, resist, cycles, halfpredict):
        part(out)
    (RESULTS / "e12-tables.md").write_text("\n".join(out), encoding="utf-8")
    for name in ["e12-big.csv", "e12-big-events.csv", "e12-bigscale.csv", "e12-bigscale-events.csv", "e12-chaos.csv", "e12-caps.csv", "e12-caps-events.csv", "e12-triggers.csv", "e12-sampled.csv",
                 "e12-sampled-logged.csv", "e12-sampled-events.csv", "e12-long.csv", "e12-margins.csv", "e12-sharpness.csv", "e12-resist.csv",
                 "e12-rescale.csv", "e12-rescale-big.csv", "e12-rescale-big-events.csv", "e12-restart-labels.csv",
                 "e12-settle.csv", "e12-oracle.csv", "e12-cycle.csv", "e12-cycle-restart.csv", "e12-predict.csv", "e12-unfloored.csv",
                 "e12-mass.csv", "e12-mass-hard.csv", "e12-mass-hard-events.csv", "e12-mass-cond.csv", "e12-mass-cond-hard.csv",
                 "e12-mass-cond-hard-events.csv", "e12-halfpredict.csv", "e12-halfpredict-hard.csv", "e12-combined.csv", "e12-combined-hard.csv",
                 "e12-halfscale.csv", "e12-halflong.csv", "e12-scale-plain.csv", "e12-cycle-modes.csv",
                 "e12-quarterlong.csv", "e12-quarter-hard.csv"]:
        raw = RESULTS / name
        packed = Path(str(raw) + ".gz")
        if raw.exists():
            # gzip stores a time, so rewriting unchanged data would change the file
            if packed.exists():
                with gzip.open(packed, "rb") as g:
                    if g.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as f, gzip.open(packed, "wb") as g:
                shutil.copyfileobj(f, g)
    print("\n".join(out))


if __name__ == "__main__":
    main()
