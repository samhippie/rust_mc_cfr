"""Topic 09 tables: restart cascades as identification followed by a linear rate

    python analysis/t09_cascades.py screen    (half A's choices -> results/t09-chosen.txt)
    python analysis/t09_cascades.py           (results/t09-tables.md; gzips the CSVs)

Reads experiments/t09_cascades.py's results and E9-E19's runs and event logs.

Definitions (fixed before looking at the results):

- A restart is a check of kind average or extrapolated (a reanchor resets no regrets). Its
  NashConv is the chosen candidate's; the NashConv it improves on is the check's anchor.
- A cascade is a maximal chain of at least 3 restarts, each at most max(200, 0.1 t)
  iterations after the one before (t the later restart's iteration), over which NashConv
  falls at least 100 times (the first restart's anchor over the last restart's NashConv).
  Its onset is its first restart's iteration and its spacing the mean gap between its
  restarts. P1 uses cascades with onset at iteration 100 or later (earlier ones are the run's
  opening); P2 and P8 use all.
- The support (P1, P3): the sequences the last iterate plays with realisation probability
  above 1e-6, compared after each iteration (`lab run --support`). For a cascade from t0 to
  t1: T_prev is the last change at or before t0; it "follows settlement" (P1) if the support
  does not change in (t0, t1] and t0 - T_prev <= 10% of the run's budget. A variant ignores
  changes in the two iterations after each restart (the restart itself moves the iterate).
- On the big games the only support record is the event logs' `flips` (sequences played,
  probability above 0, that changed between consecutive checks), so there T_prev and the
  changes inside a cascade are at the checks' resolution.
- P5: a restart is followed by stability if the iterate's NashConv at every check in the 50
  iterations after it (counts 1, 2, 3, 4, 6, 9, 13, 19, 28 and 42 when no restart comes
  sooner) is at most 10 times the restart's NashConv; the outcome is a next restart within
  1,000 iterations. Restarts in the last 1,000 iterations of a run are left out.
- Scores are log10 of the lower of a run's answer and last iterate at its last checkpoint
  within the budget, floored at -15 (analysis/e10.py); ratios are geometric means.
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import e10  # noqa: E402  (analysis/e10.py: E9's halves)

FLOOR = -15
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
R = "pdcfr+" + T
EXACT = "pdcfr+/restart-avg:0.5:1.5/sparse"
BOUND = "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound"
WARMUP = R + "/warmup:100"
RESCALE = R + "/rescale"
STABLE = [f"{R}/stable:{k}" for k in (10, 30, 100)] + [f"{R}/stable:{k}:once" for k in (30, 100)]
APPLEGATE = [f"pdcfr+/restart-avg:{b}:1.5" for b in ("0.2", "0.368")] + [f"pdcfr+/restart-avg:{b}:1.5/sparse" for b in ("0.2", "0.368")]
APPLEGATE_X = [f"pdcfr+/restart-avg:{b}:1.5/extrapolate:10:10/sparse" for b in ("0.2", "0.368")]
UNIT = [f"{R}/unit:{k}" for k in (3, 10, 30)]
STEP = "pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UC = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}"
PACE = f"pdcfr+/gainp:10:0.6/pace:0.1{T}"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
HARD = ["duel:seed=53", "leduc:cap=1", "leduc+skew:2:883+drop:0.25:838", "signal:seed=30", "leduc:bets=2-2", "signal:seed=34",
        "leduc+noise:0.1:953+skew:2:122", "duel:seed=27", "signal:seed=9", "signal:seed=63", "signal:seed=5", "duel:seed=51",
        "signal:seed=890+skew:1:891", "signal:seed=19"]
BIG = {"liars-dice:sides=8": 10_000, "goofspiel:6:order=fixed": 5_000, "leduc:ranks=10": 50_000, "liars-dice:dice=2-1:sides=4": 50_000,
       "leduc:ranks=13": 20_000, "liars-dice:sides=7": 20_000}
FRESH = {"goofspiel:6:info=winners": 5000, "liars-dice:sides=7:wild=0": 20_000, "leduc:ranks=12": 20_000, "leduc:ranks=7:suits=3": 50_000,
         "leduc:ranks=9:bets=3-3": 50_000, "liars-dice:sides=6:wild=0": 50_000, "goofspiel:6:payoff=points": 5000,
         "goofspiel:6:info=winners:payoff=points": 5000, "leduc:ranks=5:rounds=3": 10_000, "leduc:ranks=8:suits=3": 20_000,
         "leduc:ranks=6:suits=4": 20_000, "leduc:ranks=11": 20_000, "leduc:ranks=11+skew:1": 20_000, "leduc:ranks=10:independent=1": 50_000,
         "leduc:ranks=10:table=7": 50_000, "leduc:ranks=9+mistake:10:0.5": 50_000, "liars-dice:dice=1-2:sides=4": 50_000,
         "duel:seed=201:stages=4": 50_000}
FRESH_SUBSET = ["leduc:ranks=9:bets=3-3", "leduc:ranks=12", "liars-dice:sides=6:wild=0", "goofspiel:6:info=winners",
                "leduc:ranks=6:suits=4", "leduc:ranks=11+skew:1", "goofspiel:6:order=fixed"]
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
GZIPPED = ["t09-p1.csv", "t09-p1-events.csv", "t09-p1-support.csv", "t09-p1big.csv", "t09-p1big-events.csv", "t09-p1big-support.csv", "t09-spacing.csv", "t09-mixed.csv", "t09-hard.csv", "t09-p7.csv", "t09-fresh.csv",
           "t09-fresh-events.csv", "t09-sens.csv", "t09-sens-events.csv", "t09-sens-support.csv", "t09-cascades.csv",
           "t09-p5.csv", "t09-p6.csv"]
NAMES = {R: "R/sparse", EXACT: "exact checks, no extrapolation", BOUND: "E12's bound trigger", WARMUP: "R/sparse + warm-up 100",
         RESCALE: "R/sparse + /rescale", STEP: "step trigger (P9)", "pdcfr+": "PDCFR+ (no restarts)",
         UNDO: "UNDO", UC: "UC", PACE: "plain pace (never undone)", UCF: "UCF"}


def csv(name):
    raw = RESULTS / name
    for path in (raw, Path(f"{raw}.gz")):
        if path.exists():
            return pd.read_csv(path)
    return None


def name(rule):
    return NAMES.get(rule, rule.replace(R, "R/sparse"))


def mixed_games():
    t = csv("e4-targets.csv")
    d = t.groupby("game").agg(degenerate=("degenerate", "first"))
    return sorted(d[~d.degenerate.astype(bool)].index)


def scores(frames, budgets):
    """game x rule: log10 of the better of answer and last iterate at the last checkpoint
    within each game's budget (5 iterations of slack), floored"""
    d = pd.concat([f for f in frames if f is not None], ignore_index=True)
    d = d[d.game.isin(budgets)]
    d = d[d.steps <= d.game.map(budgets) + 5]
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
    last = last[last.steps >= last.game.map(budgets) * 0.98]
    last = last.assign(s=np.log10(np.minimum(last.nash_conv, last.nash_conv_last).clip(lower=10.0 ** FLOOR)))
    return last.pivot_table(index="game", columns="rule", values="s")


def compare(out, q, rules, base, title, extra_bases=()):
    """One row per rule: against base (and extra bases), over the games both have"""
    out += [f"**{title}** (against {name(base)}; ratio = geometric mean of NashConv ratios)", "",
            "| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) |"
            + "".join(f" Against {name(b)} |" for b in extra_bases),
            "|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(extra_bases)]
    for rule in rules:
        if rule not in q or base not in q:
            continue
        x = q[[rule, base]].dropna()
        if len(x) == 0:
            continue
        d = x[rule] - x[base]
        row = (f"| {name(rule)} | {len(x)} | {10 ** d.mean():.3g} | {10 ** d.median():.3g} | {(d < -0.01).mean():.0%} | {(d > 0.01).mean():.0%} | "
               f"{(d >= 1).sum()} | {(d <= -1).sum()} | {10 ** d.max():.3g} | {(x[base] <= FLOOR).sum()}, {(x[rule] <= FLOOR).sum()} |")
        for b in extra_bases:
            if b == rule:
                row += " 1 |"
            elif b in q:
                y = q[[rule, b]].dropna()
                row += f" {10 ** (y[rule] - y[b]).mean():.3g} (n {len(y)}) |"
            else:
                row += " |"
        out.append(row)
    out.append("")


def geo(q, rule, base, games=None):
    x = q[[rule, base]].dropna()
    if games is not None:
        x = x.loc[[g for g in games if g in x.index]]
    return 10 ** (x[rule] - x[base]).mean(), len(x)


# ------------------------------------------------------------------ the 192 mixed games


def mixed_scores():
    frames = [csv("e9-full.csv"), csv("e11-guards.csv"), csv("e12-triggers.csv"), csv("e12-rescale.csv"), csv("e14-mixed.csv"),
              csv("t09-mixed.csv")]
    games = mixed_games()
    q = scores(frames, {g: 5000 for g in games})
    a, b = e10.halves(games)
    return q, a, b


def screen():
    q, a, b = mixed_scores()
    pick = lambda rules: min((r for r in rules if r in q), key=lambda r: geo(q, r, R, a)[0])  # noqa: E731
    chosen = {"stable": pick(STABLE), "applegate": pick(APPLEGATE), "applegate-x": pick(APPLEGATE_X), "unit": pick(UNIT), "step": STEP}
    for key, rule in chosen.items():
        print(f"{key}: {rule}  (half A {geo(q, rule, R, a)[0]:.3g} times R/sparse)")
    (RESULTS / "t09-chosen.txt").write_text("".join(f"{k} {v}\n" for k, v in chosen.items()))
    return chosen


def chosen_rules():
    return dict(line.split(" ", 1) for line in (RESULTS / "t09-chosen.txt").read_text().splitlines())


# ------------------------------------------------------------------ cascades


def restarts_of(x):
    r = x[x.kind.isin(["average", "extrapolated"])].sort_values("step")
    gap = np.where(r.kind == "average", r.average, r.extrapolated)
    return r.step.values.astype(np.int64), r.anchor.values, gap


def cascades(x):
    """The cascades of one run's events (see the module docstring)"""
    steps, anchors, gaps = restarts_of(x)
    out = []
    if len(steps) == 0:
        return out
    chain = [0]
    chains = []
    for i in range(1, len(steps)):
        if steps[i] - steps[i - 1] <= max(200, 0.1 * steps[i]):
            chain.append(i)
        else:
            chains.append(chain)
            chain = [i]
    chains.append(chain)
    for c in chains:
        if len(c) < 3:
            continue
        fall = anchors[c[0]] / max(gaps[c[-1]], 1e-300)
        if fall < 100:
            continue
        out.append(dict(onset=int(steps[c[0]]), end=int(steps[c[-1]]), restarts=len(c), fall=np.log10(fall),
                        spacing=float(np.mean(np.diff(steps[c]))), median_spacing=float(np.median(np.diff(steps[c]))),
                        start_nc=anchors[c[0]], end_nc=gaps[c[-1]], restart_steps=steps[c]))
    return out


def changes_of(support, run_id):
    """Iterations after which the support changed, as an array"""
    s = support[support.run_id == run_id]
    if len(s) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([np.arange(a, b + 1) for a, b in zip(s["first"], s["last"])])


def settle_check(c, changes, budget, restart_steps):
    t0, t1 = c["onset"], c["end"]
    prev = changes[changes <= t0]
    t_prev = int(prev.max()) if len(prev) else 0
    inside = changes[(changes > t0) & (changes <= t1)]
    near = set()
    for s in restart_steps:
        near.update((int(s) + 1, int(s) + 2))
    inside_far = [t for t in inside if t not in near]
    prev_far = [t for t in prev if t not in near]
    t_prev_far = int(max(prev_far)) if prev_far else 0
    lag = (t0 - t_prev) / budget
    after = [int(s) for s in restart_steps if s > t_prev]
    first_after = min(after) if after else t0
    return dict(t_prev=t_prev, lag=lag, first_restart_after=first_after, delay=(first_after - t_prev) / budget, changes_inside=len(inside), follows=bool(len(inside) == 0 and lag <= 0.1),
                t_prev_far=t_prev_far, lag_far=(t0 - t_prev_far) / budget, changes_inside_far=len(inside_far),
                follows_far=bool(len(inside_far) == 0 and (t0 - t_prev_far) / budget <= 0.1),
                t_last=int(changes.max()) if len(changes) else 0)


def p1_tables(out):
    out += ["## P1: do cascades start when the support stops changing?", ""]
    ev, sup = csv("t09-p1-events.csv"), csv("t09-p1-support.csv")
    t3 = csv("t03-runs.csv")
    t3 = t3[t3.rule == "pdcfr+"].set_index("game")
    rows = []
    for (run, game), x in ev.groupby(["run_id", "game"]):
        changes = changes_of(sup, run)
        steps, _, _ = restarts_of(x)
        cs = cascades(x)
        for i, c in enumerate(cs):
            row = dict(set="stalled-58", game=game, rule=R, budget=50_000, index=i, last=i == len(cs) - 1, restarts_in_run=len(steps),
                       **{k: v for k, v in c.items() if k != "restart_steps"}, **settle_check(c, changes, 50_000, steps))
            row["t3_settle"] = t3.t_settle_1e6.get(game, np.nan)
            row["t3_conv"] = t3.converged.get(game, np.nan)
            rows.append(row)
        if not cs:
            rows.append(dict(set="stalled-58", game=game, rule=R, budget=50_000, index=-1, restarts_in_run=len(steps),
                             t_last=int(changes.max()) if len(changes) else 0, t3_settle=t3.t_settle_1e6.get(game, np.nan)))
    # four fresh big games with the support traced (t09-p1big)
    ev4, sup4 = csv("t09-p1big-events.csv"), csv("t09-p1big-support.csv")
    if ev4 is not None:
        for (run, game), x in ev4.groupby(["run_id", "game"]):
            changes = changes_of(sup4, run)
            steps, _, _ = restarts_of(x)
            cs = cascades(x)
            for i, c in enumerate(cs):
                rows.append(dict(set="fresh-4-traced", game=game, rule=R, budget=FRESH[game], index=i, last=i == len(cs) - 1,
                                 restarts_in_run=len(steps), **{k: v for k, v in c.items() if k != "restart_steps"},
                                 **settle_check(c, changes, FRESH[game], steps)))
            if not cs:
                rows.append(dict(set="fresh-4-traced", game=game, rule=R, budget=FRESH[game], index=-1, restarts_in_run=len(steps),
                                 t_last=int(changes.max()) if len(changes) else 0))
    # the big games: support changes only at the checks (flips)
    big_sets = [("big-6", R, ["e12-big-events.csv"], BIG), ("fresh-18", R, ["e14-fresh-events.csv", "e15-fresh2-events.csv"], FRESH),
                ("big-6", UCF, ["e19-free-bigsix-events.csv"], BIG), ("fresh-18", UCF, ["e19-free-fresh-events.csv", "e19-free-big-events.csv"], FRESH)]
    for set_name, rule, files, budgets in big_sets:
        e = pd.concat([csv(f) for f in files], ignore_index=True)
        e = e[(e.rule == rule) & e.game.isin(budgets)]
        for (run, game), x in e.groupby(["run_id", "game"]):
            x = x.sort_values("step")
            changes = x.step.values[x.flips.values > 0].astype(np.int64)
            steps, _, _ = restarts_of(x)
            cs = cascades(x)
            for i, c in enumerate(cs):
                rows.append(dict(set=set_name, game=game, rule=rule, budget=budgets[game], index=i, last=i == len(cs) - 1,
                                 restarts_in_run=len(steps), **{k: v for k, v in c.items() if k != "restart_steps"},
                                 **settle_check(c, changes, budgets[game], steps)))
            if not cs:
                rows.append(dict(set=set_name, game=game, rule=rule, budget=budgets[game], index=-1, restarts_in_run=len(steps),
                                 t_last=int(changes.max()) if len(changes) else 0))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t09-cascades.csv", index=False)
    c = d[d["index"] >= 0]
    late = c[c.onset >= 100]
    out += ["Cascades: chains of 3 or more restarts, each within max(200, 0.1 t) iterations of the last, NashConv falling 100 times or "
            "more over the chain. \"Follows settlement\": no support change inside the cascade and its onset at most 10% of the budget "
            "after the last change before it. On the stalled games the support is tracked every iteration (threshold 1e-6 on "
            "realisation plans); on big-6 and fresh-18 only at the checks (any change in which sequences have probability above 0); fresh-4-traced is four of the fresh games rerun under R/sparse with the support traced every iteration like the stalled ones (t09-p1big). The last column is a looser reading: no change inside the cascade, and the first restart of any kind after the last change within 10% of the budget. "
            "\"Far\" ignores changes in the 2 iterations after each restart.", "",
            "| Set | Rule | Runs | Runs with a cascade | Cascades (onset >= 100) | Follows settlement | Follows (far) | Changes inside (median) | "
            "Lag / budget (median) | Last cascade per run: follows | follows (far) | No change inside, first restart after T_prev within 10% |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (set_name, rule), g in d.groupby(["set", "rule"], sort=False):
        cc = g[(g["index"] >= 0) & (g.onset >= 100)]
        lastc = cc.loc[cc.groupby("game").onset.idxmax()] if len(cc) else cc
        out.append(f"| {set_name} | {name(rule)} | {g.game.nunique()} | {g[g['index'] >= 0].game.nunique()} | {len(cc)} | "
                   f"{cc.follows.mean():.0%} ({int(cc.follows.sum())}) | {cc.follows_far.mean():.0%} ({int(cc.follows_far.sum())}) | "
                   f"{cc.changes_inside.median():.0f} | {cc.lag.median():.3f} | {lastc.follows.mean():.0%} of {len(lastc)} | "
                   f"{lastc.follows_far.mean():.0%} | {((cc.changes_inside == 0) & (cc.delay <= 0.1)).mean():.0%} |")
    out.append("")
    s = late[late.set == "stalled-58"]
    if len(s):
        within = s[(s.t_prev > 0)]
        out += [f"On the stalled games, {int((s.changes_inside > 0).sum())} of {len(s)} cascades have support changes inside them "
                f"(median {s.changes_inside.median():.0f} iterations with a change); of the {int((s.changes_inside == 0).sum())} without, "
                f"{int(((s.changes_inside == 0) & (s.lag <= 0.1)).sum())} start within 10% of the budget after the last change "
                f"(median lag {s[s.changes_inside == 0].lag.median():.4f} of the budget).", ""]
        # against topic 03's settling time, pdcfr+ without restarts
        j = s.loc[s.groupby("game").onset.idxmin()].dropna(subset=["t3_settle"])
        if len(j) > 3:
            rho = spearmanr(np.log10(j.onset), np.log10(j.t3_settle.clip(lower=1)))[0]
            near = ((j.onset - j.t3_settle).abs() <= 5000).mean()
            out += [f"Against topic 03's T_settle (PDCFR+ without restarts, 1e-6 threshold; results/t03-runs.csv `t_settle_1e6`), the "
                    f"first late cascade's onset under R/sparse (n {len(j)} games): Spearman of the logs {rho:+.2f}; onset within 5,000 "
                    f"iterations of T_settle on {near:.0%}; onset before T_settle on {(j.onset < j.t3_settle).mean():.0%}.", ""]
    return d


def p2_tables(out):
    out += ["## P2 and P8: restart spacing in a cascade against sharpness", ""]
    rows = []
    sources = [("192", csv("e12-caps-events.csv"), R, 5000), ("stalled-58", csv("t09-p1-events.csv"), R, 50_000)]
    for set_name, e, rule, budget in sources:
        e = e[e.rule == rule]
        for (run, game), x in e.groupby(["run_id", "game"]):
            for c in cascades(x):
                rows.append(dict(set=set_name, game=game, onset=c["onset"], restarts=c["restarts"], spacing=c["spacing"],
                                 fall=c["fall"], length=c["end"] - c["onset"], gaps=list(np.diff(c["restart_steps"]))))
    d = pd.DataFrame(rows)
    sh = csv("sharpness.csv").set_index("game")
    sharp = sh.sharpness
    size = sh.sequences_p1 + sh.sequences_p2
    face = csv("t02-games.csv").set_index("game").face_sharpness
    per = []
    for (set_name, game), g in d.groupby(["set", "game"]):
        gaps = np.concatenate([np.asarray(x, dtype=float) for x in g.gaps])
        per.append(dict(set=set_name, game=game, cascades=len(g), restarts=int(g.restarts.sum()), spacing=gaps.mean(),
                        per_decade=g.length.sum() / g.fall.sum(),
                        late_spacing=np.concatenate([np.asarray(x, dtype=float) for x in g[g.onset >= 100].gaps]).mean()
                        if (g.onset >= 100).any() else np.nan,
                        sharpness=sharp.get(game, np.nan), face=face.get(game, np.nan), size=size.get(game, np.nan)))
    p = pd.DataFrame(per)
    a, b = e10.halves(mixed_games())
    out += ["Per game: the mean gap between consecutive restarts over all its cascades (R/sparse; the 192 at 5,000 iterations from "
            "E12's caps run, the 58 stalled at 50,000 from t09-p1). Sharpness: analysis/sharpness.py's (global) and topic 02's face "
            "sharpness, both relative to the payoff range, LP-solvable games only. P2 asks for Spearman >= 0.5 with 1/sharpness; "
            "P8 for an OLS slope of log spacing on log sharpness in [-2.5, -1.5]. The reverse-regression slope (OLS slope / R^2, "
            "the slope if all the scatter were noise in sharpness) bounds how steep the relation could be "
            "if sharpness were measured with error.", "",
            "| Games | Sharpness | n | Spearman (spacing, 1/sharpness) | Half A | Half B | Partial, size held (sequences) | OLS slope of log spacing on log sharpness | R^2 | Reverse-regression slope |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for set_name, sel in [("192 (5,000)", p.set == "192"), ("stalled 58 (50,000)", p.set == "stalled-58"),
                          ("192, late cascades only (onset >= 100)", (p.set == "192") & p.late_spacing.notna()),
                          ("192, iterations per decade of fall", p.set == "192"), ("stalled 58, iterations per decade", p.set == "stalled-58")]:
        col = "late_spacing" if "late" in set_name else "per_decade" if "decade" in set_name else "spacing"
        for sname in ("sharpness", "face"):
            x = p[sel].dropna(subset=[sname, col])
            x = x[(x[sname] > 0) & (x[col] > 0)]
            if len(x) < 5:
                continue
            rho = spearmanr(x[col], 1 / x[sname])[0]
            ha = x[x.game.isin(a)]
            hb = x[x.game.isin(b)]
            ra = spearmanr(ha[col], 1 / ha[sname])[0] if len(ha) > 4 else np.nan
            rb = spearmanr(hb[col], 1 / hb[sname])[0] if len(hb) > 4 else np.nan
            slope, icept = np.polyfit(np.log10(x[sname]), np.log10(x[col]), 1)
            pred = icept + slope * np.log10(x[sname])
            r2 = 1 - ((np.log10(x[col]) - pred) ** 2).sum() / ((np.log10(x[col]) - np.log10(x[col]).mean()) ** 2).sum()
            rk = lambda v: pd.Series(np.asarray(v, dtype=float)).rank().values  # noqa: E731
            y_, s_, z_ = rk(x[col]), rk(1 / x[sname]), rk(x["size"])
            ry = y_ - np.polyval(np.polyfit(z_, y_, 1), z_)
            rs = s_ - np.polyval(np.polyfit(z_, s_, 1), z_)
            partial = np.corrcoef(ry, rs)[0, 1]
            out.append(f"| {set_name} | {'global' if sname == 'sharpness' else 'face'} | {len(x)} | {rho:+.2f} | {ra:+.2f} (n {len(ha)}) | "
                       f"{rb:+.2f} (n {len(hb)}) | {partial:+.2f} | {slope:+.2f} | {r2:.2f} | {slope / r2:+.2f} |")
    out.append("")
    # spacing within a cascade: does it grow or shrink as NashConv falls?
    d2 = d[d.restarts >= 5]
    if len(d2):
        trend = []
        for _, r in d2.iterrows():
            gaps = np.asarray(r.gaps, dtype=float)
            if len(gaps) >= 4 and gaps.min() > 0:
                trend.append(np.polyfit(np.arange(len(gaps)), np.log10(gaps), 1)[0])
        trend = np.array(trend)
        out += [f"Within cascades of 5 or more restarts ({len(trend)}), the gaps grow from one restart to the next by a median factor "
                f"{10 ** np.median(trend):.2f} (log-linear fit per cascade); growing in {np.mean(trend > 0):.0%}.", ""]
    p.to_csv(RESULTS / "t09-spacing.csv", index=False)
    return p


# ------------------------------------------------------------------ the modifiers


def modifier_tables(out, chosen):
    q, a, b = mixed_scores()
    out += ["## P3, P4, P7, P9 on the 192 mixed games (5,000 iterations)", ""]
    groups = [("P3: the support-stability trigger", STABLE + [WARMUP], (WARMUP,)),
              ("P4: the Applegate-style criterion (beta of the last restart's NashConv)", APPLEGATE + APPLEGATE_X + [EXACT], (EXACT,)),
              ("P7: the unit mass at restarts", UNIT + [RESCALE], (RESCALE,)),
              ("P9: the step trigger", [STEP, BOUND, EXACT], (EXACT, BOUND))]
    for title, rules, extra in groups:
        compare(out, q.loc[[g for g in a if g in q.index]], rules, R, f"{title}, half A", extra)
        compare(out, q.loc[[g for g in b if g in q.index]], rules, R, f"{title}, half B", extra)
    # chosen rules
    out += ["**Half A's choices**: " + "; ".join(f"{k}: `{v}`" for k, v in chosen.items()), ""]
    # P4: extrapolation's factor
    ax, an = chosen["applegate-x"], chosen["applegate"]
    for half, games in (("A", a), ("B", b)):
        f, n = geo(q, ax, an, games)
        out.append(f"P4, half {half}: with the extrapolation, {f:.3g} times the NashConv of without (n {n}).")
    out.append("")
    # the 5-sided liar's dice (E12's 7.5-order first restart) and E12's three big losses
    special = ["liars-dice:sides=5:dice=1-1:wild=1", "signal:seed=4", "signal:seed=43"]
    rules = ["pdcfr+", R, WARMUP] + STABLE + [chosen["applegate"], chosen["applegate-x"], chosen["unit"], RESCALE, STEP, BOUND]
    out += ["**E12's three lasting losses to early restarts** (log10 NashConv at 5,000)", "",
            "| Rule | " + " | ".join(f"`{g}`" for g in special) + " |", "|---|" + "---|" * len(special)]
    for r in rules:
        if r in q:
            out.append(f"| {name(r)} | " + " | ".join(f"{q.at[g, r]:.2f}" if g in q.index and not np.isnan(q.at[g, r]) else "" for g in special) + " |")
    out.append("")
    # the hard games and the stalled ones
    out += ["## The 14 hard games (50,000 iterations) and the 58 LP-solvable stalled games (50,000)", ""]
    long = scores([csv("e11-long.csv"), csv("e14-long.csv"), csv("t09-hard.csv"), csv("t09-p7.csv"), csv("t09-p1.csv")],
                  {g: 50_000 for g in set(csv("t09-p1.csv").game) | set(HARD)})
    hard = long.loc[[g for g in HARD if g in long.index]]
    rules = [WARMUP, chosen["stable"], chosen["applegate"], chosen["applegate-x"], STEP] + UNIT + [RESCALE]
    compare(out, hard, rules, R, "The 14 hard games", (WARMUP, RESCALE))
    compare(out, long, UNIT + [RESCALE, WARMUP], R, "The 58 LP-solvable stalled games", (RESCALE,))
    out += ["Per game, the hard set (log10 NashConv at 50,000):", "", "| Game | " + " | ".join(name(r) for r in [R] + rules if r in hard) + " |",
            "|---|" + "---|" * len([r for r in [R] + rules if r in hard])]
    for g in hard.index:
        out.append(f"| `{g}` | " + " | ".join(f"{hard.at[g, r]:.2f}" for r in [R] + rules if r in hard) + " |")
    out.append("")
    return q, long


def fresh_tables(out, chosen):
    out += ["## P3 on seven big games (chosen in advance)", ""]
    budgets = {g: FRESH.get(g, BIG.get(g)) for g in FRESH_SUBSET}
    q = scores([csv("e12-big.csv"), csv("e14-big.csv"), csv("e14-fresh.csv"), csv("e15-fresh2.csv"), csv("t09-fresh.csv")], budgets)
    rules = [R, WARMUP, chosen["stable"]]
    out += ["| Game | Budget | " + " | ".join(name(r) for r in rules) + " |", "|---|---|" + "---|" * len(rules)]
    for g in FRESH_SUBSET:
        if g in q.index:
            out.append(f"| `{g}` | {budgets[g]:,} | " + " | ".join(f"{q.at[g, r]:.2f}" if r in q and not np.isnan(q.at[g, r]) else "" for r in rules) + " |")
    out.append("")
    compare(out, q, [WARMUP, chosen["stable"]], R, "The seven", (WARMUP,))
    ev = csv("t09-fresh-events.csv")
    if ev is not None:
        out += ["First restart iteration (t09-fresh-events.csv): " + "; ".join(
            f"`{g}` {int(x[x.kind.isin(['average', 'extrapolated'])].step.min()) if x.kind.isin(['average', 'extrapolated']).any() else 'none'}"
            for (g, r), x in ev.groupby(["game", "rule"]) if r == chosen["stable"]), ""]
    return q


# ------------------------------------------------------------------ P5, P6


def p5_tables(out):
    out += ["## P5: does stability after a restart predict the next restart?", ""]
    rows = []
    srcs = [("t09-sens-events.csv", [UNDO, UC, PACE]), ("e19-free-events.csv", [UCF])]
    for f, rules in srcs:
        e = csv(f)
        e = e[e.rule.isin(rules) & e.game.isin(SENSITIVE + ["duel:seed=53"])]
        for (run, game, rule), x in e.groupby(["run_id", "game", "rule"]):
            x = x.sort_values("step")
            steps, _, gaps = restarts_of(x)
            st = x.step.values
            it = x.iterate.values
            for i, s in enumerate(steps):
                if s > 50_000 - 1000:
                    continue
                nxt = steps[i + 1] if i + 1 < len(steps) else np.inf
                window = (st > s) & (st <= min(s + 50, nxt))
                worst = np.nanmax(it[window]) if window.any() else np.nan
                rows.append(dict(game=game, rule=rule, step=int(s), nc=gaps[i], worst50=worst, checks50=int(window.sum()),
                                 stable=bool(worst <= 10 * gaps[i]) if not np.isnan(worst) else np.nan,
                                 next_gap=nxt - s, soon=bool(nxt - s <= 1000), within50=bool(nxt - s <= 50)))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t09-p5.csv", index=False)
    out += ["Restarts (kinds average and extrapolated) on the seven sensitive games and `duel:seed=53` (50,000 iterations; UNDO, UC "
            "and the plain pace from t09-sens, UCF from E19). Stable: the iterate's NashConv at every check within 50 iterations "
            "(before any next restart) at most 10 times the restart's. Soon: the next restart within 1,000 iterations.", "",
            "| Rule | Restarts | Stable | Soon (base rate) | Accuracy | Balanced accuracy | Soon if stable | Soon if not | "
            "Restarts with the next after 50: n, accuracy |", "|---|---|---|---|---|---|---|---|---|"]
    three = d[d.rule.isin([UNDO, UC, PACE])]
    for rule, g in list(d.groupby("rule", sort=False)) + [("all", three)]:
        g = g.dropna(subset=["stable"]).astype({"stable": bool, "soon": bool, "within50": bool})
        acc = (g.stable == g.soon).mean()
        tpr = (g.stable & g.soon).sum() / max(g.soon.sum(), 1)
        tnr = (~g.stable & ~g.soon).sum() / max((~g.soon).sum(), 1)
        h = g[~g.within50]
        acc_h = (h.stable == h.soon).mean() if len(h) else np.nan
        out.append(f"| {name(rule) if rule != 'all' else 'UNDO, UC and plain pace pooled'} | {len(g)} | {g.stable.mean():.0%} | {g.soon.mean():.0%} | {acc:.0%} | "
                   f"{(tpr + tnr) / 2:.0%} | {g[g.stable].soon.mean():.0%} | {g[~g.stable].soon.mean():.0%} | {len(h)}, {acc_h:.0%} |")
    out.append("")
    out += ["UCF restarts at exactly the same iterations as UC on all eight games (the 0.001 floor never acts here), so it is left "
            "out of the pooled row and of what follows.", ""]
    d = d[d.rule != UCF]
    # the last restart of each run: stable or not
    d = d.dropna(subset=["stable"]).astype({"stable": bool, "soon": bool, "within50": bool})
    last = d.loc[d.groupby(["game", "rule"]).step.idxmax()]
    out += [f"The last restart before each run's final 1,000 iterations whose next comes later than 1,000 (or never): "
            f"{int((~last.soon & last.stable).sum())} of {int((~last.soon).sum())} were stable by this measure.", ""]
    per = d.groupby(["rule", "game"]).apply(lambda g: pd.Series(dict(n=len(g), acc=(g.stable == g.soon).mean(), soon=g.soon.mean())),
                                            include_groups=False)
    out += ["Per run (rule, game): restarts, accuracy, base rate", "", "| Rule | Game | Restarts | Accuracy | Soon |", "|---|---|---|---|---|"]
    for (rule, game), r in per.iterrows():
        out.append(f"| {name(rule)} | `{game}` | {int(r.n)} | {r.acc:.0%} | {r.soon:.0%} |")
    out.append("")
    return d


E19 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/e19")
T09 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t09")
# E19's windows under UNDO, inside a stretch without restarts, and whether the shrinking
# through that stretch revived the restarts (E18, E19) or stalled or slowed the run
WINDOWS = [("d51-3000", "duel:seed=51", "revives"), ("d51-6000", "duel:seed=51", "revives"), ("d51-12000", "duel:seed=51", "revives"),
           ("d51-16000", "duel:seed=51", "revives"), ("r9m-1000", "leduc:ranks=9+mistake:10:0.5", "revives"),
           ("r9m-4000", "leduc:ranks=9+mistake:10:0.5", "revives"), ("r9m-7000", "leduc:ranks=9+mistake:10:0.5", "revives"),
           ("bets-1500", "leduc:bets=2-2", "stalls"), ("bets-3000", "leduc:bets=2-2", "stalls"), ("bets-10000", "leduc:bets=2-2", "stalls"),
           ("d24-3000", "duel:seed=24", "slows"), ("d24-12000", "duel:seed=24", "slows"), ("d24-20000", "duel:seed=24", "slows")]
END = {"duel:seed=51": "end-d51", "leduc:bets=2-2": "end-bets", "duel:seed=24": "end-d24", "leduc:ranks=9+mistake:10:0.5": "end-r9m"}


def record(path):
    """A lab cycle record under UNDO: per pass and action sigma and the plan (own reach x sigma);
    per pass and infoset the pace's product"""
    a = pd.read_csv(path, usecols=["rule", "step", "infoset", "action", "sigma"])
    i = pd.read_csv(str(path).replace(".csv", ".infosets.csv"), usecols=["rule", "step", "infoset", "own_reach", "pace"])
    a, i = a[a.rule == UNDO].drop(columns="rule"), i[i.rule == UNDO].drop(columns="rule")
    a = a.merge(i[["step", "infoset", "own_reach"]], on=["step", "infoset"])
    a["played"] = a.own_reach * a.sigma > 1e-6
    return a, i


def p6():
    """P6: per window, the infosets the pace shrank, and whether their support or their motion
    had settled"""
    t3 = csv("t03-runs-actions.csv")
    t3 = t3[t3.rule == "pdcfr+"].groupby(["game", "infoset"]).last_flip_1e6.max()
    ends = {}
    for game, stem in END.items():
        path = T09 / f"{stem}.csv"
        if path.exists():
            a, _ = record(path)
            last = a[a.step == a.step.max()]
            ends[game] = last.set_index(["infoset", "action"]).played
    rows = []
    for stem, game, kind in WINDOWS:
        a, i = record(E19 / f"cycle-{stem}.csv")
        first, last = i.step.min(), i.step.max()
        pace = i.pivot_table(index="infoset", columns="step", values="pace")
        shrink = np.log10(pace[last] / pace[first])
        # support changes inside the window, per infoset
        bits = a.pivot_table(index=["infoset", "action"], columns="step", values="played").astype(bool)
        b = bits.values
        changed = pd.Series((b[:, 1:] != b[:, :-1]).any(axis=1), index=bits.index).groupby(level=0).any()
        # the support at the window's last pass against the run's final support
        final_diff = None
        if game in ends:
            now = bits[last]
            end = ends[game].reindex(now.index)
            final_diff = (now != end).groupby(level=0).any()
        # motion: one ratio per infoset, d_{t+1} = rho d_t over the window (sigma, every action)
        sig = a.pivot_table(index=["infoset", "action"], columns="step", values="sigma")
        d = sig.diff(axis=1).iloc[:, 1:]
        motion, resid = {}, {}
        for inf, block in d.groupby(level=0):
            x = block.values
            m = np.abs(x).sum(axis=0).mean()
            motion[inf] = m
            if m < 1e-12:
                resid[inf] = 0.0
                continue
            u, v = x[:, :-1].ravel(), x[:, 1:].ravel()
            rho = (u @ v) / max(u @ u, 1e-300)
            resid[inf] = ((v - rho * u) ** 2).sum() / max((v ** 2).sum(), 1e-300)
        for inf in pace.index:
            rows.append(dict(window=stem, game=game, kind=kind, infoset=inf, shrink=shrink.get(inf, 0.0),
                             shrunk=bool(shrink.get(inf, 0.0) < -1e-9), pace_end=pace.at[inf, last],
                             changed=bool(changed.get(inf, False)),
                             final_diff=bool(final_diff.get(inf, False)) if final_diff is not None else np.nan,
                             motion=motion.get(inf, 0.0), resid=resid.get(inf, 0.0),
                             t3_last_flip=t3.get((game, inf), np.nan), step=first))
        print(f"  {stem} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t09-p6.csv", index=False)
    out = ["## P6: which infosets the pace shrinks inside a stretch without restarts", "",
           "E19's cycle records under UNDO (13 windows of 50 or 100 passes, F:/claude-hdd-scratch/rust_mc_cfr-lab/e19). Shrunk: the "
           "pace's product fell inside the window. Support (realisation probability above 1e-6) changed inside the window; differs from "
           "the final support (UNDO's last pass at 50,000, t09 p6 records); moving: mean L1 change of sigma per pass above 1e-6; "
           "recurrence unsettled: a one-ratio linear recurrence of sigma's steps (d_t+1 = rho d_t) leaves more than 1% of their square; "
           "late under PDCFR+: one of its actions changed support status after the window's start in topic 03's run without restarts.", "",
           "| Window | Effect of the stretch | Infosets | Shrunk | Shrunk: support changed | Shrunk: not final support | Shrunk: moving | "
           "Shrunk: recurrence unsettled | Shrunk: late under PDCFR+ | Not shrunk: changed / not final / moving / unsettled |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    def share(x, col):
        x = x[col].dropna()
        return f"{x.mean():.0%}" if len(x) else ""
    for stem, g in d.groupby("window", sort=False):
        s, n = g[g.shrunk], g[~g.shrunk]
        mov = lambda x: (x.motion > 1e-6)  # noqa: E731
        late = (s.t3_last_flip > s.step).mean() if s.t3_last_flip.notna().any() else np.nan
        out.append(f"| {stem} | {g.kind.iloc[0]} | {len(g)} | {len(s)} | {share(s, 'changed')} | {share(s, 'final_diff')} | {mov(s).mean():.0%} | "
                   f"{(s.resid > 0.01).mean():.0%} | {'' if np.isnan(late) else f'{late:.0%}'} | {share(n, 'changed')} / {share(n, 'final_diff')} / "
                   f"{mov(n).mean():.0%} / {(n.resid > 0.01).mean():.0%} |")
    out += ["", "By effect (shrunk infosets pooled over the windows):", "",
            "| Effect | Shrunk infosets | Support changed | Not final support | Moving | Recurrence unsettled | Median shrink (log10) |", "|---|---|---|---|---|---|---|"]
    for kind, g in d[d.shrunk].groupby("kind", sort=False):
        out.append(f"| {kind} | {len(g)} | {share(g, 'changed')} | {share(g, 'final_diff')} | {(g.motion > 1e-6).mean():.0%} | {(g.resid > 0.01).mean():.0%} | "
                   f"{g.shrink.median():.2g} |")
    out.append("")
    (RESULTS / "t09-p6.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "screen":
        screen()
        return
    if part == "p6":
        p6()
        return
    chosen = chosen_rules()
    out = ["# Topic 09: restart cascades (tables)", "", "Written by analysis/t09_cascades.py; definitions in its docstring.", ""]
    p1_tables(out)
    p2_tables(out)
    modifier_tables(out, chosen)
    if csv("t09-fresh.csv") is not None:
        fresh_tables(out, chosen)
    if csv("t09-sens-events.csv") is not None:
        p5_tables(out)
    if (RESULTS / "t09-p6.md").exists():
        out += (RESULTS / "t09-p6.md").read_text().splitlines()
    (RESULTS / "t09-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for n in GZIPPED:
        raw = RESULTS / n
        if raw.exists():
            with open(raw, "rb") as f, gzip.open(f"{raw}.gz", "wb") as g:
                shutil.copyfileobj(f, g)
    print("wrote results/t09-tables.md")


if __name__ == "__main__":
    main()
