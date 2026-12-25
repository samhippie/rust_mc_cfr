"""Topic 53: writes results/t53-tables.md and the files beside it; called by `t53_tables.py tables`"""

import json
import math

import numpy as np
import pandas as pd

import t53_games as S
import t53_tables as T

RESULTS = S.RESULTS
NAMES = {"signal": "`signal`", "duel": "`duel`", "leduc": "changed Leduc"}
ROWS = [                                                                    # name, network's column, forecast's column, what it is
    ("decides", "net_1000", "table_1000", "**network and table at pass 1,000 (decides)**"),
    ("late", "net_late", "table_late", "the same, mean of the readings after pass 800"),
    ("at_300", "net_300", "table_300", "both at pass 300"),
    ("early_table", "net_1000", "table_300", "network at pass 1,000, table at pass 300"),
    ("no_folds", "net_no_folds", "table_no_folds", "both without folds where a call can't lose"),
    ("no_folds_plain", "net_no_folds", "table_1000", "network without those folds, table as it is"),
    ("over_uniform", "net_over_uniform", "table_over_uniform", "both over uniform play's error"),
    ("average", "net_average", "table_average", "averaged weights of both"),
    ("ucf", "net_1000", "ucf", "network, and UCF after 100 passes"),
    ("ucf_table", "table_1000", "ucf", "table, and UCF after 100 passes"),
    ("exact", "net_1000", "exact_1000", "network, and the exact update at pass 1,000"),
    ("lag", "net_lag_1000", "table_1000", "the network's lag, and the table's error"),
    ("lag_lag", "net_lag_1000", "table_lag_1000", "the network's lag and the table's lag"),
    ("lag_late", "net_lag_late", "table_late", "the network's lag and the table's error, after pass 800"),
    ("seeds", "net_seed1", "net_seed2", "the network's two seeds with each other"),
    ("seeds_table", "table_seed1", "table_seed2", "the table's two seeds with each other"),
]

TWINS = {"signal:seed=8988": "`signal:seed=3991` and `84636`", "signal:seed=1190": "`signal:seed=7022`"}      # found after the choice, before any result: the hash misses games whose hidden
# states are only numbered in another way. Same nodes, and plain CFR's last error after 5,000 passes the same to six digits. Of the tables with that error (topics 17, 35, 45, 51, 52)


def show(x):
    return "none" if not math.isfinite(x["r"]) else f"{x['r']:+.2f} ({x['low']:+.2f} to {x['high']:+.2f})"


def grid(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def geo(x):
    x = x[np.isfinite(x)]
    return f"{math.exp(x.mean()):.2g}" if len(x) else "none"


def build(d, three):
    """The lines of the page and the stored numbers"""
    n = {k: dict(all=T.number(d, a, b), **{f: T.number(d[d.family == f], a, b) for f in T.FAMILIES}) for k, a, b, _ in ROWS}
    x, families = n["decides"]["all"], {f: n["decides"][f] for f in T.FAMILIES}
    verdict, limited = T.line(x), T.limited(families)
    out = ["# Topic 53: are games that are hard for a table also hard for a small network?", "", "Written by `experiments/t53_tables.py`. Plan: `research_topics_6/53-hard-for-every-player.md` in claude-scratch. Errors are NashConv over the payoff range.", "",
           "## Part 2", "", f"**Verdict: {verdict}.** Partial rank correlation {show(x)} over {x['games']} games, tree size and family taken out; in brackets the 90% band."]
    out += [f"Lines: *shared* from {T.HIGH:+.2f} with the band above 0, *a network's own kind of hard* up to {T.LOW:+.2f}.", ""]
    out += grid(["Family alone", "Number", "By the same line"], [[NAMES[f], show(y), T.line(y)] for f, y in families.items()])
    out += [("Only `signal` holds by this line, so the advice is limited to `signal`." if limited else "It isn't a case of `signal` alone."), "", "### Beside it", "", "Partial rank correlations, made the same way. Without a line, except for UCF as a forecast: useful from +0.35.", ""]
    out += grid(["What", "All", *(NAMES[f] for f in T.FAMILIES)], [[t, *(show(n[k][c]) + ("" if n[k][c]["games"] == (60 if c == "all" else 20) else f", {n[k][c]['games']} games") for c in ("all", *T.FAMILIES))] for k, _, _, t in ROWS])
    raw = {k: float(d[a].corr(b, method="spearman")) for k, a, b in (("network and table", "net_1000", d.table_1000), ("network and nodes", "net_1000", d.nodes), ("table and nodes", "table_1000", d.nodes), ("network's lag and nodes", "net_lag_1000", d.nodes))}
    out += ["Plain rank correlations over the 60 games, nothing taken out: " + ", ".join(f"{k} {v:+.2f}" for k, v in raw.items()) + ".", "", "### How large the errors are", "", "Geometric means at pass 1,000. *Lag:* over the exact update's error in the same game, "
            f"without the games where that is under {T.FLOOR:g} of the range.", ""]
    rows = []
    for f in (*T.FAMILIES, "all"):
        y = d if f == "all" else d[d.family == f]
        rows.append([NAMES.get(f, "all"), len(y), geo(y.uniform), geo(y.ucf), geo(y.exact_1000), geo(y.table_1000), geo(y.net_1000), geo(y.net_average), geo(y.table_lag_1000), geo(y.net_lag_1000), int(y.net_lag_1000.isna().sum())])
    out += grid(["Family", "Games", "Uniform play", "UCF, 100 passes", "Exact update", "Table", "Network", "Network, averaged weights", "Table's lag", "Network's lag", "Without a lag"], rows)
    if (twin := d.game.isin(list(TWINS))).any():
        n["no_twins"] = dict(all=T.number(d[~twin], "net_1000", "table_1000"))
        out[-1:-1] = ["", "Two of the games are used ones with their hidden states numbered in another way, which the hash misses: " + ", ".join(f"`{g}` is {t}" for g, t in TWINS.items()) + f". Without them the deciding number is {show(n['no_twins']['all'])}."]
    # holes
    hole = lambda c: d[c] >= math.log(T.HOLE)                               # noqa: E731
    out += ["### Holes in these games", "", f"Error at least {T.HOLE} times that with exact play at rarely visited places, geometric mean of two seeds, pass 1,000. No line.", ""]
    rows = [[NAMES[f], *(f"{int((hole(c) & (d.family == f)).sum())} of {int((d.family == f).sum())}" for c in ("net_hole", "net_hole_average", "table_hole")), geo(d[d.family == f].net_hole)] for f in T.FAMILIES]
    out += grid(["Family", "Network", "Its averaged weights", "Table", "Network's hole factor, typical"], rows)
    y = d[hole("net_hole")].sort_values("net_hole", ascending=False)
    signs = lambda r: ["", ""] if not math.isfinite(r.factor) else [f"{int(r.wins)} places, {int(r.cap)} raise{'s' * (r.cap != 1)}", f"{r.factor:.3g}"]                # noqa: E731
    if len(y):
        out += grid(["Game", "Infosets", "Hole factor", "Averaged weights", "Table", "Network's error", "Always wins, raises", "Habit factor"], [[f"`{r.game}`", int(r.infosets), *(f"{math.exp(v):.2f}" for v in (r.net_hole, r.net_hole_average, r.table_hole)), f"{math.exp(r.net_1000):.4f}", *signs(r)] for r in y.itertuples()])
    p = d[d.factor.notna()]
    if len(p):
        rule, high, low, h = (p.wins > 0) & (p.cap >= 2), p.factor >= 3, p.factor < 1.5, hole("net_hole")[p.index]
        out += [f"Both signs on the {len(p)} poker games of part 2 (`signal` and Leduc; found beside, no test):", ""]
        out += grid(["Sign", "Yes", "No"], [["Plain rule", f"{int((h & rule).sum())} of {int(rule.sum())} have a hole", f"{int((h & ~rule).sum())} of {int((~rule).sum())}"], ["Habit factor", f"{int((h & high).sum())} of {int(high.sum())} (3 or more)", f"{int((h & low).sum())} of {int(low.sum())} (under 1.5)"],
                                             ["", f"{int((h & ~high & ~low).sum())} of {int((~high & ~low).sum())} (between)", ""]])
    stored = dict(verdict=verdict, limited=limited, numbers=n, plain=raw, holes={f: {c: int((hole(c) & (d.family == f)).sum()) for c in ("net_hole", "net_hole_average", "table_hole")} for f in T.FAMILIES})
    out += ["## Part 3", ""]
    if not len(three):
        out += [f"Fewer than {S.ENOUGH} games where the signs disagree, so part 3 ended before any network. The plain rule stands as *found by looking*.", ""]
        stored["part3"] = None
        return out, stored
    s = T.signs(three)
    out += [f"**Verdict: {s['verdict']}.** {s['games']} fresh games where the signs disagree, {s['holes']} with a hole. Right: the plain rule in {s['right']['plain rule']}, the habit factor in {s['right']['habit factor']}. The line is three quarters, {math.ceil(T.RIGHT * s['games'])} of {s['games']}.", ""]
    out += grid(["Game", "Infosets", "Always wins, raises", "Plain rule", "Habit factor", "Exact update's error", "Hole factor (seeds)", "Averaged weights", "Rare places", "Network's error", "Right"],
                [[f"`{r.game}`", int(r.infosets), f"{int(r.wins)} places, {int(r.cap)}", "yes" if r.rule else "no", f"{r.habit:.3g}, {'yes' if r.sign else 'no'}", f"{r.exact:.2g}", f"{math.exp(r.factor):.2f} ({r.seed1:.2f}, {r.seed2:.2f})", f"{math.exp(r.average):.2f}", int(r.rare), f"{math.exp(r.net):.4f}",
                  "plain rule" if (r.factor >= math.log(T.HOLE)) == bool(r.rule) else "habit factor"] for r in three.itertuples()])
    stored["part3"] = s
    return out, stored


def after(d, three):
    """Questions that came up on seeing the results. No line"""
    import re
    dummies = lambda q: [(q.family == f).to_numpy(float) for f in sorted(set(q.family))[1:]]                      # noqa: E731

    def also(q, a, b, extra=()):                                           # like T.number, with more columns taken out: least squares on ranks
        rest = np.column_stack([np.ones(len(q)), q.nodes.rank(), *dummies(q), *(q[c].rank() for c in extra)])
        e = [y - rest @ np.linalg.lstsq(rest, y, rcond=None)[0] for y in (q[a].rank().to_numpy(), q[b].rank().to_numpy())]
        return float(np.corrcoef(*e)[0, 1])

    def shown(q, a, b, extra=()):
        i = T.redrawn(q.family.to_numpy(), n=2000)
        many = [also(q.iloc[k].reset_index(drop=True), a, b, extra) for k in i]
        return show(dict(r=also(q, a, b, extra), low=float(np.nanquantile(many, 0.05)), high=float(np.nanquantile(many, 0.95))))

    e = d.assign(over_table=d.net_1000 - d.table_1000, base=[re.sub(r"\+noise:[\d.]+:\d+", "", g) if f == "leduc" else g for g, f in zip(d.game, d.family)])
    few = e.groupby(["family", "base"], as_index=False)[["net_1000", "table_1000", "nodes"]].mean()
    rows = [["network's seed 1 and table's seed 2 (other random games)", shown(e, "net_seed1", "table_seed2")], ["network's seed 2 and table's seed 1", shown(e, "net_seed2", "table_seed1")],
            ["network and table, the exact update's error taken out too", shown(e, "net_1000", "table_1000", ["exact_1000"])],
            [f"network and table, Leduc games that differ only by noise as one ({len(few)} games)", shown(few, "net_1000", "table_1000")],
            ["the network's error over the table's, and the table's error", shown(e, "over_table", "table_1000")]]
    out = ["## Added after seeing the results", "", "Partial rank correlations as above, 2,000 redrawings:", "", *grid(["What", "Number"], rows)]
    out += ["The network's error over the table's: " + ", ".join(f"{NAMES[f]} {geo(e[e.family == f].over_table)}" for f in T.FAMILIES) + f", all {geo(e.over_table)}; between {math.exp(e.over_table.min()):.2f} and {math.exp(e.over_table.max()):.3g}.", ""]
    if len(three):
        p = d[d.factor.notna()]
        a = pd.DataFrame(dict(rule=[*((p.wins > 0) & (p.cap >= 2)), *three.rule.astype(bool)], factor=[*p.factor, *three.habit], hole=[*(p.net_hole >= math.log(T.HOLE)), *(three.factor >= math.log(T.HOLE))]))
        c = lambda m: f"{int(a.hole[m].sum())} of {int(m.sum())}"            # noqa: E731
        out += [f"Both signs on all {len(a)} fresh poker games of parts 2 and 3 (part 3's were picked for disagreeing, so this is no rate for games by lot). In brackets the games they were found on.", ""]
        out += grid(["Sign", "Holes if yes", "Holes if no"], [["Plain rule", f"{c(a.rule)} (14 of 16)", f"{c(~a.rule)} (2 of 58)"], ["Habit factor", f"{c(a.factor >= 3)} (16 of 22)", f"{c(a.factor < 1.5)} (0 of 52)"]])
    return out


def near(d, three, stored):
    """What lies close to a line"""
    out, x = [], stored["numbers"]["decides"]["all"]
    for name, y in (("the deciding number", x), *((f"{NAMES[f]} alone", stored["numbers"]["decides"][f]) for f in T.FAMILIES), ("UCF as a forecast", stored["numbers"]["ucf"]["all"])):
        out += [f"{name}: {y['r']:+.3f}, line {v:+.2f}" for v in (T.HIGH, T.LOW) if abs(y["r"] - v) < 0.05]
        out += [f"{name}: the band's lower end is {y['low']:+.3f}"] if abs(y["low"]) < 0.05 else []
    if (s := stored["part3"]) and abs(max(s["right"].values()) - math.ceil(T.RIGHT * s["games"])) <= 1:
        out += [f"part 3: the better sign is right in {max(s['right'].values())} of {s['games']}, the line is {math.ceil(T.RIGHT * s['games'])}. Which sign is right depends here only on what it said, since "
                + ("no game has a hole" if not s["holes"] else f"{s['holes']} games have a hole")]
    for name, t, c in (("part 2", d, "net_hole"), ("part 3", three, "factor")):
        if len(t):
            out += [f"{name}, `{r.game}`: hole factor {math.exp(getattr(r, c)):.2f}, line {T.HOLE}" for r in t.itertuples() if 1.3 <= math.exp(getattr(r, c)) < 1.75]
    return out


def games():
    """How the games were chosen"""
    kind = lambda d: d.dropped.str.replace(r"^(not new|not built|can't be read).*", r"\1", regex=True).replace("", "counts")                                          # noqa: E731
    w, s = pd.read_csv(S.WALK, keep_default_na=False), pd.read_csv(S.SIGNS, keep_default_na=False)
    order = ["counts", "not new", "size", "settled", "no choice", "can't be read", "held back", "not built", "over the quota"]
    a, b = kind(w), kind(s)
    out = ["## The games", "", "Drawn, and why some were passed over (the first reason that applies, in the order of the columns).", ""]
    out += grid(["", "Drawn", *order], [[NAMES[f], int((w.family == f).sum()), *(int(((w.family == f) & (a == k)).sum()) for k in order)] for f in T.FAMILIES] + [["part 3's seeds", len(s), *(int((b == k).sum()) for k in order)]])
    x = pd.read_csv(S.SIGNS)
    x = x[x.factor.notna()]
    out += [f"Part 3's {len(x)} exact runs, plain rule against habit factor:", ""]
    out += grid(["Plain rule", "Under 1.5", "Between", "3 or more"], [["yes" if r else "no", *(int(((x.rule.astype(str) == str(r)) & (x.sign == k)).sum()) for k in ("no", "between", "yes"))] for r in (True, False)])
    return out


def write(d, three, runs, holes):
    out, stored = build(d, three)
    out += after(d, three) + games()
    close = near(d, three, stored)
    at = out.index("### Beside it")
    out[at:at] = ["### Near a line", "", *(f"- {x}" for x in close or ["Nothing."]), ""]
    stored["near"] = close
    e = d.copy()
    for c in e.columns:                                                     # stored as plain numbers, not as ln
        if c.startswith(("net_", "table_", "exact_")) and not c.endswith("rare") or c in ("uniform", "ucf"):
            e[c] = np.exp(e[c])
    e.to_csv(RESULTS / "t53-numbers.csv", index=False)
    if len(three):
        three.assign(factor=np.exp(three.factor), average=np.exp(three.average), net=np.exp(three.net)).rename(columns={"factor": "hole", "average": "hole_average", "sign": "habit_says"}).drop(columns=["says"]).to_csv(RESULTS / "t53-signs-holes.csv", index=False)
    holes[["game", "what", "who", "seed", "as_is", "exact", "rare", "rare_now"]].to_csv(RESULTS / "t53-holes.csv", index=False)
    runs.to_csv(RESULTS / "t53-readings.csv.gz", index=False)
    (RESULTS / "t53-verdicts.json").write_text(json.dumps(stored, indent=1), encoding="utf-8", newline="\n")
    (RESULTS / "t53-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"written: {RESULTS / 't53-tables.md'}")
