"""E18: the open questions after E17

    python analysis/e18.py      (writes results/e18-tables.md)

screen      The refunds and the pooled gain on R/sparse, on the 192 mixed games at 5,000
            iterations: half A picks, half B checks; and the gain and the pace without
            restarts, against PDCFR+.
sensitive   The seven stalled games E17 left: the three the undone pace loses by orders to
            the gain alone, the two it wins by orders, and two every rule stalls on; with UC
            and UNDO capped at 10 and at 3.
capped      The pace capped (`/pacecap:CAP`), on UNDO and PMU, on the 20 stalled games PMU or
            UNDO stall on (50,000).
sets        The refunds, PMU (the pooled gain with its lift, under the undone pace) and UC (UNDO
            with the pace capped at 100) on the 14 hard games (100,000) and E11's 69 stalled
            games (50,000).
fresh       PMU (stopped after 10 of them) and UC on the 18 fresh big games at their budgets.
big         The undone pace, PMU (stopped after 4) and UC on E11's six big games at E12's
            budgets.
loose       Caps from 10 to 1,000,000 on four sensitive games (50,000) and
            goofspiel:6:order=fixed (5,000).
hold        The pace held once restarts stop (`/pacehold:F`) on the sensitive games, duel:53,
            leduc:ranks=9+mistake:10:0.5 and goofspiel:6:order=fixed.
gap         Where restarts stop and come back under gainp, UNDO and the hold on three of the
            sensitive games, and under UNDO, UC and the looser caps on
            leduc:ranks=9+mistake:10:0.5 and goofspiel:6:order=fixed; and on how many of the 69
            stalled games UC's run is UNDO's to the last digit (its cap never binds).
Ratios are geometric means of NashConv (log10 of the better of the average or restart point
and the last iterate, floored at -15), below 1 in the rule's favour. A run counts at 5,000
iterations if its last point is at most 5 past it.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e15_analysis", HERE / "e15.py")
e15a = importlib.util.module_from_spec(spec)
sys.modules["e15_analysis"] = e15a
spec.loader.exec_module(e15a)

RESULTS = e15a.RESULTS
T = e15a.T
GP = f"pdcfr+/gainp:10:0.6{T}"
PACE = f"pdcfr+/gainp:10:0.6/pace:0.1{T}"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
REFUNDS = [f"pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund:undo{T}", f"pdcfr+/gainp:10:0.6/pace:0.1:1:refund:undo{T}",
           f"pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund{T}"]
POOLED = [f"pdcfr+/gainp:10:0.6:pooled{T}", f"pdcfr+/gainp:10:0.6:mass:pooled{T}",
          f"pdcfr+/gainp:10:0.6:pooled/pace:0.1:undo{T}", f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo{T}"]
PMU = POOLED[3]
CAPS = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}", f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo/pacecap:100{T}",
        f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo/pacecap:10{T}"]
UC = CAPS[0]
TIGHTER = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:{cap}{T}" for cap in (10, 3)]
CAP30 = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:30{T}"
LOOSE = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:{c}{T}" for c in (1000, 10000, 1000000)]
HOLDS = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacehold:{f}{T}" for f in (1, 0.25)]
CAPPED = ["duel:seed=10", "duel:seed=24", "duel:seed=35", "duel:seed=55", "duel:seed=56", "duel:seed=64", "duel:seed=68",
          "duel:seed=9", "duel:seed=27", "duel:seed=65", "duel:seed=932+reveal:0.7", "goofspiel:4:order=random:info=winners:payoff=points",
          "signal:seed=280+mistake:30:0.5:335+noise:0.03:555", "signal:seed=554+mistake:30:1:257", "liars-dice:sides=5:dice=1-1:wild=1",
          "leduc:bets=2-2", "signal:seed=9", "duel:seed=53", "leduc+noise:0.1:953+skew:2:122", "signal:seed=34"]
NO_RESTARTS = ["pdcfr+", "pdcfr+/gainp:10:0.6", "pdcfr+/gainp:10:0.6/pace:0.1", "pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund"]
e15a.NAMES.update({
    GP: "gainp", PACE: "pace", UNDO: "pace undone (UNDO)",
    REFUNDS[0]: "UNDO + refund at 0.4", REFUNDS[1]: "UNDO + refund at 1", REFUNDS[2]: "pace + refund at 0.4",
    POOLED[0]: "gainp pooled", POOLED[1]: "gainp pooled + mass", POOLED[2]: "UNDO, gain pooled", POOLED[3]: "PMU (UNDO, gain pooled + mass)",
    NO_RESTARTS[0]: "PDCFR+ (no restarts)", NO_RESTARTS[1]: "PDCFR+ + gainp", NO_RESTARTS[2]: "PDCFR+ + gainp + pace",
    NO_RESTARTS[3]: "PDCFR+ + gainp + pace + refund",
    CAPS[0]: "UC (UNDO, pace capped at 100)", CAPS[1]: "PMU, pace capped at 100", CAPS[2]: "PMU, pace capped at 10",
    TIGHTER[0]: "UNDO, pace capped at 10", TIGHTER[1]: "UNDO, pace capped at 3", CAP30: "UNDO, pace capped at 30",
    LOOSE[0]: "UNDO, capped at 1,000", LOOSE[1]: "UNDO, capped at 10,000", LOOSE[2]: "UNDO, capped at 1,000,000",
    HOLDS[0]: "UNDO, held (F 1)", HOLDS[1]: "UNDO, held (F 0.25)",
})
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
PACKED = ["e18-mixed.csv", "e18-pooled.csv", "e18-sens.csv", "e18-sens-events.csv", "e18-hard.csv", "e18-long.csv",
          "e18-big.csv", "e18-big-events.csv", "e18-pmu-hard.csv", "e18-pmu-long.csv", "e18-fresh.csv", "e18-fresh-events.csv",
          "e18-pmu-big.csv", "e18-pmu-big-events.csv", "e18-cap.csv", "e18-cap-events.csv", "e18-uc-mixed.csv", "e18-uc-hard.csv",
          "e18-uc-long.csv", "e18-capsens.csv", "e18-caps-mixed.csv", "e18-caps-hard.csv", "e18-caps-long.csv", "e18-capbig.csv", "e18-capbig-events.csv",
          "e18-capbig-small.csv", "e18-hold.csv", "e18-hold-big.csv", "e18-hold-big-events.csv", "e18-uc-fresh.csv", "e18-uc-fresh-events.csv", "e18-uc-big.csv", "e18-uc-big-events.csv",
          "e18-gap.csv", "e18-gap-events.csv"]


def csv(name):
    raw = RESULTS / name
    for path in (raw, Path(f"{raw}.gz")):
        if path.exists():
            return pd.read_csv(path)
    return None


def at_5000(names, rules):
    """game x rule over the 192 mixed games: the score at 5,000 iterations (runs ending up
    to 5 past it count), with PDCFR+ from E9 and R/sparse from E11"""
    ref = pd.concat([csv("e9-full.csv"), csv("e11-guards.csv")])
    d = pd.concat([ref[ref.rule.isin(rules)]] + [csv(n) for n in names if csv(n) is not None], ignore_index=True)
    d = d[(d.steps >= 5000) & (d.steps <= 5005)]
    d["s"] = np.log10(np.minimum(d.nash_conv, d.nash_conv_last).clip(lower=10.0 ** e15a.FLOOR))
    q = d.pivot_table(index="game", columns="rule", values="s")
    games = sorted(set(csv("e15-mixed.csv").game))
    return e15a.e10.halves(games), q.reindex(index=games, columns=[r for r in rules if r in q.columns])


def screen(out):
    out += ["## Refunds and the pooled gain on the 192 mixed games", ""]
    rules = [e15a.CHOSEN, e15a.GAIN, GP, PACE, UNDO] + REFUNDS + POOLED + [TIGHTER[0], CAP30, UC]
    against = (e15a.GAIN, GP, UNDO)
    (a, b), q = at_5000(["e16-mixed.csv", "e17-mixed.csv", "e18-mixed.csv", "e18-pooled.csv", "e18-uc-mixed.csv", "e18-caps-mixed.csv"]
                        + ["e15-mixed.csv"], rules)
    e15a.table(out, q.loc[list(a)], "**At 5,000 iterations, half A** (the screen)", against)
    e15a.table(out, q.loc[list(b)], "**Half B**", against)
    out += ["## Without restarts", ""]
    (a, b), q = at_5000(["e18-mixed.csv"], NO_RESTARTS)
    against = (NO_RESTARTS[0], NO_RESTARTS[1])
    e15a.table(out, q.loc[list(a)], "**At 5,000 iterations, half A**", against)
    e15a.table(out, q.loc[list(b)], "**Half B**", against)
    e15a.table(out, q, "**All 192**", against)


def sensitive(out):
    out += ["## The seven sensitive games at 50,000 iterations", ""]
    rules = [GP, PACE, UNDO] + REFUNDS + POOLED + [UC] + TIGHTER
    d = e15a.scored(["e16-long.csv", "e17-long.csv", "e18-sens.csv", "e18-uc-long.csv", "e18-capsens.csv"])
    q = e15a.at_budget(d, {g: 50_000 for g in SENSITIVE}, rules)
    e15a.per_game(out, q, {g: 50_000 for g in SENSITIVE})


def capped(out):
    out += ["## The capped pace on 20 stalled games at 50,000 iterations", ""]
    rules = [GP, UNDO, CAPS[0], PMU, CAPS[1], CAPS[2]]
    d = e15a.scored(["e16-long.csv", "e17-long.csv", "e18-pmu-long.csv", "e18-cap.csv"])
    budgets = {g: 50_000 for g in CAPPED}
    q = e15a.at_budget(d, budgets, rules)
    e15a.table(out, q, "**The 20 games**", (GP, UNDO, PMU))
    e15a.per_game(out, q, budgets)


def sets(out):
    out += ["## The refunds, PMU and UC on the hard and stalled games", ""]
    rules = [e15a.GAIN, GP, PACE, UNDO] + REFUNDS + [PMU, TIGHTER[0], CAP30, UC]
    against = (e15a.GAIN, GP, UNDO)
    hard = e15a.scored(["e15-hard.csv", "e16-hard.csv", "e17-hard.csv", "e18-hard.csv", "e18-pmu-hard.csv", "e18-uc-hard.csv", "e18-caps-hard.csv"])
    e15a.table(out, e15a.at_budget(hard, {g: 100_000 for g in dict.fromkeys(e15a.e12a.e12.HARD)}, rules),
               "**The 14 hard games at 100,000 iterations**", against)
    long = e15a.scored(["e15-long.csv", "e16-long.csv", "e17-long.csv", "e18-long.csv", "e18-pmu-long.csv", "e18-uc-long.csv", "e18-caps-long.csv"])
    e15a.table(out, e15a.at_budget(long, {g: 50_000 for g in sorted(set(e15a.read("e13-long.csv").game))}, rules),
               "**E11's 69 stalled games at 50,000 iterations**", against)


def fresh(out):
    out += ["## PMU and UC on the 18 fresh big games", ""]
    rules = [e15a.CHOSEN, e15a.QUARTER, e15a.SWITCH, e15a.GAIN, GP, PACE, UNDO, PMU, UC]
    d = e15a.scored(["e14-fresh.csv", "e15-fresh2.csv", "e15-gainfresh.csv", "e16-fresh.csv", "e17-fresh.csv", "e17-fresh-undo.csv",
                     "e18-fresh.csv", "e18-uc-fresh.csv"])
    q = pd.concat([e15a.at_budget(d, e15a.e14a.FRESH, rules), e15a.at_budget(d, e15a.FRESH2, rules)])
    e15a.table(out, q, "**At their budgets**", (e15a.GAIN, GP, UNDO))
    e15a.per_game(out, q, {**e15a.e14a.FRESH, **e15a.FRESH2})


def big(out):
    out += ["## The six big games", ""]
    rules = [e15a.CHOSEN, e15a.QUARTER, e15a.SWITCH, e15a.GAIN, UNDO, PMU, UC]
    d = e15a.scored(["e12-big.csv", "e12-bigscale.csv", "e13-big.csv", "e15-big.csv", "e18-big.csv", "e18-pmu-big.csv", "e18-uc-big.csv"])
    budgets = e15a.e14a_big_budgets()
    q = e15a.at_budget(d, budgets, rules)
    e15a.table(out, q, "**At their budgets**", (e15a.CHOSEN, e15a.GAIN, UNDO))
    e15a.per_game(out, q, budgets)


def loose(out):
    out += ["## Looser caps", ""]
    rules = [GP, UNDO, TIGHTER[1], TIGHTER[0], CAP30, UC] + LOOSE
    d = e15a.scored(["e16-long.csv", "e17-long.csv", "e18-uc-long.csv", "e18-caps-long.csv", "e18-capsens.csv", "e18-capbig-small.csv"])
    games = {g: 50_000 for g in ["leduc:bets=2-2", "duel:seed=24", "duel:seed=27", "signal:seed=554+mistake:30:1:257"]}
    q = e15a.at_budget(d, games, rules)
    b = e15a.scored(["e18-big.csv", "e18-uc-big.csv", "e18-capbig.csv"])
    q = pd.concat([q, e15a.at_budget(b, {"goofspiel:6:order=fixed": 5000}, rules)])
    e15a.per_game(out, q, {**games, "goofspiel:6:order=fixed": 5000})


def hold(out):
    out += ["## The pace held once restarts stop", ""]
    rules = [GP, UNDO, UC] + HOLDS
    small = {g: 50_000 for g in SENSITIVE + ["duel:seed=53"]}
    d = e15a.scored(["e16-long.csv", "e17-long.csv", "e18-uc-long.csv", "e18-hold.csv"])
    q = e15a.at_budget(d, small, rules)
    b = e15a.scored(["e16-fresh.csv", "e17-fresh.csv", "e17-fresh-undo.csv", "e18-uc-fresh.csv", "e18-big.csv", "e18-uc-big.csv", "e18-hold-big.csv"])
    big = {"leduc:ranks=9+mistake:10:0.5": 50_000, "goofspiel:6:order=fixed": 5000}
    q = pd.concat([q, e15a.at_budget(b, big, rules)])
    e15a.per_game(out, q, {**small, **big})


def gap(out):
    out += ["## Where restarts stop and come back", "",
            "Every restart (to the average or the extrapolated point), and the longest stretch without one, ending at the restart that closed it.", "",
            "| Game | Rule | Budget | log10 NashConv at the end | Restarts | Last restart | Longest gap | Restarts at |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for runs, events in [("e18-gap.csv", "e18-gap-events.csv"), ("e17-fresh-undo.csv", "e17-fresh-undo-events.csv"), ("e18-uc-fresh.csv", "e18-uc-fresh-events.csv"),
                         ("e18-big.csv", "e18-big-events.csv"), ("e18-uc-big.csv", "e18-uc-big-events.csv"), ("e18-capbig.csv", "e18-capbig-events.csv")]:
        r, e = csv(runs), csv(events)
        if r is None or e is None:
            continue
        keep = ["duel:seed=51", "duel:seed=24", "leduc:bets=2-2", "leduc:ranks=9+mistake:10:0.5", "goofspiel:6:order=fixed"]
        r = r[r.game.isin(keep) & r.rule.isin([GP, UNDO, UC] + HOLDS + LOOSE)]
        for (game, rule), x in r.groupby(["game", "rule"]):
            last = x.sort_values("steps").iloc[-1]
            score = np.log10(max(min(last.nash_conv, last.nash_conv_last), 1e-15))
            steps = e[(e.game == game) & (e.rule == rule) & e.kind.isin(["average", "extrapolated"])].step.tolist()
            gaps = np.diff([0] + steps) if steps else np.array([0])
            at = ", ".join(f"{s:,}" for s in steps)
            rows.append((keep.index(game), game, e15a.NAMES.get(rule, rule), int(last.steps), score, len(steps), steps[-1] if steps else 0,
                         f"{gaps.max():,} (to {steps[int(np.argmax(gaps))]:,})" if steps else "", at))
    for _, game, name, budget, score, count, final, longest, at in sorted(rows, key=lambda row: row[:3]):
        out.append(f"| `{game}` | {name} | {budget:,} | {score:.2f} | {count} | {final:,} | {longest} | {at} |")
    u, c = csv("e17-long.csv"), pd.concat([x for x in (csv("e18-uc-long.csv"), csv("e18-cap.csv")) if x is not None])
    u, c = u[u.rule == UNDO], c[c.rule == UC].drop_duplicates(["game", "steps"])
    j = u.merge(c, on=["game", "steps"], suffixes=("_u", "_c"))
    same = j.groupby("game").apply(lambda x: bool(((x.nash_conv_u == x.nash_conv_c) & (x.nash_conv_last_u == x.nash_conv_last_c)).all()), include_groups=False)
    out += ["", f"On {int(same.sum())} of the {len(same)} stalled games UC's run is UNDO's to the last digit at every point, so its cap never binds; "
            f"among them {', '.join(f'`{g}`' for g in sorted(same[same].index) if g in SENSITIVE + ['duel:seed=53'])}.", ""]


def main():
    out = ["# E18 tables", "", "Written by `analysis/e18.py`. " + " ".join(__doc__.split("\n\n", 2)[2].split()), ""]
    for part, needs in [(screen, "e18-mixed.csv"), (sensitive, "e18-sens.csv"), (capped, "e18-cap.csv"), (sets, "e18-long.csv"), (fresh, "e18-fresh.csv"),
                        (big, "e18-big.csv"), (loose, "e18-capbig.csv"), (hold, "e18-hold.csv"), (gap, "e18-gap.csv")]:
        if csv(needs) is not None:
            part(out)
    (RESULTS / "e18-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            # gzip stores a time, so rewriting unchanged data would change the file
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("\n".join(out))


if __name__ == "__main__":
    main()
