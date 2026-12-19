"""E19 analysis: where the pace's late shrinking helps and where it harms

    python analysis/e19.py

Reads results/e19-*.csv (or .csv.gz) and the E16-E18 runs it compares against, writes
results/e19-tables.md and gzips the raw result files. With the cycle records in
results/e19-cycles/ (experiments/e19.py records), it first boils their pace products down to
results/e19-shrinks.csv (each shrink the pace made inside the windows, with the run of
passes in a row it belongs to), results/e19-shrunk.csv (each infoset UNDO has shrunk since
its last restart, as the window shows it) and results/e19-focus.csv (infoset 254 of
leduc:bets=2-2 at 10,000 under gainp, UNDO and the waits of 10 and 30, and duel:seed=24's
four infosets at 10,000 under the wait of 30).

shrinks  how the pace shrinks inside the long stretches without restarts, and the
         infosets it has shrunk: how long their g stays below LO, how far their fit of k
         swings, and how many passes their sums remember; and the infosets the write-up
         follows (bets=2-2's 254, duel:24's four)
probe    UNDO with /pacewait:N and UC with its cap lifted where g is below FREE
         (/pacecap:100:FREE) on the sensitive games, duel:seed=53,
         leduc:ranks=9+mistake:10:0.5 and goofspiel:6:order=fixed
screen   the waits and the free caps on the 192 mixed games at 5,000 iterations, half A
         and half B
sets     the waits of 10 and 30 passes and the free caps on the 14 hard games (100,000)
         and E11's 69 stalled games (50,000)
fresh    the free cap at 0.001 on the 18 fresh big games at their budgets
big      the same on E11's six big games at E12's budgets
gaps     where restarts stop and come back under each rule
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e18_analysis", HERE / "e18.py")
e18a = importlib.util.module_from_spec(spec)
sys.modules["e18_analysis"] = e18a
spec.loader.exec_module(e18a)
e15a = e18a.e15a

RESULTS = e15a.RESULTS
T = e15a.T
GP, UNDO, UC, HOLD = e18a.GP, e18a.UNDO, e18a.UC, e18a.HOLDS[0]
WAITS = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:{n}{T}" for n in (3, 10, 30)]
WAIT100 = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:100{T}"
FREES = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:{f}{T}" for f in ("0.001", "0.01")]
e15a.NAMES.update({w: f"UNDO, waiting {n} passes" for w, n in zip(WAITS + [WAIT100], (3, 10, 30, 100))})
e15a.NAMES.update({f: f"UC, free below {x}" for f, x in zip(FREES, ("0.001", "0.01"))})
SENSITIVE = e18a.SENSITIVE
BIG = {"leduc:ranks=9+mistake:10:0.5": 50_000, "goofspiel:6:order=fixed": 5000}
LO = 0.1
RECORDS = ["bets-1500", "bets-3000", "bets-10000", "d24-3000", "d24-12000", "d24-20000", "d51-3000", "d51-6000", "d51-12000",
           "d51-16000", "r9m-1000", "r9m-4000", "r9m-7000"]
PACKED = ["e19-focus.csv", "e19-wait.csv", "e19-wait-events.csv", "e19-wait-big.csv", "e19-wait-big-events.csv", "e19-shrinks.csv", "e19-shrunk.csv",
          "e19-mixed.csv", "e19-hard.csv", "e19-long.csv", "e19-free.csv", "e19-free-events.csv", "e19-free-hard.csv", "e19-free-big.csv",
          "e19-free-big-events.csv", "e19-free-goof.csv", "e19-free-goof-events.csv", "e19-free-mixed.csv", "e19-free-long.csv",
          "e19-free-fresh.csv", "e19-free-fresh-events.csv", "e19-free-bigsix.csv", "e19-free-bigsix-events.csv"]
csv = e18a.csv


def streak(flags, keys):
    """per row, the run of True in a row up to it within its key (0 where False)"""
    run = (~flags).groupby(keys).cumsum()
    return flags.groupby([keys, run]).cumsum()


def boil():
    """From the cycle records, results/e19-shrinks.csv: per record and shrink (an UNDO
    infoset whose product fell from one pass to the next), the factor and the length of the
    run of shrinking passes in a row it belongs to; and results/e19-shrunk.csv: per record
    and infoset with a product below 1 at the window's end, its product, the share of the
    window's passes with g below LO, the longest streak of them, its median g, how far its
    k swings (log10 of the largest over the smallest), its median memory (the sum of
    positive regrets over one pass's regret, |instant|), and its mean movement (the change
    in sigma, summed over actions, per pass). A record's g is read after the pass's shrink,
    which leaves a shrink by g/LO at LO exactly, so a pass counts as below LO if it shrank
    or its g is below LO. Runs and streaks cut by the window count as far as it shows them."""
    shrinks, shrunk = [], []
    for name in RECORDS:
        path = RESULTS / "e19-cycles" / f"cycle-{name}"
        if not Path(f"{path}.infosets.csv").exists():
            return
        d = pd.read_csv(f"{path}.infosets.csv", usecols=["game", "rule", "step", "infoset", "k", "pace"])
        d = d[d.rule == UNDO].sort_values(["infoset", "step"]).reset_index(drop=True)
        d["factor"] = d.pace / d.groupby("infoset").pace.shift()
        d["shrink"] = d.factor < 1 - 1e-12
        # runs: a new one starts at each shrink that does not follow one
        d["run"] = (d.shrink & ~d.groupby("infoset").shrink.shift(fill_value=False)).cumsum()
        s = d[d.shrink].copy()
        s["length"] = s.groupby("run").step.transform("size")
        s["record"] = name
        shrinks.append(s[["record", "game", "infoset", "step", "factor", "length"]])
        a = pd.read_csv(f"{path}.csv", usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
        a = a[a.rule == UNDO]
        a = a[a.infoset.isin(d[(d.step == d.step.max()) & (d.pace < 1)].infoset)].sort_values(["infoset", "action", "step"])
        a["pos"], a["size"], a["move"] = a.regret.clip(lower=0), a.instant.abs(), a.groupby(["infoset", "action"]).sigma.diff().abs()
        per = a.groupby(["infoset", "step"])[["pos", "size", "move"]].sum(min_count=1).reset_index()
        x = d.merge(per, on=["infoset", "step"])
        x["g"] = x.k / x.pos
        x["low"] = ((x.g > 0) & (x.g < LO * (1 - 1e-9))) | x.shrink
        x["streak"] = streak(x.low, x.infoset)
        x["memory"] = x.pos / x["size"]
        positive = x.k.where(x.k > 0)
        x["k_pos"] = positive
        y = x.groupby("infoset").agg(game=("game", "first"), product=("pace", "last"), low=("low", "mean"), longest=("streak", "max"),
                                     g=("g", "median"), k_max=("k_pos", "max"), k_min=("k_pos", "min"), memory=("memory", "median"),
                                     move=("move", "mean")).reset_index()
        y["k_swing"] = np.log10(y.k_max / y.k_min)
        y["record"] = name
        shrunk.append(y.drop(columns=["k_max", "k_min"]))
    pd.concat(shrinks).to_csv(RESULTS / "e19-shrinks.csv", index=False)
    pd.concat(shrunk).to_csv(RESULTS / "e19-shrunk.csv", index=False)


def period(v):
    """the lag of the autocorrelation's highest peak after its first fall below 0, up to
    half the series (None for one that moves less than 1e-9)"""
    if np.ptp(v) < 1e-9:
        return None
    v = v - v.mean()
    ac = np.correlate(v, v, "full")[len(v) - 1:] / (v @ v)
    zero = int(np.argmax(ac < 0))
    return int(zero + np.argmax(ac[zero:len(v) // 2 + 1])) if zero else None


def focus():
    """results/e19-focus.csv from the cycle records: per record, rule and followed infoset,
    sigma of its first action (least, most, autocorrelation period), k (least, most), g
    (median, least, most), the prediction scale (median), the sum of positive regrets and
    the memory (medians), the movement a pass and the pace product at the window's end"""
    rows = []
    for name, infosets in [("bets-10000", [254]), ("bets-wait-10000", [254]), ("d24-wait-10000", [0, 1, 2, 3])]:
        path = RESULTS / "e19-cycles" / f"cycle-{name}"
        if not Path(f"{path}.infosets.csv").exists():
            return
        a = pd.read_csv(f"{path}.csv")
        i = pd.read_csv(f"{path}.infosets.csv")
        for (rule, infoset), x in a[a.infoset.isin(infosets)].groupby(["rule", "infoset"]):
            y = i[(i.rule == rule) & (i.infoset == infoset)].set_index("step")
            S = x.assign(p=x.regret.clip(lower=0)).groupby("step").p.sum()
            size = x.assign(m=x.instant.abs()).groupby("step").m.sum()
            first = x[x.action == x.action.min()].set_index("step").sigma
            moves = x.sort_values(["action", "step"]).groupby("action").sigma.diff().abs().groupby(x.step).sum()
            g = y.k / S
            rows.append(dict(record=name, rule=rule, infoset=infoset, sigma_min=first.min(), sigma_max=first.max(), period=period(first.values),
                             k_min=y.k.min(), k_max=y.k.max(), g=g.median(), g_min=g.min(), g_max=g.max(), scale=y.scale.median(), S=S.median(),
                             memory=(S / size).median(), move=moves.iloc[1:].mean(), product=y.pace.iloc[-1]))
    pd.DataFrame(rows).to_csv(RESULTS / "e19-focus.csv", index=False)


def shrinks(out):
    s = csv("e19-shrinks.csv")
    out += ["## How the pace shrinks inside the stretches without restarts", "",
            "UNDO's shrinks inside each cycle window (`lab cycle`, gainp and UNDO run to the window's start and recorded for it), "
            "split by the run of passes in a row the infoset shrank in. Orders: the sum of log10 of the factors.", "",
            "| Record | Game | Window | Infosets shrunk | Shrinks | Alone | In runs of 2-9 | In runs of 10+ | Orders alone | Orders in runs of 2-9 | Orders in runs of 10+ |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in RECORDS:
        x = s[s.record == name]
        log = -np.log10(x.factor)
        alone, mid, long = x.length == 1, (x.length >= 2) & (x.length <= 9), x.length >= 10
        window = {"r9m": 50}.get(name.split("-")[0], 100)
        start = int(name.split("-")[1])
        game = x.game.iloc[0] if len(x) else {"bets": "leduc:bets=2-2", "d24": "duel:seed=24", "d51": "duel:seed=51"}.get(name.split("-")[0], "")
        out.append(f"| {name} | `{game}` | {start + 1:,}-{start + window:,} | {x.infoset.nunique()} | {len(x)} | {alone.sum()} | {mid.sum()} | {long.sum()} | "
                   f"{log[alone].sum():.2f} | {log[mid].sum():.2f} | {log[long].sum():.2f} |")
    u = csv("e19-shrunk.csv")
    out += ["", "The infosets UNDO has shrunk since its last restart, at each window's end: those that shrank inside the window and those that did not "
            "(medians over the infosets of each group). Low: the share of the window's passes with g below LO (0.1); streak: the longest run of them; "
            "k swing: log10 of the largest k over the smallest; memory: the sum of positive regrets over one pass's regret; "
            "moving: infosets whose sigma changes by more than 1e-9 a pass.", "",
            "| Record | Shrank in the window | Infosets | Moving | Orders shrunk | Low | Longest streak | g | k swing | Memory | Movement a pass |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in RECORDS:
        x, sh = u[u.record == name], s[s.record == name]
        orders = (-np.log10(sh.factor)).groupby(sh.infoset).sum()
        active = x.infoset.isin(orders.index)
        for label, part in [("yes", x[active]), ("no", x[~active])]:
            if not len(part):
                continue
            out.append(f"| {name} | {label} | {len(part)} | {(part.move > 1e-9).sum()} | {orders.reindex(part.infoset).fillna(0).sum():.2f} | "
                       f"{part.low.median():.2f} | {part.longest.median():.0f} | {part.g.median():.2g} | {part.k_swing.median():.2f} | "
                       f"{part.memory.median():.3g} | {part.move.median():.2g} |")
    out.append("")
    f = csv("e19-focus.csv")
    if f is not None:
        out += ["The infosets followed in the write-up, over each window: sigma of the first action (least, most, autocorrelation period), "
                "k's range, g's median and range, the prediction scale's median, the sum S of positive regrets and the memory (medians), "
                "the movement a pass and the pace product at the window's end.", "",
                "| Record | Rule | Infoset | Sigma | Period | k | g | Scale | S | Memory | Movement | Product |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in f.itertuples():
            out.append(f"| {r.record} | {e15a.NAMES.get(r.rule, r.rule)} | {r.infoset} | {r.sigma_min:.4f} to {r.sigma_max:.4f} | {'' if pd.isna(r.period) else int(r.period)} | "
                       f"{r.k_min:.3g} to {r.k_max:.3g} | {r.g:.3g} ({r.g_min:.3g} to {r.g_max:.3g}) | {r.scale:.2g} | {r.S:.3g} | {r.memory:.3g} | {r.move:.2g} | "
                       f"{'' if pd.isna(r.product) else f'{r.product:.3g}'} |")
        out.append("")


def probe(out):
    out += ["## The waits and the free caps on the sensitive games, duel:53 and two big games", ""]
    rules = [GP, UNDO, UC, HOLD] + WAITS + FREES
    small = {g: 50_000 for g in SENSITIVE + ["duel:seed=53"]}
    d = e15a.scored(["e16-long.csv", "e17-long.csv", "e18-uc-long.csv", "e18-hold.csv", "e19-wait.csv", "e19-free.csv"])
    q = e15a.at_budget(d, small, rules)
    b = e15a.scored(["e16-fresh.csv", "e17-fresh.csv", "e17-fresh-undo.csv", "e18-uc-fresh.csv", "e18-big.csv", "e18-uc-big.csv",
                     "e18-hold-big.csv", "e19-wait-big.csv", "e19-free-big.csv", "e19-free-goof.csv"])
    q = pd.concat([q, e15a.at_budget(b, BIG, rules)])
    e15a.per_game(out, q, {**small, **BIG})


def sets(out):
    out += ["## The waits and the free caps on the hard and stalled games", ""]
    rules = [GP, UNDO, UC] + WAITS[1:] + FREES
    against = (GP, UNDO, UC)
    hard = e15a.scored(["e15-hard.csv", "e16-hard.csv", "e17-hard.csv", "e18-uc-hard.csv", "e19-hard.csv", "e19-free-hard.csv"])
    budgets = {g: 100_000 for g in dict.fromkeys(e15a.e12a.e12.HARD)}
    q = e15a.at_budget(hard, budgets, rules)
    e15a.table(out, q, "**The 14 hard games at 100,000 iterations**", against)
    e15a.per_game(out, q, budgets)
    if csv("e19-long.csv") is not None:
        long = e15a.scored(["e15-long.csv", "e16-long.csv", "e17-long.csv", "e18-uc-long.csv", "e19-long.csv", "e19-free-long.csv"])
        e15a.table(out, e15a.at_budget(long, {g: 50_000 for g in sorted(set(e15a.read("e13-long.csv").game))}, rules),
                   "**E11's 69 stalled games at 50,000 iterations**", against)


def screen(out):
    out += ["## The waits and the free caps on the 192 mixed games", ""]
    rules = [e15a.GAIN, GP, UNDO, UC] + WAITS + [WAIT100] + FREES
    against = (GP, UNDO, UC)
    (a, b), q = e18a.at_5000(["e16-mixed.csv", "e17-mixed.csv", "e18-uc-mixed.csv", "e19-mixed.csv", "e19-free-mixed.csv", "e15-mixed.csv"], rules)
    e15a.table(out, q.loc[list(a)], "**At 5,000 iterations, half A** (the screen)", against)
    e15a.table(out, q.loc[list(b)], "**Half B**", against)


def fresh(out):
    out += ["## The free cap on the 18 fresh big games", ""]
    rules = [e15a.GAIN, GP, UNDO, UC, FREES[0]]
    d = e15a.scored(["e15-gainfresh.csv", "e16-fresh.csv", "e17-fresh.csv", "e17-fresh-undo.csv", "e18-uc-fresh.csv", "e19-free-fresh.csv"])
    q = pd.concat([e15a.at_budget(d, e15a.e14a.FRESH, rules), e15a.at_budget(d, e15a.FRESH2, rules)])
    e15a.table(out, q, "**At their budgets**", (GP, UNDO, UC))
    e15a.per_game(out, q, {**e15a.e14a.FRESH, **e15a.FRESH2})


def big(out):
    out += ["## The free cap on the six big games", ""]
    rules = [e15a.CHOSEN, e15a.GAIN, UNDO, UC, FREES[0]]
    d = e15a.scored(["e12-big.csv", "e12-bigscale.csv", "e13-big.csv", "e15-big.csv", "e18-big.csv", "e18-uc-big.csv", "e19-free-bigsix.csv"])
    budgets = e15a.e14a_big_budgets()
    q = e15a.at_budget(d, budgets, rules)
    e15a.table(out, q, "**At their budgets**", (UNDO, UC))
    e15a.per_game(out, q, budgets)


def gaps(out):
    out += ["## Where restarts stop and come back", "",
            "Every restart (to the average or the extrapolated point), and the longest stretch without one, ending at the restart that closed it.", "",
            "| Game | Rule | Budget | log10 NashConv at the end | Restarts | Last restart | Longest gap | Restarts at |", "|---|---|---|---|---|---|---|---|"]
    keep = ["duel:seed=51", "duel:seed=24", "leduc:bets=2-2", "duel:seed=53", "leduc:ranks=9+mistake:10:0.5", "goofspiel:6:order=fixed"]
    rows = []
    for runs, events in [("e18-gap.csv", "e18-gap-events.csv"), ("e17-fresh-undo.csv", "e17-fresh-undo-events.csv"), ("e18-big.csv", "e18-big-events.csv"),
                         ("e19-wait.csv", "e19-wait-events.csv"), ("e19-wait-big.csv", "e19-wait-big-events.csv"), ("e19-free.csv", "e19-free-events.csv"),
                         ("e19-free-big.csv", "e19-free-big-events.csv"), ("e19-free-goof.csv", "e19-free-goof-events.csv")]:
        r, e = csv(runs), csv(events)
        if r is None or e is None:
            continue
        r = r[r.game.isin(keep) & r.rule.isin([GP, UNDO] + WAITS + FREES)]
        for (game, rule), x in r.groupby(["game", "rule"]):
            last = x.sort_values("steps").iloc[-1]
            score = np.log10(max(min(last.nash_conv, last.nash_conv_last), 1e-15))
            steps = e[(e.game == game) & (e.rule == rule) & e.kind.isin(["average", "extrapolated"])].step.tolist()
            gaps = np.diff([0] + steps) if steps else np.array([0])
            at = ", ".join(f"{s:,}" for s in steps) if len(steps) <= 40 else ", ".join(f"{s:,}" for s in steps[:20]) + f", ... ({len(steps) - 30} more) ..., " + ", ".join(f"{s:,}" for s in steps[-10:])
            rows.append((keep.index(game), game, e15a.NAMES.get(rule, rule), int(last.steps), score, len(steps), steps[-1] if steps else 0,
                         f"{gaps.max():,} (to {steps[int(np.argmax(gaps))]:,})" if steps else "", at))
    for _, game, name, budget, score, count, final, longest, at in sorted(set(rows), key=lambda row: row[:3]):
        out.append(f"| `{game}` | {name} | {budget:,} | {score:.2f} | {count} | {final:,} | {longest} | {at} |")
    out.append("")


def main():
    boil()
    focus()
    out = ["# E19 tables", "", "Written by `analysis/e19.py`. " + " ".join(__doc__.split("\n\n", 2)[2].split()), ""]
    for part, needs in [(shrinks, "e19-shrinks.csv"), (probe, "e19-wait.csv"), (gaps, "e19-wait.csv"), (screen, "e19-mixed.csv"), (sets, "e19-hard.csv"),
                        (fresh, "e19-free-fresh.csv"), (big, "e19-free-bigsix.csv")]:
        if csv(needs) is not None:
            part(out)
    (RESULTS / "e19-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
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
    print((RESULTS / "e19-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
