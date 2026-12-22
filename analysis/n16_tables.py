"""Next-rule experiment A (topic 16): UCF's gain and pace, with undo, on the half-prediction base

    python analysis/n16_tables.py screen   # half A: the composition reading; writes results/n16-chosen.txt
    python analysis/n16_tables.py          # everything: writes results/n16-tables.md (and n16-games.csv)

Runs: experiments/n16_runs.py (results/n16-*.csv(.gz)). Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse):
  STEP4   pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10
  RS      pdcfr+ + T (R/sparse)
  UNDO    pdcfr+/gainp:10:0.6/pace:0.1:undo + T
  UCF     pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  NEW     pdcfr+/guess:cur:1:0.5/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5/extrapolate:10:10 (the guess's
          scale is the smaller of 0.5 and the gain's hold C/g - 1/2, the solver's reading)
  NEWCF   NEW with /pacecap:100:0.001 before the restarts
  NEWX, NEWXCF  the same with /gainp:10:0.6:times (the scale is 0.5 times the hold)

Copies per set (new runs: the game scaled by K = 1 + k 1e-10, k = 0, 1, -1, 2, -2, `lab run --jobs 1`, precise;
reused runs as named, after experiments/n16_runs.py's `check` and `undo61` parts reproduced them with this
binary, results/n16-tables.md "Reproduction"):
  half A at 5,000          NEW, NEWX 5 copies (new; the screen). UCF: the re-check's 5 shifted copies (rep-mixed).
  half B at 5,000          NEW, NEWCF 5 copies (new). STEP4: topic 16's 2 (f16-halfb, precise) + 3 new.
                           UCF, UNDO, R/sparse: the re-check's 5 shifted copies (rep-mixed, audit_shift, plain).
  the 69 at 50,000         NEW, NEWCF 5 copies on the 61, 3 on the heavy 8 (new). STEP4: topic 16's copy (2 on
                           signal:seed=9 and signal:seed=554+mistake:30:1:257; f16-long69, precise) + new ones to 5
                           (3 on the heavy 8). UCF, UNDO, R/sparse as topic 16's ladder assembled them
                           (analysis/f16_ladder.py reused_69(): the re-check's 61 copies, plain; the heavy 8's recorded
                           runs and rep2 copies, plain; topic 15's 5 precise R/sparse copies on the two signal games).
                           NEWX: 5 copies on the 61 only (long69x; NEWXCF not run).
  optional                 R/sparse's three changes from STEP4 alone, 2 copies, on the four stall games (50,000) and
                           half B's three (5,000); /unit:30 on signal:seed=5, 5 copies; NEW, NEWCF, UCF --diag runs
                           (unshifted, plain) on duel:seed=24 and leduc:bets=2-2.
  held-out 20 at 50,000    NEW, NEWCF, UNDO, STEP4 5 copies (new); UCF 5 and R/sparse 2 copies (f16-hor, precise).
  and at 5,623             the same runs' checkpoint at 5,623.

Scores: log10 min(answer, last iterate) NashConv at the budget, floored first: rel2 = 2e-15 x range decides,
abs = 1e-15 alongside (analysis/f16_common.py). Ratios: geometric mean over games of the first arm's NashConv over
the second's, 5-95% band over 20,000 draws of one copy per game and arm (analysis/rep2_tables.py's compare). A game
is won (lost) in every copy when the first arm's worst copy beats (trails) the second's best by more than 0.01; by
medians when the median copies differ by more than 0.01.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f16_ladder as fl  # noqa: E402  (before f16_common: f16_common puts experiments/ first on sys.path)
import f16_common as fc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("n16_runs_mod", ROOT / "experiments" / "n16_runs.py")
nr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nr)

NAMES = dict(nr.RULE_NAMES)
REP = {"ucf": "UCF", "undo": "UNDO", "rs": "R/sparse"}
FOUR, THREE_B, SIGNALS = nr.FOUR, nr.THREE_B, nr.SIGNALS
SPREAD_GAMES = ["duel:seed=24", "duel:seed=27", "signal:seed=554+mistake:30:1:257"]
Q3_GAMES = ["signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
TOL = 0.01
ARMS = ["STEP4", "R/sparse", "UNDO", "UCF", "NEW", "NEWCF"]


def have(name):
    return fc.source(name).exists()


def new_runs(name, budget):
    if not have(name):
        return pd.DataFrame()
    d = fc.finals(fc.read(name), budget)
    d["rule"] = d.rule.map(lambda r: NAMES.get(r, r))
    d["source"] = name
    return d


def frame(parts):
    cols = ["game", "rule", "copy", "source", "nash_conv", "nash_conv_last", "range"] + list(fc.FLOORS)
    d = pd.concat([x[cols] for x in parts if len(x)], ignore_index=True)
    d["copy"] = d["copy"].astype(str)
    for c in ["nash_conv", "nash_conv_last", "range"] + list(fc.FLOORS):
        d[c] = d[c].astype(float)
    return d.drop_duplicates(["game", "rule", "copy"])


def reused_mixed():
    d = fc.read("rep-mixed.csv", dtype={"scale": str})
    d = d[d.rule.isin(REP)]
    d = fc.rep_finals(d, REP)
    d["source"] = "rep-mixed.csv"
    return d


def half_data(half, games):
    parts = [reused_mixed(), new_runs("n16-screen.csv", 5000), new_runs("n16-halfb.csv", 5000), new_runs("n16-three3b.csv", 5000)]
    s4 = new_runs("f16-halfb.csv", 5000)
    if len(s4):
        parts.append(s4[s4.rule == "STEP4"])
    d = frame(parts)
    return d[d.game.isin(games)]


def data_69():
    st = fc.stalled()
    r = fl.reused_69()
    r["rule"] = r.rule.map(REP)
    s4 = new_runs("f16-long69.csv", 50_000)
    parts = [r, s4[s4.rule == "STEP4"] if len(s4) else s4, new_runs("n16-long69.csv", 50_000), new_runs("n16-long69x.csv", 50_000),
             new_runs("n16-three.csv", 50_000), new_runs("n16-three4.csv", 50_000), new_runs("n16-unit30.csv", 50_000)]
    d = frame(parts)
    return d[d.game.isin(st)]


def data_heldout(budget):
    _, report = None, nr.heldout_report()
    h = new_runs("f16-hor.csv", budget)
    parts = [h[h.rule.isin(["UCF", "R/sparse"])] if len(h) else h, new_runs("n16-heldout.csv", budget)]
    d = frame(parts)
    return d[d.game.isin(report)]


def data_hard():
    import e12
    first = pd.concat([fc.read("rep-hard-ucf+uc+undo-1.csv", dtype={"scale": str}),
                       fc.read("rep-hard-rs@run+pdcfr@run-1+1.0000000001.csv", dtype={"scale": str})], ignore_index=True)
    first = first[(first.steps == 100_000) & first.rule.isin(REP)]
    r = fc.rep_finals(first, REP).assign(source="rep-hard")
    d = frame([r, new_runs("n16-hard.csv", 100_000)])
    return d[d.game.isin(list(e12.HARD))]


# ---------------------------------------------------------------- comparisons

def cmp(d, games, a, b, floor):
    if not ((d.rule == a).any() and (d.rule == b).any()):
        return None
    return fc.compare(d, games, a, b, floor)


def medians_count(d, games, a, b, floor):
    ma = d[(d.rule == a) & d.game.isin(games)].groupby("game")[floor].median()
    mb = d[(d.rule == b) & d.game.isin(games)].groupby("game")[floor].median()
    g = ma.index.intersection(mb.index)
    diff = ma[g] - mb[g]
    return int((diff < -TOL).sum()), int((diff > TOL).sum())


def gaps(d, games, a, b, floor):
    """per game: mean over copies of a minus mean over copies of b (log10), over the games both have"""
    ma = d[(d.rule == a) & d.game.isin(games)].groupby("game")[floor].mean()
    mb = d[(d.rule == b) & d.game.isin(games)].groupby("game")[floor].mean()
    g = ma.index.intersection(mb.index)
    return (ma[g] - mb[g]).sort_values()


def ratio_cell(c):
    return fc.fmt_ratio(c) if c else "-"


def pair_table(d, games, pairs, label):
    rows = [f"| comparison ({label}) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | "
            "copies per game (first; second) |", "|---|---|---|---|---|---|---|"]
    out = {}
    for a, b in pairs:
        c2, c1 = cmp(d, games, a, b, "rel2"), cmp(d, games, a, b, "abs")
        if c2 is None:
            continue
        ahead, behind = medians_count(d, games, a, b, "rel2")
        rows.append(f"| {a} / {b} | {c2['n']} | {ratio_cell(c2)} | {ratio_cell(c1)} | {c2['win']} / {c2['lose']} | {ahead} / {behind} | "
                    f"{fc.copies_per_game(d, a, games)}; {fc.copies_per_game(d, b, games)} |")
        out[(a, b)] = (c2, c1)
    return rows, out


def carry_rows(d, games, a, b, k=3, floor="rel2"):
    """the largest per-game gaps on both sides, and the ratio without the k games that carry most of it"""
    gp = gaps(d, games, a, b, floor)
    if not len(gp):
        return []
    total = gp.mean()
    side = gp.sort_values(ascending=bool(total < 0))  # the games on the ratio's own side first
    drop = list(side.index[:k])
    rest = [g for g in gp.index if g not in drop]
    c = cmp(d, rest, a, b, floor)
    ahead = ", ".join(f"`{g}` {v:+.2f}" for g, v in gp.head(3).items() if v < 0) or "none"
    behind = ", ".join(f"`{g}` {v:+.2f}" for g, v in gp.tail(3)[::-1].items() if v > 0) or "none"
    share = side.head(k).sum() / len(gp) / total if abs(total) > 1e-3 else np.nan
    return [f"- {a} / {b} ({floor}, {len(gp)} games, {10 ** total:.3g}): {a} furthest ahead on {ahead}; furthest behind on {behind} "
            f"(orders, mean over copies). Without the {k} games on the ratio's side ({', '.join(f'`{g}`' for g in drop)}; "
            f"{'n/a' if np.isnan(share) else f'{share:.0%}'} of its log): {ratio_cell(c)}."]


def per_game_rows(d, games, arms, floor="rel2"):
    rows = [f"| game | " + " | ".join(f"{a}: lowest / median / highest (copies)" for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for g in games:
        cells = []
        for a in arms:
            x = d[(d.game == g) & (d.rule == a)][floor]
            cells.append(f"{x.min():.2f} / {x.median():.2f} / {x.max():.2f} ({len(x)})" if len(x) else "-")
        rows.append(f"| `{g}` | " + " | ".join(cells) + " |")
    return rows


def floor_rows(d, games, arms):
    """copies at the rel2 floor (and the abs floor) per arm"""
    rows = ["| game | " + " | ".join(f"{a}: at rel2 floor / copies (abs)" for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for g in games:
        cells = []
        for a in arms:
            x = d[(d.game == g) & (d.rule == a)]
            if not len(x):
                cells.append("-")
                continue
            at2 = ((x["rel2"] - np.log10(2e-15 * x["range"])) < 1e-9).sum()
            at1 = (x["abs"] <= -15 + 1e-9).sum()
            cells.append(f"{at2} / {len(x)} ({at1})")
        rows.append(f"| `{g}` | " + " | ".join(cells) + " |")
    return rows


def win_rows(d, games, a, b, floor="rel2"):
    rows = []
    for g in games:
        x, y = d[(d.game == g) & (d.rule == a)][floor], d[(d.game == g) & (d.rule == b)][floor]
        if not (len(x) and len(y)):
            continue
        verdict = "wins in every copy" if x.max() < y.min() - TOL else ("loses in every copy" if x.min() > y.max() + TOL else "neither")
        rows.append(f"- `{g}`: {a} worst {x.max():.2f}, best {x.min():.2f}; {b} worst {y.max():.2f}, best {y.min():.2f}: {a} {verdict} "
                    f"(by {y.min() - x.max():+.2f} worst-against-best, {y.median() - x.median():+.2f} by medians; {floor})")
    return rows


def spread_rows(d, games, arms):
    rows = ["| game | floor | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
    for g in games:
        for f in fc.FLOORS:
            cells = []
            for a in arms:
                x = d[(d.game == g) & (d.rule == a)][f]
                cells.append(f"{x.max() - x.min():.2f} ({len(x)})" if len(x) else "-")
            rows.append(f"| `{g}` | {f} | " + " | ".join(cells) + " |")
    return rows


# ---------------------------------------------------------------- the reproduction checks

def reproduction():
    """each reused rule's copies rerun with this round's binary: equal to the last bit?"""
    rows = ["| reused source | rule | game | copies | rerun as | same nash_conv and nash_conv_last |", "|---|---|---|---|---|---|"]
    allsame = True
    short = {v: k for k, v in nr.rep_shift.RULES.items()}
    if have("n16-check-chaos.csv"):
        ch = fc.read("n16-check-chaos.csv")
        for (g, rule, steps), x in ch.groupby(["game", "rule", "steps"]):
            src = "rep-mixed.csv" if steps == 5000 else "rep-stalled61-ucf+uc+undo-1.csv"
            rec = fc.read(src, dtype={"scale": str})
            rec = rec[(rec.game == g) & (rec.rule == short[rule]) & (rec["scale"].astype(str) == "1")]
            if "steps" in rec:
                rec = rec[rec.steps == steps]
            m = x.merge(rec, on="shift", suffixes=("", "_rec"))
            same = bool(len(m) == len(x) == 5 and (m.nash_conv == m.nash_conv_rec).all() and (m.nash_conv_last == m.nash_conv_last_rec).all())
            allsame &= same
            rows.append(f"| `{src}` | {NAMES.get(rule, rule)} | `{g}` | {len(m)} shifts | audit_shift chaos {steps} | {same} |")
    if have("n16-check.csv"):
        ck = fc.read("n16-check.csv")
        last = fc.last_rows(ck, 10 ** 9)
        rec2 = fc.rep2.recorded("stalled", ["ucf", "undo", "rs"])
        s8 = fc.rep2.rep2("stalled8")
        s61 = fc.read("rep-stalled61-rs@run+pdcfr@run-1+1.0000000001.csv", dtype={"scale": str})
        for _, r in last.iterrows():
            base, k = fc.base_and_scale(r.game)
            name = NAMES.get(r.rule, r.rule)
            if r.nc_mode == "plain":
                key = short.get(r.rule)
                if base in fc.heavy8():
                    src = "recorded (e19/e17/e11-long)" if k == "1" else "rep2-stalled8.csv"
                    pool = rec2 if k == "1" else s8
                    x = pool[(pool.game == base) & (pool.rule == key)]
                    if k != "1":
                        x = x[x["scale"].astype(str) == k]
                else:
                    src = "rep-stalled61-rs@run (plain lab run)"
                    x = s61[(s61.game == base) & (s61.rule == key) & (s61["scale"].astype(str) == k)]
                same = bool(len(x) == 1 and x.nash_conv.iloc[0] == r.nash_conv and x.nash_conv_last.iloc[0] == r.nash_conv_last)
                rows.append(f"| {src} | {name} | `{base}` | scale {k} | lab run --nc plain, final row | {same} |")
            else:
                src = {"STEP4": "f16-long69.csv" if r.steps > 10_000 else "f16-halfb.csv", "UCF": "f16-hor.csv"}.get(name)
                if name == "R/sparse":
                    src = "f15-ladder-plain.csv" if base in SIGNALS else "f16-hor.csv"
                old = fc.read(src)
                old = old[(old.game == r.game) & (old.rule == r.rule)].sort_values("steps").reset_index(drop=True)
                new = ck[(ck.game == r.game) & (ck.rule == r.rule)].sort_values("steps").reset_index(drop=True)
                cols = ["steps", "touches", "nash_conv", "nash_conv_last"]
                same = bool(len(old) == len(new) and len(old) > 0 and old[cols].equals(new[cols]))
                rows.append(f"| `{src}` | {name} | `{base}` | scale {k} | lab run (precise), every checkpoint ({len(new)}) | {same} |")
            allsame &= same
    if have("n16-undo61.csv"):
        u = fc.last_rows(fc.read("n16-undo61.csv"), 50_000)
        rec = fc.read("rep-stalled61-ucf+uc+undo-1.csv", dtype={"scale": str})
        rec = rec[(rec.rule == "undo") & (rec["shift"] == 0) & (rec["scale"].astype(str) == "1") & (rec.steps == 50_000)]
        m = u.merge(rec, on="game", suffixes=("", "_rec"))
        same = (m.nash_conv == m.nash_conv_rec) & (m.nash_conv_last == m.nash_conv_last_rec)
        allsame &= bool(same.all())
        rows.append(f"| `rep-stalled61-ucf+uc+undo-1.csv` | UNDO | every one of the 61 | shift 0 | lab run --nc plain, final row | "
                    f"{int(same.sum())} of {len(m)} |")
        if (~same).any():
            rows.append("")
            rows.append("Differing: " + ", ".join(f"`{g}`" for g in m[~same].game))
    return rows, allsame


def pace_rows():
    if not have("n16-undo61-pace.csv"):
        return []
    p = fc.read("n16-undo61-pace.csv").sort_values("min_pace")
    rows = ["UNDO's pace product on the unshifted 61 at 50,000 (`lab run --diag`, every infoset every 1,000 iterations; "
            "`results/n16-undo61-pace.csv`), the five lowest:", "",
            "| game | smallest product | at iteration | samples below 1e-100 | at or below 1e-200 |", "|---|---|---|---|---|"]
    for _, r in p.head(5).iterrows():
        rows.append(f"| `{r.game}` | {r.min_pace:.3g} | {int(r.at_step):,} | {int(r['below_1e-100'])} | {int(r['at_or_below_1e-200'])} |")
    rows += ["", f"Games with any sample at or below 1e-200 (af0b492's floor): {int((p['at_or_below_1e-200'] > 0).sum())} of {len(p)}."]
    return rows


# ---------------------------------------------------------------- screen

def screen(write=True):
    a, _ = fc.halves()
    d = half_data("A", a)
    rows = ["## Half A at 5,000: the composition reading", "",
            "NEW takes the smaller of 0.5 and the gain's hold; NEWX (`/gainp:10:0.6:times`) 0.5 times the hold. "
            "Rule fixed before the screen: the product reading is used for the big sweeps only if NEWX / NEW has its whole "
            "5-95% band below 1 (rel2); otherwise min.", ""]
    t, res = pair_table(d, a, [("NEWX", "NEW"), ("NEW", "UCF"), ("NEWX", "UCF")], "half A")
    rows += t + [""]
    c = res.get(("NEWX", "NEW"), (None, None))[0]
    reading = "times" if c is not None and 10 ** c["hi"] < 1 else "min"
    rows += carry_rows(d, a, "NEWX", "NEW") + carry_rows(d, a, "NEW", "UCF") + [""]
    rows.append(f"Chosen: **{reading}** (NEWX / NEW rel2 {ratio_cell(c)}).")
    if write and c is not None:
        (fc.RESULTS / "n16-chosen.txt").write_text(f"reading={reading}\n", encoding="utf-8")
    return rows, reading


# ---------------------------------------------------------------- main

def section_69():
    st = fc.stalled()
    heavy = fc.heavy8()
    d = data_69()
    g65 = [g for g in st if g not in FOUR]
    arms = [x for x in ARMS + ["NEWX", "NEWXCF"] if (d.rule == x).any()]
    newish = [x for x in ("NEW", "NEWCF", "NEWX", "NEWXCF") if x in arms]
    out = ["## The 69 at 50,000", ""]
    pairs = [(x, "UCF") for x in arms if x != "UCF"] + [("NEW", "STEP4"), ("NEW", "UNDO"), ("NEWCF", "NEW"), ("STEP4", "R/sparse"), ("UNDO", "R/sparse")]
    if "NEWX" in arms:
        pairs += [("NEWX", "NEW"), ("NEWXCF", "NEWCF")]
    res = {}
    for label, games in (("all 69", st), ("the 65 (without the four stall games)", g65), ("the four stall games", FOUR),
                         ("the 61 (without the heavy 8)", [g for g in st if g not in heavy])):
        t, r = pair_table(d, games, pairs, label)
        out += [f"### {label}", ""] + t + [""]
        res[label] = r
        if label.startswith("all") or label.startswith("the 65"):
            for a in newish + ["STEP4", "UNDO"]:
                out += carry_rows(d, games, a, "UCF")
            for a, b in (("NEW", "STEP4"), ("NEW", "UNDO")):
                out += carry_rows(d, games, a, b)
            out.append("")
        if label.startswith("the 61") and "NEWX" in arms:
            out += carry_rows(d, games, "NEWX", "NEW") + carry_rows(d, games, "NEWCF", "NEW") + [""]
    out += ["### Q2: the four stall games, copies at the floor", ""] + floor_rows(d, FOUR, arms) + [""]
    out += per_game_rows(d, FOUR, arms) + [""]
    out += ["### Q3: `signal:seed=9` and `leduc+noise:0.1:953+skew:2:122`", ""] + per_game_rows(d, Q3_GAMES, arms) + [""]
    for a in newish + ["STEP4", "UNDO"]:
        out += win_rows(d, Q3_GAMES, a, "UCF")
    out.append("")
    out += ["### Q4: the copy spread (highest minus lowest copy, orders) where the pace is the amplifier", ""] + spread_rows(d, SPREAD_GAMES, arms) + [""]
    out += per_game_rows(d, SPREAD_GAMES, arms) + [""]
    out += ["### Q5: `leduc:bets=2-2`", ""] + per_game_rows(d, ["leduc:bets=2-2"], arms) + floor_rows(d, ["leduc:bets=2-2"], arms)[2:] + [""]
    for a in newish:
        out += win_rows(d, ["leduc:bets=2-2"], a, "UCF")
    out.append("")
    return out, d, res


def section_three(d, db):
    """R/sparse's three changes from STEP4 one at a time, on the four stall games (50,000) and half B's three (5,000)"""
    rules = ["STEP4 full prediction", "STEP4 /sparse", "STEP4 growth 1.5"]
    out = []
    for label, x, gs in (("the four stall games of the 69, 50,000", d, FOUR), ("half B's three stall games, 5,000", db, THREE_B)):
        x = x[x.game.isin(gs)]
        if not x.rule.isin(rules).any():
            continue
        if not out:
            out = ["## Optional: R/sparse's three changes from STEP4, one at a time (2 copies)", "",
                   "Each change alone on top of STEP4: full prediction (no `/guess:cur:1:0.5`), `/sparse`, check growth 1.5 "
                   "(`/restart-avg:0.5:1.5`). R/sparse has all three.", ""]
        arms = ["STEP4"] + rules + ["R/sparse"]
        out += [f"### {label}", ""] + floor_rows(x, gs, arms) + [""] + per_game_rows(x, gs, arms) + [""]
    return out


def section_diag():
    if not have("n16-diag-pace.csv"):
        return []
    p = fc.read("n16-diag-pace.csv")
    p["rule"] = p.rule.map(lambda r: NAMES.get(r, r))
    out = ["## NEW's stalls: pace product and guess scale (`lab run --nc plain --diag`, unshifted, every infoset every 1,000 iterations)", "",
           "`results/n16-diag-pace.csv`. Late = the second half of the run (iterations above 25,000). The scale is the guess's "
           "scale after the gain's hold (0 = no guess); g is the gain's fitted k over the positive regret sum.", "",
           "| game | rule | restarts by 50,000 | smallest pace product (iteration) | late: median pace | late: share of samples below 1e-3 "
           "| late: share with scale 0 | late: mean scale | late: median g |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in p.iterrows():
        out.append(f"| `{r.game}` | {r.rule} | {int(r.restarts_last)} | {r.min_pace:.3g} ({int(r.at_step):,}) | {r.late_pace_median:.3g} | "
                   f"{r['late_pace_below_1e-3_share']:.2f} | {r.late_scale_zero_share:.2f} | {r.late_scale_mean:.3f} | {r.late_g_median:.3g} |")
    return out + [""]


def section_unit30(d):
    rules = ["STEP4", "STEP4 /unit:30", "R/sparse half prediction", "R/sparse half prediction /unit:30", "R/sparse"]
    g = "signal:seed=5"
    x = d[(d.game == g) & d.rule.isin(rules)]
    if not (x.rule == "STEP4 /unit:30").any():
        return []
    out = ["## Optional: `/unit:30` on `signal:seed=5` with half prediction (topic 09's open question), 5 copies", ""]
    out += per_game_rows(d, [g], rules) + [""]
    out += floor_rows(d, [g], rules)[2:] + [""]
    out += win_rows(d, [g], "STEP4 /unit:30", "STEP4") + win_rows(d, [g], "R/sparse half prediction /unit:30", "R/sparse half prediction")
    # average alone (topic 09's coordinator's note): log10 of the average's NashConv, rel2 floor
    out += ["", "The average's NashConv alone (rel2 floor), lowest / median / highest:"]
    for r in rules:
        y = x[x.rule == r]
        if len(y):
            v = np.log10(np.maximum(y.nash_conv, 2e-15 * y["range"]))
            out.append(f"- {r}: {v.min():.2f} / {v.median():.2f} / {v.max():.2f} ({len(y)})")
    return out + [""]


def section_half_b():
    _, b = fc.halves()
    d = half_data("B", b)
    arms = [x for x in ARMS + ["NEWX", "NEWXCF"] if (d.rule == x).any()]
    b93 = [g for g in b if g not in THREE_B]
    out = ["## Half B at 5,000", ""]
    pairs = [(x, "UCF") for x in arms if x != "UCF"] + [("NEW", "STEP4"), ("NEW", "UNDO"), ("NEWCF", "NEW"), ("STEP4", "R/sparse")]
    for label, games in (("all 96", b), ("93, without the three stall games", b93), ("the three stall games", THREE_B)):
        t, _ = pair_table(d, games, pairs, label)
        out += [f"### {label}", ""] + t + [""]
        if label.startswith("all") or label.startswith("93"):
            for a in [x for x in ("NEW", "NEWCF") if x in arms]:
                out += carry_rows(d, games, a, "UCF")
            out.append("")
    out += ["### The three stall games of half B", ""] + floor_rows(d, THREE_B, arms) + [""] + per_game_rows(d, THREE_B, arms) + [""]
    return out, d


def section_heldout():
    out = []
    report = nr.heldout_report()
    for budget in (50_000, 5623):
        d = data_heldout(budget)
        if not (d.rule == "NEW").any():
            continue
        arms = [x for x in ARMS if (d.rule == x).any()]
        pairs = [(x, "UCF") for x in arms if x != "UCF"] + [("NEW", "STEP4"), ("NEWCF", "NEW")]
        t, _ = pair_table(d, report, pairs, f"held-out 20 at {budget:,}")
        at = {a: int(((d[d.rule == a].groupby("game").apply(lambda x: ((x["rel2"] - np.log10(2e-15 * x["range"])) < 1e-9).median() >= 0.5))).sum())
              for a in arms}
        out += [f"## The held-out 20 at {budget:,}", ""] + t + ["", "Games at the rel2 floor in at least half the copies: " +
                                                                ", ".join(f"{a} {n}" for a, n in at.items()), ""]
        for a in ("NEW", "NEWCF"):
            out += carry_rows(d, report, a, "UCF")
        out.append("")
    return out


def section_hard():
    if not have("n16-hard.csv"):
        return []
    import e12
    d = data_hard()
    games = list(e12.HARD)
    arms = [x for x in ARMS if (d.rule == x).any()]
    t, _ = pair_table(d, games, [(x, "UCF") for x in arms if x != "UCF"] + [("NEWCF", "NEW")], "the 14 hard")
    out = ["## The 14 hard at 100,000", ""] + t + [""]
    for a in ("NEW", "NEWCF"):
        out += carry_rows(d, games, a, "UCF")
    out += [""] + per_game_rows(d, Q3_GAMES + ["leduc:bets=2-2"], arms) + [""]
    return out


def cost_rows():
    rows = ["| part | processes | process-hours |", "|---|---|---|"]
    total = 0.0
    for part in ("check", "undo61", "screen", "halfb", "long69", "heldout", "long69x", "three", "three4", "three3b", "unit30", "diag", "hard"):
        h, n = 0.0, 0
        if have(f"n16-{part}.csv"):
            x = fc.read(f"n16-{part}.csv")
            s = x.groupby("run_id").seconds.max()
            h += s.sum() / 3600
            n += len(s)
        if have(f"n16-{part}-chaos.csv"):
            x = fc.read(f"n16-{part}-chaos.csv")
            w = x.groupby(["game", "rule", "steps"]).wall.first()
            h += w.sum() / 3600
            n += len(w)
        if n:
            rows.append(f"| {part} | {n} | {h:.2f} |")
            total += h
    rows.append(f"| all | | {total:.2f} |")
    return rows


def main():
    if sys.argv[1:2] == ["screen"]:
        rows, reading = screen()
        print("\n".join(rows))
        return
    out = ["# Next-rule experiment A: gain and pace on the half-prediction base", "", "Written by `analysis/n16_tables.py`:", "", "```"] + \
        "\n\n".join(__doc__.split("\n\n")[2:5]).splitlines() + ["```", ""]
    rep, same = reproduction()
    out += ["## Reproduction of the reused copies with this round's binary", ""] + rep + ["", f"All reproduced to the last bit: {same}", ""]
    out += pace_rows() + [""]
    rows, reading = screen(write=False)
    out += rows + [""]
    s69, d69, res69 = section_69()
    out += s69
    sb, db = section_half_b()
    out += sb
    out += section_heldout()
    out += section_hard()
    out += section_three(d69, db)
    out += section_unit30(d69)
    out += section_diag()
    out += ["## Cost", ""] + cost_rows() + [""]
    (fc.RESULTS / "n16-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    # per-game scores for checking (every arm, copy and set)
    _, b = fc.halves()
    keep = ["game", "rule", "copy", "source", "nash_conv", "nash_conv_last", "range", "rel2", "abs"]
    games = pd.concat([d69[keep].assign(set="69 at 50,000"), db[keep].assign(set="half B at 5,000")], ignore_index=True)
    games.to_csv(fc.RESULTS / "n16-games.csv", index=False)
    fc.gzip_copy(fc.RESULTS / "n16-games.csv")
    print("\n".join(out))


if __name__ == "__main__":
    main()
