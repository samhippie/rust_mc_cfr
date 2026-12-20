"""Second rounding-copy pass: results/rep2-tables.md

    python analysis/rep2_tables.py

Reads results/rep2-*.csv(.gz) (experiments/rep2_shift.py), the first pass's results/rep-*.csv(.gz)
and the recorded runs, and writes results/rep2-tables.md:

  topic 09 P9   the step trigger against exact checks without extrapolation (P9's deciding
                3.52x, 3x line), against E12's bound trigger (its 2.17x) and against R/sparse,
                half B at 5,000, five shifted copies of every rule
  big six       UCF, UC and UNDO on three copies (the recorded run, which on these non-duel games
                is the fixed binary's to the last bit, and the game scaled by 1 +- 1e-10);
                PDCFR+ and R/sparse on the recorded run plus a scaled copy where it ran
  stalled 69    the first pass's 61 (five shifts) with the 8 heavy games (copies as the big six)

Scores and comparisons as analysis/rep_tables.py: log10 min(answer, last iterate) NashConv at the
budget, floored at 1e-15 (abs), 5e-16 x range (rel) or 2e-15 x range (rel2); a ratio is the
geometric mean over games of the first rule's NashConv over the second's; the 5-95% band is over
20,000 draws, each taking one copy per game and rule at random (from the copies that game has, so
sets where games have different numbers of copies are fine); a game is won in every copy when the
first rule's worst copy beats the second's best by more than 0.01 (log10), lost in every copy in
reverse, tied when all copies of both are within 0.01, else it depends on the copy.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep2_shift  # noqa: E402
import rep_shift  # noqa: E402

NAMES = {"ucf": "UCF", "uc": "UC", "undo": "UNDO", "rs": "R/sparse", "pdcfr": "PDCFR+", "step": "step trigger",
         "exact": "exact checks, no extrapolation", "bound": "E12's bound trigger"}
PAIRS = [("ucf", "pdcfr"), ("ucf", "rs"), ("ucf", "uc"), ("ucf", "undo"), ("uc", "undo")]
TOL = 0.01
DRAWS = 20_000
FLOORS = ("abs", "rel", "rel2")


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def score(nc, ncl, rng, floor):
    lo = {"abs": 1e-15, "rel": 5e-16 * rng, "rel2": 2e-15 * rng}[floor]
    return np.log10(np.maximum(np.minimum(nc, ncl), lo))


def ranges(games):
    """payoff max - min from `lab info` (pinned binary)"""
    out = {}
    for g in games:
        text = subprocess.run([rep2_shift.LAB, "info", g], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
        cells = [c.strip() for c in text[1].split(",")]
        out[g] = float(cells[-2]) - float(cells[-3])
    return pd.Series(out)


def recorded(kind, rules):
    """the recorded single run of each rule at the budget, as copy 1/0"""
    budgets = rep2_shift.budgets_of(kind)
    rows = []
    for rule in rules:
        d = pd.read_csv(source(rep2_shift.RECORDED[kind][rule] + ".csv"))
        d = d[d.rule == rep_shift.RULES[rule]]
        for g, b in budgets.items():
            x = d[(d.game == g) & (d.steps <= b + 5)]
            if len(x):
                last = x.loc[x.steps.idxmax()]
                rows.append({"game": g, "rule": rule, "scale": "1", "shift": 0, "steps": b, "nash_conv": last.nash_conv,
                             "nash_conv_last": last.nash_conv_last, "recorded_steps": int(last.steps)})
    return pd.DataFrame(rows)


def rep2(stage):
    p = source(f"rep2-{stage}.csv")
    return pd.read_csv(p, dtype={"scale": str}) if p.exists() else pd.DataFrame()


def finish(d, rng=None):
    d = d.copy()
    d["scale"] = d["scale"].astype(str)
    d["copy"] = d["scale"] + "/" + d["shift"].astype(int).astype(str)
    if rng is not None:
        d["range"] = d.game.map(rng)
    d["range"] = d.groupby("game")["range"].transform(lambda x: x.fillna(x.max()))
    d = d.drop_duplicates(["game", "rule", "copy"])
    for f in FLOORS:
        d[f] = score(d.nash_conv, d.nash_conv_last, d["range"], f)
    return d


def arrays(d, rule, games, floor):
    x = d[(d.rule == rule) & d.game.isin(games)]
    return {g: v[floor].to_numpy() for g, v in x.groupby("game")}


def compare(d, games, a, b, floor, rng, line=None):
    A, B = arrays(d, a, games, floor), arrays(d, b, games, floor)
    common = sorted(set(A) & set(B))
    n = len(common)
    if n == 0:
        return None
    base = np.mean([A[g][0] - B[g][0] for g in common])  # first listed copy: 1/0 where present
    allmean = np.mean([A[g].mean() - B[g].mean() for g in common])
    gm = np.zeros(DRAWS)
    for g in common:
        gm += A[g][rng.integers(0, len(A[g]), DRAWS)] - B[g][rng.integers(0, len(B[g]), DRAWS)]
    gm /= n
    lo, hi = np.percentile(gm, [5, 95])
    win = lose = tie = 0
    ten_a = ten_b = 0
    for g in common:
        x, y = A[g], B[g]
        if x.max() < y.min() - TOL:
            win += 1
        elif x.min() > y.max() + TOL:
            lose += 1
        elif max(x.max(), y.max()) - min(x.min(), y.min()) <= TOL:
            tie += 1
        ten_a += x.min() > y.max() + 1
        ten_b += y.min() > x.max() + 1
    r = dict(n=n, base=base, allmean=allmean, lo=lo, hi=hi, p=(gm < 0).mean(), win=win, lose=lose, tie=tie,
             dep=n - win - lose - tie, ten_a=int(ten_a), ten_b=int(ten_b))
    if line is not None:
        r["above"] = (gm > np.log10(line)).mean()
    return r


def ordered(d):
    """put copy 1/0 first in every (game, rule) group, so 'base' is the unshifted, unscaled copy"""
    return d.assign(_o=(d["copy"] != "1/0").astype(int)).sort_values(["game", "rule", "_o", "copy"]).drop(columns="_o")


def fmt(x):
    return f"{x:.3g}"


HEAD = ["| Comparison | Floor | Games | Recorded (one run) | Unshifted, unscaled copy | Mean over copies | 5-95% over copies | "
        "Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | "
        "First 10x behind in every copy | Second 10x behind in every copy |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def pair_rows(d, games, rec, pairs, rng, floors=FLOORS):
    rows = []
    for a, b in pairs:
        for f in floors:
            c = compare(d, games, a, b, f, rng)
            if c is None:
                continue
            o = ""
            if rec is not None:
                ra, rb = rec[rec.rule == a].set_index("game")[f], rec[rec.rule == b].set_index("game")[f]
                cg = ra.index.intersection(rb.index).intersection(games)
                o = f"{fmt(10 ** (ra[cg] - rb[cg]).mean())} ({len(cg)})" if len(cg) else ""
            rows.append(f"| {NAMES[a]} / {NAMES[b]} | {f} | {c['n']} | {o} | {fmt(10 ** c['base'])} | {fmt(10 ** c['allmean'])} | "
                        f"{fmt(10 ** c['lo'])} to {fmt(10 ** c['hi'])} | {c['p']:.0%} | {c['win']} | {c['lose']} | {c['tie']} | "
                        f"{c['dep']} | {c['ten_a']} | {c['ten_b']} |")
    return rows


def spread_rows(d, games, rules, floor="abs"):
    rows = ["| Rule | Copies (per game) | Games | Moved > 0.1 | > 1 | Max spread (game) | Set mean, lowest to highest copy |",
            "|---|---|---|---|---|---|---|"]
    for r in rules:
        x = d[(d.rule == r) & d.game.isin(games)]
        if x.empty:
            continue
        s = x.groupby("game")[floor].agg(lambda v: v.max() - v.min())
        cp = x.groupby("game").copy.nunique()
        p = x.pivot_table(index="game", columns="copy", values=floor)
        full = p.dropna(axis=1)
        means = full.mean(axis=0) if full.shape[1] else pd.Series([np.nan])
        cps = f"{cp.min()}" if cp.min() == cp.max() else f"{cp.min()}-{cp.max()}"
        rows.append(f"| {NAMES[r]} | {cps} | {len(s)} | {(s > 0.1).sum()} | {(s > 1).sum()} | {s.max():.2f} ({s.idxmax()}) | "
                    f"{means.min():.3f} to {means.max():.3f} |")
    return rows


def per_game_rows(d, games, rules, rec, floor="abs"):
    head = "| Game | Budget | " + " | ".join(f"{NAMES[r]}: recorded; lowest / median / highest (copies)" for r in rules) + " |"
    rows = [head, "|" + "---|" * (2 + len(rules))]
    budgets = d.groupby("game").steps.first()
    for g in games:
        cells = []
        for r in rules:
            x = d[(d.game == g) & (d.rule == r)][floor]
            o = rec[(rec.game == g) & (rec.rule == r)][floor] if rec is not None else pd.Series(dtype=float)
            ostr = f"{o.iloc[0]:.2f}" if len(o) else "-"
            cells.append(f"{ostr}; {x.min():.2f} / {x.median():.2f} / {x.max():.2f} ({len(x)})" if len(x) else f"{ostr}; -")
        rows.append(f"| `{g}` | {int(budgets.get(g, 0)):,} | " + " | ".join(cells) + " |")
    return rows


def p9(out, rng):
    """topic 09 P9 on half B at 5,000: five shifted copies of every rule"""
    b = rep_shift.half_b()
    mixed = pd.read_csv(source("rep-mixed.csv"), dtype={"scale": str})
    mixed = mixed[(mixed.rule == "rs") & (mixed.scale.astype(str) == "1") & mixed.game.isin(b)]
    t9 = pd.read_csv(source("rep-t09.csv"), dtype={"scale": str})
    t9 = t9[(t9.rule == "step") & t9.game.isin(b)]
    new = rep2("t09p9")
    if new.empty:
        return
    d = ordered(finish(pd.concat([mixed, t9, new[new.game.isin(b)]], ignore_index=True)))
    out += ["## Topic 09 P9: the step trigger against exact checks without extrapolation, half B at 5,000", "",
            "P9 (research_topics/09-restart-cascades.md): the step trigger (`" + rep_shift.RULES["step"] + "`) works as a free "
            "trigger within 3x of exact checks (`" + rep2_shift.RULES["exact"] + "`, same rule without the extrapolation) on half B. "
            "*Against:* it does no better than E12's bound trigger (`" + rep2_shift.RULES["bound"] + "`). Recorded "
            "(results/t09-tables.md, one run each, old binary at `--jobs 8`): 3.52x exact checks (refuted, outside 3x), 2.17x the "
            "bound trigger, 17.4x R/sparse; 10x or more behind exact checks on 13 games, the bound trigger on 5. Here every rule "
            "over five shifted copies (step: results/rep-t09.csv; exact checks and the bound trigger: results/rep2-t09p9.csv; "
            "R/sparse: results/rep-mixed.csv); copy 1/0 is `lab run --jobs 1` with the fixed binary.", "",
            "| Ratio | Floor | Games | Recorded | Unshifted copies | Mean over copies | 5-95% over copies | Draws above 3x | "
            "Draws with the first rule ahead | First 10x behind in every copy | First 10x behind in some copy |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    rec = {("step", "exact"): 3.52, ("step", "bound"): 2.17, ("step", "rs"): 17.4, ("exact", "rs"): 4.94, ("bound", "rs"): 8.03}
    for (a, bb), r0 in rec.items():
        for f in FLOORS:
            c = compare(d, b, a, bb, f, rng, line=3)
            if c is None:
                continue
            A, B = arrays(d, a, b, f), arrays(d, bb, b, f)
            some = sum(A[g].max() > B[g].min() + 1 for g in set(A) & set(B))
            out.append(f"| {NAMES[a]} / {NAMES[bb]} | {f} | {c['n']} | {r0 if f == 'abs' else ''} | {fmt(10 ** c['base'])} | "
                       f"{fmt(10 ** c['allmean'])} | {fmt(10 ** c['lo'])} to {fmt(10 ** c['hi'])} | {c['above']:.0%} | {c['p']:.1%} | {c['ten_a']} | {some} |")
    out += ["", "How far rounding alone moves each rule here (floor abs):", ""]
    out += spread_rows(d, b, ["step", "exact", "bound", "rs"]) + [""]
    return d


def big(out, rng):
    rules = ["ucf", "uc", "undo", "rs", "pdcfr"]
    rec = recorded("bigsix", rules)
    new = pd.concat([rep2("bigsix"), rep2("bigplain")], ignore_index=True)
    if new.empty:
        return
    games = list(rep2_shift.budgets_of("bigsix"))
    rng_ = ranges(games)
    d = ordered(finish(pd.concat([rec, new], ignore_index=True), rng_))
    recf = finish(rec, rng_)
    have = d.groupby("game").rule.nunique()
    out += ["## E11's six big games at E19's budgets", "",
            "Copies: the recorded run (results/e19-free-bigsix, e18-uc-big, e18-big, e12-big; on these non-duel games the "
            "fixed binary's to the last bit, see experiments/rep2_shift.py) and the game scaled by 1.0000000001 and 0.9999999999 "
            "(results/rep2-bigsix.csv, UCF, UC and UNDO); PDCFR+ and R/sparse: the recorded run, plus the game scaled by "
            "1.0000000001 where results/rep2-bigplain.csv has it. Budgets: liars-dice:sides=8 10,000 (UC's and UNDO's recorded "
            "runs end at 10,002), goofspiel:6:order=fixed 5,000, leduc:ranks=10 and liars-dice:dice=2-1:sides=4 50,000, "
            "leduc:ranks=13 and liars-dice:sides=7 20,000.", ""]
    out += ["**How far rounding alone moves each rule** (floor abs)", ""] + spread_rows(d, games, rules) + [""]
    out += ["**All six**", ""] + HEAD + pair_rows(d, games, recf, PAIRS, rng) + [""]
    out += ["**Per game** (floor abs)", ""] + per_game_rows(d, games, rules, recf) + [""]
    return d, recf


def stalled(out, rng):
    rules = ["ucf", "uc", "undo", "rs", "pdcfr"]
    first = []
    for p in sorted(RESULTS.glob("rep-stalled61*.csv*")):
        if p.suffix == ".gz" and Path(str(p)[:-3]).exists():
            continue
        first.append(pd.read_csv(p, dtype={"scale": str}))
    first = pd.concat(first, ignore_index=True)
    first = first[first.steps == 50_000]
    heavy = list(rep2_shift.budgets_of("stalled"))
    rec8 = recorded("stalled", rules)
    new = pd.concat([rep2("stalled8"), rep2("s8plain")], ignore_index=True)
    if new.empty:
        return
    new = new.drop(columns=["wall", "mode"], errors="ignore")
    rng8 = ranges(heavy)
    d8 = finish(pd.concat([rec8, new], ignore_index=True), rng8)
    d61 = finish(first)
    d = ordered(pd.concat([d61, d8], ignore_index=True))
    games = sorted(d.game.unique())
    # recorded single runs on all 69 (old binary; the 61's duels at --jobs 4 got a slightly different tree)
    old = []
    for rule in rules:
        x = pd.read_csv(source(rep2_shift.RECORDED["stalled"][rule] + ".csv"))
        x = x[(x.rule == rep_shift.RULES[rule]) & (x.steps <= 50_005) & x.game.isin(games)]
        last = x.loc[x.groupby("game").steps.idxmax()]
        old.append(pd.DataFrame({"game": last.game, "rule": rule, "scale": "1", "shift": 0, "steps": 50_000,
                                 "nash_conv": last.nash_conv, "nash_conv_last": last.nash_conv_last}))
    allr = d.groupby("game")["range"].max()
    oldf = finish(pd.concat(old, ignore_index=True), allr)
    out += ["## E11's 69 stalled games at 50,000 iterations", "",
            "The 61 from the first pass (five shifted copies of UCF, UC and UNDO; PDCFR+ and R/sparse unscaled and scaled by "
            "1.0000000001; results/rep-stalled61-*.csv) and the 8 heavy games (6 goofspiels, 2 leduc+reveal): UCF, UC and UNDO on "
            "the recorded run (bit-identical to the fixed binary on non-duel games) and the game scaled by 1 +- 1e-10 "
            "(results/rep2-stalled8.csv); PDCFR+ and R/sparse on the recorded run and the game scaled by 1.0000000001 "
            "(results/rep2-s8plain.csv). 'Recorded' is every rule's own single run on all 69 (results/e19-free-long, e18-uc-long, "
            "e17-long, e11-long).", ""]
    cp = d[d.game.isin(heavy) & d.rule.isin(["ucf", "uc", "undo"])].groupby(["game", "rule"]).copy.nunique().unstack()
    full = [g for g in heavy if g in cp.index and (cp.loc[g] >= 3).all()]
    short = [g for g in heavy if g not in full]
    out += [f"The budget stopped the runs before {len(short)} of the 8 heavy games had three copies of UCF, UC and UNDO: "
            + ", ".join(f"`{g}`" for g in short) + ". They enter the tables below with what they have (the recorded run, "
            "plus any scaled copy); PDCFR+ and R/sparse have only the recorded run on all 8.", ""]
    out += ["**How far rounding alone moves each rule** (floor abs; the 8 heavy games)", ""] + spread_rows(d, heavy, rules) + [""]
    out += [f"**The {len(full)} heavy games with three copies**", ""] + HEAD + pair_rows(d, full, oldf, PAIRS, rng) + [""]
    out += ["**Per game, the 8 heavy games** (floor abs)", ""] + per_game_rows(d, heavy, rules, oldf) + [""]
    out += [f"**All 69** ({len(short)} heavy games with fewer copies)", ""] + HEAD + pair_rows(d, games, oldf, PAIRS, rng) + [""]
    rest = [g for g in games if g not in short]
    out += [f"**The {len(rest)} with copies** (the 61 and the {len(full)} heavy games with three copies)", ""] + HEAD + pair_rows(d, rest, oldf, PAIRS, rng) + [""]
    return d


def main():
    rng = np.random.default_rng(20261221)
    out = ["# Rounding copies, second pass: topic 09 P9, the big six and the 8 heavy stalled games", "",
           "Written by `analysis/rep2_tables.py` from results/rep2-*.csv(.gz) (`experiments/rep2_shift.py`, pinned binaries "
           "built from d1e4dd0), the first pass's results/rep-*.csv(.gz) and the recorded runs. A rounding copy is the same game "
           "in exact arithmetic: payoffs shifted by a multiple of the range (copies `1/0` to `1/4`: 0, 1e-13, 0.0371, -0.2917, "
           "0.618 x range) or scaled by 1 +- 1e-10 (copies `1.0000000001/0`, `0.9999999999/0`). Scores: log10 min(answer, last "
           "iterate) NashConv at the budget, floored at 1e-15 (abs), 5e-16 x range (rel) or 2e-15 x range (rel2). Ratios: "
           "geometric mean over games of the first rule's NashConv over the second's (below 1: the first rule is ahead). '5-95% "
           "over copies': 20,000 draws of one copy per game and rule. 'Wins / loses in every copy': every copy of the first rule "
           "ahead of (behind) every copy of the second by more than 0.01 in log10. '10x behind in every copy': the rule's best copy "
           "more than 10x behind the other's worst.", ""]
    for f in (p9, big, stalled):
        try:
            f(out, rng)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"{f.__name__}: {e!r}")
    (RESULTS / "rep2-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote results/rep2-tables.md")


if __name__ == "__main__":
    main()
