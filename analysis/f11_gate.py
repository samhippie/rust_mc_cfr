"""Topic 11 follow-up 2: punishability as a gate on UCF's pace. Reads experiments/f11_gate.py's
outputs and writes results/f11-gate.md.

    python analysis/f11_gate.py

Inputs (each read from its .csv.gz when the .csv is absent, so the tables rebuild from the
committed files alone): results/rep-mixed.csv (UCF's five shifted copies, the rounding
re-check), f11-gate.csv (the gated rules' copies, and UCF's on the scaled game), f11-gate-sets.csv
(each classified infoset's class), f11-gate-paced.csv (where UCF's pace acts), f11-ucf-repro.csv.

Scores as analysis/rep2_tables.py: log10 of min(answer, last iterate) NashConv at 5,000, floored at
2e-15 x range (rel2, the main floor) or 1e-15 (abs). A ratio is the geometric mean over games of
the first rule's NashConv over the second's: 10^(mean over games of the mean over copies of the
score difference); its 5-95% band is over 20,000 draws, each taking one copy per game and rule at
random. Per game: won (lost) in every copy when the first rule's worst copy beats the second's
best (best is behind the worst) by more than 0.01 log10; "10x behind in every copy" when the best
copy is behind the other's worst by more than 1.

Verdict (fixed in experiments/f11_gate.py before the runs): five shifted copies, rel2 floor;
confirmed if gm(a / UCF) <= 1.1, gm(b / UCF) >= 1.3 and the band of b / a lies above 1; refuted
if the band of b / a contains 1 or lies below it; otherwise inconclusive; read on ten copies a
deciding number within 10% of its threshold.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
from curves import markdown  # noqa: E402

DRAWS = 20_000
TOL = 0.01
NAMES = {"ucf": "UCF", "a": "(a) pace above the median only", "b": "(b) pace below the median only"}
SHORT = {"ucf": "UCF", "a": "(a)", "b": "(b)"}


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def score(nc, ncl, rng, floor, answer_only=False):
    best = nc if answer_only else np.minimum(nc, ncl)
    lo = {"abs": 1e-15, "rel2": 2e-15 * rng}[floor]
    return np.log10(np.maximum(best, lo))


def load():
    g = pd.read_csv(source("f11-gate.csv"), dtype={"scale": str})
    games = sorted(g.game.unique())
    r = pd.read_csv(source("rep-mixed.csv"), dtype={"scale": str})
    r = r[(r.rule == "ucf") & r.game.isin(games) & (r.scale == "1")]
    d = pd.concat([r[["game", "scale", "rule", "shift", "range", "nash_conv", "nash_conv_last"]],
                   g[["game", "scale", "rule", "shift", "range", "nash_conv", "nash_conv_last"]]], ignore_index=True)
    d["copy"] = d.scale + "/" + d["shift"].astype(int).astype(str)
    d = d.drop_duplicates(["game", "rule", "copy"])
    for f in ("abs", "rel2"):
        d[f] = score(d.nash_conv, d.nash_conv_last, d["range"], f)
    d["answer_rel2"] = score(d.nash_conv, d.nash_conv_last, d["range"], "rel2", answer_only=True)
    return d, games


def arrays(d, rule, games, col, scales):
    x = d[(d.rule == rule) & d.game.isin(games) & d.scale.isin(scales)].sort_values("copy")
    return {g: v[col].to_numpy() for g, v in x.groupby("game")}


def compare(d, games, a, b, col, scales, seed=11):
    rng = np.random.default_rng(seed)
    A, B = arrays(d, a, games, col, scales), arrays(d, b, games, col, scales)
    common = sorted(set(A) & set(B))
    n = len(common)
    per = pd.Series({g: A[g].mean() - B[g].mean() for g in common})
    gm = np.zeros(DRAWS)
    for g in common:
        gm += A[g][rng.integers(0, len(A[g]), DRAWS)] - B[g][rng.integers(0, len(B[g]), DRAWS)]
    gm /= n
    lo, hi = np.percentile(gm, [5, 95])
    win = sum(A[g].max() < B[g].min() - TOL for g in common)
    lose = sum(A[g].min() > B[g].max() + TOL for g in common)
    tie = sum(max(A[g].max(), B[g].max()) - min(A[g].min(), B[g].min()) <= TOL for g in common)
    ten_a = sum(A[g].min() > B[g].max() + 1 for g in common)
    ten_b = sum(B[g].min() > A[g].max() + 1 for g in common)
    copies = sorted({len(A[g]) for g in common} | {len(B[g]) for g in common})
    return dict(n=n, mean=per.mean(), lo=lo, hi=hi, win=win, lose=lose, tie=tie, dep=n - win - lose - tie,
                ten_a=ten_a, ten_b=ten_b, per=per, copies=copies, A=A, B=B)


def fmt(x):
    return f"{10 ** x:.3g}"


PAIRS = [("a", "ucf"), ("b", "ucf"), ("b", "a")]


def pair_table(d, games, scales, cols=("rel2", "abs")):
    rows = []
    for a, b in PAIRS:
        for col in cols:
            c = compare(d, games, a, b, col, scales)
            rows.append({"ratio": f"{SHORT[a]} / {SHORT[b]}", "floor": col, "games": c["n"], "copies": "/".join(map(str, c["copies"])),
                         "geo. mean": fmt(c["mean"]), "5-95%": f"{fmt(c['lo'])} to {fmt(c['hi'])}",
                         "first ahead in every copy": c["win"], "behind in every copy": c["lose"], "tied in every copy": c["tie"],
                         "depends on the copy": c["dep"], "first 10x behind, every copy": c["ten_a"],
                         "second 10x behind, every copy": c["ten_b"]})
    return pd.DataFrame(rows)


def gaps(d, games, scales, col="rel2", k=5, drop=3):
    """per pair: the largest per-game gaps on both sides (mean over copies of the score
    difference) and the ratio without the `drop` games that carry most of it"""
    out = []
    for a, b in PAIRS:
        c = compare(d, games, a, b, col, scales)
        per = c["per"].sort_values()
        worse = per[per > 0].sort_values(ascending=False).head(k)
        better = per[per < 0].head(k)
        def tag(g):
            x, y = c["A"][g], c["B"][g]
            if x.min() > y.max() + TOL:
                return "behind in every copy"
            if x.max() < y.min() - TOL:
                return "ahead in every copy"
            return "depends on the copy"
        lines = [f"**{SHORT[a]} / {SHORT[b]}** ({col}): geometric mean {fmt(c['mean'])} over {c['n']} games; "
                 f"{int((per > 0.01).sum())} games behind and {int((per < -0.01).sum())} ahead on the mean over copies "
                 f"(|log10 difference| > 0.01), {int((per.abs() <= 0.01).sum())} within 0.01."]
        lines.append("Largest gaps with the first rule behind (factor, game, per copy): "
                     + ("; ".join(f"{fmt(v)} `{g}` ({tag(g)})" for g, v in worse.items()) or "none") + ".")
        lines.append("Largest gaps with the first rule ahead: "
                     + ("; ".join(f"{fmt(v)} `{g}` ({tag(g)})" for g, v in better.items()) or "none") + ".")
        carry = (per.sort_values(ascending=False) if c["mean"] > 0 else per.sort_values()).head(drop).index
        rest = [g for g in games if g not in set(carry)]
        c2 = compare(d, rest, a, b, col, scales)
        share = per[carry].sum() / per.sum() if per.sum() != 0 else np.nan
        lines.append(f"Without the {drop} games that carry most of it ({', '.join(f'`{g}`' for g in carry)}; "
                     f"{share:.0%} of the summed log difference): {fmt(c2['mean'])} ({fmt(c2['lo'])} to {fmt(c2['hi'])}) over "
                     f"{c2['n']} games.")
        out.append("\n".join(f"- {x}" for x in lines))
    return "\n\n".join(out)


def restriction(games):
    sets = pd.read_csv(source("f11-gate-sets.csv"))
    paced = pd.read_csv(source("f11-gate-paced.csv"))
    m = paced.merge(sets[["game", "infoset", "class"]], on=["game", "infoset"], how="left")
    m["class"] = m["class"].fillna("unclassified")
    m = m[m.game.isin(games)]
    rows = []
    total_inf = len(m)
    ever = m.min_pace < 1
    for variant, closed in (("a", "below"), ("b", "above")):
        c = m["class"] == closed
        per = m.assign(c=c, ever=ever).groupby("game").apply(
            lambda x: pd.Series({"inf": x.c.mean(), "shr": x.shrinks[x.c].sum() / x.shrinks.sum() if x.shrinks.sum() > 0 else np.nan}),
            include_groups=False)
        rows.append({"variant": NAMES[variant], "closed infosets": int(c.sum()), "of all infosets": f"{c.mean():.1%}",
                     "of infosets UCF's pace ever shrinks": f"{(c & ever).sum() / ever.sum():.1%}",
                     "of UCF's shrink passes": f"{m.shrinks[c].sum() / m.shrinks.sum():.1%}",
                     "of UCF's summed log shrink": f"{m.log_shrink[c].sum() / m.log_shrink.sum():.1%}",
                     "per game, median share of shrink passes": f"{per.shr.median():.1%}",
                     "games where it closes none of UCF's shrinks": int((per.shr.fillna(0) == 0).sum())})
    cls = m.groupby("class").agg(infosets=("infoset", "size"), ever_shrunk=("min_pace", lambda v: int((v < 1).sum())),
                                 shrink_passes=("shrinks", "sum"), log_shrink=("log_shrink", "sum")).reset_index()
    cls["shrink passes per infoset"] = (cls.shrink_passes / cls.infosets).round(1)
    cls["share of shrink passes"] = [f"{v:.1%}" for v in cls.shrink_passes / cls.shrink_passes.sum()]
    cls["log_shrink"] = cls.log_shrink.round(1)
    none = m.groupby("game").shrinks.sum()
    passes = m.groupby("game").passes.first()
    head = (f"UCF on the {m.game.nunique()} games (unshifted copy, `lab run --diag --diag-every 1`): {total_inf} infosets, "
            f"{int(ever.sum())} shrunk at least once, {int(m.shrinks.sum())} shrink passes in all "
            f"({m.shrinks.sum() / (m.groupby('game').size() * passes).sum():.2%} of infoset-passes); UCF's pace shrinks nothing "
            f"at all on {int((none == 0).sum())} of the games.")
    return head, pd.DataFrame(rows), cls


def verdict(d, games):
    out = []
    res = {}
    for scales, label in ((["1"], "five shifted copies"), (["1", "1.0000000001"], "ten copies (five shifted, five shifted on the scaled game)")):
        ca = compare(d, games, "a", "ucf", "rel2", scales)
        cb = compare(d, games, "b", "ucf", "rel2", scales)
        cba = compare(d, games, "b", "a", "rel2", scales)
        res[label] = (ca, cb, cba)
        a_ok = 10 ** ca["mean"] <= 1.1
        b_ok = 10 ** cb["mean"] >= 1.3
        ba_above = cba["lo"] > 0
        ba_tie = cba["lo"] <= 0
        if a_ok and b_ok and ba_above:
            v = "confirmed"
        elif ba_tie:
            v = "refuted ((b) level with or better than (a))"
        else:
            v = "inconclusive"
        near = [name for name, x, t in (("a / UCF", 10 ** ca["mean"], 1.1), ("b / UCF", 10 ** cb["mean"], 1.3)) if abs(x / t - 1) <= 0.1]
        out.append(f"- On {label}: a / UCF {fmt(ca['mean'])} ({fmt(ca['lo'])} to {fmt(ca['hi'])}); b / UCF {fmt(cb['mean'])} "
                   f"({fmt(cb['lo'])} to {fmt(cb['hi'])}); b / a {fmt(cba['mean'])} ({fmt(cba['lo'])} to {fmt(cba['hi'])}). "
                   f"By the predeclared rule: **{v}**" + (f"; within 10% of a threshold: {', '.join(near)}" if near else "") + ".")
    return "\n".join(out), res


def main():
    d, games = load()
    out = ["# Topic 11 follow-up 2: punishability as a gate on UCF's pace\n",
           "Written by analysis/f11_gate.py from experiments/f11_gate.py's runs. UCF = `pdcfr+/gainp:10:0.6/pace:0.1:undo/"
           "pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; the gated rule adds `/pacegate`, which keeps "
           "UCF's fitted gain as the pace's signal but closes some infosets to the pace. (a) closes the infosets whose exact "
           "punishability (topic 02, LP interior equilibrium, own reach at least 1e-6) is below the game's median, so the "
           "pace acts only above it; (b) closes those above it. Ties at the median and unclassified infosets stay open in "
           f"both. Half B's {len(games)} LP games at 5,000 iterations. UCF's five shifted copies are the rounding re-check's "
           "(results/rep-mixed.csv.gz), checked to reproduce bit for bit (results/f11-ucf-repro.csv). Scores: min(answer, "
           "last iterate), plain scoring on both sides (audit_shift), floor 2e-15 x range (rel2) and 1e-15 (abs).\n"]
    rep = pd.read_csv(source("f11-ucf-repro.csv"))
    out.append(f"Reproduction check: {int(rep.identical.sum())} of {len(rep)} recorded UCF copies "
               f"({', '.join(sorted(rep.game.unique()))}) equal this round's audit_shift's bit for bit.\n")
    sets = pd.read_csv(source("f11-gate-sets.csv"))
    for variant, closed in (("a", "below"), ("b", "above")):
        shut = set(sets[sets["class"] == closed].game)
        free = [g for g in games if g not in shut]
        x = d[d.game.isin(free) & d.scale.isin(["1"]) & d.rule.isin(["ucf", variant])]
        p = x.pivot_table(index=["game", "copy"], columns="rule", values=["nash_conv", "nash_conv_last"])
        same = bool(((p["nash_conv"]["ucf"] == p["nash_conv"][variant]) & (p["nash_conv_last"]["ucf"] == p["nash_conv_last"][variant])).all())
        out.append(f"Check: ({variant}) closes no infoset on {len(free)} games ({', '.join(f'`{g}`' for g in free) or 'none'}); "
                   f"there its five copies equal UCF's bit for bit: {same if free else '-'}.\n")
    paced = pd.read_csv(source("f11-gate-paced.csv"))
    quiet = set(paced.groupby("game").shrinks.sum().loc[lambda t: t == 0].index)
    for variant in ("a", "b"):
        x = d[d.scale.isin(["1"]) & d.rule.isin(["ucf", variant])]
        p = x.pivot_table(index=["game", "copy"], columns="rule", values=["nash_conv", "nash_conv_last"])
        eq = ((p["nash_conv"]["ucf"] == p["nash_conv"][variant]) & (p["nash_conv_last"]["ucf"] == p["nash_conv_last"][variant]))
        first = eq.xs(eq.index.get_level_values("copy").min(), level="copy")
        out.append(f"Check: ({variant}) equals UCF bit for bit in the unshifted copy on all {int(first[list(quiet)].sum())} of the "
                   f"{len(quiet)} games where UCF's pace never shrinks there (results/f11-gate-paced.csv), and on "
                   f"{int(first.drop(list(quiet)).sum())} of the other {len(first) - len(quiet)}; in all five copies on "
                   f"{int(eq.groupby(level='game').all().sum())} of {len(first)} games.\n")
    v, _ = verdict(d, games)
    out.append("## Verdict numbers\n\n" + v + "\n")
    t = pair_table(d, games, ["1"])
    out.append("## Five shifted copies\n\n" + markdown(t, list(t.columns)) + "\n")
    t = pair_table(d, games, ["1", "1.0000000001"])
    out.append("## Ten copies (five shifted, five shifted on the game scaled by 1.0000000001)\n\n" + markdown(t, list(t.columns)) + "\n")
    t = pair_table(d, games, ["1"], cols=("answer_rel2",))
    out.append("## Check: the answer alone (not the better of answer and last iterate), five copies, rel2\n\n"
               + markdown(t, list(t.columns)) + "\n")
    out.append("## Per-game gaps, five shifted copies, rel2\n\n" + gaps(d, games, ["1"]) + "\n")
    head, t, cls = restriction(games)
    out.append("## How much the gate restricts\n\n" + head + "\n\n" + markdown(t, list(t.columns)) + "\n\nBy class:\n\n"
               + markdown(cls, list(cls.columns)) + "\n")
    s = pd.read_csv(source("f11-gate-sets.csv"))
    med_inf = s.groupby("game")["median"].first()
    out.append(f"Classes: {', '.join(f'{k} {v}' for k, v in s['class'].value_counts().items())} of the infosets topic 02 measured "
               f"(two actions or more). Games whose median is the all-free value (so (a) closes nothing there): "
               f"{', '.join(f'`{g}`' for g in med_inf[np.isinf(med_inf)].index) or 'none'}.\n")
    (RESULTS / "f11-gate.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
