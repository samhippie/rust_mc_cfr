"""Topic 11, P3: punishability as the pace's signal against UCF. Reads the runs of
experiments/t11_pace.py and writes results/t11-pace.md.

    python analysis/t11_pace.py

Scores are E9's (analysis/e10.py scores): log10 of the lower of the answer's and the last
iterate's NashConv at the last checkpoint within the budget, floored at 1e-15; a rule's
score against UCF is the geometric mean of the per-game ratios (10^mean difference), with
the count of games 2x worse / 2x better and the worst ratio. Half A chooses C (and, after
the screen, the signal variant); half B and the fresh six report.

Fixed after half A's screen and before any half-B or fresh run: the deciding rule is the
predeclared variant (free) at half A's choice from the predeclared grid, C = 8.85; its
half-B comparison uses exact signals on the 67 LP games and cheap signals on the 29 others
(96 games, "deciding" row). "Level" means a geometric mean against UCF of at most 1.1 on
half B and on the fresh six; "clearly worse" means above 1.5 on either, or 2x-worse games
outnumbering 2x-better ones by 3 or more on half B. The nofree variant at its half-A best
(C = 8.85) is reported beside it as a post-hoc variant, not as the verdict.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402
from curves import markdown  # noqa: E402

RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import t11_pace as run  # noqa: E402

LOG2 = np.log10(2)


def label(rule, signal):
    if "pacepun" not in rule:
        return "UCF"
    c = rule.split("pacepun:")[1].split("/")[0]
    kind = "nofree" if str(signal).endswith("nofree") else "free"
    src = "cheap" if "cheap" in str(signal) else "exact"
    return f"{kind} {src} C={c}"


def load(names, budget):
    frames = []
    for n in names:
        path = RESULTS / f"{n}.csv"
        if not path.exists():
            path = RESULTS / f"{n}.csv.gz"
        if path.exists():
            frames.append(pd.read_csv(path))
    d = pd.concat(frames)
    d["signal"] = d["signal"].fillna("") if "signal" in d else ""
    d["rule"] = [label(r, s) for r, s in zip(d.rule, d.signal)]
    return e10.scores(d, budget)


def compare(s, base="UCF"):
    rows = []
    for c in s.columns:
        if c == base:
            continue
        x = s[[c, base]].dropna()
        dl = x[c] - x[base]
        rows.append({"rule": c, "games": len(x), "geo. mean vs UCF": f"{10 ** dl.mean():.3g}", "median": f"{10 ** dl.median():.3g}",
                     "2x worse": int((dl > LOG2).sum()), "2x better": int((dl < -LOG2).sum()),
                     "worst": f"{10 ** dl.max():.3g}", "best": f"{10 ** dl.min():.3g}",
                     "both at 1e-14 or below": int(((x[c] <= -14) & (x[base] <= -14)).sum())})
    return pd.DataFrame(rows)


def fresh_scores(names):  # noqa: C901
    """the fresh six: UCF from the `lab punish` runs (same rule, same budget; the better of its
    answer and last iterate is what both report) and from E19, the swapped rule from its runs"""
    rows = []
    p = pd.read_csv(source("t11-punish.csv")) if source("t11-punish.csv").exists() else None
    e19 = pd.read_csv(RESULTS / "e19-free-fresh.csv.gz")
    for g, steps in run.FRESH.items():
        row = {"game": g, "steps": steps}
        if p is not None and g in set(p.game):
            row["UCF (punish run)"] = p[p.game == g].nash_conv.iloc[0]
        e = e19[(e19.game == g) & (e19.steps <= steps + 5)]
        if len(e):
            last = e.loc[e.steps.idxmax()]
            row["UCF (E19)"] = min(last.nash_conv, last.nash_conv_last)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("game")
    for n in names:
        path = source(f"{n}.csv")
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d["signal"] = d["signal"].fillna("")
        for (g, rule, sig), x in d.groupby(["game", "rule", "signal"]):
            last = x.loc[x.steps.idxmax()]
            out.loc[g, label(rule, sig)] = min(last.nash_conv, last.nash_conv_last)
    return out


def source(name):
    path = RESULTS / name
    return path if path.exists() else RESULTS / (name + ".gz")


def approximation():
    """the cheap signal against the exact one, on half B's LP games, per infoset"""
    from scipy.stats import spearmanr
    p = pd.read_csv(source("t11-punish.csv"))
    e = pd.read_csv(RESULTS / "t02-infosets.csv.gz")
    e = e[e.profile == "star_int"]
    m = p.merge(e[["game", "player", "infoset", "punish"]], on=["game", "player", "infoset"], suffixes=("_cheap", "_exact"))
    both = m.punish_cheap.notna() & m.punish_exact.notna()
    pooled = spearmanr(m.punish_cheap[both], m.punish_exact[both]).statistic
    per = m[both].groupby("game").apply(lambda d: spearmanr(d.punish_cheap, d.punish_exact).statistic if len(d) > 4 else np.nan)
    r = (m.punish_cheap / m.punish_exact)[both]
    return (f"Cheap against exact punishability, half B's LP games ({m.game.nunique()} games, {len(m)} infosets measured by both): "
            f"Spearman {pooled:+.3f} over the {int(both.sum())} with both defined (median per game {per.median():+.3f}, "
            f"{int(per.notna().sum())} games with more than 4); median ratio {r.median():.3f}, within 2x on {((r > 0.5) & (r < 2)).mean():.0%}. "
            f"All-free in both: {int((m.punish_cheap.isna() & m.punish_exact.isna()).sum())}; all-free only in the cheap one: "
            f"{int((m.punish_cheap.isna() & m.punish_exact.notna()).sum())}; only in the exact one: "
            f"{int((m.punish_cheap.notna() & m.punish_exact.isna()).sum())}. All-free share over all of `lab punish`'s infosets: "
            f"{p.punish.isna().mean():.0%}.\n")


def main():
    a, b = run.halves()
    lp = run.lp_games()
    out = ["# Topic 11, P3: punishability as the pace's signal\n",
           "Written by analysis/t11_pace.py from experiments/t11_pace.py's runs. UCF = `" + run.UCF + "`; the swapped rule "
           "adds `/pacepun:C` (the pace reads C x punishability x range over the infoset's regret sum in place of the fitted "
           "gain over it). 'free': all-free infosets get the flattest value (1e-9 x range), as predeclared; 'nofree': they get "
           "no value (added after half A's screen). 'exact': topic 02's exact punishability at the LP's interior equilibrium; "
           "'cheap': the one-pass version at UCF's own answer after 20,000 iterations (`lab punish`). Scores: E9's, 5,000 "
           "iterations, floor 1e-15; ratios against UCF's own run with the same settings (results/t11-ucf.csv).\n"]
    s = load(["t11-ucf", "t11-screen", "t11-screen2"], run.STEPS)
    sa = s.loc[[g for g in a if g in lp and g in s.index]]
    t = compare(sa)
    out.append(f"## Half A screen ({len(sa)} LP games, exact signals)\n\n" + markdown(t, list(t.columns)) + "\n")
    halfb = sorted({p.name.split(".csv")[0] for p in RESULTS.glob("t11-halfb-*.csv*")})
    if halfb:
        s = load(["t11-ucf"] + halfb, run.STEPS)
        # exact where the LP gives it, cheap elsewhere: the deciding comparison's columns
        for kind in ("free", "nofree"):
            for c in sorted({col.split("C=")[1] for col in s.columns if col.startswith(kind + " ")}):
                ex, ch = f"{kind} exact C={c}", f"{kind} cheap C={c}"
                if ex in s and ch in s:
                    s[f"{kind} exact+cheap C={c}"] = [s.loc[g, ex] if g in lp else s.loc[g, ch] for g in s.index]
        for title, games in [(f"Half B, LP games ({len([g for g in b if g in lp])})", [g for g in b if g in lp]),
                             (f"Half B, non-LP games ({len([g for g in b if g not in lp])}, cheap signals only)", [g for g in b if g not in lp]),
                             ("Half B, all 96", list(b))]:
            x = s.loc[[g for g in games if g in s.index]]
            t = compare(x)
            out.append(f"## {title}\n\n" + markdown(t, list(t.columns)) + "\n")
    if source("t11-punish.csv").exists():
        out.append("## The cheap signal\n\n" + approximation())
    fresh = sorted({p.name.split(".csv")[0] for p in RESULTS.glob("t11-fresh-*.csv*")})
    f = fresh_scores(fresh)
    show = f.reset_index()
    for c in show.columns[2:]:
        show[c] = [f"{v:.3g}" if pd.notna(v) else "-" for v in show[c]]
    out.append("## Fresh six (topic 16's FRESH_SUBSET, at its budgets; better of answer and last iterate)\n\n"
               + markdown(show, list(show.columns)) + "\n")
    refs = ("steps", "UCF", "UCF (punish run)", "UCF (E19)")
    cols = [c for c in f.columns if c not in refs]
    for ref in ("UCF", "UCF (punish run)", "UCF (E19)"):
        if ref not in f or not cols:
            continue
        lines = []
        for c in cols:
            x = f[[c, ref]].dropna()
            dl = lg(x[c]) - lg(x[ref])
            lines.append(f"{c}: geometric mean {10 ** dl.mean():.3g} over {len(x)} games, worst {10 ** dl.max():.3g}, "
                         f"2x worse {int((dl > LOG2).sum())}, 2x better {int((dl < -LOG2).sum())}")
        out.append(f"Fresh six against {ref}: " + "; ".join(lines) + ".\n")
    (RESULTS / "t11-pace.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


def lg(x):
    return np.log10(np.maximum(np.asarray(x, float), 1e-15))


if __name__ == "__main__":
    main()
