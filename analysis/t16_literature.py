"""Tables for topic 16 (experiments/t16_literature.py): results/t16-tables.md

    python analysis/t16_literature.py screen   # half A's screen: writes results/t16-chosen.txt
    python analysis/t16_literature.py          # every table the result files allow; gzips them

Scores are E10's: log10 of the lower NashConv of the answer and the last iterate at the last
checkpoint within the budget, floored at 1e-15. A ratio is 10 to the mean (geometric mean)
or median difference of scores; below 1 means the first rule is the better.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
# the driver has this file's name, so load it by path
_spec = importlib.util.spec_from_file_location("t16_driver", ROOT / "experiments" / "t16_literature.py")
t16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t16)

FLOOR = -15.0
AT_FLOOR = -14.0
PACKED = ["t16-screen.csv", "t16-mixed.csv", "t16-long.csv", "t16-long-events.csv", "t16-hard.csv",
          "t16-hard-events.csv", "t16-fresh.csv", "t16-fresh-events.csv", "t16-check.csv", "t16-mievents.csv",
          "t16-mievents-events.csv", "t16-jobs-lab-1.csv", "t16-jobs-lab-4.csv", "t16-jobs-lab-8.csv", "t16-jobs-head-1.csv",
          "t16-jobs-head-4.csv", "t16-jobs-head-8.csv"]


def csv(name):
    path = RESULTS / name
    if path.exists():
        return pd.read_csv(path)
    if Path(f"{path}.gz").exists():
        return pd.read_csv(f"{path}.gz")
    return None


def scores(d, budget):
    d = d[d.steps <= budget + 5]
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
    score = np.log10(np.maximum(np.minimum(last.nash_conv, last.nash_conv_last), 10 ** FLOOR))
    return last.assign(score=score).pivot_table(index="game", columns="rule", values="score")


def ratio(delta):
    return f"{10 ** delta:.3g}"


def names():
    """short names for the rules, in table order"""
    c = t16.chosen()
    s, t = c["smooth"], c["stable"]
    out = {t16.SAPCFR: "SAPCFR+", t16.SAPDCFR: "SAPCFR+ with PDCFR+'s discount", t16.APCFR: "APCFR+",
           t16.APDCFR: "APDCFR+", t16.IR: "IR-PCFR+", t16.MI: "MI-SPCFR+ (eta 1, as published)",
           t16.MI_LOCAL: "MI-SPCFR+ per infoset (eta 1)",
           t16.smooth(s): f"Smooth PCFR+ (floor {s})", t16.stable(t): f"Stable PCFR+ (level {t})",
           t16.rs_sprm(s): f"Restarted smooth PCFR+ (floor {s})", t16.RPCFR_HALF: "Restarted PCFR+ (1/2)",
           t16.RPCFR_E: "Restarted PCFR+ (1/e)", "pcfr+": "PCFR+", "pdcfr+": "PDCFR+", t16.HALF: "pdcfr+, half prediction",
           t16.UCF: "UCF", "wpcfr+": "APDCFR+'s weights alone (wpcfr+)",
           t16.DCFR15: "DCFR alpha 1.5, floored, predictive (dcfr:1.5:-:2.5+/predict)",
           "dcfr:-:-:2.5+/predict": "PCFR+ with average t^2.5 (dcfr:-:-:2.5+/predict)"}
    if "mi" in c and c["mi"] != "1":
        out[t16.mi(c["mi"])] = f"MI-SPCFR+ (eta {c['mi']}, screened)"
        out[t16.mi(c["mi"], True)] = f"MI-SPCFR+ per infoset (eta {c['mi']})"
    if "rs" in c:
        out[t16.rs_sprm(c["rs"])] = f"Restarted smooth PCFR+ (floor {c['rs']})"
    return out


def compare(p, rule, base):
    """one row: games, geometric-mean and median ratio, shares better and worse by 2%+, worst
    and best ratio, games at the floor (base, rule)"""
    both = p[[rule, base]].dropna()
    d = both[rule] - both[base]
    floor = lambda r: int((both[r] <= AT_FLOOR).sum())  # noqa: E731
    return (len(both), ratio(d.mean()), ratio(d.median()), f"{(d < -0.01).mean():.0%}", f"{(d > 0.01).mean():.0%}",
            ratio(d.max()), ratio(d.min()), f"{floor(base)}, {floor(rule)}")


def table_against(p, rules, base, title):
    nm = names()
    out = [f"| rule | games | gm ratio vs {title} | median | better | worse | worst | best | at floor ({title}, rule) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rules:
        if r in p and r != base:
            out.append("| " + nm.get(r, r) + " | " + " | ".join(str(x) for x in compare(p, r, base)) + " |")
    return out


def screen():
    d = csv("t16-screen.csv")
    a, _ = t16.halves()
    p = scores(d, 5000).loc[lambda x: x.index.isin(a)]
    out = ["## Half A's screen: levels and eta (96 games, 5,000 iterations)", "",
           "| rule | games | mean score | median score | at floor |", "|---|---|---|---|---|"]
    best = {}
    for kind, make, levels in [("smooth", t16.smooth, t16.LEVELS), ("stable", t16.stable, t16.LEVELS), ("mi", t16.mi, t16.ETAS),
                               ("rs", t16.rs_sprm, t16.RS_LEVELS)]:
        means = {}
        for level in levels:
            if make(level) not in p:
                continue
            col = p[make(level)]
            means[level] = col.mean()
            out.append(f"| {make(level)} | {col.count()} | {col.mean():.3f} | {col.median():.3f} | {int((col <= AT_FLOOR).sum())} |")
        if means:
            best[kind] = min(means, key=means.get)
    m = csv("t16-mixed.csv")
    if m is not None:
        q = scores(m[m.rule == "pcfr+"], 5000).loc[lambda x: x.index.isin(a)]
        if "pcfr+" in q and q["pcfr+"].count():
            col = q["pcfr+"]
            out.append(f"| pcfr+ (reference, results/t16-mixed.csv) | {col.count()} | {col.mean():.3f} | {col.median():.3f} | {int((col <= AT_FLOOR).sum())} |")
    out += ["", "Chosen (lowest mean score): " + ", ".join(f"{k} {v}" for k, v in best.items()) + ".", ""]
    (RESULTS / "t16-chosen.txt").write_text("".join(f"{k}={v}\n" for k, v in best.items()))
    return out


def mixed(out):
    d = csv("t16-mixed.csv")
    a, b = t16.halves()
    p = scores(d, 5000)
    pb = p.loc[p.index.isin(b)]
    rules = t16.published()
    out += ["## Half B of the 192 at 5,000 iterations", "",
            "Against UCF:", "", *table_against(pb, rules + t16.REFS[:3] + ["wpcfr+"], t16.UCF, "UCF"), "",
            "Against PCFR+:", "", *table_against(pb, rules + t16.REFS[1:] + ["wpcfr+"], "pcfr+", "PCFR+"), "",
            "Against PDCFR+:", "", *table_against(pb, [t16.SAPDCFR, t16.APDCFR, "wpcfr+", t16.DCFR15, "dcfr:-:-:2.5+/predict", t16.HALF, t16.UCF], "pdcfr+", "PDCFR+"), "",
            "APDCFR+'s weights beside the lab's discounting, against PCFR+:", "",
            *table_against(pb, ["wpcfr+", t16.DCFR15, "dcfr:-:-:2.5+/predict"], "pcfr+", "PCFR+"), ""]
    # UCF's runs here repeat E19's to the bit?
    e19 = csv("e19-free-mixed.csv")
    if e19 is not None:
        q = scores(e19[e19.rule == t16.UCF], 5000)[t16.UCF]
        j = pd.concat([pb[t16.UCF], q], axis=1, join="inner")
        diff = (j.iloc[:, 0] - j.iloc[:, 1]).abs()
        out += [f"UCF on half B against E19's runs (results/e19-free-mixed.csv): {int((diff == 0).sum())} of {len(j)} games repeat the score "
                f"exactly; the others: " + ", ".join(f"{g} {d:.3g}" for g, d in diff[diff > 0].sort_values().items()) + " (log10).", ""]
    jobs = []
    for name in ["lab", "head"]:
        for n in [1, 4, 8]:
            x = csv(f"t16-jobs-{name}-{n}.csv")
            if x is not None:
                jobs.append(x[x.steps == 5000].assign(binary=name, jobs=n))
    if jobs:
        k = pd.concat(jobs)
        k["s"] = np.log10(np.minimum(k.nash_conv, k.nash_conv_last).clip(lower=10 ** FLOOR))
        t = k.pivot_table(index="game", columns=["binary", "jobs"], values="s")
        out += ["UCF's score at 5,000 by binary (this one, lab; HEAD's, head) and --jobs (results/t16-jobs-*.csv):", "",
                "| game | " + " | ".join(f"{b} {n}" for b, n in t.columns) + " |", "|---|" + "---|" * len(t.columns)]
        for g in t.index:
            out.append(f"| {g} | " + " | ".join(f"{v:.4f}" for v in t.loc[g]) + " |")
        same = all((t[("lab", n)] == t[("head", n)]).all() for n in [1, 4, 8] if ("lab", n) in t and ("head", n) in t)
        out += ["", f"- the two binaries agree exactly at every --jobs: {same}", ""]
    # P1
    out += ["### P1: SAPCFR+ against the half prediction", ""]
    for rule in [t16.SAPCFR, t16.SAPDCFR]:
        n, gm, med, better, worse, *_ = compare(pb, rule, t16.HALF)
        d = (pb[rule] - pb[t16.HALF]).dropna().sort_values()
        k = int(round(0.05 * len(d)))
        out.append(f"- {names()[rule]} / pdcfr+ half prediction: {gm} (median {med}, {n} games; better on {better}, worse on {worse}; "
                   f"5% trimmed each side {ratio(d.iloc[k:len(d) - k].mean())}; without the worst game {ratio(d.iloc[:-1].mean())})")
    n, gm, med, *_ = compare(pb, t16.SAPCFR, "pcfr+")
    out.append(f"- SAPCFR+ / PCFR+: {gm} (median {med})")
    n, gm, med, *_ = compare(pb, t16.SAPDCFR, "pdcfr+")
    out.append(f"- SAPCFR+ with PDCFR+'s discount / PDCFR+: {gm} (median {med})")
    out.append("")
    return p


def lp_traits():
    """per game: full reach at the interior equilibrium (every infoset reached with
    probability above 1e-9 under t04's star_int), sharpness (global and face), delta"""
    t4 = csv("t04-infosets.csv")
    t4 = t4[t4.profile == "star_int"]
    reach = t4.groupby("game").reach.min()
    r = pd.DataFrame({"min_reach": reach, "full_reach": reach > 1e-9})
    s = csv("sharpness.csv").set_index("game").sharpness
    f = csv("t02-games.csv").set_index("game").face_sharpness
    t3 = csv("t03-runs.csv")
    delta = t3[t3.rule == "pdcfr+"].set_index("game").delta
    return r.join(s, how="outer").join(f, how="outer").join(delta, how="outer")


def p3(out, p):
    tr = lp_traits()
    d = (p[t16.IR] - p["pcfr+"]).dropna()
    a, b = t16.halves()
    out += ["### P3: IR-PCFR+ against PCFR+ by reach at equilibrium (192 at 5,000, both halves)", "",
            "Full reach: every infoset reached with probability above 1e-9 under the interior equilibrium "
            "(results/t04-infosets.csv.gz, profile star_int); LP games only.", "",
            "| half | group | games | gm ratio IR/PCFR+ | median | IR better | IR worse | both at floor |", "|---|---|---|---|---|---|---|---|"]
    for half, games in [("A", a), ("B", b), ("both", a + b)]:
        x = d[d.index.isin(games)]
        for name, flag in [("full reach", True), ("unreached infosets", False)]:
            g = x[x.index.isin(tr.index[tr.full_reach == flag])]
            both = ((p.loc[g.index, t16.IR] <= AT_FLOOR) & (p.loc[g.index, "pcfr+"] <= AT_FLOOR)).sum()
            out.append(f"| {half} | {name} | {len(g)} | {ratio(g.mean())} | {ratio(g.median())} | {(g < -0.01).mean():.0%} | "
                       f"{(g > 0.01).mean():.0%} | {both} |")
        no = x[~x.index.isin(tr.index[tr.full_reach.notna()])]
        out.append(f"| {half} | not an LP game | {len(no)} | {ratio(no.mean())} | {ratio(no.median())} | {(no < -0.01).mean():.0%} | "
                   f"{(no > 0.01).mean():.0%} | |")
    full = d[d.index.isin(tr.index[tr.full_reach == True])]  # noqa: E712
    part = d[d.index.isin(tr.index[tr.full_reach == False])]  # noqa: E712
    u = mannwhitneyu(full, part)
    out += ["", f"- difference of geometric means (full reach over unreached): {ratio(full.mean() - part.mean())}; "
            f"Mann-Whitney p = {u.pvalue:.3g} (n {len(full)}, {len(part)})", ""]


def p5(out, p):
    tr = lp_traits()
    a, b = t16.halves()
    out += ["### P5: Restarted PCFR+ against PCFR+ by sharpness (192 at 5,000, both halves)", "",
            "Sharpness from results/sharpness.csv (global) and results/t02-games.csv (face_sharpness); LP games only. "
            "Quarters by global sharpness, highest first.", ""]
    for rule in [t16.RPCFR_HALF, t16.RPCFR_E]:
        d = (p[rule] - p["pcfr+"]).dropna()
        j = pd.DataFrame({"d": d, "rule": p[rule], "base": p["pcfr+"]}).join(tr, how="inner").dropna(subset=["sharpness"])
        j["quarter"] = pd.qcut(-j.sharpness.rank(method="first"), 4, labels=["sharpest", "2nd", "3rd", "flattest"])
        out += [f"{names()[rule]}:", "", "| quarter | games | sharpness range | gm ratio vs PCFR+ | median | better | worse | rule at floor | PCFR+ at floor |",
                "|---|---|---|---|---|---|---|---|---|"]
        for q, g in j.groupby("quarter", observed=True):
            out.append(f"| {q} | {len(g)} | {g.sharpness.min():.2g}-{g.sharpness.max():.2g} | {ratio(g.d.mean())} | {ratio(g.d.median())} | "
                       f"{(g.d < -0.01).mean():.0%} | {(g.d > 0.01).mean():.0%} | {int((g.rule <= AT_FLOOR).sum())} | {int((g.base <= AT_FLOOR).sum())} |")
        rows = []
        for half, games in [("A", a), ("B", b), ("both", a + b)]:
            h = j[j.index.isin(games)]
            f = h.dropna(subset=["face_sharpness"])
            rows.append(f"{half} {spearmanr(np.log10(h.sharpness), h.d)[0]:+.2f} (n {len(h)}), face "
                        f"{spearmanr(np.log10(f.face_sharpness.clip(lower=1e-300)), f.d)[0]:+.2f}")
        out += ["", "- Spearman of log10 sharpness with log10(rule/PCFR+) (negative: sharper games gain more): " + "; ".join(rows), ""]


def traits(out, p):
    """which traits sort each rule's gain over PCFR+ on half B"""
    tr = lp_traits()
    _, b = t16.halves()
    out += ["### Traits and the published rules' gains (half B, LP games)", "",
            "Spearman of log10(rule/PCFR+) with log10 sharpness, log10 face sharpness, log10 delta (t03, pdcfr+) and "
            "full reach (1 = full). Negative: the gain grows with the trait.", "",
            "| rule | games | sharpness | face sharpness | delta | full reach |", "|---|---|---|---|---|---|"]
    for rule in t16.published() + [t16.UCF, "pdcfr+"]:
        if rule not in p:
            continue
        d = (p[rule] - p["pcfr+"]).dropna()
        j = pd.DataFrame({"d": d}).join(tr, how="inner")
        j = j[j.index.isin(b)]
        cells = []
        for col, f in [("sharpness", np.log10), ("face_sharpness", lambda v: np.log10(v.clip(lower=1e-300))), ("delta", np.log10),
                       ("full_reach", lambda v: v.astype(float))]:
            k = j.dropna(subset=[col])
            cells.append(f"{spearmanr(f(k[col]), k.d)[0]:+.2f} ({len(k)})" if len(k) > 5 else "")
        out.append(f"| {names()[rule]} | {len(j)} | " + " | ".join(cells) + " |")
    out.append("")


def reused_long():
    """UCF's runs on the 69 (E19) and PCFR+'s and PDCFR+'s (E11)"""
    e19 = csv("e19-free-long.csv")
    e11 = csv("e11-long.csv")
    return pd.concat([e19[e19.rule == t16.UCF], e11[e11.rule.isin(["pcfr+", "pdcfr+"])]])


def floor_log(events, budget):
    """MI's floor per game: the iteration of its last growth, as a share of the budget"""
    e = events[events.kind == "floor-last"]
    return e.assign(share=e.step / budget).set_index(["game", "rule"])[["step", "count", "anchor", "share"]]


def big_set(out, name, budget, title, reused):
    d = csv(f"t16-{name}.csv")
    if d is None:
        return None
    p = scores(pd.concat([d, reused]) if reused is not None else d, budget)
    rules = [r for r in t16.published() if r in p]
    out += [f"## {title}", "", *table_against(p, rules + ["pcfr+", "pdcfr+"], t16.UCF, "UCF"), "",
            "Against PCFR+:", "", *table_against(p, rules + ["pdcfr+", t16.UCF], "pcfr+", "PCFR+"), ""]
    # the published rule nearest UCF
    gaps = {r: (p[r] - p[t16.UCF]).dropna().mean() for r in rules}
    best = min(gaps, key=gaps.get)
    out += [f"- nearest published rule to UCF: {names()[best]}, UCF better by {ratio(gaps[best])} (geometric mean)", ""]
    ev = csv(f"t16-{name}-events.csv")
    if ev is not None and len(ev):
        f = floor_log(ev, budget)
        for rule in [t16.MI, t16.MI_LOCAL]:
            if rule in f.index.get_level_values("rule"):
                x = f.xs(rule, level="rule")
                out.append(f"- {names()[rule]}'s floor: last growth at a median {x.share.median():.1%} of the run; "
                           f"within the first 10% on {(x.share <= 0.1).sum()} of {len(x)} games ({(x.share <= 0.1).mean():.0%}); "
                           f"after half the run on {(x.share > 0.5).sum()}; growths median {x['count'].median():.0f}, "
                           f"final level median {x.anchor.median():.3g}")
        out.append("")
    return p


def mi_floor(out):
    ev = csv("t16-mievents-events.csv")
    if ev is None:
        return
    f = floor_log(ev, 5000)
    out += ["### MI-SPCFR+'s floor on half B (5,000 iterations; results/t16-mievents-events.csv, kind floor-last)", "",
            "| rule | games | last growth, median share of the run | games with the last growth in the first 10% | after half the run | growths, median | final floor, median |",
            "|---|---|---|---|---|---|---|"]
    for rule in sorted(set(f.index.get_level_values("rule"))):
        x = f.xs(rule, level="rule")
        out.append(f"| {names().get(rule, rule)} | {len(x)} | {x.share.median():.1%} | {(x.share <= 0.1).sum()} ({(x.share <= 0.1).mean():.0%}) | "
                   f"{(x.share > 0.5).sum()} | {x['count'].median():.0f} | {x.anchor.median():.3g} |")
    out.append("")


def p4(out, sets):
    out += ["### P4: the two games where the sums need to grow", "",
            "| set | game | " + " | ".join(names()[r] for r in t16.published()) + " | UCF |",
            "|---|---|" + "---|" * (len(t16.published()) + 1)]
    for set_name, p in sets:
        if p is None:
            continue
        for g in ["signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]:
            if g in p.index:
                row = p.loc[g]
                cells = [f"{row[r]:.2f}" if r in row and pd.notna(row[r]) else "" for r in t16.published()]
                present = {r: row[r] for r in t16.published() if r in row and pd.notna(row[r])}
                best = min(present, key=present.get) if present else None
                cells = [f"**{c}**" if r == best else c for r, c in zip(t16.published(), cells)]
                out.append(f"| {set_name} | {g} | " + " | ".join(cells) + f" | {row.get(t16.UCF, np.nan):.2f} |")
    out += ["", "Scores are log10 NashConv; bold is the best published rule on the row.", ""]


def check(out):
    d = csv("t16-check.csv")
    if d is None:
        return
    mine = scores(d, 50_000)
    old = scores(reused_long(), 50_000)
    out += ["## Repeat check (reused runs again with this binary)", "", "| game | rule | t16 | reused |", "|---|---|---|---|"]
    for g in mine.index:
        for r in mine.columns:
            if pd.notna(mine.loc[g, r]):
                out.append(f"| {g} | {names().get(r, r)} | {mine.loc[g, r]:.6f} | {old.loc[g, r]:.6f} |")
    out.append("")


def costs(out):
    out += ["## Cost (sum of each run's seconds at its last checkpoint)", "", "| file | runs | core-hours |", "|---|---|---|"]
    total = 0.0
    for name in ["t16-screen.csv", "t16-mixed.csv", "t16-mievents.csv", "t16-long.csv", "t16-hard.csv", "t16-fresh.csv", "t16-check.csv"]:
        d = csv(name)
        if d is None:
            continue
        last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
        h = last.seconds.sum() / 3600
        total += h
        out.append(f"| {name} | {len(last)} | {h:.2f} |")
    out += [f"| all | | {total:.2f} |", ""]


def main():
    if sys.argv[1:] == ["screen"]:
        print("\n".join(screen()))
        return
    out = ["# Topic 16: the literature's newest rules against UCF", "",
           "Generated by analysis/t16_literature.py from results/t16-*.csv(.gz). Rules: experiments/t16_literature.py.", ""]
    out += screen()
    p = mixed(out)
    p3(out, p)
    p5(out, p)
    traits(out, p)
    reused = reused_long()
    long = big_set(out, "long", 50_000, "The 69 stalled at 50,000 iterations", reused)
    hard_ref = csv("e19-free-hard.csv")
    hard = big_set(out, "hard", 100_000, "The 14 hard at 100,000 iterations", hard_ref[hard_ref.rule == t16.UCF])
    fresh_ref = csv("e19-free-fresh.csv")
    fresh = None
    if csv("t16-fresh.csv") is not None:
        d = pd.concat([csv("t16-fresh.csv"), fresh_ref[fresh_ref.game.isin(t16.FRESH_SUBSET)]])
        parts = [scores(d[d.game == g], b) for g, b in t16.FRESH_SUBSET.items()]
        fresh = pd.concat(parts)
        rules = [r for r in t16.published() + ["pcfr+", "pdcfr+"] if r in fresh]
        out += ["## The fresh big games (subset)", "",
                "The six of the 18 cheapest for UCF in E19, chosen before any run, each at its E14/E15 budget; UCF's runs are E19's.", "",
                *table_against(fresh, rules, t16.UCF, "UCF"), "",
                "| game | " + " | ".join(names()[r] for r in rules) + " | UCF |", "|---|" + "---|" * (len(rules) + 1)]
        for g in fresh.index:
            out.append(f"| {g} | " + " | ".join(f"{fresh.loc[g, r]:.2f}" if pd.notna(fresh.loc[g, r]) else "" for r in rules)
                       + f" | {fresh.loc[g, t16.UCF]:.2f} |")
        out.append("")
        ev = csv("t16-fresh-events.csv")
        if ev is not None and len(ev):
            e = ev[ev.kind == "floor-last"].copy()
            e["share"] = [s / t16.FRESH_SUBSET[g] for g, s in zip(e.game, e.step)]
            for rule in [t16.MI]:
                x = e[e.rule == rule]
                if len(x):
                    out += [f"- {names()[rule]}'s floor on the fresh games: last growth at a median {x.share.median():.1%} of the run; "
                            f"within 10% on {(x.share <= 0.1).sum()} of {len(x)}", ""]
    mi_floor(out)
    p4(out, [("69 at 50,000", long), ("14 at 100,000", hard)])
    check(out)
    costs(out)
    (RESULTS / "t16-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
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
    print((RESULTS / "t16-tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
