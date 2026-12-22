"""Next-rule experiment B (topic 10): GTPOOL on the wider sets, a coin in place of its test, and its
growth on the half-prediction rules

    python analysis/n10_tables.py     # writes results/n10-tables.md, n10-verdicts.csv, n10-counts.csv, n10-games.csv

Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse, G = /pacegrow:8:10:4/pacegrowtest:20:1.5:10:pooled:double):
  UCF      pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  GTPOOL   UCF with G before the restarts
  RANDOM   GTPOOL with a seeded coin for the test's verdict, P per game = GTPOOL's keep share there
  OWN      the same with P per infoset (three games)
  NEW, NEWCF, NEW+G, NEWCF+G   experiment A's rules, without and with G

Copies (the game scaled by K = 1 + k 1e-10, k = 0, 1, -1, 2, -2, `lab run --jobs 1`, precise, unless said):
  GTPOOL, RANDOM   results/n10-gtlong, n10-randlong (the 69 at 50,000; 5 copies, 3 on 7 of the heavy 8) and
                   n10-gthalfb, n10-randhalfb (half B at 5,000; 5 copies)
  OWN              results/n10-own (the two growth games and signal:seed=34 at 50,000; 5 copies)
  NEWCF+G, NEW+G   results/n10-combo, n10-combonew (the 15 at 50,000; 5 copies)
  UCF, NEW, NEWCF  as experiment A assembled them (analysis/n16_tables.py data_69, half_data): UCF is the
                   re-check's shifted copies (plain scoring; 1-5 copies on the heavy 8), NEW and NEWCF
                   results/n16-long69 plus n10-base (k = 2, -2 on the one of the 15 that is a heavy game)
  GROW             UCF + /pacegrow:8:10:1.5 (topic 14), its copies from f14-growref and f10-grow
  "UCF, pooled"    UCF's copies with topic 10 follow-up 1's five precise ones (f10-ucf) added on its 16 games

Scores: log10 min(answer, last iterate) NashConv at the budget, floored first: rel2 = 2e-15 x range decides,
abs = 1e-15 alongside. Ratios: geometric mean over games of the first arm's NashConv over the second's,
5-95% band over 20,000 draws of one copy per game and arm (analysis/rep2_tables.py compare). A game is won in
every copy when the first arm's worst copy beats the second's best by more than 0.01. Gaps are per game, in
orders: the first arm's mean over copies less the second's (positive: the first is worse).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n16_tables as a16  # noqa: E402  (experiment A's assembly; loads f16_common with experiments/ on the path)

fc = a16.fc
ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("n10_runs_mod", ROOT / "experiments" / "n10_runs.py")
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)

GROW2, S34, FROZEN12, FIFTEEN, NAMED = nb.GROW2, nb.S34, nb.FROZEN12, nb.FIFTEEN, nb.NAMED
TOL = 0.01
GROW = nb.UCF.replace("/restart-avg", "/pacegrow:8:10:1.5/restart-avg", 1)
APART = 1.5  # kept growths per copy: "differ a lot" (fixed before the runs)


def new_runs(name, budget):
    if not fc.source(name).exists():
        return pd.DataFrame()
    d = fc.finals(fc.read(name), budget)
    d["rule"] = d.rule.map(nb.name_of)
    d["source"] = name
    return d


def data_69():
    old = a16.data_69()
    old = old[old.rule.isin(["UCF", "UNDO", "STEP4", "NEW", "NEWCF"])]
    f10 = new_runs("f10-ucf.csv", 50_000)
    pooled = pd.concat([old[old.rule == "UCF"], f10[old.columns]]).assign(rule="UCF, pooled")
    parts = [old, pooled] + [new_runs(f"n10-{p}.csv", 50_000) for p in ("gtlong", "randlong", "own", "base", "combo", "combonew")]
    return a16.frame(parts)


def data_b():
    b = fc.halves()[1]
    old = a16.half_data("B", b)
    old = old[old.rule.isin(["UCF", "UNDO", "STEP4", "NEW", "NEWCF"])]
    return a16.frame([old, new_runs("n10-gthalfb.csv", 5000), new_runs("n10-randhalfb.csv", 5000)])


# ---------------------------------------------------------------- comparisons

def outcomes(d, games, a, b, floor="rel2"):
    """games a wins, loses, and is 10x behind on, in every copy; and by medians"""
    out = {"win": [], "lose": [], "ten": [], "med_win": 0, "med_lose": 0, "floor": 0}
    for g in games:
        x, y = d[(d.game == g) & (d.rule == a)], d[(d.game == g) & (d.rule == b)]
        if not (len(x) and len(y)):
            continue
        if ((x.rel2 - np.log10(2e-15 * x["range"])) < 1e-9).all() and ((y.rel2 - np.log10(2e-15 * y["range"])) < 1e-9).all():
            out["floor"] += 1
        x, y = x[floor], y[floor]
        if x.max() < y.min() - TOL:
            out["win"].append(g)
        if x.min() > y.max() + TOL:
            out["lose"].append(g)
        if x.min() > y.max() + 1:
            out["ten"].append(g)
        out["med_win"] += x.median() < y.median() - TOL
        out["med_lose"] += x.median() > y.median() + TOL
    return out


def without_largest(d, games, a, b, floor="rel2", k=3):
    """the ratio without the k games with the largest gaps by absolute size, whichever way they point"""
    gp = a16.gaps(d, games, a, b, floor)
    drop = list(gp.abs().sort_values(ascending=False).index[:k])
    return drop, a16.cmp(d, [g for g in gp.index if g not in drop], a, b, floor)


def ratio(c):
    return a16.ratio_cell(c)


def mean_interval(d, games, a, b, floor="rel2", draws=4000):
    """2.5-97.5% interval of the ratio of the means over copies: copies resampled with replacement within each game and
    arm, games fixed. Narrower than the 5-95% band, which is the spread of single-copy comparisons. Not in the
    predictions; with 3-5 copies it is, if anything, too narrow"""
    rng = np.random.default_rng(20261222)
    x = [(d[(d.game == g) & (d.rule == a)][floor].to_numpy(), d[(d.game == g) & (d.rule == b)][floor].to_numpy()) for g in games]
    x = [(u, v) for u, v in x if len(u) and len(v)]
    m = sum(rng.choice(u, (draws, len(u))).mean(axis=1) - rng.choice(v, (draws, len(v))).mean(axis=1) for u, v in x) / len(x)
    return 10 ** np.percentile(m, 2.5), 10 ** np.percentile(m, 97.5)


VERDICTS = []


def section(d, sets, a, b, budget):
    """one comparison over the sets: a table, then the largest gaps both ways per set"""
    out = [f"### {a} / {b} at {budget:,}", "",
           "| set | games | rel2 (5-95%) | abs (5-95%) | band width (rel2) | interval of the mean over copies (rel2) | without the 3 largest gaps (rel2) | wins / losses in every copy | by medians "
           "| 10x behind in every copy | both at the rel2 floor in every copy | copies (first; second) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    notes = []
    for label, games in sets:
        c2, c1 = a16.cmp(d, games, a, b, "rel2"), a16.cmp(d, games, a, b, "abs")
        if c2 is None:
            continue
        o = outcomes(d, games, a, b)
        drop, w = without_largest(d, games, a, b) if c2["n"] > 4 else ([], None)
        mi = mean_interval(d, games, a, b)
        out.append(f"| {label} | {c2['n']} | {ratio(c2)} | {ratio(c1)} | {10 ** (c2['hi'] - c2['lo']):.3g}x | {mi[0]:.3g}-{mi[1]:.3g} | {ratio(w)} | {len(o['win'])} / {len(o['lose'])} | "
                   f"{o['med_win']} / {o['med_lose']} | {len(o['ten'])} | {o['floor']} | {fc.copies_per_game(d, a, games)}; {fc.copies_per_game(d, b, games)} |")
        gp = a16.gaps(d, games, a, b, "rel2")
        behind = ", ".join(f"`{g}` {v:+.2f}" for g, v in gp[::-1].head(4).items() if v > TOL) or "none"
        ahead = ", ".join(f"`{g}` {v:+.2f}" for g, v in gp.head(4).items() if v < -TOL) or "none"
        notes.append(f"- {label}: furthest behind on {behind}; furthest ahead on {ahead}." +
                     (f" Dropped as the 3 largest gaps: {', '.join(f'`{g}`' for g in drop)}." if drop else "") +
                     (f" Wins in every copy: {', '.join(f'`{g}`' for g in o['win']) or 'none'}. Losses in every copy: "
                      f"{', '.join(f'`{g}`' for g in o['lose']) or 'none'}."))
        VERDICTS.append(dict(first=a, second=b, budget=budget, set=label, games=c2["n"], ratio=10 ** c2["allmean"], lo=10 ** c2["lo"], hi=10 ** c2["hi"],
                             abs_ratio=10 ** c1["allmean"], abs_lo=10 ** c1["lo"], abs_hi=10 ** c1["hi"],
                             without3=10 ** w["allmean"] if w else np.nan, without3_lo=10 ** w["lo"] if w else np.nan, without3_hi=10 ** w["hi"] if w else np.nan,
                             mean_lo=mi[0], mean_hi=mi[1], wins=len(o["win"]), losses=len(o["lose"]), ten_behind=len(o["ten"]), win_games=" ".join(o["win"]), lose_games=" ".join(o["lose"])))
    return out + [""] + notes + [""]


# ---------------------------------------------------------------- reproduction and counts

def reproduction():
    """follow-up 1's 80 GTPOOL runs (f10-gtpool, lab-8f277c3+f10.exe) against this round's"""
    old, new = fc.read("f10-gtpool.csv"), fc.read("n10-gtlong.csv")
    cols = ["steps", "touches", "nash_conv", "nash_conv_last"]
    same = differ = 0
    for (g, r), x in old.groupby(["game", "rule"]):
        y = new[(new.game == g) & (new.rule == r)]
        ok = len(x) == len(y) and (x.sort_values("steps")[cols].to_numpy() == y.sort_values("steps")[cols].to_numpy()).all()
        same, differ = same + bool(ok), differ + (not ok)
    return [f"Follow-up 1's GTPOOL runs (`f10-gtpool.csv.gz`), rerun with this round's binary: {same} of {same + differ} identical at every checkpoint "
            "(steps, touches, both NashConvs, to the last bit).", ""]


def growth(names):
    """per game and arm: growths per copy (mean), and the pooled keep rate"""
    parts = []
    for n in names:
        if fc.source(f"n10-{n}-growth.csv").exists():
            parts.append(fc.read(f"n10-{n}-growth.csv"))
    g = pd.concat(parts, ignore_index=True)
    g["base"] = [fc.base_and_scale(x)[0] for x in g.game]
    t = g.groupby(["base", "arm"]).agg(copies=("game", "size"), grown=("grown", "mean"), kept=("kept", "mean"), undone=("undone", "mean"),
                                       still=("still", "mean"), ended=("ended", "mean"), held=("held", "mean"), grew=("grew", "mean"),
                                       kept_min=("kept", "min"), kept_max=("kept", "max")).reset_index()
    t["rate"] = t.kept / (t.kept + t.undone).where(lambda v: v > 0)
    return t


def count_table(t, games, arms, p=None):
    rows = ["| game | arm | copies | started | kept (lowest-highest copy) | undone | ended by a restart | keep rate | P given | infosets that grew | held |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in games:
        for a in arms:
            x = t[(t.base == g) & (t.arm == a)]
            if not len(x):
                continue
            x = x.iloc[0]
            given = f"{p[g]:g}" if p and a == "RANDOM" and g in p else ("per infoset" if a == "OWN" else "-")
            rows.append(f"| `{g}` | {a} | {x.copies} | {x.grown:,.0f} | {x.kept:,.0f} ({x.kept_min:,}-{x.kept_max:,}) | {x.undone:,.0f} | {x.ended:,.0f} | "
                        f"{x.rate:.3f} | {given} | {x.grew:,.0f} | {x.held:.4g} |")
    return rows


def count_sets(t, sets, arms):
    rows = ["| set | arm | games | started | kept | undone | keep rate (pooled) | games where the two arms' kept counts are more than "
            f"{APART}x apart (coin more / test more) | median over games of kept, coin over test |", "|---|---|---|---|---|---|---|---|---|"]
    for label, games in sets:
        w = t[t.base.isin(games)].pivot(index="base", columns="arm", values="kept")
        for a in arms:
            x = t[t.base.isin(games) & (t.arm == a)]
            if not len(x):
                continue
            apart, med = "-", "-"
            if a == "RANDOM" and "GTPOOL" in w:
                r = (w["RANDOM"] + 1e-9) / (w["GTPOOL"] + 1e-9)
                r = r[(w["RANDOM"] > 0) | (w["GTPOOL"] > 0)]
                apart, med = f"{int((r > APART).sum())} / {int((r < 1 / APART).sum())} of {len(r)}", f"{r.median():.3g}"
            rows.append(f"| {label} | {a} | {len(x)} | {x.grown.sum():,.0f} | {x.kept.sum():,.0f} | {x.undone.sum():,.0f} | "
                        f"{x.kept.sum() / max((x.kept + x.undone).sum(), 1e-9):.3f} | {apart} | {med} |")
    return rows


def concentration(part, games, arms):
    """how the undos spread over infosets: the share of undos on the tenth of the growing infosets with the most"""
    if not fc.source(f"n10-{part}-infosets.csv").exists():
        return []
    d = fc.read(f"n10-{part}-infosets.csv")
    d["base"] = [fc.base_and_scale(x)[0] for x in d.game]
    rows = []
    for g in games:
        for a in arms:
            x = d[(d.base == g) & (d.arm == a)]
            if not len(x):
                continue
            s = []
            for _, y in x.groupby("game"):
                u = np.sort(y.undone.to_numpy())[::-1]
                n = max(1, int(np.ceil(len(u) / 10)))
                s.append((u[:n].sum() / max(u.sum(), 1), (y.undone == 0).mean(), y.block.max() / 10, y.undone.max()))
            m = np.mean(s, axis=0)
            rows.append(f"| `{g}` | {a} | {m[0]:.2f} | {m[1]:.2f} | {m[3]:.1f} | {m[2]:.0f} |")
    return rows


def shared(d, db, long, half, games, arms):
    """the games in both sets: each arm's gap to UCF at 5,000 and at 50,000, and whether a game's growth goes with its gap"""
    from scipy.stats import spearmanr
    out = [f"The {len(games)} games of half B that are among the 69, each arm against UCF at both budgets (rel2):", "",
           "| arm | ratio at 5,000 | ratio at 50,000 | games an order or more behind in the mean at 5,000 | of those, still so at 50,000 | games an order or more behind at 50,000 only |",
           "|---|---|---|---|---|---|"]
    lists = []
    for a in arms:
        g5, g50 = a16.gaps(db, games, a, "UCF", "rel2"), a16.gaps(d, games, a, "UCF", "rel2")
        early, late = set(g5.index[g5 >= 1]), set(g50.index[g50 >= 1])
        out.append(f"| {a} | {ratio(a16.cmp(db, games, a, 'UCF', 'rel2'))} | {ratio(a16.cmp(d, games, a, 'UCF', 'rel2'))} | {len(early)} | {len(early & late)} | {len(late - early)} |")
        lists.append(f"- {a}, gap at 5,000 and at 50,000: " + "; ".join(f"`{g}` {g5[g]:+.2f}, {g50[g]:+.2f}" for g in g5.sort_values(ascending=False).index if g in early | late) + ".")
    out += [""] + lists + ["", "Across games, Spearman correlation of the gap to UCF with GTPOOL's growth there (held; kept per copy):", ""]
    for label, dd, t, gs in (("the 69 at 50,000", d, long, fc.stalled()), ("half B at 5,000", db, half, fc.halves()[1])):
        x = t[t.arm == "GTPOOL"].set_index("base").join(a16.gaps(dd, gs, "GTPOOL", "UCF", "rel2").rename("gap"), how="inner")
        r = [spearmanr(x[c], x.gap) for c in ("held", "kept")]
        out.append(f"- {label} ({len(x)} games): held {r[0].statistic:+.2f} (p {r[0].pvalue:.2g}); kept {r[1].statistic:+.2f} (p {r[1].pvalue:.2g}).")
    return out + [""]


def at_floor(d, games, arms):
    """per arm: games with every copy at the rel2 floor, and copies above it"""
    rows = ["| arm | games with every copy at the rel2 floor | copies above it |", "|---|---|---|"]
    for a in arms:
        x = d[(d.rule == a) & d.game.isin(games)]
        up = (x["rel2"] - np.log10(2e-15 * x["range"])) >= 1e-9
        rows.append(f"| {a} | {int((~up).groupby(x.game).all().sum())} of {x.game.nunique()} | {int(up.sum())} of {len(x)} |")
    return rows


def dispersion(sets):
    """whether an arm's verdicts depend on the infoset more than a coin's do: per run, the mean over infosets with 5 or
    more decided growths of (undone - n q)^2 / (n q (1 - q)), q the run's undo share over them (about 1 for a coin; blocks
    make n depend on the verdicts, so RANDOM's own value is the yardstick)"""
    rows = ["| set | games | median over games: GTPOOL | RANDOM | games where GTPOOL's is higher |", "|---|---|---|---|---|"]
    for label, parts, games in sets:
        d = pd.concat([fc.read(f"n10-{p}-infosets.csv") for p in parts], ignore_index=True)
        d["base"] = [fc.base_and_scale(x)[0] for x in d.game]
        d["n"] = d.kept + d.undone
        d = d[(d.n >= 5) & d.base.isin(games)]
        out = []
        for (base, arm, game), x in d.groupby(["base", "arm", "game"]):
            q = x.undone.sum() / x.n.sum()
            if len(x) >= 20 and 0 < q < 1:
                out.append((base, arm, ((x.undone - x.n * q) ** 2 / (x.n * q * (1 - q))).mean()))
        t = pd.DataFrame(out, columns=["base", "arm", "v"]).groupby(["base", "arm"]).v.mean().unstack("arm").dropna()
        rows.append(f"| {label} | {len(t)} | {t.GTPOOL.median():.2f} | {t.RANDOM.median():.2f} | {int((t.GTPOOL > t.RANDOM).sum())} of {len(t)} |")
        if label.startswith("the 69"):
            rows += [f"| `{g}` | 1 | {t.GTPOOL[g]:.2f} | {t.RANDOM[g]:.2f} | |" for g in NAMED if g in t.index]
    return rows


def apart(u, v):
    """-1 if every copy of the first is lower than every copy of the second by more than TOL, 1 the other way, else 0"""
    return -1 if u.max() < v.min() - TOL else 1 if u.min() > v.max() + TOL else 0


def chance(frames, draws=4000):
    """how many games two arms would split in every copy if their copies came from one distribution: copies relabelled at
    random within each game. Not in the predictions"""
    rows = ["| set | games where some copy of either arm is above the floor | games split in every copy, expected from relabelled copies | seen |", "|---|---|---|---|"]
    rng = np.random.default_rng(20261222)
    for label, d, games in frames:
        n, want, seen = 0, 0.0, 0
        for g in games:
            u, v = (d[(d.game == g) & (d.rule == a)].rel2.to_numpy() for a in ("RANDOM", "GTPOOL"))
            x = np.concatenate([u, v])
            if np.ptp(x) < TOL:
                continue
            q = [rng.permutation(x) for _ in range(draws)]
            n, want, seen = n + 1, want + np.mean([apart(y[:len(u)], y[len(u):]) != 0 for y in q]), seen + (apart(u, v) != 0)
        rows.append(f"| {label} | {n} | {want:.2f} | {seen} |")
    return rows


def average_alone(frames):
    """the every-copy verdicts again with the average's NashConv alone (rel2 floor), without the last iterate"""
    rows = ["| comparison | set | every-copy wins and losses | the same on the average alone |", "|---|---|---|---|"]
    for label, d, games, a, b in frames:
        y = np.log10(np.maximum(d.nash_conv, 2e-15 * d["range"]))
        t = [[apart(z[(d.game == g) & (d.rule == a)], z[(d.game == g) & (d.rule == b)]) for z in (d.rel2, y)] for g in games]
        hit = [x for x in t if x[0]]
        rows.append(f"| {a} / {b} | {label} | {len(hit)} | {sum(x[0] == x[1] for x in hit)} |")
    return rows


def cost():
    rows, total = ["| part | runs | process-hours of solving |", "|---|---|---|"], 0.0
    for p in ("gtlong", "gthalfb", "randlong", "randhalfb", "own", "base", "combo", "combonew", "diag"):
        if fc.source(f"n10-{p}.csv").exists():
            s = fc.read(f"n10-{p}.csv").groupby("run_id").seconds.max()
            rows.append(f"| {p} | {len(s)} | {s.sum() / 3600:.2f} |")
            total += s.sum() / 3600
    return rows + [f"| all | | {total:.2f} |"]


# ---------------------------------------------------------------- main

def main():
    st, b = fc.stalled(), fc.halves()[1]
    special = set(GROW2) | set(FROZEN12)
    s69 = [("all 69", st), ("the 67, without the two growth games", [g for g in st if g not in GROW2]), ("the two growth games", GROW2),
           ("the 12 PMU froze", FROZEN12), ("the rest (55)", [g for g in st if g not in special]), ("the 15", FIFTEEN)]
    in12 = [g for g in b if g in FROZEN12]
    sb = [("all 96 (no growth game among them)", b), (f"the {len(in12)} of the 12 in half B", in12), (f"the rest ({len(b) - len(in12)})", [g for g in b if g not in FROZEN12])]
    d, db = data_69(), data_b()
    have = set(d.rule)
    out = ["# Next-rule experiment B: GTPOOL on the wider sets, a coin for its test, growth on the half-prediction rules", "",
           "Written by `analysis/n10_tables.py`:", "", "```"] + "\n\n".join(__doc__.split("\n\n")[2:]).strip().splitlines() + ["```", ""]
    out += ["## Reproduction", ""] + reproduction()

    out += ["## Q1: GTPOOL against UCF", ""] + section(d, s69, "GTPOOL", "UCF", 50_000)
    out += ["With follow-up 1's five precise UCF copies added on its 16 games (a sensitivity row):", ""] + section(d, s69[:4], "GTPOOL", "UCF, pooled", 50_000)
    out += section(db, sb, "GTPOOL", "UCF", 5000)

    long, half = growth(["gtlong", "randlong", "own", "combo", "combonew"]), growth(["gthalfb", "randhalfb"])
    out += ["### The cost at 5,000 and at 50,000", ""] + shared(d, db, long, half, [g for g in b if g in st], [x for x in ("GTPOOL", "RANDOM") if (db.rule == x).any()])

    out += ["## Q2: the three named games at 50,000", ""]
    arms = [x for x in ("UCF", "GTPOOL", "RANDOM", "OWN", "NEW", "NEWCF", "NEW+G", "NEWCF+G") if x in have]
    out += a16.per_game_rows(d, NAMED, arms) + ["", "The same with the abs floor:", ""] + a16.per_game_rows(d, NAMED, arms, "abs") + [""]
    for a in ("GTPOOL", "RANDOM", "OWN"):
        if a in have:
            out += a16.win_rows(d, NAMED, a, "UCF")
    out += ["", "Against UCF's pooled copies (follow-up 1's added):", ""] + a16.win_rows(d, NAMED, "GTPOOL", "UCF, pooled") + [""]

    out += ["## Q3: the coin against the test", "", "The 69 at 50,000:", ""] + at_floor(d, st, ["UCF", "GTPOOL", "RANDOM"]) + ["", "Half B at 5,000:", ""] + \
        at_floor(db, b, ["UCF", "GTPOOL", "RANDOM"]) + [""]
    if "RANDOM" in have:
        out += section(d, s69, "RANDOM", "GTPOOL", 50_000) + section(d, s69, "RANDOM", "UCF", 50_000)
        out += ["Named games, RANDOM against GTPOOL:", ""] + a16.win_rows(d, NAMED, "RANDOM", "GTPOOL") + [""]
    if (db.rule == "RANDOM").any():
        out += section(db, sb, "RANDOM", "GTPOOL", 5000) + section(db, sb, "RANDOM", "UCF", 5000)
    if "RANDOM" in have:
        gr = pd.concat([fc.read("f14-growref.csv"), fc.read("f10-grow.csv")], ignore_index=True)
        gr = fc.finals(gr[gr.rule == GROW], 50_000).assign(rule="GROW", source="f14-growref, f10-grow")
        dg = a16.frame([d[d.rule.isin(["RANDOM", "GTPOOL"])], gr[gr.game.isin(FIFTEEN)]])
        out += ["GROW (topic 14: `/pacegrow:8:10:1.5`, no test; follow-up 1's copies) on the 15. It grows by 1.5, not 4, so the test is not the only difference.", ""]
        for x in ("GTPOOL", "RANDOM"):
            out += section(dg, [("the two growth games", GROW2), ("the 12 PMU froze", FROZEN12)], x, "GROW", 50_000)
    if "OWN" in have:
        out += ["OWN (P per infoset) on the three named games:", ""]
        for o in ("GTPOOL", "RANDOM"):
            out += a16.win_rows(d, NAMED, "OWN", o)
        out += [""] + section(d, [("the two growth games", GROW2), ("the three named games", NAMED)], "OWN", "GTPOOL", 50_000)

    out += ["## Growth counts", "",
            "Per copy (mean over copies): growths started, kept, undone and ended by a restart first; the keep rate is kept over kept + undone. Held: the mean over "
            "infosets and iterations of log10 of the product of growths standing (the pace's later shrinks not counted).", ""]
    pt = pd.read_csv(nb.nr.result_file("n10-p.csv")) if (nb.nr.result_file("n10-p.csv")).exists() else pd.DataFrame(columns=["set", "game", "P", "fallback"])
    pl = {r.game: r.P for r in pt[pt.set == "69"].itertuples()}
    out += ["### The 69 at 50,000 (sums over games of the per-copy means)", ""] + count_sets(long, s69[:5], ["GTPOOL", "RANDOM"]) + [""]
    out += ["### Half B at 5,000", ""] + count_sets(half, sb, ["GTPOOL", "RANDOM"]) + [""]
    for label, t in (("the 69", long), ("half B", half)):
        w = t[t.arm.isin(["GTPOOL", "RANDOM"])].pivot(index="base", columns="arm", values="kept").dropna()
        r = ((w.RANDOM + 1e-9) / (w.GTPOOL + 1e-9))[(w.RANDOM > 0) | (w.GTPOOL > 0)]
        far = r[(r > APART) | (r < 1 / APART)]
        out.append(f"- {label}, more than {APART}x apart in kept growths: " + ("; ".join(f"`{g}` ({w.GTPOOL[g]:.1f} kept by the test, {w.RANDOM[g]:.1f} by the coin)" for g in far.index) or "none") + ".")
    out += ["", "### Does the test's verdict depend on the infoset?", ""] + dispersion([("the 69 at 50,000", ["gtlong", "randlong"], st), ("half B at 5,000", ["gthalfb", "randhalfb"], b)]) + [""]
    kr = long.pivot(index="base", columns="arm", values="rate").loc[FIFTEEN]
    out += [f"Keep rate under half prediction against GTPOOL's, on the 15: NEWCF+G's is higher on {int((kr['NEWCF+G'] > kr['GTPOOL']).sum())} (medians {kr['NEWCF+G'].median():.3f} "
            f"and {kr['GTPOOL'].median():.3f}), NEW+G's on {int((kr['NEW+G'] > kr['GTPOOL']).sum())} (median {kr['NEW+G'].median():.3f}).", ""]
    if len(pt):
        out += ["P per game: " + "; ".join(f"{s}: median {x.P.median():.3f}, range {x.P.min():.3f}-{x.P.max():.3f}, fallback 0.7 on {int(x.fallback.sum())} of {len(x)}"
                                          for s, x in pt.groupby("set")) + " (`results/n10-p.csv`).", ""]
    out += ["### The three named games", ""] + count_table(long, NAMED, ["GTPOOL", "RANDOM", "OWN", "NEWCF+G", "NEW+G"], pl) + [""]
    out += ["### The 12 PMU froze", ""] + count_table(long, FROZEN12, ["GTPOOL", "RANDOM", "NEWCF+G", "NEW+G"], pl) + [""]
    conc = concentration("gtlong", NAMED, ["GTPOOL"]) + concentration("randlong", NAMED, ["RANDOM"]) + concentration("own", NAMED, ["OWN"])
    out += ["### How the undos spread over infosets (mean over copies)", "",
            "| game | arm | share of undos on the tenth of growing infosets with the most | share of growing infosets never undone | most undos at one infoset | "
            "longest block at the end, over the first |", "|---|---|---|---|---|---|"] + conc + [""]

    out += ["## Q4: growth on the half-prediction rules", ""]
    s15 = [("the 15", FIFTEEN), ("the two growth games", GROW2), ("the 12 PMU froze", FROZEN12), ("the 13 without the growth games", [S34] + FROZEN12)]
    for a, o in (("NEWCF+G", "NEWCF"), ("NEW+G", "NEW"), ("NEWCF+G", "UCF"), ("NEW+G", "UCF"), ("NEWCF+G", "GTPOOL"), ("NEW+G", "GTPOOL"), ("NEWCF", "UCF"), ("GTPOOL", "UCF")):
        if a in have and o in have:
            out += section(d, s15, a, o, 50_000)
    out += ["### Per game, the 15 (rel2: lowest / median / highest)", ""] + a16.per_game_rows(d, FIFTEEN, arms) + [""]
    for a, o in (("NEWCF+G", "NEWCF"), ("NEW+G", "NEW")):
        if a in have:
            out += a16.win_rows(d, FIFTEEN, a, o) + [""]
    out += ["## Two checks on the every-copy verdicts", "", "RANDOM against GTPOOL, by chance:", ""] + chance([("the 69 at 50,000", d, st), ("half B at 5,000", db, b)]) + [""]
    out += average_alone([("the 69 at 50,000", d, st, "GTPOOL", "UCF"), ("half B at 5,000", db, b, "GTPOOL", "UCF"), ("the 69 at 50,000", d, st, "RANDOM", "GTPOOL"),
                          ("half B at 5,000", db, b, "RANDOM", "GTPOOL"), ("the 15 at 50,000", d, FIFTEEN, "NEWCF+G", "NEWCF"), ("the 15 at 50,000", d, FIFTEEN, "NEW+G", "NEW")]) + [""]
    out += ["## Cost", ""] + cost() + [""]
    (fc.RESULTS / "n10-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    keep = ["game", "rule", "copy", "source", "nash_conv", "nash_conv_last", "range", "rel2", "abs"]
    for name, frame in (("n10-games.csv", pd.concat([d[keep].assign(set="69 at 50,000"), db[keep].assign(set="half B at 5,000")], ignore_index=True)),
                        ("n10-verdicts.csv", pd.DataFrame(VERDICTS)),
                        ("n10-counts.csv", pd.concat([long.assign(set="69 at 50,000"), half.assign(set="half B at 5,000")], ignore_index=True))):
        frame.to_csv(fc.RESULTS / name, index=False)
        fc.gzip_copy(fc.RESULTS / name)
    print("\n".join(out))


if __name__ == "__main__":
    main()
