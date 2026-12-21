"""Topic 01 follow-ups 1, 2 and 5: results/f01-tables.md

    python analysis/f01_profiles.py

Reads experiments/f01_profiles.py's results/f01-actions.csv, f01-sweep.csv and f01-entropy.csv
(136 LP-solvable mixed games, two rounding copies each) and writes:

1. Follow-up 1: the support guessed at profiles without the plain average's uniform tail
   (CFR+'s linearly weighted average and last iterate, `pdcfr+`'s last iterate and t^5
   average, all at 100 iterations) against the interior equilibrium's (star_int: the union
   of every equilibrium's support), action by action as t01's §2 did, with the extra actions
   broken down by the equilibrium's gap and by their counterfactual reach.
2. Follow-up 2: Spearman (136 games) of gap_near at thresholds 10^-1 to 10^-6 at CFR's
   average after 10 to 10,000 iterations against gap_near at star_int, beside each profile's
   median NashConv over the range; and per game, the error |gap_near - star_int's| against
   the threshold over that game's own NashConv.
3. Follow-up 5: the revealing infosets where belief entropy is higher at star_int than at
   uniform play, against the prior over their histories (chance's reach alone).

Gzips the CSVs it reads.
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PACKED = ["f01-actions.csv", "f01-sweep.csv", "f01-entropy.csv", "f01-reach.csv", "f01-actions-23.csv", "f01-reach-23.csv"]
SUPPORT = 1e-6
BAND = 1e-3
GUESSES = ["cfr100", "plus100", "plus100_last", "pdcfr100", "pdcfr100_avg", "cfr1000"]
NAMES = {"cfr100": "CFR average, 100 (t01's)", "plus100": "CFR+ average (weights t), 100", "plus100_last": "CFR+ last iterate, 100",
         "pdcfr100": "`pdcfr+` last iterate, 100", "pdcfr100_avg": "`pdcfr+` average (weights t^5), 100", "cfr1000": "CFR average, 1,000"}
MARKS = [10, 30, 100, 300, 1000, 3000, 10000]
KS = range(2, 13)


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def spearman(a, b):
    ok = a.notna() & b.notna()
    if ok.sum() < 3 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return np.nan
    return a[ok].rank().corr(b[ok].rank())


def threshold(k):
    return 10 ** (-k / 2)


def label(k):
    t = threshold(k)
    return f"{t:.0e}" if k % 2 == 0 else f"{t:.1e}"


# ---------------------------------------------------------------- follow-up 1


def load_actions():
    """Actions of every copy, with each 100-iteration profile's total reach at the infoset"""
    a = pd.read_csv(source("f01-actions.csv"))
    rc = pd.read_csv(source("f01-reach.csv"))
    extra = RESULTS / "f01-actions-23.csv"
    if extra.exists() or Path(str(extra) + ".gz").exists():
        a = pd.concat([a, pd.read_csv(source("f01-actions-23.csv"))], ignore_index=True)
        rc = pd.concat([rc, pd.read_csv(source("f01-reach-23.csv"))], ignore_index=True)
    key = pd.MultiIndex.from_arrays([a["copy"], a.game, a.infoset])
    for prof in GUESSES:
        if prof == "cfr1000":
            a["reach_cfr1000"] = 1.0  # a plain average plays every action with some probability: it reaches what star_int does
            continue
        r = rc[rc.profile == prof].set_index(["copy", "game", "infoset"]).reach
        a[f"reach_{prof}"] = r.reindex(key).fillna(0.0).values
    return a


def classify(x, prof, ref="star_int", played=1e-3, restrict=True):
    truth = x[f"p_{ref}"] > SUPPORT
    reached = x[f"reach_{prof}"] > 1e-9 if restrict else pd.Series(True, index=x.index)
    guess = x[f"p_{prof}"] > played
    return truth, guess, reached


def supports(out):
    a = load_actions()
    copies = sorted(a["copy"].unique())
    out += ["## Follow-up 1: supports at profiles without the uniform tail", "",
            f"{len(a[a['copy'] == 0])} actions per copy at the infosets the interior equilibrium reaches, in {a.game.nunique()} games. "
            f"An equilibrium plays an action when its probability is above {SUPPORT:g}. The guess: the actions the profile plays "
            "with probability above 1e-3 (t01's §2, P3's literal reading). Missed: in the equilibrium's support, not in the guess. "
            f"Extra: in the guess, not in the support. The band: the equilibrium's gap under {BAND:g} of the payoff range "
            "(a missed action has gap 0 at the equilibrium, so it is in the band by construction). Copies: 0 the game as exported; "
            "1, 2, 3 every payoff shifted by 0.0371, -0.2917 and 0.618 x range (copies 2 and 3 for this follow-up only).", "",
            "A behaviour strategy read off a realisation plan is a uniform fill-in at infosets the player's own plan doesn't reach. "
            "A plain average reaches every infoset the equilibrium does, but a last iterate (and, rarely, a t^5 average) can leave "
            "some unreached, so the main table counts a profile's guess only at infosets its total reach is above 1e-9; the second "
            "table counts every infoset, fill-ins included, as t01's §2 did.", ""]
    rows = {}
    for restrict in (True, False):
        title = ("**Against the interior equilibrium (star_int), at infosets the profile reaches**" if restrict else
                 "**The same at every infoset star_int reaches (fill-ins counted, t01's §2 reading)**")
        out += [title, "", "| Profile | Copy | Actions the profile doesn't reach (star_int plays) | Misclassified | Missed | Extra | "
                "Misclassified in band | Extra in band | Extra under 1e-6 |", "|---|---|---|---|---|---|---|---|---|"]
        for prof in GUESSES:
            for copy in copies:
                x = a[a["copy"] == copy]
                truth, guess, reached = classify(x, prof, restrict=restrict)
                gap = x.gap_star_int
                wrong, missed, extra = (truth != guess) & reached, truth & ~guess & reached, guess & ~truth & reached
                band = gap < BAND
                r = {"unreached": int((~reached).sum()), "unreached_played": int((~reached & truth).sum()), "wrong": int(wrong.sum()),
                     "missed": int(missed.sum()), "extra": int(extra.sum()),
                     "wrong_band": (wrong & band).sum() / max(wrong.sum(), 1), "extra_band": (extra & band).sum() / max(extra.sum(), 1),
                     "extra_tie": (extra & (gap < 1e-6)).sum() / max(extra.sum(), 1)}
                rows[(restrict, prof, copy)] = r
                out.append(f"| {NAMES[prof]} | {copy} | {r['unreached']} ({r['unreached_played']}) | {r['wrong']} | {r['missed']} | "
                           f"{r['extra']} | {r['wrong_band']:.1%} | {r['extra_band']:.1%} | {r['extra_tie']:.1%} |")
        out.append("")
    out += ["**Extra actions in the band, over the copies** (at infosets the profile reaches)", "",
            "| Profile | " + " | ".join(f"copy {c}" for c in copies) + " | Lowest | Highest | Extra actions, all copies |",
            "|---|" + "---|" * (len(copies) + 3)]
    for prof in GUESSES:
        v = [rows[(True, prof, c)]["extra_band"] for c in copies]
        n = sum(rows[(True, prof, c)]["extra"] for c in copies)
        nb = sum(rows[(True, prof, c)]["extra_band"] * rows[(True, prof, c)]["extra"] for c in copies)
        out.append(f"| {NAMES[prof]} | " + " | ".join(f"{u:.1%}" for u in v) + f" | {min(v):.1%} | {max(v):.1%} | {n} ({nb / max(n, 1):.1%} in band) |")
    out.append("")
    # against the vertex, for reference
    out += ["**Against the LP vertex (star) instead** (copy 0, at infosets the profile reaches; the vertex leaves out actions other "
            "equilibria play, so its extra actions include ties)", "",
            "| Profile | Missed | Extra | Extra in band | Extra under 1e-6 |", "|---|---|---|---|---|"]
    x = a[a["copy"] == 0]
    for prof in GUESSES:
        truth, guess, reached = classify(x, prof, ref="star")
        missed, extra = truth & ~guess & reached, guess & ~truth & reached
        out.append(f"| {NAMES[prof]} | {int(missed.sum())} | {int(extra.sum())} | {(extra & (x.gap_star < BAND)).sum() / max(extra.sum(), 1):.1%} | "
                   f"{(extra & (x.gap_star < 1e-6)).sum() / max(extra.sum(), 1):.1%} |")
    out.append("")
    edges = [0, 1e-6, 1e-3, 1e-2, 0.1, np.inf]
    out += ["**The interior equilibrium's gap at the extra actions** (share of each profile's extra actions in each band; copy 0, "
            "infosets the profile reaches)", "",
            "| Profile | Extra | < 1e-6 | 1e-6 to 1e-3 | 1e-3 to 1e-2 | 1e-2 to 0.1 | ≥ 0.1 |", "|---|---|---|---|---|---|---|"]
    for prof in GUESSES:
        truth, guess, reached = classify(x, prof)
        g = x.gap_star_int[guess & ~truth & reached]
        h = np.histogram(np.maximum(g, 0), bins=edges)[0] / max(len(g), 1)
        out.append(f"| {NAMES[prof]} | {len(g)} | " + " | ".join(f"{v:.0%}" for v in h) + " |")
    out.append("")
    wedges = [0, 1e-3, 1e-2, 0.1, np.inf]
    out += ["**Where the extra actions are** (copy 0, infosets the profile reaches): the counterfactual reach W of their infoset at "
            "star_int (chance's and the opponent's), the reach-weighted gap W x gap (the scale of the regret an iteration adds "
            "against the action), and the probability the profile gives them", "",
            "| Profile | Extra | W < 1e-3 | 1e-3 to 1e-2 | 1e-2 to 0.1 | W ≥ 0.1 | W x gap < 1e-3 | Median probability | Above 0.1 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for prof in GUESSES:
        truth, guess, reached = classify(x, prof)
        sel = guess & ~truth & reached
        w = x.cf_reach_star_int[sel]
        h = np.histogram(w, bins=wedges)[0] / max(sel.sum(), 1)
        wg = (w * np.maximum(x.gap_star_int[sel], 0) < 1e-3).mean()
        pp = x[f"p_{prof}"][sel]
        out.append(f"| {NAMES[prof]} | {int(sel.sum())} | " + " | ".join(f"{v:.0%}" for v in h) +
                   f" | {wg:.0%} | {pp.median():.3f} | {(pp > 0.1).mean():.0%} |")
    out.append("")
    out += ["**The guess at 1e-2** (copy 0; star_int; infosets the profile reaches)", "", "| Profile | Missed | Extra | Extra in band |",
            "|---|---|---|---|"]
    for prof in GUESSES:
        truth, guess, reached = classify(x, prof, played=1e-2)
        missed, extra = truth & ~guess & reached, guess & ~truth & reached
        out.append(f"| {NAMES[prof]} | {int(missed.sum())} | {int(extra.sum())} | "
                   f"{(extra & (x.gap_star_int < BAND)).sum() / max(extra.sum(), 1):.1%} |")
    out.append("")
    return rows


# ---------------------------------------------------------------- follow-up 2


def sweep(out):
    s = pd.read_csv(source("f01-sweep.csv"))
    out += ["## Follow-up 2: the gap_near threshold against iterations", "",
            "gap_near at threshold τ: the share of gaps (every action but one best one, at infosets the profile reaches above 1e-9, "
            "over the payoff range) below τ. Spearman over the 136 games between plain CFR's average after N iterations and the "
            "interior equilibrium (star_int), at the same τ. The prediction: ≥ 0.7 wherever τ is at least the profile's median "
            "NashConv over the range (cells marked **bold**), ≤ 0.5 where τ is 10 times below it or more (cells marked _italic_).", ""]
    cells = {}
    for copy in (0, 1):
        x = s[s["copy"] == copy]
        star = x[x.profile == "star_int"].set_index("game")
        med = {n: x[x.profile == f"cfr{n}"].nash_conv.median() for n in MARKS}
        out += [f"**Copy {copy}**", "", "| τ | " + " | ".join(f"cfr{n}" for n in MARKS) + " |", "|---|" + "---|" * len(MARKS),
                "| median NashConv | " + " | ".join(f"{med[n]:.1e}" for n in MARKS) + " |"]
        for k in KS:
            row = []
            for n in MARKS:
                p = x[x.profile == f"cfr{n}"].set_index("game")
                r = spearman(p[f"near_{k}"], star[f"near_{k}"])
                cls = "above" if threshold(k) >= med[n] else ("below10" if threshold(k) <= med[n] / 10 else "between")
                cells[(copy, k, n)] = (r, cls)
                txt = f"{r:+.2f}" if np.isfinite(r) else "n/a"
                row.append(f"**{txt}**" if cls == "above" else f"_{txt}_" if cls == "below10" else txt)
            out.append(f"| {label(k)} | " + " | ".join(row) + " |")
        out.append("")
    out += ["**The prediction cell by cell** (thresholds 1e-1 to 1e-5, as the follow-up set them; and 1e-1 to 1e-6 with the half "
            "decades)", "", "| Copy | Thresholds | Cells with τ ≥ median NashConv | ... of them ≥ 0.7 | Lowest | Cells with τ ≤ median / 10 | "
            "... of them ≤ 0.5 | Highest |", "|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for copy in (0, 1):
        for name, ks in [("decades 1e-1 to 1e-5", [2, 4, 6, 8, 10]), ("all, 1e-1 to 1e-6", list(KS))]:
            above = [cells[(copy, k, n)][0] for k in ks for n in MARKS if cells[(copy, k, n)][1] == "above"]
            below = [cells[(copy, k, n)][0] for k in ks for n in MARKS if cells[(copy, k, n)][1] == "below10"]
            above_f = [v for v in above if np.isfinite(v)]
            below_f = [v for v in below if np.isfinite(v)]
            verdict[(copy, name)] = (above, below)
            out.append(f"| {copy} | {name} | {len(above)} | {sum(v >= 0.7 for v in above_f)} | {min(above_f):+.2f} | {len(below)} | "
                       f"{sum(v <= 0.5 for v in below_f)} | {max(below_f) if below_f else np.nan:+.2f} |")
    out.append("")
    # the cells by tau over the profile's median NashConv
    out += ["**The cells by τ over the profile's median NashConv** (all 77 cells per copy: Spearman's lowest, median and highest)", "",
            "| τ / median NashConv | Copy 0: cells | lowest | median | highest | Copy 1: lowest | median | highest |", "|---|---|---|---|---|---|---|---|"]
    edges = [0, 0.1, 0.3, 1, 2, 3, 10, np.inf]
    meds = {c: {n: s[(s["copy"] == c) & (s.profile == f"cfr{n}")].nash_conv.median() for n in MARKS} for c in (0, 1)}
    for lo, hi in zip(edges[:-1], edges[1:]):
        cells_c = []
        for c in (0, 1):
            v = [cells[(c, k, n)][0] for k in KS for n in MARKS if lo <= threshold(k) / meds[c][n] < hi and np.isfinite(cells[(c, k, n)][0])]
            cells_c.append(v)
        out.append(f"| {lo:g} to {hi:g} | {len(cells_c[0])} | " + " | ".join(
            f"{min(v):+.2f} | {np.median(v):+.2f} | {max(v):+.2f}" if v else " | | " for v in cells_c) + " |")
    out.append("")
    # per game: does a profile resolve gaps down to its own NashConv?
    out += ["**Per game: the error against the threshold over the game's own NashConv** (copy 0; all seven CFR averages pooled; "
            "|gap_near at the profile − at star_int|, and how often the profile's gap_near is within 0.05 of star_int's)", "",
            "| τ / NashConv | Cells | Median error | 90th percentile | Within 0.05 |", "|---|---|---|---|---|"]
    x = s[s["copy"] == 0]
    star = x[x.profile == "star_int"].set_index("game")
    recs = []
    for n in MARKS:
        p = x[x.profile == f"cfr{n}"].set_index("game")
        for k in KS:
            ratio = threshold(k) / p.nash_conv.clip(lower=1e-300)
            err = (p[f"near_{k}"] - star.loc[p.index, f"near_{k}"]).abs()
            recs.append(pd.DataFrame({"ratio": ratio, "err": err}))
    r = pd.concat(recs).dropna()
    bins = [0, 0.01, 0.1, 0.3, 1, 3, 10, 100, np.inf]
    r["bin"] = pd.cut(r.ratio, bins, right=False)
    for b, y in r.groupby("bin", observed=True):
        out.append(f"| {b.left:g} to {b.right:g} | {len(y)} | {y.err.median():.3f} | {y.err.quantile(0.9):.3f} | {(y.err <= 0.05).mean():.0%} |")
    out.append("")
    # the original t01 reproduction
    t = pd.read_csv(source("t01-traits.csv"))
    for prof in ["cfr100", "star_int"]:
        mine = x[x.profile == prof].set_index("game")
        old = t[t.profile == prof].set_index("game")
        d1 = (mine.near_4 - old["gap_near_0.01"]).abs().max()
        d2 = (mine.near_6 - old["gap_near_0.001"]).abs().max()
        out.append(f"Check against t01-traits.csv ({prof}, copy 0): largest difference in gap_near at 1e-2 {d1:.1e}, at 1e-3 {d2:.1e}.")
    out.append("")
    return cells, verdict


# ---------------------------------------------------------------- follow-up 5


def entropy(out):
    e = pd.read_csv(source("f01-entropy.csv"))
    out += ["## Follow-up 5: the entropy rises against the prior", "",
            "Per infoset with several histories that uniform play and star_int both reach (t01's §3 set). The prior: the belief "
            "chance's reach alone gives (players' moves weighted 1). KL to uniform: ln(histories) − H, the divergence of a belief "
            "from uniform over the infoset's histories. Rising: star_int's belief entropy above uniform play's by more than 1e-9 "
            "nats, at an infoset labelled revealing (t01's 171).", ""]
    res = {}
    for copy in (0, 1):
        x = e[(e["copy"] == copy) & (e.label == "revealing")].copy()
        x["rise"] = x.H_star_int - x.H_uniform > 1e-9
        x["fall"] = x.H_star_int - x.H_uniform < -1e-9
        x["skew_game"] = x.game.str.contains("skew")
        x["prior_norm"] = np.where(x.histories > 1, x.H_prior / np.log(x.histories), 1.0)
        res[copy] = x
    x = res[0]
    rise, fall = x[x.rise], x[x.fall]
    out += [f"Copy 0: {len(x)} revealing infosets, {int(x.rise.sum())} rising in {rise.game.nunique()} games, {int(x.fall.sum())} falling "
               f"(copy 1: {int(res[1].rise.sum())} rising in {res[1][res[1].rise].game.nunique()} games). At uniform play the belief "
               f"equals the prior at {(x.uniform_vs_prior_tv < 1e-9).mean():.0%} of the revealing infosets (total variation under 1e-9; "
               f"largest {x.uniform_vs_prior_tv.max():.1e}).", ""]
    out += ["**The prediction by copy** (rising infosets; the follow-up's mechanism: normalised prior H < 0.99 and star_int's belief "
            "closer to uniform than the prior's, by KL)", "", "| Copy | Rising | Games | Prior skewed | star_int closer | Both | Both, skew games | Both, other games |",
            "|---|---|---|---|---|---|---|---|"]
    for copy, y in res.items():
        r = y[y.rise]
        both = (r.prior_norm < 0.99) & (r.kl_star_int < r.kl_prior - 1e-12)
        out.append(f"| {copy} | {len(r)} | {r.game.nunique()} | {(r.prior_norm < 0.99).mean():.0%} | {(r.kl_star_int < r.kl_prior - 1e-12).mean():.0%} | "
                   f"{both.mean():.1%} | {both[r.skew_game].mean():.0%} of {int(r.skew_game.sum())} | {both[~r.skew_game].mean():.0%} of {int((~r.skew_game).sum())} |")
    out.append("")
    out += ["**Rising against falling infosets** (copy 0)", "",
            "| Infosets | Number | Games | Prior skewed (normalised H < 0.99) | ... < 0.999 | ... < 0.95 | Median normalised prior H | "
            "star_int closer to uniform than the prior (KL) | ... (total variation) | Both: prior < 0.99 and closer (KL) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, y in [("rising", rise), ("falling", fall), ("rising, skew games", rise[rise.skew_game]), ("rising, other games", rise[~rise.skew_game]),
                    ("falling, skew games", fall[fall.skew_game])]:
        closer = y.kl_star_int < y.kl_prior - 1e-12
        closer_tv = y.tv_star_int < y.tv_prior - 1e-12
        both = (y.prior_norm < 0.99) & closer
        out.append(f"| {name} | {len(y)} | {y.game.nunique()} | {(y.prior_norm < 0.99).mean():.0%} | {(y.prior_norm < 0.999).mean():.0%} | "
                   f"{(y.prior_norm < 0.95).mean():.0%} | {y.prior_norm.median():.3f} | {closer.mean():.0%} | {closer_tv.mean():.0%} | {both.mean():.0%} |")
    out.append("")
    out += ["**The rising infosets by game** (copy 0)", "",
            "| Game | Rising | Revealing | Median normalised prior H at the rising | Median rise (nats) | Prior skewed and star_int closer |",
            "|---|---|---|---|---|---|"]
    for g, y in rise.groupby("game"):
        both = ((y.prior_norm < 0.99) & (y.kl_star_int < y.kl_prior - 1e-12)).mean()
        out.append(f"| `{g}` | {len(y)} | {int((x.game == g).sum())} | {y.prior_norm.median():.3f} | {(y.H_star_int - y.H_uniform).median():.3f} | {both:.0%} |")
    out.append("")
    # the other route to a rise: uniform play's own belief is not the prior
    out += ["**Uniform play's belief against the prior** (copy 0). At a revealing infoset uniform play gives the prior unless the "
            "opponent's infosets on the paths to its histories have different numbers of actions (`drop`, `mistake` and `dup` change "
            "the number at a share of infosets): uniform play then weights the paths by different products of 1/k and itself skews "
            "the belief.", "",
            "| Infosets | Number | Uniform play's belief ≠ prior | ... and H(uniform) < H(star_int) ≤ H(prior): star_int moves back toward the prior | "
            "Prior skewed and star_int closer (the follow-up's mechanism) | Either |", "|---|---|---|---|---|---|"]
    for name, y in [("rising", rise), ("rising, skew games", rise[rise.skew_game]), ("rising, other games", rise[~rise.skew_game]),
                    ("all revealing with uniform ≠ prior", x[x.uniform_vs_prior_tv > 1e-9])]:
        differs = y.uniform_vs_prior_tv > 1e-9
        back = differs & (y.H_uniform < y.H_star_int) & (y.H_star_int <= y.H_prior + 1e-12)
        mech = (y.prior_norm < 0.99) & (y.kl_star_int < y.kl_prior - 1e-12)
        out.append(f"| {name} | {len(y)} | {differs.mean():.0%} | {back.mean():.0%} | {mech.mean():.0%} | {(back | mech).mean():.0%} |")
    m = x[x.uniform_vs_prior_tv > 1e-9]
    out += ["", f"Revealing infosets where uniform play's belief differs from the prior: {len(m)} in {m.game.nunique()} games, of which "
            f"{m.rise.mean():.0%} rise (against {x[x.uniform_vs_prior_tv <= 1e-9].rise.mean():.1%} of the others). Games: "
            + ", ".join(f"`{g}`" for g in sorted(m.game.unique())) + ".", ""]
    return res


def main():
    out = ["# Topic 01 follow-ups 1, 2 and 5", "",
           "Written by `analysis/f01_profiles.py` from `experiments/f01_profiles.py`'s results: the 136 LP-solvable mixed games, "
           "two rounding copies (copy 1: payoffs shifted by 0.0371 x range). All profiles computed in Python from `lab export` "
           "trees; NashConv in double precision.", ""]
    supports(out)
    sweep(out)
    entropy(out)
    (RESULTS / "f01-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("\n".join(out))


if __name__ == "__main__":
    main()
