"""Topic 10 follow-up 3: the fit's floor with the guess's scale fixed, against gainp's adaptive one

    python analysis/f10_floor.py extract   per-infoset readings from the raw `lab cycle` windows
                                           (F:, experiments/f10_cycle.py floor) -> results/f10-floor-infosets.csv
    python analysis/f10_floor.py           the tables from results/f10-floor-infosets.csv(.gz),
                                           results/f10-noise3.csv(.gz) -> results/f10-floor.md

Readings (analysis/f10_common.py per_infoset) on every infoset that moves on 10 or more of the
window's 100 passes (3,000 + 100, both copies). The prediction (follow-up 3): with theta fixed,
the pooled fit over S matches the white-push floor, 0.6 at theta 0.5 and 0.4 at theta 1, within
10% (the median over moving infosets); against: only the adaptive runs match. The adaptive rules'
"match" is checked the way topic 10 read it (the running k over S against the floor at the
infoset's own theta), and against the identity behind it: with theta = C/g - 1/2 (C = 0.6),
white_floor(theta) is within 4% of g for g from 0.4 to 0.8 (table "the identity").
Also: whether F1 and F5 play exactly pdcfr+ and pdcfr+/guess:cur:1:0.5 (the same sigma, instant
and regret in every row), and whether the two copies agree (per rule and game, medians on each).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("f10_common", HERE / "f10_common.py")
c = importlib.util.module_from_spec(_s)
_s.loader.exec_module(c)

RULES = {
    "pdcfr+/gainp:10:0.6": "A0",
    "pdcfr+/gainp:10:0.6/pace:0.4:2": "AL",
    "pdcfr+/gainp:10:0.6:noguess/pace:1e-300": "F1",
    "pdcfr+/guess:cur:1:0.5/gainp:10:0.6:noguess/pace:1e-300": "F5",
    "pdcfr+/gainp:10:0.6:noguess/pace:0.4:2": "F1L",
    "pdcfr+/guess:cur:1:0.5/gainp:10:0.6:noguess/pace:0.4:2": "F5L",
    "pdcfr+": "P1",
    "pdcfr+/guess:cur:1:0.5": "P5",
}
LABEL = {"A0": "gainp (adaptive)", "AL": "gainp + E17's lift (adaptive; topic 10's check)", "F1": "theta 1 fixed",
         "F5": "theta 0.5 fixed", "F1L": "theta 1 fixed + lift", "F5L": "theta 0.5 fixed + lift"}
GAMES = {"bets": "leduc:bets=2-2", "d24": "duel:seed=24", "d56": "duel:seed=56"}
COPIES = {"": "unscaled", "-s": "x1.0000000001"}


def short_rule(r):
    import re
    return RULES.get(re.sub(r"pace:0\.0+1(?=$|/)", "pace:1e-300", r), r)


def extract():
    rows, same = [], []
    for tag, game in GAMES.items():
        for cp, cname in COPIES.items():
            a, i = c.load_window(f"floor-{tag}{cp}")
            a["rule"] = a.rule.map(short_rule)
            i["rule"] = i.rule.map(short_rule)
            for f, p in (("F1", "P1"), ("F5", "P5")):
                x = a[a.rule == f][["step", "infoset", "action", "sigma", "instant", "regret"]].reset_index(drop=True)
                y = a[a.rule == p][["step", "infoset", "action", "sigma", "instant", "regret"]].reset_index(drop=True)
                same.append(dict(game=game, copy=cname, rule=f, plain=p, rows=len(x), identical=bool(len(x) == len(y) and x.equals(y))))
            keep = [r for r in LABEL]
            d = c.per_infoset(a[a.rule.isin(keep)], i[i.rule.isin(keep)])
            d["copy"] = cname
            d["game"] = game
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(c.RESULTS / "f10-floor-infosets.csv", index=False)
    pd.DataFrame(same).to_csv(c.RESULTS / "f10-floor-identical.csv", index=False)
    c.gz("f10-floor-infosets.csv")
    c.gz("f10-floor-identical.csv")
    print(pd.DataFrame(same).to_string())


def med(x):
    return f"{np.median(x):.3g}" if len(x) else "-"


def tables():
    d = pd.read_csv(c.source("f10-floor-infosets.csv"))
    same = pd.read_csv(c.source("f10-floor-identical.csv"))
    nz = pd.read_csv(c.source("f10-noise3.csv"))
    out = ["# Topic 10 follow-up 3: the fit's floor with the guess's scale fixed", "",
           "Written by `analysis/f10_floor.py` from `results/f10-floor-infosets.csv.gz`, `f10-floor-identical.csv.gz` and "
           "`f10-noise3.csv.gz` (definitions in its docstring and `analysis/f10_common.py`).", ""]
    # the model
    out += ["## The model (`experiments/f10_models.py noise3`)", "",
            "One two-action infoset, a white push, S held; true g = 1/S. Pooled fit over S and the running clipped k over S (median), "
            "with the white-push floor at the fixed theta, or at the median theta for the adaptive rule (theta = min(1, max(0, 0.6/g - 1/2))).", "",
            "| theta | push sd | S | true g | pooled fit / S | running k / S | median theta | floor at that theta | pooled / floor |",
            "|---|---|---|---|---|---|---|---|---|"]
    for _, r in nz[nz.sd == 0.01].iterrows():
        out.append(f"| {r.theta_mode} | {r.sd:g} | {r.S:g} | {r.g_true:.4g} | {r.pooled_over_S:.3f} | {r.ghat_median:.3f} | {r.theta_median:.2f} | "
                   f"{r.floor_at_theta:.2f} | {r.pooled_over_floor:.3f} |")
    big = nz[nz.S >= 20]
    out += ["", "At S of 20 or more (both push sizes): pooled / floor "
            + "; ".join(f"theta {m}: {big[big.theta_mode == m].pooled_over_floor.min():.3f} to {big[big.theta_mode == m].pooled_over_floor.max():.3f}"
                        for m in ("1.0", "0.5", "0.0", "adaptive")) + ". The adaptive rule's theta sits at 0 in every run "
            f"(median theta {nz[nz.theta_mode == 'adaptive'].theta_median.max():.2f} at most): the running clipped k reads about 2 S on a white push, "
            "above 2C = 1.2, so gainp turns the guess off.", ""]
    # the identity
    out += ["## The identity behind topic 10's lab match", "",
            "gainp holds theta at C/g - 1/2 (C = 0.6; within [0, 1]). The floor at that theta, as a function of g:", "",
            "| g | theta = 0.6/g - 1/2 | white floor at theta | floor / g |", "|---|---|---|---|"]
    for g in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2):
        th = min(1.0, max(0.0, 0.6 / g - 0.5))
        out.append(f"| {g} | {th:.3f} | {c.white_floor(th):.3f} | {c.white_floor(th) / g:.3f} |")
    out += ["", "So wherever the hold sets an infoset's theta (g from 0.4 to 1.2), comparing its running g with the floor at its own theta "
            "compares g with a function of g that is within 4% of g from 0.4 to 0.8. That comparison cannot fail there.", ""]
    # the lab
    out += ["## The lab (`lab cycle`, 3,000 + 100, `experiments/f10_cycle.py floor`)", "",
            "F1 and F5 (the gain only read, the pace's LO at 1e-300) against plain `pdcfr+` and `pdcfr+/guess:cur:1:0.5`: "
            f"identical in {int(same.identical.sum())} of {len(same)} windows (sigma, instant and regret in every row).", "",
            "Per game, rule and copy, over the infosets that move on 10 or more passes: the median pooled fit over S, the median running "
            "k over S (g_run), the median theta, the medians of the white floor and of the floor with each infoset's own lag "
            "autocorrelations (push), and the median of pooled / white.", "",
            "| game | rule | copy | infosets | pooled / S | g_run | theta | white floor | push floor | pooled / white | g_run / white | "
            "pooled within 10% of white |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for game in GAMES.values():
        for key in LABEL:
            for cname in COPIES.values():
                x = d[(d.game == game) & (d.rule == key) & (d["copy"] == cname)]
                if len(x) == 0:
                    out.append(f"| {game} | {key} | {cname} | 0 | | | | | | | | |")
                    continue
                pw = x.pooled_over_S / x.white
                out.append(f"| {game} | {key} | {cname} | {len(x)} | {med(x.pooled_over_S)} | {med(x.g_run)} | {med(x.theta)} | {med(x.white)} | "
                           f"{med(x.push.dropna())} | {med(pw)} | {med(x.g_run / x.white)} | {(np.abs(pw - 1) <= 0.1).mean():.0%} |")
    out += ["", "Rules: " + "; ".join(f"{k} = {LABEL[k]}" for k in LABEL) + ".", ""]
    # the verdict lines: fixed-theta rules pooled over the three games and both copies
    out += ["## Pooled over the three games (each copy separately)", "",
            "| rule | copy | infosets | pooled / S, median (IQR) | pooled / white, median | within 10% of white | g_run / white, median | "
            "c1, median | pooled / push, median | within 10% of push |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for key in LABEL:
        for cname in COPIES.values():
            x = d[(d.rule == key) & (d["copy"] == cname)]
            if len(x) == 0:
                continue
            pw = x.pooled_over_S / x.white
            q1, q3 = np.quantile(x.pooled_over_S, [0.25, 0.75])
            pp = (x.pooled_over_S / x.push).dropna()
            out.append(f"| {key} | {cname} | {len(x)} | {np.median(x.pooled_over_S):.3g} ({q1:.3g} to {q3:.3g}) | {np.median(pw):.3g} | "
                       f"{(np.abs(pw - 1) <= 0.1).mean():.0%} | {np.median(x.g_run / x.white):.3g} | {np.median(x.c1.dropna()):.2f} | "
                       f"{np.median(pp):.3g} | {(np.abs(pp - 1) <= 0.1).mean():.0%} |")
    out.append("")
    (c.RESULTS / "f10-floor.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract()
    else:
        tables()
