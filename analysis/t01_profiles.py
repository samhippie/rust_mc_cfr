"""Topic 01 tables: do cheap profiles carry the equilibrium's traits? results/t01-tables.md

    python analysis/t01_profiles.py

Reads experiments/t01_profiles.py's results/t01-traits.csv, t01-actions.csv and t01-games.csv
(136 LP-solvable mixed games, seven profiles), and:

1. ranks each trait at each cheap profile against its value at the equilibrium (Spearman
   over the 136 games, and within each family with at least 10 games): P1, P2;
2. compares the support a 100-iteration CFR average shows with the equilibrium's, action by
   action, and asks how big the equilibrium's gap is at the actions it gets wrong: P3;
3. compares belief entropy at the equilibrium with uniform play's, by the tree's information
   label: P4;
4. adds the 100-iteration traits to E9's stall analysis (sharpness against `pdcfr+`'s
   NashConv after 5,000 iterations, the average's, over the payoff range, as
   analysis/sharpness.py takes it), choosing on E9's half A and reporting on half B: P5.

The equilibrium is the interior one (star_int: the union of every equilibrium's support)
unless a table says the LP's vertex (star).
"""

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402  (E9's half split)

RESULTS = ROOT / "results"
PACKED = ["t01-traits.csv", "t01-actions.csv", "t01-games.csv"]
PROFILES = ["uniform", "cfr10", "cfr100", "cfr1000", "pdcfr100", "star"]
TRAITS = ["gap_near_0.01", "gap_near_0.001", "gap_median", "gap_mean", "belief_H", "belief_Hn", "evpi", "evpi_max",
          "support_played", "support_wouldbe", "mix_share"]
SUPPORT = 1e-6
BAND = 1e-3


def source(name):
    """The raw CSV, or its committed .gz copy"""
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def spearman(a, b):
    ok = a.notna() & b.notna()
    return a[ok].rank().corr(b[ok].rank())


def load():
    t = pd.read_csv(source("t01-traits.csv"))
    fam = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    return t, fam


def cross_profile(out, t, fam):
    star = t[t.profile == "star_int"].set_index("game")
    out += ["## 1. Each trait at each profile against its value at the equilibrium", "",
            "Spearman over the 136 games, against the trait at the interior equilibrium. Gaps are taken as "
            "`lab features` takes them (every action but one best one, at infosets the profile reaches).", "",
            "| Trait | " + " | ".join(PROFILES) + " |", "|---|" + "---|" * len(PROFILES)]
    table = {}
    for trait in TRAITS:
        cells = []
        for prof in PROFILES:
            x = t[t.profile == prof].set_index("game")[trait]
            r = spearman(x, star[trait])
            table[(trait, prof)] = r
            cells.append(f"{r:+.2f}")
        out.append(f"| {trait} | " + " | ".join(cells) + " |")
    out.append("")
    # medians, to see the levels, not only the ranks
    out += ["**Medians over the 136 games**", "", "| Trait | " + " | ".join(PROFILES + ["star_int"]) + " |",
            "|---|" + "---|" * (len(PROFILES) + 1)]
    for trait in TRAITS + ["nash_conv"]:
        med = [t[t.profile == p][trait].median() for p in PROFILES + ["star_int"]]
        out.append(f"| {trait} | " + " | ".join(f"{m:.3g}" for m in med) + " |")
    out.append("")
    # by family
    fams = [f for f, n in star.index.map(fam).value_counts().items() if n >= 10]
    out += ["**Within families** (Spearman with the interior equilibrium's value; families with at least 10 games)", "",
            "| Trait | Profile | " + " | ".join(f"{f} ({(star.index.map(fam) == f).sum()})" for f in fams) + " |",
            "|---|---|" + "---|" * len(fams)]
    for trait in ["gap_near_0.01", "gap_near_0.001", "gap_median", "belief_H", "evpi", "support_played", "support_wouldbe"]:
        for prof in ["uniform", "cfr100", "cfr1000", "pdcfr100"]:
            x = t[t.profile == prof].set_index("game")[trait]
            cells = []
            for f in fams:
                g = star.index[star.index.map(fam) == f]
                cells.append(f"{spearman(x.loc[g], star.loc[g, trait]):+.2f}")
            out.append(f"| {trait} | {prof} | " + " | ".join(cells) + " |")
    out.append("")
    # the vertex as the reference instead
    vert = t[t.profile == "star"].set_index("game")
    out += ["**The same against the LP's vertex** (gap_near at 1e-2, 1e-3; belief entropy)", "",
            "| Profile | gap_near_0.01 | gap_near_0.001 | belief_H | support_played |", "|---|---|---|---|---|"]
    for prof in PROFILES[:-1] + ["star_int"]:
        x = t[t.profile == prof].set_index("game")
        out.append(f"| {prof} | " + " | ".join(f"{spearman(x[c], vert[c]):+.2f}"
                                             for c in ["gap_near_0.01", "gap_near_0.001", "belief_H", "support_played"]) + " |")
    out.append("")
    return table


def supports(out):
    a = pd.read_csv(source("t01-actions.csv"))
    out += ["## 2. The support at CFR's 100-iteration average against the equilibrium's", "",
            f"{len(a)} actions at the infosets the interior equilibrium reaches, in {a.game.nunique()} games. "
            f"An equilibrium plays an action when its probability is above {SUPPORT:g}. The guesses: the actions "
            "the average plays with probability above 1e-3 (P3's literal reading, `lab features`' support "
            "threshold) or 1e-2, and the would-be support, the actions within 1e-3 of the best at the average. "
            f"The band: the equilibrium's gap under {BAND:g} of the payoff range. An action the equilibrium "
            "plays has gap 0 there, so a missed one (in the equilibrium's support, not in the guess) is in the "
            "band by construction; what P3 can test is the extra ones (in the guess, not in the support).", "",
            "| Reference | Guess | Misclassified | Missed | Extra | Misclassified in band | Extra in band | "
            "Extra under 1e-6 | Per-game median, misclassified in band |", "|---|---|---|---|---|---|---|---|---|"]
    rows = {}
    for ref in ["star_int", "star"]:
        truth = a[f"p_{ref}"] > SUPPORT
        gap = a[f"gap_{ref}"]
        for name, guess in [("played > 1e-3", a.p_cfr100 > 1e-3), ("played > 1e-2", a.p_cfr100 > 1e-2),
                            ("gap < 1e-3", a.gap_cfr100 < 1e-3)]:
            wrong = truth != guess
            missed, extra = truth & ~guess, guess & ~truth
            band = gap < BAND
            per_game = (wrong & band).groupby(a.game).sum() / wrong.groupby(a.game).sum()
            rows[(ref, name)] = {"wrong": int(wrong.sum()), "band": (wrong & band).sum() / max(wrong.sum(), 1),
                                 "extra": int(extra.sum()), "extra_band": (extra & band).sum() / max(extra.sum(), 1)}
            out.append(f"| {ref} | {name} | {wrong.sum()} ({wrong.mean():.0%}) | {missed.sum()} | {extra.sum()} | "
                       f"{(wrong & band).sum() / max(wrong.sum(), 1):.0%} | {(extra & band).sum() / max(extra.sum(), 1):.0%} | "
                       f"{(extra & (gap < 1e-6)).sum() / max(extra.sum(), 1):.0%} | {per_game.median():.0%} |")
    out.append("")
    # the gaps of the extra actions
    truth = a.p_star_int > SUPPORT
    out += ["**The equilibrium's gap at the extra actions** (interior equilibrium; share of the extra actions in each band)", "",
            "| Guess | Extra | < 1e-6 | 1e-6 to 1e-3 | 1e-3 to 1e-2 | 1e-2 to 0.1 | ≥ 0.1 |", "|---|---|---|---|---|---|---|"]
    edges = [0, 1e-6, 1e-3, 1e-2, 0.1, np.inf]
    for name, guess in [("played > 1e-3", a.p_cfr100 > 1e-3), ("played > 1e-2", a.p_cfr100 > 1e-2),
                        ("gap < 1e-3", a.gap_cfr100 < 1e-3)]:
        g = a.gap_star_int[guess & ~truth]
        h = np.histogram(np.maximum(g, 0), bins=edges)[0] / max(len(g), 1)
        out.append(f"| {name} | {len(g)} | " + " | ".join(f"{x:.0%}" for x in h) + " |")
    out.append("")
    # how the average's probability on an unplayed action relates to the equilibrium's gap
    out.append(f"Over all {(~truth).sum()} actions the interior equilibrium doesn't play: Spearman between the "
               f"average's probability and the equilibrium's gap {spearman(a.p_cfr100[~truth], a.gap_star_int[~truth]):+.2f}.\n")
    return rows


def beliefs(out, t):
    g = pd.read_csv(source("t01-games.csv")).set_index("game")
    u = t[t.profile == "uniform"].set_index("game").belief_H
    out += ["## 3. Belief entropy at the equilibrium against uniform play", "",
            "Labels from the tree. At an infoset with several histories, compare the opponent's (infoset, action) "
            "paths to them (the acting player's own path is the same, by perfect recall): paths with the same "
            "action indices through different infosets differ only in what the opponent saw of chance (*revealing*: "
            "play can reveal private state); different action indices are a hidden action; one path for all "
            "leaves beliefs to chance alone. Infosets can be both revealing and hidden-action. Games: revealing if "
            "any infoset is.", ""]
    rev = (g.infosets_revealing + g.infosets_both) > 0
    hid = (g.infosets_hidden + g.infosets_both) > 0
    groups = [("revealing", rev), ("hidden action only", ~rev & hid), ("neither (chance only or perfect)", ~rev & ~hid)]
    out += ["**Per game, reach-weighted mean belief entropy** (lower / equal / higher at the equilibrium than at uniform, "
            "1e-9 nats)", "", "| Games | Number | Equilibrium | Lower | Equal | Higher |", "|---|---|---|---|---|---|"]
    res = {}
    for name, mask in groups:
        for prof in ["star_int", "star"]:
            s = t[t.profile == prof].set_index("game").belief_H
            d = (s - u)[mask[mask].index] if mask.any() else pd.Series(dtype=float)
            res[(name, prof)] = d
            out.append(f"| {name} | {int(mask.sum())} | {prof} | {(d < -1e-9).sum()} | {(abs(d) <= 1e-9).sum()} | {(d > 1e-9).sum()} |")
    out.append("")
    out += ["**Per infoset** (infosets with several histories that both profiles reach; counts summed over games)", "",
            "| Infoset label | Equilibrium | Infosets | Lower | Higher | Games with any higher |", "|---|---|---|---|---|---|"]
    for cls in ["revealing", "both", "hidden", "chance"]:
        for prof in ["star_int", "star"]:
            n, lo, hi = (g[f"H_{cls}_{k}_{prof}"] for k in ["n", "lower", "higher"])
            out.append(f"| {cls} | {prof} | {n.sum()} | {lo.sum()} | {hi.sum()} | {(hi > 0).sum()} |")
    out.append("")
    reveal = g.infosets_star_reveals > 0
    out.append(f"Revealing games where the interior equilibrium's play does depend on the private state (in some "
               f"revealing group, the opponent's equilibrium probabilities differ): {int((rev & reveal).sum())} of {int(rev.sum())}.\n")
    worst = res[("revealing", "star_int")].sort_values().tail(5)
    out.append("Revealing games where the mean rises most (star_int minus uniform, nats): " +
               ", ".join(f"`{k}` {v:+.3f}" for k, v in worst.items()) + ".\n")
    return res, g


def e9_analysis(out, t, fam):
    s = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    d = pd.read_csv(RESULTS / "e9-full.csv.gz")
    d = d[d.rule == "pdcfr+"]
    last = d.loc[d.groupby("game").steps.idxmax()].set_index("game")
    y = np.log10(np.maximum(last.nash_conv / s.range, 1e-16)).dropna()  # sharpness.py's "avg"
    half_a, half_b = e10.halves(sorted(last.index))
    games = sorted(s.index)
    A = [g for g in games if g in set(half_a)]
    B = [g for g in games if g in set(half_b)]
    X = pd.DataFrame({"log_sharpness": np.log10(s.sharpness)}, index=s.index)
    cand = []
    for prof in ["cfr100", "pdcfr100"]:
        x = t[t.profile == prof].set_index("game")
        for c in TRAITS + ["nash_conv"]:
            X[f"{prof}:{c}"] = x[c]
            cand.append(f"{prof}:{c}")
    no_nc = [c for c in cand if not c.endswith("nash_conv")]
    out += ["## 4. The 100-iteration traits in E9's stall analysis", "",
            "Outcome: `pdcfr+`'s average NashConv after 5,000 iterations (E9) over the payoff range, log10, floored at "
            "1e-16 (analysis/sharpness.py's column). E9's half split (analysis/e10.py `halves`), restricted to the "
            f"136 games: {len(A)} on half A, {len(B)} on half B. Candidates: every trait above at `cfr100` and "
            "`pdcfr100`, and each profile's NashConv.", "",
            f"Sharpness on all 136: {spearman(X.log_sharpness, y.loc[games]):+.2f} (sharpness.md: -0.67); on half A "
            f"{spearman(X.log_sharpness.loc[A], y.loc[A]):+.2f}; on half B {spearman(X.log_sharpness.loc[B], y.loc[B]):+.2f}.", ""]
    out += ["**Each candidate alone** (Spearman with the outcome)", "", "| Candidate | Half A | Half B | All 136 |",
            "|---|---|---|---|"]
    single = {}
    for c in ["log_sharpness"] + cand:
        single[c] = (spearman(X[c].loc[A], y.loc[A]), spearman(X[c].loc[B], y.loc[B]), spearman(X[c].loc[games], y.loc[games]))
        out.append(f"| {c} | {single[c][0]:+.2f} | {single[c][1]:+.2f} | {single[c][2]:+.2f} |")
    out.append("")

    def pct(frame, cols):
        return np.column_stack([np.ones(len(frame))] + [frame[c].rank(pct=True).values for c in cols])

    def fit(cols):
        xa = pct(X.loc[A], cols)
        coef = np.linalg.lstsq(xa, y.loc[A].rank(pct=True).values, rcond=None)[0]
        pa = pd.Series(xa @ coef, index=A)
        pb = pd.Series(pct(X.loc[B], cols) @ coef, index=B)
        return spearman(pa, y.loc[A]), spearman(pb, y.loc[B]), coef, pb

    def forward(base, pool, steps):
        cols = list(base)
        for _ in range(steps):
            best = max(pool, key=lambda c: fit(cols + [c])[0] if c not in cols else -2)
            cols.append(best)
        return cols

    rng = np.random.default_rng(1)
    boot = [rng.choice(len(B), len(B)) for _ in range(2000)]
    yb = y.loc[B].values
    sb = X.log_sharpness.loc[B].values

    def boot_gain(pred):
        p = pred.values
        diffs = []
        for idx in boot:
            r1 = pd.Series(p[idx]).rank().corr(pd.Series(yb[idx]).rank())
            r0 = -pd.Series(sb[idx]).rank().corr(pd.Series(yb[idx]).rank())
            diffs.append(r1 - r0)
        return np.percentile(diffs, [5, 50, 95])

    out += ["**Models chosen on half A** (rank regression on percentile ranks, greedy forward selection by half A's "
            "Spearman; reported as the Spearman of the fitted score with the outcome; the gain is half B's Spearman minus "
            "|sharpness's| on half B, with a 90% bootstrap interval over B's games)", "",
            "| Model | Columns | Half A | Half B | Gain on B (5%, 50%, 95%) |", "|---|---|---|---|---|"]
    models = {}
    specs = [("sharpness alone", ["log_sharpness"]),
             ("sharpness + 1 trait (no NashConv)", forward(["log_sharpness"], no_nc, 1)),
             ("sharpness + 2 traits (no NashConv)", forward(["log_sharpness"], no_nc, 2)),
             ("sharpness + 1 (with NashConv)", forward(["log_sharpness"], cand, 1)),
             ("sharpness + 2 (with NashConv)", forward(["log_sharpness"], cand, 2)),
             ("1 trait, no sharpness (no NashConv)", forward([], no_nc, 1)),
             ("2 traits, no sharpness (no NashConv)", forward([], no_nc, 2)),
             ("1, no sharpness (with NashConv)", forward([], cand, 1)),
             ("2, no sharpness (with NashConv)", forward([], cand, 2))]
    for name, cols in specs:
        ra, rb, coef, pb = fit(cols)
        lo, mid, hi = boot_gain(pb)
        models[name] = (cols, ra, rb, (lo, mid, hi))
        out.append(f"| {name} | {', '.join(f'`{c}`' for c in cols)} | {ra:+.2f} | {rb:+.2f} | {lo:+.2f}, {mid:+.2f}, {hi:+.2f} |")
    out.append("")
    return single, models, X, y, A, B


def main():
    t, fam = load()
    out = ["# Topic 01: equilibrium traits at cheap profiles", "",
           "Written by `analysis/t01_profiles.py` from `experiments/t01_profiles.py`'s results. Profiles: uniform; plain "
           "CFR's average after 10, 100, 1,000 iterations; `pdcfr+`'s last iterate after 100; the LP's vertex (star); "
           "an interior equilibrium (star_int).", ""]
    cross_profile(out, t, fam)
    supports(out)
    beliefs(out, t)
    e9_analysis(out, t, fam)
    (RESULTS / "t01-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw, packed = RESULTS / name, RESULTS / f"{name}.gz"
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as old:
                    if old.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("\n".join(out))


if __name__ == "__main__":
    main()
