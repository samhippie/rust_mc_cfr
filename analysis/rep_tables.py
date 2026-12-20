"""Part A of the determinism and rounding re-check: results/rep-tables.md

    python analysis/rep_tables.py

Reads results/rep-<set>*.csv(.gz) (experiments/rep_shift.py: each game under each rule on
several rounding copies, trees that are the same game in exact arithmetic) and the recorded
single runs the lab's decisions used (E9-E19 files, old binary, `--jobs 4` for most), and
writes results/rep-tables.md.

Scores: log10 of min(answer, last iterate) NashConv at the budget, floored two ways:
  abs  at 1e-15 (the lab's floor)
  rel  at 5e-16 x the payoff range (above NashConv's own rounding noise, ~4e-17 x range
       median and 1.4e-16 x range at most; results/audit-report.md finding 2)
Comparisons: geometric mean of NashConv ratios over a set = 10^(mean of score differences).
Spread across copies: 20,000 draws, each picking one copy per game and rule at random
(independently for the two rules); the 5-95% range of the set's geometric mean.
Per game, over all copies: UCF wins in every copy if its worst copy beats the rival's best
by more than 0.01 (log10; e10's "ahead"), loses in every copy if its best copy is behind the
rival's worst by more than 0.01, ties in every copy if every copy of both is within 0.01 of
every other, else the outcome depends on the copy.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

NAMES = {"ucf": "UCF", "uc": "UC", "undo": "UNDO", "rs": "R/sparse", "pdcfr": "PDCFR+"}
BUDGET = {"mixed": 5000, "hard": 100_000, "stalled": 50_000}
TITLE = {"mixed": "The 192 mixed games at 5,000 iterations", "hard": "The 14 hard games at 100,000 iterations",
         "stalled": "E11's stalled games at 50,000 iterations: the 61 cheaper of the 69"}
# the recorded single runs (old binary) the decisions used
OLD = {
    "mixed": {"ucf": "e19-free-mixed", "uc": "e18-uc-mixed", "undo": "e17-mixed", "rs": "e11-guards", "pdcfr": "e9-full"},
    "hard": {"ucf": "e19-free-hard", "uc": "e18-uc-hard", "undo": "e17-hard", "rs": "e12-long", "pdcfr": "e12-long"},
    "stalled": {"ucf": "e19-free-long", "uc": "e18-uc-long", "undo": "e17-long", "rs": "e11-long", "pdcfr": "e11-long"},
}
PAIRS = [("ucf", "pdcfr"), ("ucf", "uc"), ("ucf", "undo"), ("ucf", "rs"), ("uc", "undo"), ("undo", "rs")]
TOL = 0.01
DRAWS = 20_000


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def score(nc, ncl, rng, floor):
    best = np.minimum(nc, ncl)
    lo = {"abs": 1e-15, "rel": 5e-16 * rng, "rel2": 2e-15 * rng}[floor]
    return np.log10(np.maximum(best, lo))


def load(name):
    """every rep-<name>*.csv: one row per (game, rule, copy)"""
    frames = []
    for p in sorted(RESULTS.glob(f"rep-{name}*.csv*")):
        if p.suffix == ".gz" and Path(str(p)[:-3]).exists():
            continue
        if "log" in p.name:
            continue
        frames.append(pd.read_csv(p, dtype={"scale": str}))
    d = pd.concat(frames, ignore_index=True)
    d["copy"] = d["scale"].astype(str) + "/" + d["shift"].astype(str)
    d["range"] = d.groupby("game")["range"].transform(lambda x: x.fillna(x.max()))
    d = d.drop_duplicates(["game", "rule", "copy"])
    for f in ("abs", "rel", "rel2"):
        d[f] = score(d.nash_conv, d.nash_conv_last, d["range"], f)
    return d


def old_scores(name, ranges):
    """the recorded single run of each rule at the budget (last checkpoint within budget + 5)"""
    out = {}
    for rule, file in OLD[name].items():
        d = pd.read_csv(source(file + ".csv"))
        d = d[(d.rule == rep_shift.RULES[rule]) & (d.steps <= BUDGET[name] + 5)]
        last = d.loc[d.groupby("game").steps.idxmax()].set_index("game")
        rng = ranges.reindex(last.index)
        out[rule] = pd.DataFrame({f: score(last.nash_conv, last.nash_conv_last, rng, f) for f in ("abs", "rel", "rel2")})
    return out


def fmt(x):
    return f"{x:.3g}"


def spread_table(d, games, floor):
    rows = ["| Rule | Copies | Games | Moved > 0.01 | > 0.1 | > 1 | Mean spread | Max spread (game) | Set mean, lowest to highest copy |",
            "|---|---|---|---|---|---|---|---|---|"]
    for rule in NAMES:
        r = d[(d.rule == rule) & d.game.isin(games)]
        if r.empty:
            continue
        p = r.pivot_table(index="game", columns="copy", values=floor)
        s = p.max(axis=1) - p.min(axis=1)
        means = p.mean(axis=0)
        rows.append(f"| {NAMES[rule]} | {p.shape[1]} | {p.shape[0]} | {(s > 0.01).sum()} | {(s > 0.1).sum()} | {(s > 1).sum()} | "
                    f"{s.mean():.3f} | {s.max():.2f} ({s.idxmax()}) | {means.min():.3f} to {means.max():.3f} |")
    return rows


def compare(d, games, a, b, floor, rng):
    pa = d[(d.rule == a) & d.game.isin(games)].pivot_table(index="game", columns="copy", values=floor)
    pb = d[(d.rule == b) & d.game.isin(games)].pivot_table(index="game", columns="copy", values=floor)
    common = pa.index.intersection(pb.index)
    pa, pb = pa.loc[common], pb.loc[common]
    A, B = pa.to_numpy(), pb.to_numpy()
    n = len(common)
    base_a = pa[pa.columns[0]] if "1/0" not in pa.columns else pa["1/0"]
    base_b = pb[pb.columns[0]] if "1/0" not in pb.columns else pb["1/0"]
    base = (base_a - base_b).mean()
    allmean = (np.nanmean(A, axis=1) - np.nanmean(B, axis=1)).mean()
    ia = rng.integers(0, A.shape[1], size=(DRAWS, n))
    ib = rng.integers(0, B.shape[1], size=(DRAWS, n))
    rows_ = np.arange(n)
    diffs = A[rows_, ia] - B[rows_, ib]
    gm = diffs.mean(axis=1)
    lo, hi = np.percentile(gm, [5, 95])
    worst_a, best_a = A.max(axis=1), A.min(axis=1)
    worst_b, best_b = B.max(axis=1), B.min(axis=1)
    win = worst_a < best_b - TOL
    lose = best_a > worst_b + TOL
    allv = np.concatenate([A, B], axis=1)
    tie = (allv.max(axis=1) - allv.min(axis=1)) <= TOL
    dep = ~(win | lose | tie)
    ten_all = (best_a > worst_b + 1).sum()      # a 10x behind b in every copy pair
    ten_some = (worst_a > best_b + 1).sum()     # in some pairing
    ten_b_all = (best_b > worst_a + 1).sum()
    ten_b_some = (worst_b > best_a + 1).sum()
    p_ahead = (gm < 0).mean()
    return dict(n=n, base=base, allmean=allmean, lo=lo, hi=hi, p=p_ahead, win=int(win.sum()), lose=int(lose.sum()),
                tie=int(tie.sum()), dep=int(dep.sum()), ten_all=int(ten_all), ten_some=int(ten_some),
                ten_b_all=int(ten_b_all), ten_b_some=int(ten_b_some))


def old_ratio(old, games, a, b, floor):
    sa, sb = old[a][floor], old[b][floor]
    common = sa.index.intersection(sb.index).intersection(games)
    return (sa[common] - sb[common]).mean(), len(common)


HEAD = ["| Comparison | Floor | Games | Recorded (old binary, one run) | Fixed binary, base copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind: every copy / some copy | Second 10x behind: every / some |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def pair_rows(d, games, old, floors, pairs, rng):
    rows = []
    for a, b in pairs:
        if not ((d.rule == a).any() and (d.rule == b).any()):
            continue
        for f in floors:
            c = compare(d, games, a, b, f, rng)
            o, on = old_ratio(old, games, a, b, f) if old else (np.nan, 0)
            rows.append(f"| {NAMES[a]} / {NAMES[b]} | {f} | {c['n']} | {fmt(10 ** o)} ({on}) | {fmt(10 ** c['base'])} | "
                        f"{fmt(10 ** c['allmean'])} | {fmt(10 ** c['lo'])} to {fmt(10 ** c['hi'])} | {c['p']:.0%} | {c['win']} | "
                        f"{c['lose']} | {c['tie']} | {c['dep']} | {c['ten_all']} / {c['ten_some']} | {c['ten_b_all']} / {c['ten_b_some']} |")
    return rows


def per_game(d, games, a, b, floor, limit=25):
    """the games whose outcome depends on the copy, largest swing first"""
    pa = d[(d.rule == a) & d.game.isin(games)].pivot_table(index="game", columns="copy", values=floor)
    pb = d[(d.rule == b) & d.game.isin(games)].pivot_table(index="game", columns="copy", values=floor)
    common = pa.index.intersection(pb.index)
    rows = []
    for g in common:
        x, y = pa.loc[g].dropna().to_numpy(), pb.loc[g].dropna().to_numpy()
        if x.max() < y.min() - TOL or x.min() > y.max() + TOL or max(x.max(), y.max()) - min(x.min(), y.min()) <= TOL:
            continue
        rows.append((max(x.max() - x.min(), y.max() - y.min()), g, x, y))
    rows.sort(key=lambda r: -r[0])
    out = [f"| Game | {NAMES[a]} copies (lowest, median, highest) | {NAMES[b]} copies (lowest, median, highest) |", "|---|---|---|"]
    for _, g, x, y in rows[:limit]:
        out.append(f"| `{g}` | {x.min():.2f}, {np.median(x):.2f}, {x.max():.2f} | {y.min():.2f}, {np.median(y):.2f}, {y.max():.2f} |")
    return out, len(rows)


def main():
    rng = np.random.default_rng(20261220)
    out = ["# Rounding copies: UCF against PDCFR+, UC, UNDO and R/sparse", "",
           "Written by `analysis/rep_tables.py` from results/rep-*.csv(.gz) (`experiments/rep_shift.py`). "
           "Each game ran under each rule on several rounding copies: trees that are the same game in exact arithmetic "
           "(payoffs shifted by 0, 1e-13, 0.0371, -0.2917 and 0.618 times the payoff range; some sets also on the game "
           "scaled by 1.0000000001), so every difference between copies of one rule is rounding alone. Copy `1/0` is the "
           "unshifted game, which equals `lab run --jobs 1` with the fixed binary bit for bit.", "",
           "Scores: log10 min(answer, last iterate) NashConv at the budget. Floor `abs`: 1e-15 (the lab's); floor `rel`: "
           "5e-16 x the payoff range; floor `rel2` (in the all-games tables): 2e-15 x the range, above the most negative NashConv "
           "seen on these copies (-1.5e-15 x range, results/rep-mixed.csv). The stalled set leaves out its 8 most expensive "
           "games (6 goofspiels and 2 leduc+reveal games, 70% of UCF's time; experiments/rep_shift.py stalled_split). Ratios are geometric means of the first rule's NashConv over the second's (below 1: "
           "the first rule is ahead). 'Recorded' is the decision's own single run (old binary; most of these at `--jobs 4`, "
           "where 14 of the 39 duels in the 192 got a slightly different tree), with the number of games in brackets. "
           "'5-95% over copies': 20,000 draws, each taking one random copy per game and rule. 'Wins/loses in every copy': "
           "every copy of the first rule is ahead of (behind) every copy of the second by more than 0.01 in log10; 'ties': "
           "all copies of both within 0.01; else 'depends on the copy'. '10x behind, every copy': the first rule's best copy "
           "is more than 10x behind the second's worst; 'some copy': its worst copy is more than 10x behind the second's best.", ""]
    names = [n for n in BUDGET if list(RESULTS.glob(f"rep-{n}*.csv*"))]
    for name in names:
        d = load(name)
        d = d[d.steps == BUDGET[name]]
        ranges = d.groupby("game")["range"].first()
        try:
            old = old_scores(name, ranges)
        except Exception as e:  # noqa: BLE001
            print(f"{name}: no recorded runs ({e})")
            old = None
        games = sorted(d.game.unique())
        out += [f"## {TITLE[name]}", ""]
        copies = d.groupby("rule").copy.nunique().to_dict()
        out += ["Copies per rule: " + ", ".join(f"{NAMES[r]} {copies[r]}" for r in NAMES if r in copies) + f"; {len(games)} games.", ""]
        out += ["**How far rounding alone moves each rule** (spread = highest minus lowest copy, log10, floor abs)", ""]
        out += spread_table(d, games, "abs") + [""]
        out += ["Floor rel:", ""] + spread_table(d, games, "rel") + [""]
        groups = [("All games", games)]
        if name == "mixed":
            a, b = rep_shift_halves(games)
            groups += [("Half A", a), ("Half B", b)]
        for label, gs in groups:
            floors = ["abs", "rel", "rel2"] if label == "All games" else ["abs", "rel"]
            out += [f"**{label}** ({len(gs)} games)", ""] + HEAD + pair_rows(d, gs, old, floors, PAIRS, rng) + [""]
        for a_, b_ in [("ucf", "pdcfr"), ("ucf", "undo"), ("ucf", "uc")]:
            if (d.rule == a_).any() and (d.rule == b_).any():
                t, k = per_game(d, games, a_, b_, "abs")
                out += [f"Games where {NAMES[a_]} against {NAMES[b_]} depends on the copy ({k}; largest copy spread first, at most 25, floor abs):", ""] + t + [""]
    (RESULTS / "rep-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote results/rep-tables.md")


def rep_shift_halves(games):
    """E9's split (analysis/e10.py halves): half A chose, half B reported"""
    import random
    shuffled = sorted(games)
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


if __name__ == "__main__":
    main()
