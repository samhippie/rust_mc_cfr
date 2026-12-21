"""Topic 14 follow-up 3, first step: does FREE (UCF's :0.001) or the cap (UC) matter anywhere
besides leduc:bets=2-2? From existing rounding copies only, plus this round's additions.

    python analysis/f14_free.py

Data (every run is UCF, UC and UNDO as experiments/rep_shift.py spells them):
  192    the 192 mixed games at 5,000: five shifted copies each (results/rep-mixed.csv.gz;
         examples/audit_shift.rs, plain scoring; the d1e4dd0-era fixed binary)
  hard   the 14 hard games at 100,000: five shifted copies (rep-hard-ucf+uc+undo-1.csv.gz)
  61     the 61 cheaper stalled games at 50,000: five shifted copies (rep-stalled61-...)
  heavy8 the 8 heavy stalled games at 50,000: the recorded run (bit-identical to the fixed
         binary on these non-duel games) plus up to two scaled copies (rep2-stalled8.csv.gz),
         loaded as analysis/rep2_tables.py loads them
  big6   E11's six big games at E19's budgets: the recorded run plus two scaled copies
         (rep2-bigsix.csv.gz), as rep2_tables.py loads them
  sens8  topic 09's follow-up: E18's seven sensitive games and duel:seed=53 at 50,000, five
         scaled copies, lab run with precise scoring (results/f09-sens-run-*.csv.gz)
  free13 this round's two more copies of UCF and UC on leduc:ranks=13 at 20,000 (scales 1 +- 2e-10;
         results/f14-free13.csv, lab run, precise), added to big6

Per pair (UCF/UC: FREE; UC/UNDO: the cap; UCF/UNDO: both) and set:
  acts      games where the two runs differ in at least one copy (final NashConvs of the
            average and the last iterate not equal to 1e-12 relative): the modifier changed
            the trajectory there
  matters   games where the scores (rel2 floor, 2e-15 x range) differ by more than 0.01
            (log10) in at least one copy
  every     games won or lost in every copy (the lab's convention: the first rule's worst copy
            beats the second's best by more than 0.01), at the rel2 floor and the abs floor
  paired    games where the same-copy difference has the same sign and exceeds 0.01 in every
            copy (copies paired by shift or scale)
  ratio     geometric mean of NashConv ratios with its 5-95% band over 20,000 draws of one copy
            per game and rule (rel2 floor)
Score: log10 min(average, last iterate) NashConv at the budget, floored as named.

Writes results/f14-free.md and results/f14-free-games.csv (per game and pair).
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
import rep_shift  # noqa: E402

LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f14/bin/lab-f0e3a1a-before.exe"
NAMES = {"ucf": "UCF", "uc": "UC", "undo": "UNDO"}
RULE_KEY = {rep_shift.RULES[k]: k for k in NAMES}
PAIRS = [("ucf", "uc"), ("uc", "undo"), ("ucf", "undo")]
WHAT = {("ucf", "uc"): "FREE", ("uc", "undo"): "the cap", ("ucf", "undo"): "cap and FREE"}
TOL = 0.01
DRAWS = 20_000


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def ranges(games):
    out = {}
    for g in games:
        text = subprocess.run([LAB, "info", g], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
        cells = [c.strip() for c in text[1].split(",")]
        out[g] = float(cells[-2]) - float(cells[-3])
    return pd.Series(out)


def rep2_tables():
    spec = importlib.util.spec_from_file_location("rep2_tables", ROOT / "analysis" / "rep2_tables.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def scores(d, rng):
    d = d.copy()
    d["range"] = d.game.map(rng)
    best = np.minimum(d.nash_conv, d.nash_conv_last)
    d["abs"] = np.log10(np.maximum(best, 1e-15))
    d["rel2"] = np.log10(np.maximum(best, 2e-15 * d["range"]))
    return d


def load_sets():
    sets = {}
    m = rep2_tables()
    sets["192"] = pd.read_csv(source("rep-mixed.csv"), dtype={"scale": str})
    sets["hard"] = pd.read_csv(source("rep-hard-ucf+uc+undo-1.csv"), dtype={"scale": str})
    s61 = pd.read_csv(source("rep-stalled61-ucf+uc+undo-1.csv"), dtype={"scale": str})
    sets["61"] = s61[s61.steps == 50_000]
    for name, kind, stage in (("heavy8", "stalled", "stalled8"), ("big6", "bigsix", "bigsix")):
        rec = m.recorded(kind, list(NAMES))
        new = m.rep2(stage).drop(columns=["wall", "mode"], errors="ignore")
        sets[name] = pd.concat([rec, new], ignore_index=True)
    sens = []
    for k in ("1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"):
        d = pd.read_csv(source(f"f09-sens-run-{k}.csv"))
        d = d[d.rule.isin(RULE_KEY)]
        last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
        base = last.game.str.replace(r"\+scale:.*$", "", regex=True)
        sens.append(pd.DataFrame({"game": base, "rule": last.rule.map(RULE_KEY), "scale": k, "shift": 0,
                                  "nash_conv": last.nash_conv, "nash_conv_last": last.nash_conv_last}))
    sets["sens8"] = pd.concat(sens, ignore_index=True)
    if source("f14-free13.csv").exists():
        # this round's two more copies of UCF and UC on leduc:ranks=13 (scales 1 +- 2e-10), with the big six's three
        d = pd.read_csv(source("f14-free13.csv"))
        d = d[d.rule.isin(RULE_KEY) & (d.steps <= 20_005)]
        last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
        scale = last.game.str.extract(r"\+scale:(.*)$")[0].fillna("1")
        sets["big6"] = pd.concat([sets["big6"], pd.DataFrame({"game": last.game.str.replace(r"\+scale:.*$", "", regex=True), "rule": last.rule.map(RULE_KEY),
                                  "scale": scale, "shift": 0, "nash_conv": last.nash_conv, "nash_conv_last": last.nash_conv_last})], ignore_index=True)
    out = {}
    for name, d in sets.items():
        d = d[d.rule.isin(NAMES)].copy()
        d["scale"] = d["scale"].astype(str)
        d["copy"] = d["scale"] + "/" + d["shift"].astype(int).astype(str)
        d = d.drop_duplicates(["game", "rule", "copy"])
        out[name] = d
    allgames = sorted(set().union(*[set(d.game) for d in out.values()]))
    rng = ranges(allgames)
    return {k: scores(v, rng) for k, v in out.items()}


def per_game(d, a, b):
    rows = []
    for g, x in d.groupby("game"):
        pa = x[x.rule == a].set_index("copy")
        pb = x[x.rule == b].set_index("copy")
        common = pa.index.intersection(pb.index)
        if len(pa) == 0 or len(pb) == 0:
            continue
        same = [(np.isclose(pa.loc[c, "nash_conv"], pb.loc[c, "nash_conv"], rtol=1e-12, atol=0)
                 and np.isclose(pa.loc[c, "nash_conv_last"], pb.loc[c, "nash_conv_last"], rtol=1e-12, atol=0)) for c in common]
        r = dict(game=g, first=a, second=b, copies_a=len(pa), copies_b=len(pb), paired=len(common), differ=int(len(common) - sum(same)))
        for f in ("rel2", "abs"):
            xa, xb = pa[f].to_numpy(), pb[f].to_numpy()
            diff = (pa.loc[common, f] - pb.loc[common, f]).to_numpy()
            r[f"{f}_matters"] = bool((np.abs(diff) > TOL).any())
            r[f"{f}_win"] = bool(xa.max() < xb.min() - TOL)
            r[f"{f}_lose"] = bool(xa.min() > xb.max() + TOL)
            r[f"{f}_paired_win"] = bool(len(diff) > 0 and (diff < -TOL).all())
            r[f"{f}_paired_lose"] = bool(len(diff) > 0 and (diff > TOL).all())
            r[f"{f}_a"] = f"{xa.min():.2f} / {np.median(xa):.2f} / {xa.max():.2f}"
            r[f"{f}_b"] = f"{xb.min():.2f} / {np.median(xb):.2f} / {xb.max():.2f}"
            r[f"{f}_mean_diff"] = float(np.mean(diff)) if len(diff) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def ratio(d, a, b, rng, f="rel2"):
    A = {g: v[f].to_numpy() for g, v in d[d.rule == a].groupby("game")}
    B = {g: v[f].to_numpy() for g, v in d[d.rule == b].groupby("game")}
    common = sorted(set(A) & set(B))
    gm = np.zeros(DRAWS)
    for g in common:
        gm += A[g][rng.integers(0, len(A[g]), DRAWS)] - B[g][rng.integers(0, len(B[g]), DRAWS)]
    gm /= len(common)
    mean = np.mean([A[g].mean() - B[g].mean() for g in common])
    lo, hi = np.percentile(gm, [5, 95])
    return 10 ** mean, 10 ** lo, 10 ** hi, len(common)


def main():
    rng = np.random.default_rng(20261221)
    sets = load_sets()
    titles = {"192": "192 mixed at 5,000 (5 shifted copies, plain)", "hard": "14 hard at 100,000 (5 shifted, plain)",
              "61": "61 stalled at 50,000 (5 shifted, plain)", "heavy8": "8 heavy stalled at 50,000 (recorded + up to 2 scaled)",
              "big6": "big six at E19's budgets (recorded + 2 scaled; leduc:ranks=13 + 2 more)", "sens8": "sensitive 7 + duel:seed=53 at 50,000 (5 scaled, precise; f09)",
              }
    out = ["# Topic 14 follow-up 3, first step: where do FREE and the cap act?", "",
           "Written by `analysis/f14_free.py` from existing rounding copies (see its docstring for files, binaries and scoring). "
           "Score: log10 min(average, last iterate) NashConv at the budget; rel2 floor 2e-15 x range, abs floor 1e-15. "
           "'Acts': the two rules' runs differ in at least one copy. 'Matters': scores differ by more than 0.01 in some copy (rel2). "
           "'Every copy': the first rule's worst copy beats the second's best by more than 0.01 (the lab's convention). "
           "'Paired': same-copy differences all of one sign and above 0.01.", "",
           "| Set | Pair (what differs) | Games | Acts | Matters (rel2) | Wins / losses in every copy (rel2) | (abs) | Paired wins / losses (rel2) | Ratio (rel2) | 5-95% |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    allrows = []
    for name, d in sets.items():
        for a, b in PAIRS:
            pg = per_game(d, a, b)
            if pg.empty:
                continue
            pg["set"] = name
            allrows.append(pg)
            r, lo, hi, n = ratio(d, a, b, rng)
            out.append(f"| {titles[name]} | {NAMES[a]}/{NAMES[b]} ({WHAT[(a, b)]}) | {n} | {int((pg.differ > 0).sum())} | {int(pg.rel2_matters.sum())} | "
                       f"{int(pg.rel2_win.sum())} / {int(pg.rel2_lose.sum())} | {int(pg.abs_win.sum())} / {int(pg.abs_lose.sum())} | "
                       f"{int(pg.rel2_paired_win.sum())} / {int(pg.rel2_paired_lose.sum())} | {r:.3g} | {lo:.3g} to {hi:.3g} |")
    g = pd.concat(allrows, ignore_index=True)
    g.to_csv(RESULTS / "f14-free-games.csv", index=False)
    out += ["", "## Games won or lost in every copy, or paired in every copy (rel2)", "",
            "| Set | Game | Pair | First rule: lowest / median / highest | Second rule | Every copy | Paired |", "|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        if r.rel2_win or r.rel2_lose or r.rel2_paired_win or r.rel2_paired_lose:
            every = "win" if r.rel2_win else "loss" if r.rel2_lose else "-"
            paired = "win" if r.rel2_paired_win else "loss" if r.rel2_paired_lose else "-"
            out.append(f"| {r.set} | `{r.game}` | {NAMES[r.first]}/{NAMES[r.second]} | {r.rel2_a} | {r.rel2_b} | {every} | {paired} |")
    out += ["", "## Where FREE acts: UCF against UC, games whose runs differ in some copy", "",
            "| Set | Game | Copies differing / paired | UCF: lowest / median / highest (rel2) | UC | Mean same-copy difference |", "|---|---|---|---|---|---|"]
    for _, r in g[(g.first == "ucf") & (g.second == "uc") & (g.differ > 0)].iterrows():
        out.append(f"| {r.set} | `{r.game}` | {r.differ} / {r.paired} | {r.rel2_a} | {r.rel2_b} | {r.rel2_mean_diff:+.2f} |")
    out += ["", "## Where the cap acts: UC against UNDO, games whose scores differ by more than 0.01 in some copy", "",
            "| Set | Game | Copies differing / paired | UC: lowest / median / highest (rel2) | UNDO | Mean same-copy difference |", "|---|---|---|---|---|---|"]
    for _, r in g[(g.first == "uc") & (g.second == "undo") & g.rel2_matters].iterrows():
        out.append(f"| {r.set} | `{r.game}` | {r.differ} / {r.paired} | {r.rel2_a} | {r.rel2_b} | {r.rel2_mean_diff:+.2f} |")
    (RESULTS / "f14-free.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
