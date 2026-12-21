"""Topic 09 follow-up 5: are the small-sum gains real, and what do R/sparse's restarts keep?

    python analysis/f09_cosine.py          (results/f09-unit.md, f09-cosine.csv, f09-cosine.md)

1. The gains over copies (experiments/f09_runs.py unit): R/sparse and /unit:3, /unit:10, /unit:30 on
   signal:seed=5 and leduc:bets=2-2 at 50,000, five copies each (the game scaled by 1, 1 +- 1e-10,
   1 +- 2e-10). Score: log10 of the lower of the answer's and the last iterate's NashConv over the
   payoff range at the last checkpoint, floored at 2e-15 (the 1e-15-of-the-payoff floor alongside).
   A gain holds in every copy when the rule's worst copy beats R/sparse's best by more than 0.01.
   The difference's 5-95% band is over 20,000 draws of one copy of each.

2. The measure (experiments/f09_cosine.py records): at each restart s of R/sparse, per infoset with at
   least two actions, from the cycle record:
   - kept: the regret vector at pass s (the restart has set it to the kept mass spread as the target
     strategy says); before: the regret vector at pass s-1;
   - ahead: the instantaneous regrets summed over the passes after s up to s+100 or the pass before
     the next restart;
   - cos_kept, cos_before: their cosines with ahead (follow-up 5's measure is cos_kept);
   - held: the kept mass (sum of positive regrets) over the mean L1 size of one pass's instantaneous
     regret ahead (passes' worth held, the inverse of the effective step);
   - move: L1 of ahead over the kept mass;
   - identity (results/f09-cosine.csv only): the share of the infoset's passes ahead where
     |sum_a sigma_t(a) r_t(a)| > 1e-9 sum_a |r_t(a)|. The record's sigma is the strategy after the
     pass's update (Solver::diagnostics returns self.sigma), not always the one the pass's regrets were
     taken against, so this is not zero; it is kept as a note, not used.
   Weights: own reach x counterfactual reach at pass s (the infoset's reach probability); infosets
   below 1e-6 are left out. Per restart the weighted median; per game the median over restarts.
   Prediction: the winners' median cos_kept below 0.3, the controls' above 0.7.
"""

import importlib.util
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("f09_cos_exp", ROOT / "experiments" / "f09_cosine.py")
cos_exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cos_exp)
SCALES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
R = "pdcfr+" + T
UNIT = {f"{R}/unit:{k}": f"/unit:{k}" for k in (3, 10, 30)}
DRAWS = 20_000


def wmedian(v, w):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])]) if len(v) else np.nan


def unit_table(out):
    frames = []
    for k in SCALES:
        p = RESULTS / f"f09-unit-run-{k}.csv"
        if p.exists():
            d = pd.read_csv(p)
            frames.append(d.assign(copy=k, game=d.game.str.replace(f"+scale:{k}", "", regex=False)))
    d = pd.concat(frames, ignore_index=True)
    d = d[d.steps <= 50_005]
    last = d.loc[d.groupby(["game", "rule", "copy"]).steps.idxmax()].copy()
    rng = cos_exp.ranges(sorted(last.game.unique()))
    last["range"] = last.game.map(rng) * last["copy"].astype(float)
    nc = np.minimum(last.nash_conv, last.nash_conv_last)
    last["rel2"] = np.log10(np.maximum(nc / last["range"], 2e-15))
    last["abs"] = np.log10(np.maximum(nc, 1e-15))
    last[["game", "rule", "copy", "steps", "nash_conv", "nash_conv_last", "range", "rel2", "abs"]].to_csv(RESULTS / "f09-unit.csv", index=False)
    rgen = np.random.default_rng(5)
    out += ["## 1. The small-sum gains over five copies (results/f09-unit.csv)", "",
            "log10 NashConv over the range at 50,000, floored at 2e-15 (in brackets: log10 NashConv floored at 1e-15 in payoff units).", "",
            "| Game | Rule | " + " | ".join(SCALES) + " | Against R/sparse: mean difference (5-95%) | Ahead in every copy |",
            "|---|---|" + "---|" * len(SCALES) + "---|---|"]
    for g, x in last.groupby("game"):
        base = x[x.rule == R].set_index("copy")
        for rule in [R] + list(UNIT):
            y = x[x.rule == rule].set_index("copy")
            cells = " | ".join(f"{y.at[k, 'rel2']:.2f} ({y.at[k, 'abs']:.2f})" if k in y.index else "" for k in SCALES)
            if rule == R:
                out.append(f"| `{g}` | R/sparse | {cells} | | |")
                continue
            a, b = y.rel2.values, base.rel2.values
            draws = a[rgen.integers(0, len(a), DRAWS)] - b[rgen.integers(0, len(b), DRAWS)]
            lo, hi = np.percentile(draws, [5, 95])
            every = bool(a.max() < b.min() - 0.01)
            out.append(f"| `{g}` | {UNIT[rule]} | {cells} | {np.mean(a) - np.mean(b):+.2f} ({lo:+.2f} to {hi:+.2f}) | {every} |")
    out.append("")
    return last


def measure_record(path, game, s, next_restart):
    a = pd.read_csv(path)
    i = pd.read_csv(str(path).replace(".csv", ".infosets.csv"))
    a = a.sort_values(["step", "infoset", "action"])
    last_pass = min(s + 100, next_restart - 1)
    rows = []
    w = i[i.step == s].set_index("infoset")
    w = (w.own_reach * w.cf_reach)
    kept = a[a.step == s].set_index(["infoset", "action"]).regret
    before = a[a.step == s - 1].set_index(["infoset", "action"]).regret
    ahead = a[(a.step > s) & (a.step <= last_pass)]
    npass = ahead.step.nunique()
    if npass == 0:
        return rows
    summed = ahead.groupby(["infoset", "action"]).instant.sum()
    l1 = ahead.assign(ab=ahead.instant.abs()).groupby(["infoset", "step"]).ab.sum().groupby(level=0).mean()
    per_pass = ahead.assign(x=ahead.sigma * ahead.instant, ab=ahead.instant.abs()).groupby(["infoset", "step"])[["x", "ab"]].sum()
    ident = (per_pass.x.abs() > 1e-9 * per_pass.ab).groupby(level=0).mean()
    for inf, k in kept.groupby(level=0):
        if len(k) < 2 or w.get(inf, 0.0) < 1e-6:
            continue
        kv, bv, dv = k.values, before.loc[inf].values, summed.loc[inf].values
        nk, nb, nd = np.linalg.norm(kv), np.linalg.norm(bv), np.linalg.norm(dv)
        mass = np.maximum(kv, 0).sum()
        rows.append(dict(game=game, restart=s, passes=npass, infoset=inf, weight=w[inf],
                         cos_kept=kv @ dv / (nk * nd) if nk > 0 and nd > 0 else np.nan,
                         cos_before=bv @ dv / (nb * nd) if nb > 0 and nd > 0 else np.nan,
                         held=mass / l1[inf] if l1.get(inf, 0) > 0 else np.nan,
                         move=np.abs(dv).sum() / mass if mass > 0 else np.nan,
                         identity=ident.get(inf, np.nan)))
    return rows


def main():
    out = ["# Topic 09 follow-up 5: small sums at restarts", "", "Written by analysis/f09_cosine.py (definitions in its docstring).", ""]
    unit_table(out)
    rs, _ = cos_exp.restarts()
    rows = []
    for g, steps in rs.items():
        for j, s in enumerate(steps):
            p = cos_exp.path_of(g, s)
            if not p.exists():
                continue
            nxt = steps[j + 1] if j + 1 < len(steps) else 10 ** 9
            rows += measure_record(p, g, s, nxt)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f09-cosine.csv", index=False)
    per = []
    for (g, s), x in d.groupby(["game", "restart"]):
        row = dict(game=g, restart=s, infosets=len(x), passes=int(x.passes.iloc[0]))
        for col in ("cos_kept", "cos_before", "held", "move"):
            y = x.dropna(subset=[col])
            if not col.startswith("cos"):
                y = y[y[col] > 0]
            row[col] = wmedian(y[col].values if col.startswith("cos") else np.log10(y[col].values), y.weight.values) if len(y) else np.nan
        row["identity_off"] = float(np.average(x.identity.fillna(0), weights=x.weight))
        per.append(row)
    per = pd.DataFrame(per)
    match = RESULTS / "f09-cos-match.csv"
    m = pd.read_csv(match) if match.exists() else None
    out += ["## 2. What the restarts keep (results/f09-cosine.csv; per restart the reach-weighted median over infosets)", ""]
    if m is not None:
        past = m.past_last_check.astype(bool)
        late = m.past_match_offsets.fillna("").astype(str).str.len() > 0
        out.append(f"Records against their runs (results/f09-cos-match.csv): {int(m.run_match.sum())} of {len(m)} window ends match the run's "
                   f"checkpoint T + c(T) to 4 significant digits; the checkpoints one unit before and after match {int(m.before_match.sum())} and "
                   f"{int(m.after_match.sum())}. The other {int((~m.run_match).sum())} lie past the run's last check (it had stopped checking at its "
                   f"floor), where c(T) misses the last event's own checks; {int((past & late).sum())} of them match 2-3 units later "
                   f"(column past_match_offsets).")
        out.append("")
    out += ["| Game | Role | Restarts | cos_kept: median (range) | cos_before: median | log10 held: median (range) | log10 move: median |",
            "|---|---|---|---|---|---|---|"]
    for g in cos_exp.WINNERS + cos_exp.CONTROLS:
        x = per[per.game == g]
        if not len(x):
            continue
        role = "winner" if g in cos_exp.WINNERS else "control"
        out.append(f"| `{g}` | {role} | {len(x)} | {x.cos_kept.median():+.3f} ({x.cos_kept.min():+.3f} to {x.cos_kept.max():+.3f}) | "
                   f"{x.cos_before.median():+.3f} | {x.held.median():.2f} ({x.held.min():.2f} to {x.held.max():.2f}) | {x.move.median():.2f} |")
    out.append("")
    for role, games in (("winners", cos_exp.WINNERS), ("controls", cos_exp.CONTROLS)):
        x = per[per.game.isin(games)]
        out.append(f"- {role}: median over restarts of cos_kept {x.cos_kept.median():+.3f}, of cos_before {x.cos_before.median():+.3f}, "
                   f"of log10 held {x.held.median():.2f}, of log10 move {x.move.median():.2f} ({len(x)} restarts).")
    out.append("")
    per.to_csv(RESULTS / "f09-cosine-restarts.csv", index=False)
    (RESULTS / "f09-cosine.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
