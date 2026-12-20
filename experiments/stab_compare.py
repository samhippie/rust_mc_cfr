"""Robustness work (results/stab-report.md): the working tree's lab against HEAD d1e4dd0's
(target-alt3/lab-old-d1e4dd0.exe, built from the unchanged tree before any edit), to show the
latent-issue guards (pace product floor, unbounded discount tables) and the new code paths
with their defaults change no `lab run` result.

  1. 12 mixed-set games (audit_compare's) x UCF, PDCFR+ and CFR+ at 1,000 full iterations,
     old and new: identical in every column but seconds?
  2. Sampled runs that read the discount tables across gaps (dcfr and pdcfr+, external
     sampling, 20,000 traversals) on 4 games, old and new.
  3. New only: UCF/margin:0 must equal UCF bit for bit (the margin's tests with M = 0 are the
     plain ones), and `--nc precise` must leave the runs' steps the same while changing only
     NashConv columns by rounding-sized amounts (reported, not required).

One process per game, --jobs 1, below-normal priority. Writes results/stab-compare-*.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import BIN, RESULTS, ROOT, UCF, lower_priority, run  # noqa: E402

OLD = ROOT / "target-alt3" / "lab-old-d1e4dd0.exe"
NEW = BIN / "lab.exe"
GAMES12 = ["duel:seed=42", "duel:seed=56", "duel:seed=64", "duel:seed=35", "duel:seed=4", "duel:seed=383+depth:5",
           "kuhn", "leduc", "kuhn:6+skew:2:422", "leduc+skew:2:883+drop:0.25:838", "signal:seed=5", "liars-dice:sides=3:dice=1-2:wild=1"]
SAMPLED = ["kuhn", "leduc", "duel:seed=56", "signal:seed=5"]


def runs(exe, name, games, algos, extra, nc=None):
    out = RESULTS / f"stab-compare-{name}.csv"
    out.unlink(missing_ok=True)
    for g in games:
        args = ["run", "--jobs", 1, "--games", g, "--algos", algos, *extra, "--out", out]
        if nc:
            args += ["--nc", nc]
        run(exe, *args)
    return pd.read_csv(out)


def same(a, b):
    a = a.drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
    b = b.drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True)
    return len(a), a.equals(b)


if __name__ == "__main__":
    lower_priority()
    full = ["--est", "full", "--steps", 1000, "--points", 4]
    sampled = ["--est", "external", "--steps", 20000, "--first", 1000, "--points", 4, "--seeds", "1-2"]
    algos = f"{UCF},pdcfr+,plus"
    old = runs(OLD, "full-old", GAMES12, algos, full)
    new = runs(NEW, "full-new", GAMES12, algos, full)
    print("1. full passes, old vs new: %d rows, identical: %s" % same(old, new))
    so = runs(OLD, "sampled-old", SAMPLED, "dcfr,pdcfr+", sampled)
    sn = runs(NEW, "sampled-new", SAMPLED, "dcfr,pdcfr+", sampled)
    print("2. sampled (discount tables), old vs new: %d rows, identical: %s" % same(so, sn))
    m0 = runs(NEW, "margin0", GAMES12, UCF + "/margin:0", full)
    u = new[new.rule == UCF].drop(columns=["run_id", "rule", "seconds"]).sort_values(["game", "steps"]).reset_index(drop=True)
    m = m0.drop(columns=["run_id", "rule", "seconds"]).sort_values(["game", "steps"]).reset_index(drop=True)
    print(f"3a. UCF/margin:0 vs UCF: {len(m)} rows, identical: {u.equals(m)}")
    p = runs(NEW, "precise", GAMES12, algos, full, nc="precise")
    for d in (new, p):
        d["seq"] = d.groupby("run_id").cumcount()
    j = new.merge(p, on=["run_id", "seq"], suffixes=("", "_p"))
    assert len(j) == len(new) == len(p)
    print(f"3b. --nc precise: steps and values equal where expected: steps {bool((j.steps == j.steps_p).all())}, touches {bool((j.touches == j.touches_p).all())}, value {bool((j.value == j.value_p).all())}")
    for col in ("nash_conv", "nash_conv_last"):
        d = (j[col] - j[col + "_p"]).abs()
        rel = d / j[[col, col + "_p"]].abs().max(axis=1).replace(0, np.nan)
        print(f"    {col}: {int((d > 0).sum())} of {len(j)} differ; largest |diff| {d.max():.3g}; "
              f"largest relative {rel.max():.3g}; plain negative {int((j[col] < 0).sum())}, precise negative {int((j[col + '_p'] < 0).sum())}")
