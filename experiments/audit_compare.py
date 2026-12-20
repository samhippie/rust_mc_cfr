"""Audit: the working tree's lab against HEAD 5011637's (target-alt3/lab-old-5011637.exe), to
show the applied fix (features' M constant summed in level order) changes no `lab run` result:
12 games from the mixed set, UCF, pdcfr+ and plus, 1,000 iterations; and `lab features` on 6
games. Writes results/audit-compare-*.csv and prints whether they match."""
import pandas as pd
from audit_common import *

OLD = ROOT / "target-alt3" / "lab-old-5011637.exe"
NEW = BIN / "lab.exe"
GAMES12 = ["duel:seed=42", "duel:seed=56", "duel:seed=64", "duel:seed=35", "duel:seed=4", "duel:seed=383+depth:5",
           "kuhn", "leduc", "kuhn:6+skew:2:422", "leduc+skew:2:883+drop:0.25:838", "signal:seed=5", "liars-dice:sides=3:dice=1-2:wild=1"]
FEAT = ["duel:seed=56", "duel:seed=64", "kuhn:6+skew:2:422", "leduc", "signal:seed=5", "goofspiel:4:info=winners"]

if __name__ == "__main__":
    lower_priority()
    for name, exe in (("old", OLD), ("new", NEW)):
        out = RESULTS / f"audit-compare-runs-{name}.csv"
        out.unlink(missing_ok=True)
        run(exe, "run", "--jobs", 2, "--games", ",".join(GAMES12), "--algos", f"{UCF},pdcfr+,plus", "--est", "full",
            "--steps", 1000, "--points", 4, "--out", out)
        fo = RESULTS / f"audit-compare-features-{name}.csv"
        fo.unlink(missing_ok=True)
        run(exe, "features", *FEAT, "--solve", 500, "--probe", 200, "--jobs", 2, "--out", fo)
    a, b = (pd.read_csv(RESULTS / f"audit-compare-runs-{n}.csv").drop(columns="seconds").sort_values(["run_id", "steps"]).reset_index(drop=True) for n in ("old", "new"))
    print(f"runs: {len(a)} rows; identical: {a.equals(b)}")
    fa, fb = (pd.read_csv(RESULTS / f"audit-compare-features-{n}.csv", dtype=str).sort_values("game").reset_index(drop=True) for n in ("old", "new"))
    print(f"features: {len(fa)} games; identical as printed: {fa.equals(fb)}")
