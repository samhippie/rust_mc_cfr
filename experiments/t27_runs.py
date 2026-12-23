"""Topic 27, P4: evenly spread chance draws (`--est es+even`, one count per chance node as in the paper, and
`es+even:each`, one per node and traverser) against independent ones

    python experiments/t27_runs.py paper      Kuhn and 3-rank Leduc at the paper's budgets, 200 seeds
    python experiments/t27_runs.py halfb      half B's 80 games where chance has a share: `cfr` with es and
                                              es+even, 32 seeds, 10^7 nodes
    python experiments/t27_runs.py full       full CFR on the same games after the same number of iterations
    python experiments/t27_runs.py own        P4c: dcfr:2:0.5:1 with os:0.6/predict, batches of 1,000, 16 seeds
    python experiments/t27_runs.py dice       the paper's liar's dice at three budgets, 32 seeds
    python experiments/t27_runs.py batch      T2, void: --batch is only the discount clock, which cfr does not use, so
                                              these are halfb's runs again

The same with one count per node and traverser, written down after the runs above:

    python experiments/t27_runs.py halfa      T3b: half A, es, es+even and es+even:each, 16 seeds; and full CFR
    python experiments/t27_runs.py owna       P4c on half A, all three draws, 16 seeds
    python experiments/t27_runs.py each       paper, dice, halfb, own and batch with +even:each -> t27-each-WHAT.csv.gz

Each writes results/t27-WHAT.csv.gz: the run CSV's columns, last checkpoint of each budget only. Runs a game's
seeds side by side with `lab run --jobs` (JOBS, default 10), at idle priority. A finished game is kept in
HOME/runs and not run again.
"""

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t27")
LAB = HOME / "bin" / "lab-f5aafce+each.exe"                                 # runs lab-f5aafce+even.exe's lines the same, bit for bit
JOBS = int(os.environ.get("JOBS", 10))
DICE = "liars-dice:sides=6:dice=1-1:wild=1"
BUDGET = 10_000_000


def half(which):
    """Half A (0) or B (1) of the 192 mixed games (experiments/t16_literature.py), where chance has a share of the variance"""
    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT / "analysis"))
    spec = importlib.util.spec_from_file_location("t16_runs", ROOT / "experiments" / "t16_literature.py")   # analysis/ has one too
    t16_literature = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t16_literature)
    s = pd.read_csv(RESULTS / "t27-shares.csv").set_index("game").loc[t16_literature.halves()[which]]
    return s[s.reach_chance > 1e-9].sort_values("nodes")


def lab(what, game, *options):
    out = HOME / "runs" / what / (hashlib.md5((game + " ".join(map(str, options))).encode()).hexdigest() + ".csv")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        part.unlink(missing_ok=True)
        subprocess.run([str(LAB), "run", "--games", game, *map(str, options), "--jobs", str(JOBS), "--out", str(part)],
                       check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
        part.replace(out)
    return pd.read_csv(out)


def half_b():
    return half(1)


def last(d):
    return d.sort_values("steps").groupby(["game", "rule", "estimator", "seed"], as_index=False).last()


PLAIN = "es,es+even"
OWN = "os:0.6/predict,os:0.6+even/predict"


def fixed_budget(what, game, est, nodes, seeds, *more):
    return last(lab(what, game, "--est", est, *more, "--touches", nodes, "--first", nodes, "--seeds", f"1-{seeds}"))


def full_cfr(what, game, steps):
    steps = max(round(steps), 1)
    return last(lab(what, game, "--algos", "cfr", "--est", "full", "--steps", steps, "--first", steps))


def paper(est):
    return [fixed_budget("paper", game, est, nodes, 200, "--algos", "cfr") for game, nodes in (("kuhn:3", 800_000), ("leduc:ranks=3", 1_500_000))]


def dice(est):
    return [fixed_budget("dice", DICE, est, nodes, 32, "--algos", "cfr").assign(budget=nodes) for nodes in (150_000, 1_000_000, 10_000_000)]


def halfb(game, g, est):
    return [fixed_budget("halfb", game, est, BUDGET, 32, "--algos", "cfr")]


def own(game, g, est):
    return [fixed_budget("own", game, est, BUDGET, 16, "--algos", "dcfr:2:0.5:1", "--batch", 1000)]


def full(game, g, est):
    return [full_cfr("full", game, BUDGET / g.reach_work / 2)]              # an iteration is a traversal for each player


def batch(game, g, est):
    parts = []
    for size in (30, 300):
        e = fixed_budget("batch", game, est, BUDGET, 16, "--algos", "cfr", "--batch", size)
        parts.append(e)
        if est == PLAIN:
            parts.append(full_cfr("batch", game, e.steps.mean() / 2 / size).assign(batch=size))
    return parts


def halfa(game, g, est):
    part = 1 if g.nodes < 5000 else 10                                     # a tenth of the iterations on large games: an upper bound
    return [fixed_budget("halfa", game, est, BUDGET, 16, "--algos", "cfr"), full_cfr("halfa", game, BUDGET / g.reach_work / 2 / part)]


def save(name, rows):
    d = pd.concat(rows)
    d.to_csv(RESULTS / f"t27-{name}.csv.gz", index=False)
    print(name, len(d), "rows,", f"{d.seconds.sum() / 3600:.2f} core-hours", flush=True)


def over(which, f, est):
    return [part for game, g in half(which).iterrows() for part in f(game, g, est)]


def main(what):
    if what == "each":
        for f in (paper, dice):
            save(f"each-{f.__name__}", f("es+even:each"))
        for f, est in ((halfb, "es+even:each"), (own, "os:0.6+even:each/predict"), (batch, "es+even:each")):
            save(f"each-{f.__name__}", over(1, f, est))
    elif what in ("paper", "dice"):
        save(what, dict(paper=paper, dice=dice)[what](PLAIN))
    elif what == "halfa":
        save(what, over(0, halfa, "es,es+even,es+even:each"))
    elif what == "owna":
        save(what, over(0, own, OWN + ",os:0.6+even:each/predict"))
    else:
        save(what, over(1, dict(halfb=halfb, full=full, own=own, batch=batch)[what], OWN if what == "own" else PLAIN))


if __name__ == "__main__":
    if not set(sys.argv[1:]) & {"paper", "halfb", "full", "own", "dice", "batch", "halfa", "owna", "each"}:
        sys.exit(__doc__)
    for what in sys.argv[1:]:
        main(what)
