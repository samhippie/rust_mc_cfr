"""Topic 17: which new games stop UCF, or full prediction

    python experiments/t17_runs.py screen     R/sparse, RSHALF and UCF for 5,000 iterations, copy 1 -> results/t17-screen.csv.gz
    python experiments/t17_runs.py time       20 of the chosen games on copies 2 and 3 at 50,000: what the confirm step would cost
    python experiments/t17_runs.py confirm    every chosen game (or CAP a family) on copies 2 and 3 -> results/t17-confirm.csv.gz
    python experiments/t17_runs.py missed     UCF on copies 2 and 3 of 20 games a family that weren't chosen -> results/t17-missed.csv.gz
    python experiments/t17_runs.py extra      games in a class: UCF without the pace on 2 and 3, UCF on 4, 5 and 6 -> results/t17-extra.csv.gz
    python experiments/t17_runs.py old        the odd games known before (OLD), all of these runs -> results/t17-old.csv.gz

A copy: every payoff times its own 1 + 1e-13 u (topic 21's, the seed is the copy's number). `level` is the score: the better of the answer
and the last iterate, log10 of NashConv over the range, not below CUT. Parts are kept, so a stopped stage goes on where it was.
"""

import hashlib
import io
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import t21_half
import t34_runs
from n16_runs import RS, RSHALF, UCF
from t34_runs import RESULTS, room, training

HOME = t34_runs.HOME.parent / "t17"
LAB = t21_half.LAB = str(t34_runs.HOME.parent / "t35" / "bin" / "lab-2982ba6+t35.exe")
RULES = {"R/sparse": RS, "RSHALF": RSHALF, "UCF": UCF, "no pace": UCF.replace("/pace:0.1:undo/pacecap:100:0.001", "")}
THREE = ["R/sparse", "RSHALF", "UCF"]
OLD = {"full-prediction stall": ["signal:seed=5", "signal:seed=63", "leduc+skew:2:883+drop:0.25:838", "signal:seed=890+skew:1:891", "signal:seed=29", "signal:seed=43", "signal:seed=44"],
       "cap": ["leduc:bets=2-2"], "growth": ["signal:seed=9", "leduc+noise:0.1:953+skew:2:122"],
       "pace or rounding": ["duel:seed=24", "duel:seed=42", "duel:seed=27", "signal:seed=554+mistake:30:1:257", "signal:seed=280+mistake:30:0.5:335+noise:0.03:555"],
       "UCF stuck (topic 33)": ["duel:seed=7770", "duel:seed=9170", "leduc+skew:2:3876", "leduc:bets=2-2+skew:0.5:9487", "leduc:cap=1+mistake:30:0.5:6725", "leduc:cap=1+noise:0.03:3357",
                                "signal:seed=2003"]}
SOLVED, CUT, APART = -11, -13, 3
CAP = 45                                                                   # games a family in `confirm`; all 255 would take 6 core-hours


def level(d):
    return np.log10(np.maximum(np.minimum(d.nash_conv, d.nash_conv_last) / d.range, 10.0 ** CUT))


def one(job):
    game, seed, rules, steps, at = job
    part = HOME / "parts" / f"{hashlib.sha256(repr(job).encode()).hexdigest()[:20]}.csv"
    if not part.exists():
        tree = HOME / "trees" / f"{part.stem}.tree"
        span, start = t21_half.copy(game, seed, tree), time.time()
        p = subprocess.run([LAB, "run", "--jobs", "1", "--games", f"file:{tree}", "--algos", ",".join(RULES[r] for r in rules), "--est", "full", "--steps", str(steps), "--at", at],
                           capture_output=True, text=True, creationflags=0x40)
        tree.unlink()
        if p.returncode:
            raise RuntimeError(f"{job}: {p.stderr[-400:]}")
        d = pd.read_csv(io.StringIO(p.stdout), comment="#")
        name = {v: k for k, v in RULES.items()}
        d = d.assign(game=game, seed=seed, rule=d.rule.map(name), range=span, wall=(time.time() - start) / len(rules))
        assert d.rule.notna().all() and set(d.rule) == set(rules)
        d[["game", "seed", "rule", "steps", "nash_conv", "nash_conv_last", "range", "wall"]].to_csv(part.with_suffix(".tmp"), index=False)
        part.with_suffix(".tmp").replace(part)
    return pd.read_csv(part)


def stage(what, jobs):
    """In blocks, with a look at the training before each"""
    while (now := training()) and now > 24.7:
        print(f"training at {now:.1f} s an iteration: not starting yet", flush=True)
        time.sleep(110)
    start, rows, total = time.time(), [], len(jobs)
    while jobs:
        n = room()
        block, jobs = jobs[:8 * n], jobs[8 * n:]
        with ThreadPoolExecutor(n) as pool:
            rows += pool.map(one, block)
        print(f"  {what}: {len(rows)} of {total} done, {time.time() - start:.0f} s, training at {training() or 0:.1f} s", flush=True)
    d = pd.concat(rows, ignore_index=True)
    print(f"{what}: {d.drop_duplicates(['game', 'seed', 'rule']).wall.sum() / 3600:.2f} core-hours", flush=True)
    return d


def at(d, budget):
    """Every run's level at a budget: the first row at or past it (a restart check may step over it)"""
    x = d[(d.steps >= budget) & (d.steps < budget + 6)].sort_values("steps").drop_duplicates(["game", "seed", "rule"])
    return x.assign(level=level(x)).set_index(["game", "seed", "rule"]).level.unstack("rule")


def games():
    return pd.read_csv(RESULTS / "t17-games.csv")


def chosen():
    """The games two rules put APART orders apart in the screen, and those UCF hasn't solved in it"""
    x = at(pd.read_csv(RESULTS / "t17-screen.csv.gz"), 5000).droplevel("seed")
    g = games().set_index("game")
    g["apart"], g["unsolved"] = x[THREE].max(axis=1) - x[THREE].min(axis=1) >= APART, x.UCF > SOLVED
    return g


def confirmed():
    """The chosen games within the cap, the largest first"""
    g = chosen()
    g = g[g.apart | g.unsolved]
    g = g.sort_values("nodes", ascending=False)
    timed = g.index.isin(timing(g).index)                                  # a random draw too, so these can be the first of each family's
    return pd.concat([g[timed], *(x.sample(min(len(x), CAP - (timed & (g.family == f)).sum()), random_state=17) for f, x in g[~timed].groupby("family"))]).sort_values("nodes", ascending=False)


def timing(g):
    return g.sample(20, random_state=1)


def classes():
    """Per confirmed game: UCF's, R/sparse's and RSHALF's levels in copies 2 and 3 at 50,000, and the classes these decide"""
    x = at(pd.read_csv(RESULTS / "t17-confirm.csv.gz"), 50_000).unstack("seed")
    d = pd.DataFrame({"full-prediction stall": (x["R/sparse"] - x["RSHALF"] >= APART).all(axis=1), "UCF stuck": (x["UCF"] > SOLVED).all(axis=1)})
    d["split"] = (x["UCF"] > SOLVED).any(axis=1) & ~d["UCF stuck"]         # the two copies disagree
    return d


LONG = (50_000, "1000,5000,20000,50000")

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "screen":
        d = stage(what, [(g, 1, THREE, 5000, "1000,5000") for g in games().sort_values("nodes", ascending=False).game])
        d.to_csv(RESULTS / "t17-screen.csv.gz", index=False)
        print(chosen().groupby("family")[["apart", "unsolved"]].agg("sum").to_string())
    elif what == "time":
        g = chosen()
        g = g[g.apart | g.unsolved].sort_values("nodes", ascending=False)
        some = timing(g)
        d = stage(what, [(n, s, THREE, *LONG) for n in some.index for s in (2, 3)])
        each = d.drop_duplicates(["game", "seed", "rule"]).wall.sum() / len(some)
        print(f"{each:.0f} s a game; {len(g)} chosen {g.family.value_counts().to_dict()}: {each * len(g) / 3600:.2f} core-hours for all")
    elif what == "confirm":
        stage(what, [(n, s, THREE, *LONG) for n in confirmed().index for s in (2, 3)]).to_csv(RESULTS / "t17-confirm.csv.gz", index=False)
        print(classes().sum().to_string())
    elif what == "missed":
        g = chosen()
        g = g[~(g.apart | g.unsolved)]
        g = pd.concat(x.sample(20, random_state=17) for _, x in g.groupby("family"))
        stage(what, [(n, s, ["UCF"], *LONG) for n in g.index for s in (2, 3)]).to_csv(RESULTS / "t17-missed.csv.gz", index=False)
    elif what == "extra":
        c = classes()
        c = c[c.any(axis=1)]
        d = stage(what, [(n, s, [r], *LONG) for n in c.index for s, r in ((2, "no pace"), (3, "no pace"), (4, "UCF"), (5, "UCF"), (6, "UCF"))])
        d.to_csv(RESULTS / "t17-extra.csv.gz", index=False)
    elif what == "old":
        jobs = [(n, s, [*THREE, "no pace"] if s < 4 else ["UCF"], *LONG) for x in OLD.values() for n in x for s in range(2, 7)]
        stage(what, jobs).to_csv(RESULTS / "t17-old.csv.gz", index=False)
    else:
        sys.exit(__doc__)
