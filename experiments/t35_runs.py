"""Topic 35: does the new sampled rule hold up on unused games, and is a growing hold better still?

    python experiments/t35_runs.py tune      C of `hold:sqrt:C` on half B's 80 games and topic 34's 90 settled ones, 8 seeds, 10^7 nodes
    python experiments/t35_runs.py new       P1, P2: 120 unsettled and 60 settled new games (results/t35-games.csv), 16 seeds, 10^7 nodes
    python experiments/t35_runs.py large     P3: a dozen larger games at 10^7 and 10^8 nodes, 4 seeds
    python experiments/t35_runs.py refs      added after seeing the above: with ordinary draws, the old default (new dice games, larger games) and the
                                             variant the lab advises for noisy games (all of them); 8 seeds on the new games, 4 on the larger

NOW is the rule the lab recommends, A topic 34's candidate, B the same with a growing hold. Each stage writes results/t35-STAGE.csv.gz
as topic 34's do; the driver, its cache and its look at the training's speed before each game are topic 34's.
"""

import sys
import time

import pandas as pd

import t27_runs
import t34_runs
from t34_runs import OLD, OS, REC, RESULTS, training

t34_runs.HOME = t34_runs.HOME.parent / "t35"
t34_runs.LAB = t34_runs.HOME / "bin" / "lab-2982ba6+t35.exe"
CS = ["0.03", "0.1", "0.3", "1"]
CHOSEN = "0.3"                                                             # from `tune` (results/t35-tables.md), set before `new`
NOW, A = (REC, OS.format(""), "1000"), (OLD, OS.format("+even:all"), "1000/hold:10")
PLAIN, NOISY = (OLD, OS.format(""), "1000"), (REC + "/guess:base:0.3", OS.format(""), "1000")


def growing(c):
    return (OLD, OS.format("+even:all"), f"1000/hold:sqrt:{c}")


def old_settled():
    d = pd.read_csv(RESULTS / "t34-kinds.csv")
    return [g for g in d[d.pure].game if g != "leduc+reveal:0.5+depth:3"]                             # there P2 never has a choice


def tune():
    return [(g, growing(c), 10_000_000, 8) for g in [*t27_runs.half_b().index, *old_settled()] for c in CS]


def games(which):
    d = pd.read_csv(RESULTS / "t35-games.csv")
    return d[d["set"] == which].game.tolist()


def new():
    return [(g, c, 10_000_000, 16) for g in games("new") for c in (NOW, A, growing(CHOSEN))]


def large():
    return [(g, c, n, 4) for n in (10_000_000, 100_000_000) for g in games("large") for c in (NOW, A, growing(CHOSEN))]


def refs():
    small = [(g, NOISY, 10_000_000, 8) for g in games("new")] + [(g, PLAIN, 10_000_000, 8) for g in games("new") if g.startswith("liars")]
    return small + [(g, c, n, 4) for n in (10_000_000, 100_000_000) for g in games("large") for c in (PLAIN, NOISY)]


if __name__ == "__main__":
    stages = dict(tune=tune, new=new, large=large, refs=refs)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    what, start, rows = sys.argv[1], time.time(), []
    jobs = stages[what]()
    while (now := training()) and now > 24.7:                              # the look before the stage
        print(f"training at {now:.1f} s an iteration: not starting yet", flush=True)
        time.sleep(110)
    for k, job in enumerate(jobs):
        rows.append(t34_runs.lab(*job))
        if k % 100 == 99:
            print(f"  {what}: {k + 1} of {len(jobs)}, {time.time() - start:.0f} s, training at {training() or 0:.1f} s", flush=True)
    d = pd.concat(rows)
    d.to_csv(RESULTS / f"t35-{what}.csv.gz", index=False)
    print(f"{what}: {len(d)} runs, {d.seconds.sum() / 3600:.2f} core-hours, training at {training() or 0:.1f} s", flush=True)
