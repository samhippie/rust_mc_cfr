"""Topic 63: the runs. Each stage can be stopped and started again; finished runs are kept in HOME/runs

    python experiments/t63_runs.py check     amendment 2: is one run read at 10^6, 10^7 and 10^8 nodes the same as three runs? The smallest of the eight, seed 1
    python experiments/t63_runs.py time      seed 1 of one duel, one dice game and one signal game, both ways, and what step 1 will cost
    python experiments/t63_runs.py step1     the eight and their controls, both ways, seeds 1 to 4 -> results/t63-step1.csv
    python experiments/t63_runs.py step2     the variants of results/t63-variants.csv, the same way -> results/t63-step2.csv
"""

import csv
import datetime
import sys

import t63_lib as T

SMALL = "signal:seed=600+depth:4+reveal:0.1"
ONE_EACH = [T.EIGHT[0], T.EIGHT[2], SMALL]
KEEP = ["game", "estimator", "seed", "steps", "touches", "seconds", "nash_conv", "nash_conv_last", "value"]


def pairs():
    return list(csv.DictReader(open(T.RESULTS / "t63-controls.csv", newline="")))


def games():
    return T.EIGHT + [r["control"] for r in pairs()]


def check():
    same = lambda r: {k: r[k] for k in KEEP if k != "seconds"}  # noqa: E731
    bad, jobs = [], []
    for est in (T.OS, T.ES):
        jobs += [(est, None)] + [(est, b) for b in T.BUDGETS]
    got = {}
    T.in_parts(jobs, lambda j: got.update({j: T.run(SMALL, j[0], 1) if j[1] is None else T.run(SMALL, j[0], 1, first=j[1], last=j[1])}))
    for est in (T.OS, T.ES):
        for k, b in enumerate(T.BUDGETS):
            a, z = same(got[est, None][k]), same(got[est, b][-1])
            print("same" if a == z else "DIFFERENT", est, b, a["touches"], z["touches"])                        # no error is shown here
            bad += [] if a == z else [(est, b, a, z)]
    print("amendment 2 holds" if not bad else bad)


def timed():
    secs = {}
    T.in_parts([(g, e) for g in ONE_EACH for e in (T.OS, T.ES)], lambda j: secs.update({j: float(T.run(*j, 1)[-1]["seconds"])}))
    for j, s in secs.items():
        print(f"{s:6.1f} s  {j}")
    family = {g.split(":")[0]: sum(secs[g, e] for e in (T.OS, T.ES)) for g in ONE_EACH}
    print(f"step 1: {sum(4 * family[g.split(':')[0]] for g in games()) / 3600:.3f} core-hours")


def table(which, name):
    jobs = [(g, e, s) for g in dict.fromkeys(which) for s in T.SEEDS for e in (T.OS, T.ES)]
    got = {}

    def work(j):
        got[j] = T.run(*j)
        if len(got) % 16 == 0:
            print(f"  {datetime.datetime.now():%H:%M:%S} {len(got)} of {len(jobs)}", flush=True)

    T.in_parts(jobs, work)
    with open(T.RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, KEEP, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(r for j in jobs for r in got[j])
    print(f"{name}: {len(jobs)} runs, {sum(float(got[j][-1]['seconds']) for j in jobs) / 3600:.3f} core-hours", flush=True)


if __name__ == "__main__":
    T.settle()
    what = sys.argv[1:]
    if what == ["check"]:
        check()
    elif what == ["time"]:
        timed()
    elif what == ["step1"]:
        table(games(), "t63-step1.csv")
    elif what == ["step2"]:
        table([r["game"] for r in csv.DictReader(open(T.RESULTS / "t63-variants.csv", newline=""))], "t63-step2.csv")
    else:
        sys.exit(__doc__)
