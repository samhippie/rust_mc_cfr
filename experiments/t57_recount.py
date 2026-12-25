"""Topic 57 counted again from the raw parts. Imports nothing of the topic's other scripts, of the lab or of chain.py

    python experiments/t57_recount.py numbers     effects, bands and verdicts from the parts, against results/t57-*.csv
    python experiments/t57_recount.py games       which games must mix, by all pure plans of one player against all of the other, against results/t57-traits.csv
    python experiments/t57_recount.py policies    three fresh parts made again: bit for bit the same, and NashConv of their dumped policies from the game's rules

The redrawings here are others than the analysis's (20,000, Python's generator), so band ends differ a little.
"""
import csv
import ctypes
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HOME, RESULTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t57"), Path(__file__).resolve().parent.parent / "results"
EXE = HOME / "bin" / "t57_pull-5b520e2+t57.exe"
DRAWS, PULLS = list(range(311, 391)), ("0.027", "0.045", "0.1")


def spent(what, seconds):
    with open(HOME / "spent.csv", "a") as file:
        file.write(f"recount {what},{seconds:.3f}\n")


# ---------------------------------------------------------------- the game, written down from its description


def game(draw):
    """payoff[type 1][type 2][a1][b1][a2][b2] to player 1"""
    r = np.random.default_rng([44000, draw])
    both, own = r.normal(size=(2, 2)), r.normal(size=(2, 2, 2, 2))
    u = np.empty((2,) * 6)
    for t1, t2, a1, b1, a2, b2 in np.ndindex(u.shape):
        moved = sum(.8 * math.tanh((both[a, b] + .5 * (t1 - t2) + own[t1, t2, a, b]) / 2) for a, b in ((a1, b1), (a2, b2)))
        u[t1, t2, a1, b1, a2, b2] = math.erf(moved / (.85 * 2))
    return u


PLANS = [[(k >> j) & 1 for j in range(5)] for k in range(32)]                # a type's pure plan: the first choice, then the second one after own 0 and other 0, 0 1, 1 0, 1 1


def plan_table(u):
    """value[t1][t2][plan 1][plan 2]"""
    v = np.empty((2, 2, 32, 32))
    for i, x in enumerate(PLANS):
        for j, y in enumerate(PLANS):
            a, b = x[0], y[0]
            v[:, :, i, j] = u[:, :, a, b, x[1 + 2 * a + b], y[1 + 2 * b + a]]
    return v


def nash_conv(u, policy):
    """POLICY: the program's 40 numbers. Places: first choices of player 1's two types, then player 2's; then the second ones, player 1's before player 2's, by own and other first choice, then type"""
    v, mixed = plan_table(u), np.empty((2, 2, 32))
    for p in (0, 1):
        for t in (0, 1):
            for i, x in enumerate(PLANS):
                chance = policy[2 * (2 * p + t) + x[0]]
                # where the own first choice is another one the plan's second choice doesn't matter: all of them share the chance
                for other in (0, 1):
                    chance *= policy[2 * (4 + 8 * p + 2 * (2 * x[0] + other) + t) + x[1 + 2 * x[0] + other]]
                mixed[p, t, i] = chance / 4
    best = sum(max(sum(v[t, o] @ mixed[1, o] for o in (0, 1))) for t in (0, 1)) / 4 + sum(max(-sum(mixed[0, o] @ v[o, t] for o in (0, 1))) for t in (0, 1)) / 4
    return best / (u.max() - u.min())


def must_mix(u):
    """Whether no pair of pure plans is an equilibrium: 1,024 plans (32 for each type) against 1,024"""
    v = plan_table(u)
    i, j = np.indices((32, 32)).reshape(2, -1)                              # the plans of a player's first and second type
    table = (v[0, 0][np.ix_(i, i)] + v[0, 1][np.ix_(i, j)] + v[1, 0][np.ix_(j, i)] + v[1, 1][np.ix_(j, j)]) / 4
    return table.min(1).max() < table.max(0).min() - 1e-12


# ---------------------------------------------------------------- the numbers


def middle(rows, after, passes):
    """{(branch, policy): the third largest of the five readings}"""
    five = {}
    for r in rows:
        if r["part"] == "rest" and r["after"] == after and int(r["pass"]) in passes:
            five.setdefault((r["branch"], r["policy"]), []).append(float(r["value"]))
    assert len(five) == 9 and all(len(x) == 5 for x in five.values())
    return {k: sorted(x)[2] for k, x in five.items()}


READS = {"800": ("800", {20, 40, 60, 80, 100}), "3200 early": ("3200", {20, 40, 60, 80, 100}), "3200": ("3200", {920, 940, 960, 980, 1000})}


def cells():
    """{(policy, pull, read, branch): {draw: [seed 1, seed 2]}}"""
    out = {}
    for pull in PULLS:
        for d in DRAWS:
            for s in "12":
                with open(HOME / "parts" / f"{pull}-{d}-{s}.csv") as file:
                    rows = list(csv.DictReader(file))
                for read, (after, passes) in READS.items():
                    for (b, policy), x in middle(rows, after, passes).items():
                        out.setdefault((policy, pull, read, b), {}).setdefault(d, []).append(x)
    return out


def ratio(top, bottom, draws):
    x = 1.0
    for t in top:
        x *= math.fsum(t[d] for d in draws)
    for b in bottom:
        x /= math.fsum(b[d] for d in draws)
    return x


def band(top, bottom, draws, n=20_000):
    r, v = random.Random(75), []
    index = {d: k for k, d in enumerate(draws)}
    t, b = ([np.array([x[d] for d in index]) for x in y] for y in (top, bottom))
    for _ in range(n):
        i = r.choices(range(len(draws)), k=len(draws))
        v.append(math.prod(x[i].sum() for x in t) / math.prod(x[i].sum() for x in b))
    v.sort()
    return v[n // 20], v[n - n // 20 - 1]


def numbers():
    raw = cells()
    e = {k: {d: sum(x) / 2 for d, x in y.items()} for k, y in raw.items()}
    said = {}
    for name in ("effects", "predictions"):
        with open(RESULTS / f"t57-{name}.csv") as file:
            for r in csv.DictReader(file):
                key = (r["games"], r["policy"], r["kind"], r["prediction"]) if name == "predictions" else (r["games"], r["policy"], r["kind"], r["pull"], r["read"], r["branch"])
                said[key] = [float(r[c]) for c in ("value", "low", "high")]
    with open(RESULTS / "t57-traits.csv") as file:
        mix = [int(r["draw"]) for r in csv.DictReader(file) if int(r["mix_reached"]) > 0]
    off, ends, n = 0.0, 0.0, 0

    def compare(key, top, bottom, draws):
        nonlocal off, ends, n
        x, (low, high) = ratio(top, bottom, draws), band(top, bottom, draws)
        there = said[key]
        off, ends, n = max(off, abs(x / there[0] - 1)), max(ends, abs(low / there[1] - 1), abs(high / there[2] - 1)), n + 1
        return x, low, high
    show = lambda b: f"{b[0]:.3f} ({b[1]:.3f} to {b[2]:.3f})"                 # noqa: E731
    print("ease / tighten over keep, ratio of mean errors, all games, averages begun")
    for policy in ("begun", "empty"):
        for read in READS:
            for pull in PULLS:
                x = [compare(("all", policy, "means", pull, read, b), [e[policy, pull, read, b]], [e[policy, pull, read, "keep"]], DRAWS) for b in ("ease", "tighten")]
                if policy == "begun":
                    print(f"  {read:11} pull {pull:6} " + "   ".join(map(show, x)))
    for read in READS:                                                       # must mix: a sample is enough
        compare(("must mix", "begun", "means", "0.045", read, "tighten"), [e["begun", "0.045", read, "tighten"]], [e["begun", "0.045", read, "keep"]], mix)
    # geometric means, seeds in logarithms
    for read in READS:
        for pull in PULLS:
            for b in ("ease", "tighten"):
                y = [sum(math.log(max(p, 1e-17)) - math.log(max(q, 1e-17)) for p, q in zip(raw["begun", pull, read, b][d], raw["begun", pull, read, "keep"][d])) / 2 for d in DRAWS]
                off, n = max(off, abs(math.exp(math.fsum(y) / 80) / said["all", "begun", "geometric", pull, read, b][0] - 1)), n + 1
    c = lambda pull, read, b: e["begun", pull, read, b]                      # noqa: E731
    p1 = [c("0.027", "800", "ease"), c("0.1", "800", "keep")], [c("0.027", "800", "keep"), c("0.1", "800", "ease")]
    p2 = [c("0.045", "3200", "tighten")], [c("0.045", "3200", "keep")]
    result = {}
    for q, (top, bottom) in (("P1", p1), ("P2", p2)):
        b = compare(("all", "begun", "means", q), top, bottom, DRAWS)
        compare(("must mix", "begun", "means", q), top, bottom, mix)
        weigh = {d: sum(x[d] / (sum(x.values()) / 80) for x in top + bottom) for d in DRAWS}
        rest = sorted(DRAWS, key=lambda d: weigh[d])[:75]
        less = compare(("without the five largest", "begun", "means", q), top, bottom, sorted(rest))
        x, low, high = b
        if q == "P1":
            result[q] = "holds" if x >= 1.3 and low > 1 else "against" if x <= 1.1 and high < 1.3 else "undecided"
        else:
            result[q] = "holds" if x <= .8 and high < 1 else "against" if x >= .95 and low > .8 else "undecided"
        print(f"{q}: {show(b)}: {result[q]}; without draws {sorted(set(DRAWS) - set(rest))}: {show(less)}")
        for x in top + bottom:
            print(f"    its own five largest make up {sum(sorted(x.values())[-5:]) / sum(x.values()):.1%} of a mean of {sum(x.values()) / 80:.3e}")
    for q, read in (("P3 early", "3200 early"), ("P3", "3200")):
        print(f"{q}: " + show(compare(("all", "begun", "means", q), [c("0.045", read, "ease"), c("0.045", "800", "keep")], [c("0.045", read, "keep"), c("0.045", "800", "ease")], DRAWS)))
    there = {q: x["verdict"] for q, x in json.loads((RESULTS / "t57-verdicts.json").read_text()).items()}
    print(f"{n} values against the analysis: largest difference {off:.0e}; band ends, other redrawings: {ends:.1%}; verdicts {'the same' if there == result else f'DIFFERENT: {there}'}")
    assert off < 1e-9 and there == result


def games():
    with open(RESULTS / "t57-traits.csv") as file:
        said = {int(r["draw"]): int(r["mix_reached"]) > 0 for r in csv.DictReader(file)}
    mine = {d: bool(must_mix(game(d))) for d in DRAWS}
    other = [d for d in DRAWS if mine[d] != said[d]]
    print(f"must mix: {sum(mine.values())} of 80 here, {sum(said.values())} in t57-traits.csv; different: {', '.join(f'draw {d} (here {mine[d]})' for d in other) or 'none'}")


def policies():
    folder = HOME / "again"
    folder.mkdir(exist_ok=True)
    worst, n, cpu = 0.0, 0, []
    for pull, d, s in (("0.045", 311, 1), ("0.027", 352, 2), ("0.1", 390, 1)):
        begun = time.time()
        p = subprocess.run([str(EXE), "run", f"file:{(HOME / 'trees').as_posix()}/chain-{d}-2.tree", "3.7", pull, "0.05", "100", str(s), "keep,ease,tighten", f"dump={folder.as_posix()}"], capture_output=True, creationflags=0x40)
        cpu.append(time.time() - begun)
        assert p.returncode == 0, p.stderr[-300:]
        old = (HOME / "parts" / f"{pull}-{d}-{s}.csv").read_bytes()
        rows = {(r["after"], r["part"], r["branch"], r["pass"], r["policy"]): float(r["value"]) for r in csv.DictReader(old.decode().splitlines())}
        u = game(d)
        here = []
        for after, last in (("800", "100"), ("3200", "1000")):
            for part, branches, t in (("trunk", ("trunk",), after), ("change", ("keep", "ease", "tighten"), "200"), ("rest", ("keep", "ease", "tighten"), last)):
                for b in branches:
                    for q in ("begun", "empty", "last"):
                        x = np.fromfile(folder / f"{after}-{part}-{b}-{q}.f64")[:40]
                        here.append((nash_conv(u, x), rows["0" if part == "trunk" else after, part, b, t, q]))
        gap = max(abs(a - b) for a, b in here)
        worst, n = max(worst, gap), n + len(here)
        print(f"pull {pull}, draw {d}, seed {s}: {len(old.splitlines()) - 1} readings {'the same bit for bit' if p.stdout == old else 'DIFFERENT'}; NashConv of {len(here)} policies from the rules, largest difference {gap:.0e}, "
              f"e.g. {here[-3][0]:.12f} and {here[-3][1]:.12f}")
        assert p.stdout == old
    print(f"policies: {n}, largest difference {worst:.0e}")
    assert worst < 1e-12
    return sum(cpu)


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(sum(1 << int(c) for c in os.environ.get("T57_CORES", "20,22").split(","))))
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("numbers", "games", "policies"):
        sys.exit(__doc__)
    more = {"numbers": numbers, "games": games, "policies": policies}[what]() or 0
    spent(what, time.process_time() + more)
