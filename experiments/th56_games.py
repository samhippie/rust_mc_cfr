"""Fresh games for topic T56 (topics/theory/side-3/T56.md), by lot. Every draw is written down with what became of it.
    th56_games.py trial|test        -> results/th56-draws-KIND.csv, trees in F:/claude-hdd-scratch/theory/T56/trees
Groups:  small   five families, 1,000 to 50,000 nodes, names by the pool's lot (th_pool.draw)
         large   100,000 to 1,000,000 nodes, lists below
         rare    small ones, each with an added move that loses 100 at once at a share of the places (+mistake:100)
         huge    1 to 3 million nodes, from the lists of `large`
Refused: wrong size, no fresh seed in the name (only seeds make a tree surely new), a player without a choice, in `small` and `large` a loss of 100."""
import csv
import random
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import th_pool as P

LAB, HOME = "F:/claude-hdd-scratch/theory/bin/lab-0ab477f.exe", Path("F:/claude-hdd-scratch/theory/T56")
RESULTS = Path(__file__).resolve().parent.parent / "results"
FAMILIES = ("signal", "duel", "leduc", "liars-dice", "goofspiel")
SIZE = {"small": (1000, 50_000), "rare": (1000, 50_000), "large": (100_000, 1_000_000), "huge": (1_000_001, 3_000_000)}
WANT = {"test": {"small": dict(zip(FAMILIES, (5, 5, 5, 5, 4))), "large": dict(zip(FAMILIES, (2, 2, 2, 1, 1))), "rare": {**dict.fromkeys(FAMILIES, 1), "duel": 2}, "huge": dict(duel=1, leduc=1, goofspiel=1)},
        "trial": {"small": dict.fromkeys(FAMILIES, 3), "large": dict(signal=1, leduc=1, goofspiel=1), "rare": dict(duel=1, leduc=1, goofspiel=1), "huge": {}}}
# first seed and number of seeds in names, first number of the lots
SEEDS = {"test": {"small": (1_110_000, 4000), "large": (1_114_000, 1000), "rare": (1_115_000, 500), "huge": (1_115_500, 500)}, "trial": {"small": (1_118_000, 600), "large": (1_118_600, 200), "rare": (1_118_800, 200), "huge": (0, 1)}}
LOTS = {"test": 1_116_000, "trial": 1_119_900}


class Lot(random.Random):
    """The pool's lot draws its seeds as SEEDS + randint(1000, 9999)"""
    many = 1

    def randint(self, a, b):
        return super().randint(0, self.many - 1) if (a, b) == (1000, 9999) else super().randint(a, b)


def name(group, family, r, first):
    if group in ("large", "huge"):
        big, s = group == "huge", lambda: first + r.randint(1000, 9999)
        change = r.choice([f"noise:0.1:{s()}", f"skew:0.5:{s()}", f"drop:0.25:{s()}"])
        return {"signal": f"signal:seed={s()}", "duel": f"duel:seed={s()}" + r.choice(["", ":stages=4"]),
                "leduc": "leduc:" + (r.choice(["ranks=14", "ranks=16"]) if big else r.choice(["ranks=6", "suits=4", "ranks=8:cap=1", "ranks=5:suits=3", "ranks=7", "ranks=6:suits=3"])) + f":table={s()}",
                "liars-dice": "liars-dice:sides=6:dice=1-1" + r.choice([":wild=0", ":wild=1"]) + "+" + change,
                "goofspiel": ("goofspiel:6" if big else "goofspiel:5") + r.choice(["", ":info=winners", ":payoff=points"]) + "+" + (change if big else f"dup:1:{r.choice([0.25, 0.5])}:{s()}")}[family]
    keep, P.SEEDS = P.SEEDS, first
    try:
        text = P.draw(family, r)
        return text + f"+mistake:100:{r.choice([0.25, 0.5, 1])}:{first + r.randint(1000, 9999)}" if group == "rare" else text
    finally:
        P.SEEDS = keep


def nodes(text):
    r = subprocess.run([LAB, "info", text], capture_output=True, text=True, creationflags=0x4000)
    if r.returncode:
        return None
    head, row = (x.split(", ") for x in r.stdout.splitlines()[:2])
    return int(dict(zip(head, row))["nodes"])


def path(text):
    return HOME / "trees" / (re.sub(r"[:=]", "_", text).replace("+", "~") + ".tree")


def draw(kind):
    rows, k = [], 0
    for group, want in WANT[kind].items():
        for family, many in want.items():
            r, k, kept, n = Lot(LOTS[kind] + k), k + 1, 0, 0
            first, r.many = SEEDS[kind][group]
            while kept < many:
                n += 1
                if n > 400:
                    sys.exit(f"{group} {family}: 400 draws gave {kept} of {many}")
                row = dict(group=group, family=family, draw=n, name=name(group, family, r, first), nodes="", became="")
                rows.append(row)
                seeds = [int(x) for x in re.findall(r"\d{7}", row["name"])]
                if not any(first <= s < first + r.many for s in seeds):
                    row["became"] = "no seed"
                elif group != "rare" and "mistake:100:" in row["name"]:
                    row["became"] = "loss of 100"
                elif not (size := nodes(row["name"])):
                    row["became"] = "refused by the program"
                elif not SIZE[group][0] <= size <= SIZE[group][1]:
                    row["nodes"], row["became"] = size, "size"
                else:
                    row["nodes"] = size
                    subprocess.run([LAB, "export", row["name"], str(path(row["name"]))], check=True, capture_output=True, creationflags=0x4000)
                    if not all(P.tree_id(path(row["name"]))["choice"]):
                        row["became"] = "one player has no choice"
                        path(row["name"]).unlink()
                    else:
                        row["became"], kept = "kept", kept + 1
                        print(group, family, row["name"], size, flush=True)
    with open(RESULTS / f"th56-draws-{kind}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def games(kind):
    with open(RESULTS / f"th56-draws-{kind}.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["became"] == "kept"]


if __name__ == "__main__":
    draw(sys.argv[1])
