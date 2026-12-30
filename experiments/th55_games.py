"""Easy trees and small changes of them for topic T55 (topics/theory/side-3/T55.md): fresh names by lot, the changed trees at several sizes, and the job file of th55_run.rs.

    th55_games.py draw trial|test          -> results/th55-draws-KIND.csv
A tree is easy if half prediction is at an error of 1e-6 of the range within EASY passes and stays there. Kinds of change as in F6 (f6_trees.changed): noise on every payoff, every chance of a
card or roll changed (deal), a rare card with payoffs of its own that player 1 alone sees (rare)."""
import csv
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import th_games as G
import th_pool as P
import f6_trees as X

HOME = Path("F:/claude-hdd-scratch/theory/T55")
RESULTS = Path(__file__).resolve().parent.parent / "results"
SIDE2 = Path(__file__).resolve().parents[3] / "topics/theory/side-2"
G.LAB = "F:/claude-hdd-scratch/theory/bin/lab-0ab477f.exe"
FAMILIES = X.FAMILIES
KINDS = ("noise", "deal", "rare")
EASY = 300
# kind of lot: ((group, trees a family, nodes from, to), ..), first seed in names, how many, first number of the lots, of the changes
LOTS = {"test": ((("small", 12, 60, 1000), ("large", 2, 1001, 5000)), 1_100_000, 8000, 1_108_000, 1_108_100),
        "trial": ((("small", 2, 60, 1000), ("large", 1, 1001, 5000)), 1_109_000, 800, 1_109_800, 1_109_900),
        "more": ((("small", 6, 60, 1000),), 1_100_000, 8000, 1_108_020, 1_108_200)}            # only if fewer than 30 trees are left in the main line (T55.md)


class Lot(random.Random):
    """The pool's lot draws its seeds as SEEDS + randint(1000, 9999)"""
    many = 8000

    def randint(self, a, b):
        return super().randint(0, self.many - 1) if (a, b) == (1000, 9999) else super().randint(a, b)


def drawn(family, r, first):
    keep, P.SEEDS = P.SEEDS, first
    try:
        return P.draw(family, r)
    finally:
        P.SEEDS = keep


def names(kind):
    with open(RESULTS / f"th55-draws-{kind}.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["became"] == "kept"]


def used(kind):
    """Trees that aren't fresh: F6's, its recount's, and this topic's earlier lots"""
    lists = [RESULTS / "f6-draws.csv", RESULTS / "f6-draws-trial.csv", SIDE2 / "F-recount/draws-trees.csv", SIDE2 / "F-recount/draws-trees-trial.csv"]
    lists += [RESULTS / f"th55-draws-{k}.csv" for k in {"trial": [], "test": ["trial"], "more": ["trial", "test"]}[kind]]
    return {X.mark(G.Game.lab(r["name"])) for p in lists for r in csv.DictReader(open(p, encoding="utf-8")) if r["became"] == "kept"}


def draw(kind):
    import th55_run as R
    groups, first, many, lots, _ = LOTS[kind]
    seen, rows = used(kind), []
    for g, (group, each, low, high) in enumerate(groups):
        for f, family in enumerate(FAMILIES):
            r, kept, n = Lot(lots + 10 * g + f), 0, 0
            r.many = many
            while kept < each and n < 600:
                name, n = drawn(family, r, first), n + 1
                row = dict(group=group, family=family, draw=n, name=name, nodes=0, half="", became="")
                rows.append(row)
                try:
                    text = G.lab("info", name).splitlines()
                    row["nodes"] = int(dict(zip(text[0].split(", "), text[1].split(", ")))["nodes"])
                except RuntimeError:
                    row["became"] = "refused"
                    continue
                if not low <= row["nodes"] <= high:
                    row["became"] = "size"
                    continue
                game = G.Game.lab(name)
                if not all((side.count > 1).any() for side in game.side):
                    row["became"] = "one player has no choice"
                elif (m := X.mark(game)) in seen:
                    row["became"] = "seen"
                else:
                    seen.add(m)
                    p = R.settles(*R.lab([game], "half", 2 * EASY, 1e-9)[0][:2], 1e-6)
                    row["half"] = int(p) if np.isfinite(p) else ""
                    row["became"] = "kept" if p <= EASY else "slow"
                    kept += row["became"] == "kept"
    with open(RESULTS / f"th55-draws-{kind}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["group", "family", "draw", "name", "nodes", "half", "became"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print({(g[0], f): sum(r["became"] == "kept" for r in rows if (r["group"], r["family"]) == (g[0], f)) for g in groups for f in FAMILIES}, len(rows), "draws")


def cases(kind):
    """(tree's row, kind of change, make(size))"""
    for i, r in enumerate(names(kind)):
        for k in KINDS:
            make = lambda size, r=r, k=k, seed=LOTS[kind][4] + i: X.changed(r["name"], k, size, seed)
            if make(0) is not None:
                yield r, k, make


def new_places(game, base_sets):
    """By player and sequence: does it belong to a set that only the change brings in? f6_trees.changed numbers player 0's sets at the rare card after all sets of the base game"""
    return [np.r_[False, np.repeat(np.asarray(side.number) >= base_sets, side.count)] for side in game.side]


def job(games, sizes, new, most, arms):
    """Text for th55_run.rs. games: the same tree at each of `sizes`, largest first. arms: {name: "rule first last factor end know q"}"""
    g = games[0]
    num = lambda v: " ".join(map(str, v))
    key = g.end_seq[0].astype(np.int64) * g.side[1].n + g.end_seq[1]
    cell, of = np.unique(key, return_inverse=True)
    out = [str(most)]
    for s in g.side:
        out.append(f"{s.m} {s.n} {num(s.parent.tolist())} {num(s.start.tolist())} {num(s.count.tolist())}")
    out.append(f"{len(cell)} " + " ".join(f"{c // g.side[1].n} {c % g.side[1].n}" for c in cell.tolist()))
    out.append(str(len(sizes)))
    for h, z in zip(games, sizes):
        if not all(np.array_equal(h.end_seq[p], g.end_seq[p]) for p in (0, 1)):
            raise ValueError("the sizes don't share a tree")
        v = np.bincount(of, h.end_chance * h.end_value, len(cell))
        out.append(f"{z!r} {h.range!r} " + " ".join(map(repr, v.tolist())))
    out += [num(n.astype(int).tolist()) for n in new]
    out.append(f"{len(arms)} " + " ".join(f"{k} {v}" for k, v in arms.items()))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    draw(sys.argv[2])
