"""Topic 63: a second program for the claim about where the error sits. Everything here is plain Python on the exported tree and shares nothing with t63_places.rs
but the averaged strategy (examples/t63_dump.rs) and the solution

    python experiments/t63_check.py

For duel:seed=39 and the dice game with a loss of 100 (one path, seed 1, 10^8 nodes): NashConv against the pinned program's, the solution's NashConv, `their_odd` and
`one_way` of every infoset, and the fall at the ten places with the largest fall and at ten drawn ones.
"""

import csv
import os
import random
import shutil
import subprocess
import sys
from array import array

import t63_lib as T
from t63_places import RUNS, SOLUTIONS, slug

sys.path.insert(0, str(T.ROOT / "analysis"))
import equilibria  # noqa: E402  (only its reader of exported trees)

EXE = T.HOME / "bin/t63_dump.exe"


def floats(path):
    a = array("d")
    a.frombytes(open(path, "rb").read())
    return a


class Tree:
    def __init__(self, raw):
        self.nodes, self.children, self.chance, self.player = raw
        self.start, self.count = [0] * len(self.player), [0] * len(self.player)
        for kind, _, edges, infoset, _ in self.nodes:
            if kind >= 2:
                self.count[infoset] = edges
        for i in range(1, len(self.player)):
            self.start[i] = self.start[i - 1] + self.count[i - 1]
        self.members = {}
        for i, (kind, _, _, infoset, _) in enumerate(self.nodes):
            if kind >= 2:
                self.members.setdefault(infoset, []).append(i)

    def best(self, me, sigma):
        """Best response of `me`, recursive over infosets: an infoset is decided the first time one of its histories is asked for"""
        reach, choice, value = [0.0] * len(self.nodes), {}, {}
        reach[0] = 1.0
        for i, (kind, first, edges, infoset, _) in enumerate(self.nodes):
            for k in range(edges):
                p = self.chance[first + k] if kind == 1 else 1.0 if kind == 2 + me else sigma[self.start[infoset] + k]
                reach[self.children[first + k]] = reach[i] * p

        def worth(i):
            if i not in value:
                kind, first, edges, infoset, payoff = self.nodes[i]
                kids = self.children[first:first + edges]
                if kind == 0:
                    value[i] = payoff if me == 0 else -payoff
                elif kind == 1:
                    value[i] = sum(self.chance[first + k] * worth(c) for k, c in enumerate(kids))
                elif kind != 2 + me:
                    value[i] = sum(sigma[self.start[infoset] + k] * worth(c) for k, c in enumerate(kids))
                else:
                    if infoset not in choice:
                        total = [sum(reach[h] * worth(self.children[self.nodes[h][1] + k]) for h in self.members[infoset]) for k in range(edges)]
                        choice[infoset] = total.index(max(total))
                    value[i] = worth(kids[choice[infoset]])
            return value[i]

        return worth(0)

    def ways(self, solution):
        """infoset -> (fewest moves of the other player that the solution doesn't play, one path's visits a traversal of the other player)"""
        odd, visits, path = {}, {}, {0: ((0, 0), (1.0, 1.0), (1.0, 1.0), 1.0)}
        for i, (kind, first, edges, infoset, _) in enumerate(self.nodes):
            n, plays, draws, luck = path.pop(i)
            if kind >= 2:
                p = kind - 2
                odd[infoset] = min(odd.get(infoset, 99), n[1 - p])
                visits[infoset] = visits.get(infoset, 0.0) + luck * plays[p] * draws[1 - p]
            for k in range(edges):
                a = [list(n), list(plays), list(draws), luck]
                if kind == 1:
                    a[3] *= self.chance[first + k]
                else:
                    s = solution[self.start[infoset] + k]
                    a[0][kind - 2] += s < 1e-6
                    a[1][kind - 2] *= s
                    a[2][kind - 2] *= .6 / edges + .4 * s
                path[self.children[first + k]] = tuple(map(tuple, a[:3])) + (a[3],)
        return odd, visits


def look(game):
    out, tree_file = T.HOME / f"check-{slug(game)}.f64", T.HOME / f"check-{slug(game)}.tree"
    subprocess.run([str(EXE), game, T.OS, "1", str(out)], check=True, creationflags=0x40)
    subprocess.run([str(T.LAB), "export", game, str(tree_file)], check=True, capture_output=True, creationflags=0x40)
    tree, sigma, solution = Tree(equilibria.load(tree_file)), list(floats(out)), floats(SOLUTIONS / f"{slug(game)}.f64")
    now = [tree.best(p, sigma) for p in (0, 1)]
    want = float(T.run(game, T.OS, 1)[-1]["nash_conv"])
    print(f"{game}: NashConv {sum(now):.10e}, pinned program {want:.10e}; the solution's {sum(tree.best(p, solution) for p in (0, 1)):.1e}")
    rows = [r for r in csv.DictReader(open(RUNS / f"{slug(game)}-one-1.places.csv", newline="")) if r["budget"] == str(10**8)]
    odd, visits = tree.ways(solution)
    wrong = sum(int(r["their_odd"]) != odd[int(r["infoset"])] or abs(float(r["one_way"]) - visits[int(r["infoset"])]) > 1e-12 for r in rows)
    print(f"  their_odd and one_way: {len(rows) - wrong} of {len(rows)} infosets the same")
    rows.sort(key=lambda r: -float(r["fall"]))
    worst = 0.0
    for r in rows[:10] + random.Random(63).sample(rows[10:], 10):
        i, p = int(r["infoset"]), int(r["player"])
        changed = list(sigma)
        for a in range(tree.start[i], tree.start[i] + tree.count[i]):
            changed[a] = solution[a]
        worst = max(worst, abs(now[1 - p] - tree.best(1 - p, changed) - float(r["fall"])))
    print(f"  fall at 20 places: largest difference {worst:.1e}, largest fall {float(rows[0]['fall']):.2e}")


if __name__ == "__main__":
    T.settle()
    sys.setrecursionlimit(10_000)
    if not EXE.exists():
        with T.lock():
            subprocess.run(["cargo", "build", "--release", "--offline", "-q", "-j", "1", "--example", "t63_dump"], cwd=T.HOME / "places", env=dict(os.environ, CARGO_TARGET_DIR=str(T.HOME / "target")), check=True, creationflags=0x40)
            shutil.copy2(T.HOME / "target/release/examples/t63_dump.exe", EXE)
    T.in_parts(["liars-dice:4+mistake:100:0.5:258", "duel:seed=39"], look)
