"""Topic 63, A2: the size of the best move's lead, fixed before any run, and the built games as tree files

    python experiments/t63_built.py lead      amendment 11's rule -> results/t63-lead.csv (every first decision) and HOME/built/lead.txt (the size; never written over)
    python experiments/t63_built.py build     the games -> HOME/built/*.tree, results/t63-built.csv

A stage: both players pick 1 of 3 moves at once and then see them. At the end one coin: player 1 wins 1 with probability 1/2 + the sum of the stage values, else loses 1.
With L the lead over the range, player 1's stage values for (own move, other's move) are
  settled     move 0 is best for both by L:  -L if only player 1 leaves move 0, +L if only player 2 does, else 0
  unsettled   rock, paper, scissors: +L if player 1's move beats player 2's, -L if it loses, else 0. The same three values.
A lead of L in the probability is 2 L in the expected payoff, which is L of the range (-1 to 1).
  lopsided    ADDED BY ME, NO LINE: rock, paper, scissors where scissors beats paper by L / 4 only. In plain rock, paper, scissors every run starts at the solution
              (uniform play), so its error at the start says nothing about a delay. Here the solution is 1/9, 4/9, 4/9 and the start is wrong.
"""

import csv
import statistics
import struct
import subprocess
import sys

import t63_lib as T
from t63_check import Tree, equilibria, floats
from t63_places import PLAIN, SOLUTIONS, slug

BUILT = T.HOME / "built"
SETTLED = lambda L, a, b: L * ((b != 0) - (a != 0))  # noqa: E731
CIRCLE = lambda L, a, b: 0.0 if a == b else L if (a - b) % 3 == 1 else -L  # noqa: E731   1 beats 0, 2 beats 1, 0 beats 2: rock, paper, scissors


def LOPSIDED(L, a, b):
    return CIRCLE(L, a, b) * (.25 if {a, b} == {1, 2} else 1)


GAMES = {"settled3": (SETTLED, 3), "unsettled3": (CIRCLE, 3), "settled1": (SETTLED, 1), "lopsided3": (LOPSIDED, 3)}


def first_decisions(game):
    """[(infoset, player, [each move's worth to the player if both go on with the solution, over the range])]"""
    file = T.HOME / f"check-{slug(game)}.tree"
    if not file.exists():
        subprocess.run([str(T.LAB), "export", game, str(file)], check=True, capture_output=True, creationflags=0x40)
    t, s = Tree(equilibria.load(file)), floats(SOLUTIONS / f"{slug(game)}.f64")
    n = len(t.nodes)
    value, reach, made = [0.0] * n, [[1.0, 1.0] for _ in range(n)], [[0, 0] for _ in range(n)]      # reach[i][p]: chance and everybody but p
    for i, (kind, first, edges, infoset, payoff) in enumerate(t.nodes):
        for k in range(edges):
            c, p = t.children[first + k], t.chance[first + k] if kind == 1 else s[t.start[infoset] + k]
            reach[c] = [r * (1.0 if kind == 2 + q else p) for q, r in enumerate(reach[i])]
            made[c] = [m + (kind == 2 + q) for q, m in enumerate(made[i])]
    for i in range(n - 1, -1, -1):
        kind, first, edges, infoset, payoff = t.nodes[i]
        value[i] = payoff if kind == 0 else sum((t.chance[first + k] if kind == 1 else s[t.start[infoset] + k]) * value[t.children[first + k]] for k in range(edges))
    span = max(x[4] for x in t.nodes if x[0] == 0) - min(x[4] for x in t.nodes if x[0] == 0)
    out = []
    for infoset, nodes in t.members.items():
        p = t.nodes[nodes[0]][0] - 2
        if made[nodes[0]][p] == 0:
            total = sum(reach[h][p] for h in nodes)
            out.append((infoset, p, [(1 - 2 * p) * sum(reach[h][p] * value[t.children[t.nodes[h][1] + k]] for h in nodes) / total / span for k in range(t.count[infoset])], [s[t.start[infoset] + k] for k in range(t.count[infoset])]))
    return out


def lead():
    rows = []
    for g in PLAIN:
        for infoset, p, q, s in first_decisions(g):
            order = sorted(q, reverse=True)
            assert s[q.index(order[0])] > 1 - 1e-9, "the solution plays the best move"
            rows.append(dict(game=g, infoset=infoset, player=p, lead=order[0] - order[1], third=order[0] - order[-1]))
            print(f"{g} infoset {infoset} player {p}: lead over the second {order[0] - order[1]:.5f}, over the third {order[0] - order[-1]:.5f} of the range")
    with open(T.RESULTS / "t63-lead.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    size = statistics.median(r["lead"] for r in rows)
    print("medians:", {g: round(statistics.median(r["lead"] for r in rows if r["game"] == g), 5) for g in PLAIN}, f"all {len(rows)} together: {size!r}")
    BUILT.mkdir(exist_ok=True)
    with open(BUILT / "lead.txt", "x") as f:
        f.write(repr(size))


def tree(stage, stages, L):
    """The file format of src/lab/tree.rs: nodes in preorder, edges in node order"""
    nodes, kids, chance, player, ids = [], [], [], [], {}

    def grow(history, pending):
        i = len(nodes)
        nodes.append(None)
        if len(history) == stages:
            p = .5 + sum(stage(L, a, b) for a, b in history)
            assert 0 < p < 1
            kind, infoset, value, probs = 1, 0xFFFFFFFF, 0.0, [p, 1 - p]
        else:
            q = 0 if pending is None else 1
            infoset = ids.setdefault((q, history), len(ids))
            if infoset == len(player):
                player.append(q)
            kind, value, probs = 2 + q, 0.0, [0.0] * 3
        first = len(kids)
        kids.extend([0] * len(probs))
        chance.extend(probs)
        nodes[i] = (kind, len(probs), infoset, value)
        for k in range(len(probs)):
            kids[first + k] = len(nodes)
            if kind == 1:
                nodes.append((0, 0, 0xFFFFFFFF, 1.0 - 2 * k))
            elif pending is None:
                grow(history, k)
            else:
                grow(history + ((pending, k),), None)

    grow((), None)
    return nodes, kids, chance, player


def write(name, stage, stages, L):
    nodes, kids, chance, player = tree(stage, stages, L)
    out = BUILT / f"{name}.tree"
    label = f"t63-{name}".encode()
    with open(out, "xb") as f:
        f.write(b"CFRTREE1" + struct.pack("<4Q", len(label), len(nodes), len(kids), len(player)) + label)
        f.write(b"".join(struct.pack("<BIId", k, e, i, v) for k, e, i, v in nodes))
        f.write(struct.pack(f"<{len(kids)}I", *kids) + struct.pack(f"<{len(kids)}d", *chance) + bytes(player) + struct.pack(f"<{len(player)}Q", *range(len(player))))
    return out


def name_of(game):
    return f"file:{(BUILT / f'{game}.tree').as_posix()}"


def build():
    L = float((BUILT / "lead.txt").read_text())
    rows = []
    for name, (stage, stages) in GAMES.items():
        write(name, stage, stages, L)
        text = subprocess.run([str(T.LAB), "info", name_of(name)], check=True, capture_output=True, text=True, creationflags=0x40).stdout.split("\n")
        rows.append(dict(built=name, lead=L, **dict(zip(text[0].split(", "), text[1].split(", ")))))
        print(rows[-1])
    with open(T.RESULTS / "t63-built.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    T.settle()
    with T.lock():
        dict(lead=lead, build=build)[sys.argv[1]]()
