"""Topic 67, part 1, no line: what UC and the recommended sampled rule do on cell A's game              (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t67_rules.py tree     writes HOME/games/t67_A_alike.tree for the lab's program and checks it: uniform play and exact play against the closed form
    python experiments/t67_rules.py run      UC, 5,000 full passes; the sampled rule, four seeds, read at 10^4 to 10^8 nodes -> results/t67-rules.csv

The program is topic 35's stored one, which reads `file:X.tree` (amendment 6: no Rust code). Errors in the table are over the payoff range of 2.
"""

import csv
import struct
import sys

import t67_core as C
import t67_games as G

UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
SAMPLED = ("dcfr:2:0.5:1", "os:0.6+even:all/predict", "1000/hold:10")
TREE = C.HOME / "games" / "t67_A_alike.tree"
NONE = 0xFFFFFFFF


def tree(cell, common):
    """The file format of src/lab/tree.rs: nodes in preorder, edges in node order. Infosets are numbered as they first appear: (question, player)"""
    nodes, kids, chance, player, ids = [], [], [], [], {}

    def add(kind, infoset=NONE, value=0.0, probs=()):
        nodes.append((kind, len(probs), infoset, value, len(kids)))
        kids.extend([0] * len(probs))
        chance.extend(probs)
        return len(nodes) - 1

    def decision(q, p):
        if (q, p) not in ids:
            ids[q, p] = len(ids)
            player.append(p)
        return add(2 + p, ids[q, p], 0.0, (0.0, 0.0))

    def link(node, k, child):
        kids[nodes[node][4] + k] = child

    def after_bet(q, a, called):
        n = decision(q, 1)
        link(n, 0, add(0, value=a))
        link(n, 1, add(0, value=called))
        return n

    two = G.questions(cell, common)
    root = add(1, probs=[x for k, _, s in two for x in (k * s, k * (1 - s))])
    for q, (_, a, _) in enumerate(two):
        link(root, 2 * q, after_bet(q, a, 1.0))
        n = decision(q, 0)
        link(root, 2 * q + 1, n)
        link(n, 0, add(0, value=-a))
        link(n, 1, after_bet(q, a, -1.0))
    return nodes, kids, chance, player


def write(path, cell, common):
    nodes, kids, chance, player = tree(cell, common)
    label = G.name(cell, common).encode()
    data = b"CFRTREE1" + struct.pack("<4Q", len(label), len(nodes), len(kids), len(player)) + label + b"".join(struct.pack("<BIId", k, e, i, v) for k, e, i, v, _ in nodes)
    data += struct.pack(f"<{len(kids)}I", *kids) + struct.pack(f"<{len(kids)}d", *chance) + bytes(player) + struct.pack(f"<{len(player)}Q", *range(len(player)))
    if path.exists():
        assert path.read_bytes() == data, f"{path} is there and says something else"
    else:
        path.write_bytes(data)


def nash_conv(path, chances):
    """Read back from the file: both players' best pure answers by trying all of them. chances: action 1 by infoset, in the file's order"""
    b = path.read_bytes()
    assert b[:8] == b"CFRTREE1"
    name, n, e, m = struct.unpack("<4Q", b[8:40])
    at = 40 + name
    nodes = [struct.unpack_from("<BIId", b, at + 17 * i) for i in range(n)]
    at += 17 * n
    kids, chance = struct.unpack_from(f"<{e}I", b, at), struct.unpack_from(f"<{e}d", b, at + 4 * e)
    who = b[at + 12 * e:at + 12 * e + m]
    assert len(b) == at + 12 * e + 9 * m
    first = [sum(x[1] for x in nodes[:i]) for i in range(n)]

    def value(q, i=0):
        kind, edges, infoset, v = nodes[i]
        if kind == 0:
            return v
        p = chance[first[i]:first[i] + edges] if kind == 1 else (1 - q[infoset], q[infoset])
        return sum(x * value(q, kids[first[i] + k]) for k, x in enumerate(p))

    best = []
    for p in (0, 1):
        own = [i for i in range(m) if who[i] == p]
        tries = []
        for bits in range(2 ** len(own)):
            q = list(chances)
            for k, i in enumerate(own):
                q[i] = float(bits >> k & 1)
            tries.append(value(q))
        best.append(max(tries) if p == 0 else min(tries))
    return best[0] - best[1], value(list(chances))


def check():
    write(TREE, "A", "alike")
    order = [1, 0, 3, 2]                                                    # the file's infosets (player 2 common, player 1 common, ...) as places of t67_games
    ok, x = [], G.exact("A", "alike")
    for name, q in (("uniform play", [0.5] * 4), ("exact play", x), ("never calling the seldom bet", [*x[:3], 0.0])):
        mine, file = 2 * G.errors("A", "alike", q)[0], nash_conv(TREE, [q[i] for i in order])
        ok.append(abs(mine - file[0]) < 1e-15)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {name}: NashConv {file[0]:.12g} by playing out the written tree, {mine:.12g} by the closed form")
    ok.append(abs(nash_conv(TREE, [x[i] for i in order])[1] - G.value("A", "alike")) < 1e-15)
    print(f"{'ok  ' if ok[-1] else 'FAIL'} the game's value {G.value('A', 'alike'):.12g}")
    sec, text = C.program("info", f"file:{TREE.as_posix()}", text=True)
    C.note("info A", sec)
    line = dict(zip(*[x.split(", ") for x in text.strip().splitlines()]))
    uniform = 2 * G.errors("A", "alike", [0.5] * 4)[0]
    ok.append(abs(float(line["uniform_nash_conv"]) - uniform) < 1e-6 and line["nodes"] == "17" and (line["infosets_p1"], line["infosets_p2"], line["payoff_min"], line["payoff_max"]) == ("2", "2", "-1", "1"))
    print(f"{'ok  ' if ok[-1] else 'FAIL'} the lab's program reads {line['nodes']} nodes, {line['infosets_p1']} + {line['infosets_p2']} places, uniform play {line['uniform_nash_conv']} (closed form {uniform:.6f})")
    C.write(C.HOME / "tree-tested.txt", "ok\n" if all(ok) else "no\n")
    sys.exit(not all(ok))


def run():
    assert (C.HOME / "tree-tested.txt").read_text().strip() == "ok", "run `tree` first"
    game, rows, value = f"file:{TREE.as_posix()}", [], G.value("A", "alike")
    jobs = [("UC", 0, ["--algos", UC, "--est", "full", "--steps", 5000, "--first", 1, "--points", 10])]
    jobs += [("sampled", s, ["--algos", SAMPLED[0], "--est", SAMPLED[1], "--batch", SAMPLED[2], "--touches", 10**8, "--first", 10**4, "--points", 2, "--seeds", s]) for s in (1, 2, 3, 4)]
    (C.HOME / "rules").mkdir(parents=True, exist_ok=True)
    for what, seed, args in jobs:
        out = C.HOME / "rules" / f"{what}-{seed}.csv"
        if not out.exists():
            part = out.with_suffix(".part")
            part.unlink(missing_ok=True)
            with C.lock(20):
                sec, _ = C.program("run", "--games", game, *args, "--jobs", 1, "--out", part)
            part.replace(out)
            C.note(f"rules {what} {seed}", sec)
        for r in csv.DictReader(open(out, newline="")):
            rows.append(dict(rule=what, seed=seed, steps=r["steps"], touches=r["touches"], seconds=r["seconds"], error=float(r["nash_conv"]) / 2, error_last=float(r["nash_conv_last"]) / 2, value_off=float(r["value"]) - value))
    with open(C.RESULTS / "t67-rules.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    uc = [r for r in rows if r["rule"] == "UC"]
    for line in (0.01, 1e-3, 1e-6, 1e-11):
        k = next((i for i in range(len(uc)) if all(x["error"] <= line for x in uc[i:])), None)
        print(f"UC: error at {line:g} or less from pass {uc[k]['steps'] if k is not None else '- (never)'} on")
    print(f"UC at the end: error {uc[-1]['error']:.2e} after {uc[-1]['steps']} passes, value off by {uc[-1]['value_off']:.1e}")
    for k in range(9):
        x = [[r for r in rows if r["rule"] == "sampled" and r["seed"] == s][k] for s in (1, 2, 3, 4)]
        print(f"sampled, {float(x[0]['touches']):.3g} nodes: error of the average " + ", ".join(f"{r['error']:.2e}" for r in x) + " | of the last strategy " + ", ".join(f"{r['error_last']:.2e}" for r in x))


if __name__ == "__main__":
    stages = dict(tree=check, run=run)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    C.begin(f"rules {sys.argv[1]}")
    with C.lock(30):
        stages[sys.argv[1]]()
