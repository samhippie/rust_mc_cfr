"""Topic 78, step 1: how much of the tree could a full pass leave out?                    (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan and amendments: research_topics_10/78-does-a-pass-need-the-whole-tree.md in claude-scratch. The counting is in examples/t78_share.rs; the solver isn't changed.

    python experiments/t78_runs.py build        the counting program, into HOME/target, at two jobs; a copy goes to HOME/bin
    python experiments/t78_runs.py test         (1) plain Leduc: every count once more in Python, node by node along the path from the root; (2) the errors at the six passes against the lab's stored program, five Leduc games and one
                                                large game of each family, digit for digit
    python experiments/t78_runs.py run          the 18 games and both rules -> HOME/runs, results/t78-share.csv, and the gate
    python experiments/t78_runs.py spent

COLUMNS of t78-share.csv. `pass`: the lab's clock, on which UC's restart checks count as passes; what is counted is the last iteration before that reading. `skipped`: nodes where chance times the other player's reach is
exactly 0, over all nodes, mean of the two players' passes. `skipped_inner`: the same without the endings, above and below the line. `places_unreached`: the places where it is 0 at every node, over all places, each in its own
player's pass. `needed_by_neither`: nodes where the player's own reach is 0, too, over all nodes, mean of the two passes.
"""

import json
import os
import shutil
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
import t71_core as C

C.BUDGET["t78"] = 0.1 * 3600                                                # core-seconds, the build and the tests among them
C.use("t78")
C.CORE, C.LOCK = 20, C.DATA / "lock20"                                      # the other lab agent works on 22
C.LAB = C.OLD_LAB

import numpy as np
from t70_core import tree

EXE = C.HOME / "bin/t78_share.exe"
RULES = {"half": "pdcfr+/guess:cur:1:0.5", "UC": C.UC}
PASSES = (1, 3, 10, 30, 100, 300)
LARGE = ["signal:seed=81344:rounds=2:ranks=9", "signal:seed=52217:rounds=2:ranks=9", "signal:seed=29996:rounds=2:ranks=9", "duel:seed=57474:stages=2:actions=5:types=5", "duel:seed=50433:stages=2:actions=6:types=4",
         "leduc:ranks=7:table=15228", "leduc:ranks=8:table=31153", "leduc:ranks=9:table=57315"]
CHAINS = [f"chain-{d}-8" for d in range(391, 396)]
LEDUC = ["leduc", "leduc:bets=2-2+reveal:0.3", "leduc:cap=1+skew:0.5:82320", "leduc:ranks=4:cap=1+mistake:15:0.5:33774", "leduc:bets=2-2+mistake:15:1:86680+skew:1:15323", "leduc+reveal:0.3+depth:6"]
GROUPS = {"large": LARGE, "chain": CHAINS, "leduc": LEDUC}
TESTED = [*LEDUC, LARGE[0], LARGE[3], LARGE[5]]


def name(game):
    return f"file:{(C.DATA / 't70/trees' / (game + '.tree')).as_posix()}" if game.startswith("chain-") else game


def scoring(game):
    return "precise" if game in LEDUC else "plain"                          # as in topic 70: plain over 100,000 nodes


def raw(game, rule):
    return C.HOME / "runs" / f"{C.file_of(game)}_{rule}.csv"


def seconds(game):
    return 3 if game in LEDUC else 15


def one(game, rule):
    if not raw(game, rule).exists():
        C.write(raw(game, rule), C.program(name(game), RULES[rule], ",".join(map(str, PASSES)), scoring(game), exe=EXE).replace("\r\n", "\n"))
    return C.rows_of(raw(game, rule))


def build():
    env = dict(os.environ, CARGO_TARGET_DIR=str(C.HOME / "target"))
    with C.lock(120):
        code = subprocess.run(["cargo", "build", "--release", "--example", "t78_share", "-j", "2"], cwd=C.ROOT, env=env, creationflags=C.IDLE).returncode
    if code:
        sys.exit("the build failed")
    EXE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(C.HOME / "target/release/examples/t78_share.exe", EXE)
    print("built", C.sha(EXE)[:16])


def slowly(path, rule):
    """The counts of one dumped run, [(pass, player, skipped, skipped_inner, neither, unreached)]: each node by itself, from the choices and chances on its path"""
    rec, ch, pr, owner = tree(f"{path}.tree")
    up, by, at = {0: None}, {}, 0                                           # node -> parent and edge
    slots, start = {}, 0
    for i, (k, e, place, _) in enumerate(rec):
        if k >= 2:
            slots.setdefault(int(place), int(e))
    first = {}
    for p in sorted(slots):
        first[p] = start
        start += slots[p]
    for i, (k, e, place, _) in enumerate(rec):
        for j in range(int(e)):
            up[int(ch[at + j])], by[int(ch[at + j])] = i, (int(k), first.get(int(place)) if k >= 2 else None, j, float(pr[at + j]))
        at += int(e)
    paths = {}
    for i in range(len(rec)):
        n, path_ = i, []
        while up[n] is not None:
            path_.append(by[n])
            n = up[n]
        paths[i] = path_
    x, out = np.fromfile(path).reshape(len(PASSES), 2, -1), []
    assert x.shape[2] == start
    for a, pass_ in enumerate(PASSES):
        for player in (0, 1):
            s, zero, both = x[a, player], [], 0
            for i in range(len(rec)):
                never = any((k == 1 and p == 0) or (k == 3 - player and s[f + j] == 0) for k, f, j, p in paths[i])
                zero.append(never)
                both += never and any(k == 2 + player and s[f + j] == 0 for k, f, j, p in paths[i])
            seen = {}
            for i, z in enumerate(zero):
                if rec["k"][i] == 2 + player:
                    seen[int(rec["i"][i])] = seen.get(int(rec["i"][i]), True) and z
            out.append((pass_, player + 1, sum(zero), sum(z for i, z in enumerate(zero) if rec["k"][i] != 0), both, sum(seen.values())))
    return out


def test():
    for rule in RULES:
        d = C.HOME / f"dump-{rule}"
        with C.lock(20):
            text = C.program("leduc", RULES[rule], ",".join(map(str, PASSES)), "precise", d, exe=EXE)
            C.write(raw("leduc", rule), text.replace("\r\n", "\n"))
            mine = [tuple(int(r[k]) for k in ("pass", "player", "skipped", "skipped_inner", "neither", "unreached")) for r in C.rows_of(raw("leduc", rule))]
            slow = slowly(d, rule)
        print(f"leduc, {rule}: {'all 12 rows the same in Python' if mine == slow else f'NOT THE SAME: {mine} {slow}'}; at pass 10 {mine[4]} {mine[5]}")
        assert mine == slow
    bad = 0
    for game in TESTED:
        for rule in RULES:
            with C.lock(2 * seconds(game)):
                mine = {int(r["pass"]): (r["nash_conv"], r["nash_conv_last"]) for r in one(game, rule)}
                text = C.program("run", "--games", name(game), "--algos", RULES[rule], "--est", "full", "--steps", PASSES[-1], "--first", PASSES[-1], "--at", ",".join(map(str, PASSES[:-1])), "--points", 1, "--jobs", 1, "--nc", scoring(game))
            C.write(C.HOME / "lab" / f"{C.file_of(game)}_{rule}.csv", text.replace("\r\n", "\n"))
            lab = [(r["nash_conv"], r["nash_conv_last"]) for r in C.rows_of(C.HOME / "lab" / f"{C.file_of(game)}_{rule}.csv")]
            same = [tuple(map(float, a)) for a in mine.values()] == [tuple(map(float, b)) for b in lab]
            bad += not same
            print(f"{game}, {rule}: {'the six errors, both kinds, are the lab program' + chr(39) + 's' if same else f'NOT THE SAME: {mine} {lab}'}", flush=True)
    if bad:
        sys.exit(f"{bad} not the same")
    C.write(C.HOME / "TESTED", "")


def run():
    if not (C.HOME / "TESTED").exists():
        sys.exit("the tests haven't passed")
    C.turns([(g, r) for g in (*LEDUC, *LARGE, *CHAINS) for r in RULES if not raw(g, r).exists()], lambda j: one(*j), lambda j: seconds(j[0]))
    rows = []
    for group, games in GROUPS.items():
        for game in games:
            for rule in RULES:
                x = one(game, rule)
                for p in PASSES:
                    a, b = (next(r for r in x if int(r["pass"]) == p and r["player"] == q) for q in "12")
                    n, inner, places = int(a["nodes"]), int(a["inner"]), int(a["places"]) + int(b["places"])
                    mean = lambda k, of: (int(a[k]) + int(b[k])) / 2 / of     # noqa: E731
                    rows.append({"group": group, "game": game, "nodes": n, "places": places, "rule": rule, "pass": p, "skipped": mean("skipped", n), "skipped_inner": mean("skipped_inner", inner),
                                 "places_unreached": (int(a["unreached"]) + int(b["unreached"])) / places, "needed_by_neither": mean("neither", n)})
    C.table(C.RESULTS / "t78-share.csv", rows)
    show(rows)


def show(rows):
    for what in ("skipped", "skipped_inner", "places_unreached", "needed_by_neither"):
        print(f"\n{what}: median (smallest to largest)")
        for group in GROUPS:
            for rule in RULES:
                print(f"  {group:6s} {rule:5s}", "   ".join(f"{p}: {statistics.median(v):.2f} ({min(v):.2f}-{max(v):.2f})" for p in PASSES for v in [[r[what] for r in rows if (r["group"], r["rule"], r["pass"]) == (group, rule, p)]]))
    at10 = {r["game"]: r["skipped"] for r in rows if (r["group"], r["rule"], r["pass"]) == ("large", "half", 10)}
    print("\nskipped at pass 10, half prediction, the eight large games:", json.dumps({g: round(x, 3) for g, x in at10.items()}))
    n = sum(x >= 0.5 for x in at10.values())
    print(f"half or more in {n} of {len(at10)}:", "step 2" if n >= 5 else "stop")


if __name__ == "__main__":
    stages = dict(build=build, test=test, run=run)
    if sys.argv[1:] == ["spent"]:
        sys.exit(print(f"{C.spent():.0f} of {C.MOST:.0f} core-seconds"))
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    C.begin(sys.argv[1])
    stages[sys.argv[1]]()
