"""Topic 80: the runs            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t80_run.py pin          t80_learn.py and what it calls -> t80/bin with their hashes, and all draws -> t80/draws.json. Refused once anything has been trained
    python t80_run.py first        two *New* runs without branches, timed; then `t80_read.py check`
    python t80_run.py one          after the first check: seed 1 of *Four* (trunk) and of the table, which count for the gate later
    python t80_run.py wide         the plan's next step with *New* over 0.35: seeds 1 and 2 of `wide` (256 units a layer), otherwise as `first`
    python t80_run.py strong       a look at the pull 0.05, whatever width gives: *New* seeds 1 and 2, *Four* seed 1, all else as before (the plan, "After the first two runs")
    python t80_run.py gate         the rest of part 1, seed by seed: *Four* and *New* with both branches, four passes over each batch (seeds 1 to 5), the table (1 to 4)
    python t80_run.py part2        the other three pulls, seeds 1 to 4, no branches and no gauge. Only when the coordinator says so
    python t80_run.py status       what is there, what it took; computes nothing

A RUN is a folder t80/parts/ARM-PULL-SEED, a PART one of its files' stems: trunk, keep, eased (t80_learn.py says what is in them). A part whose .csv is there isn't made again. Any call may be stopped at any time
and repeated: a trunk goes on from its last full hundred passes, a branch (about 20 seconds) begins again. Training only ever uses the pinned files. Prints seconds, never a result.

ORDER. Seed by seed, so that whatever stops the runs leaves whole pairs. MONEY: before a part that would take the gate (0.9 core-hours) or part 2 (0.4) over its share by a third, it stops and says so.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t80_machine
from t80_machine import BIN, C, GATE_SHARE, HOME, PARTS, PULLS_SHARE

FILES = ("t29_learn.py", "t45_learn.py", "t52_learn.py", "t80_core.py", "t80_learn.py")
HERE, TOOK = Path(__file__).resolve().parent, HOME / "took.jsonl"
PULL, OTHERS = 0.01, (0.022, 0.05, 0.0045)
PRICE = {("new", "trunk"): 75, ("four", "trunk"): 45, ("new4", "trunk"): 85, ("table", "trunk"): 30, ("new", "keep"): 25, ("four", "keep"): 15, ("wide", "trunk"): 210}      # core-seconds, from short tries; replaced by the ones measured


def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def learner():
    """The pinned trainer"""
    for line in (BIN / "sha256.txt").read_text().splitlines():
        h, name = line.split(" *")
        assert sha(BIN / name) == h, name
    sys.path.insert(0, str(BIN))
    import t80_learn as R
    for m in (R, R.G, R.T, R.N, R.L):
        assert Path(m.__file__).resolve().parent == BIN.resolve(), m.__file__
    return R


def pin():
    if PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(HERE / name, BIN / name)
    C.write(BIN / "sha256.txt", "".join(f"{sha(BIN / n)} *{n}\n" for n in FILES))
    import t80_core as G
    C.write(HOME / "draws.json", json.dumps(dict(test=G.draws(G.TEST, "test"), four={s: G.draws(4, "four", s) for s in range(1, G.FOURS + 1)})))
    print((BIN / "sha256.txt").read_text(), end="")


def took():
    return [json.loads(x) for x in TOOK.read_text().splitlines()] if TOOK.exists() else []


def price(arm, part):
    kind = arm, "keep" if part == "eased" else part
    same = [r["all"] for r in took() if (r["run"].split("-")[0], "keep" if r["part"] == "eased" else r["part"]) == kind]
    return sum(same) / len(same) if same else PRICE[kind]


def jobs(stage):
    """(arm, pull, seed, part) in their order"""
    if stage == "first":
        return [("new", PULL, s, "trunk") for s in (1, 2)]
    if stage == "one":
        return [("four", PULL, 1, "trunk"), ("table", PULL, 1, "trunk")]
    if stage == "wide":
        return [("wide", PULL, s, "trunk") for s in (1, 2)]
    if stage == "strong":
        return [("new", 0.05, 1, "trunk"), ("new", 0.05, 2, "trunk"), ("four", 0.05, 1, "trunk")]
    if stage == "gate":
        return [(arm, PULL, s, part) for s in range(1, 11) for arm, most, parts in (("four", 10, ("trunk", "keep", "eased")), ("new", 10, ("trunk", "keep", "eased")), ("new4", 5, ("trunk",)), ("table", 4, ("trunk",))) if s <= most for part in parts]
    return [(arm, pull, s, "trunk") for s in (1, 2, 3, 4) for pull in OTHERS for arm in ("four", "new")]


def make(stage):
    R, turn = learner(), C.Turn()
    share, mine = (PULLS_SHARE, ("part2",)) if stage == "part2" else (GATE_SHARE, ("first", "one", "wide", "strong", "gate"))
    todo = [j for j in jobs(stage) if not (PARTS / f"{j[0]}-{j[1]:g}-{j[2]}" / f"{j[3]}.csv").exists()]
    print(f"{len(todo)} of {len(jobs(stage))} parts to make, about {sum(price(j[0], j[3]) for j in todo):.0f} core-seconds", flush=True)
    for n, (arm, pull, seed, part) in enumerate(todo, 1):
        spent = sum(r["all"] for r in took() if r["stage"] in mine)
        if spent + price(arm, part) > share * 4 / 3:
            sys.exit(f"STOP: {spent:.0f} core-seconds are used; the next part would take this over {share:.0f} by a third")
        folder, wall = PARTS / f"{arm}-{pull:g}-{seed}", time.time()
        folder.mkdir(parents=True, exist_ok=True)
        turn.piece(price(arm, part))

        def pause():                                                        # everything is on disk: somebody else's turn, if the lock was held for long
            if turn.held and time.time() - turn.begun > 55:
                turn.end()
                turn.piece(30)
        if part == "trunk":
            t = R.trunk(str(folder), arm, pull, seed, pause=pause, gauge=int(stage != "part2" and arm in ("new", "four", "wide")))
        else:
            t = R.branch(str(folder), part, arm, pull, seed)
        C.note(f"{folder.name} {part}")
        with open(TOOK, "a") as f:
            f.write(json.dumps(dict(stage=stage, run=folder.name, part=part, at=time.strftime("%H:%M:%S")) | {k: round(v, 1) for k, v in t.items()}) + "\n")
        print(f"  {time.strftime('%H:%M:%S')} {n} of {len(todo)}: {folder.name} {part}, {t['all']:.0f} core-seconds, {time.time() - wall:.0f} s", flush=True)
        if stage == "first" and t["all"] > 100:
            print("  OVER 100 core-seconds: ask before going on")
    turn.end()
    print(f"{stage}: all {len(jobs(stage))} parts are there; {sum(r['all'] for r in took() if r['stage'] in mine):.0f} core-seconds of {share:.0f}", flush=True)


def status():
    kinds = {}
    for r in took():
        kinds.setdefault((r["run"].split("-")[0], r["part"]), []).append(r)
    for (arm, part), x in kinds.items():
        print(f"{arm:6}{part:6} {len(x):3} parts, the first {x[0]['all']:.0f} core-seconds, mean {sum(r['all'] for r in x) / len(x):.0f}" + (f" (gauge {sum(r['gauge'] for r in x) / len(x):.0f}, readings {sum(r['read'] for r in x) / len(x):.0f})" if part == "trunk" else ""))
    for stage in ("first", "one", "wide", "strong", "gate", "part2"):
        there = sum((PARTS / f"{a}-{p:g}-{s}" / f"{k}.csv").exists() for a, p, s, k in jobs(stage))
        print(f"{stage}: {there} of {len(jobs(stage))} parts, {sum(r['all'] for r in took() if r['stage'] == stage):.0f} core-seconds")
    print(f"{C.spent():.0f} core-seconds in all but the tests")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what == "pin":
        pin()
    elif what == "status":
        status()
    elif what in ("first", "one", "wide", "strong", "gate", "part2"):
        t80_machine.begin(f"runs {what}")
        make(what)
    else:
        sys.exit(__doc__)
