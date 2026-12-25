"""Follow-up F2, step 2: scores the whole runs of the second training program, and topic 55's own runs the same way

    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe experiments/f2_score.py old     topic 55's 30 parts of arms a, b, d; every number has to be the one in t55/scores, letter by letter
    ... f2_score.py new     the 30 parts in f2/runs; refuses unless all are there, `old` was right and f2_verdict.py's `test` and `check` have passed. Prints no result

The scoring is f1_learn.score: topic 55's (t55_learn.score, its columns first and unchanged) with folds and holes by visits beside it. Rare places come from the runs that are scored, both seeds together.
Output: HOME/old/SEED-ARM.csv and HOME/new/SEED-ARM.csv. f2/runs is only read, and the second program isn't looked at.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import f1_learn as F                                                        # first: idle priority, one thread, logical processor 20, the pinned modules of topic 55
import torch

HOME, RUNS = F.DATA / "f2/verdict", F.DATA / "f2/runs"
ARMS = "abd"


def sound(stem, game):
    """What the file format promises: 28 policies, each place's legal actions add up to 1, nothing on illegal ones, no two policies alike"""
    d = F.V.policies(stem)
    assert set(d) == {("net", s, t) for s in (1, 2) for t in F.X.KEPT} and len(json.load(open(stem + ".json"))["index"]) == 28, stem
    for k, p in d.items():
        assert p.shape == (game.NI, game.A) and torch.isfinite(p).all() and (p >= 0).all() and not p[~game.legal].any() and (p.sum(1) - 1).abs().max() < 1e-5, (stem, k)
    x = torch.stack(list(d.values()))
    assert all((x[i] - x[j]).abs().max() > 1e-6 for i in range(28) for j in range(i)), f"{stem}: two policies are the same"


def score(which, folder):
    out = HOME / which
    out.mkdir(parents=True, exist_ok=True)
    for seed in F.games():
        game = F.L.Game(F.json_of(seed))
        for arm in ARMS:
            if which == "new":
                sound(str(folder / f"{seed}-{arm}"), game)
            if not (out / f"{seed}-{arm}.csv").exists():
                F.wait_for_the_clock(20)
                F.score(str(out / f"{seed}-{arm}.csv"), F.json_of(seed), str(F.T55 / f"exact/{seed}.pt"), str(folder / f"{seed}-{arm}"))
    print(f"{len(list(out.glob('*.csv')))} parts scored")


def old():
    score("old", F.T55 / "parts")
    n, same, rows = len(F.X.COLUMNS.split(",")), 0, 0
    for seed in F.games():
        for arm in ARMS:
            a, b = ([",".join(x.split(",")[:n]) for x in p.read_text().splitlines()] for p in (HOME / f"old/{seed}-{arm}.csv", F.T55 / f"scores/{seed}-{arm}.csv"))
            same += a == b
            rows += len(a) - 1
    print(f"{'ok  ' if same == 30 else 'FAIL'} {same} of 30 parts, {rows} rows, as in topic 55's own scores, letter by letter")
    (HOME / "old-ok.json").write_text(json.dumps(same == 30))
    return same == 30


def new():
    for f in ("old-ok", "test-ok", "check-ok"):
        if not (HOME / f"{f}.json").exists() or not json.loads((HOME / f"{f}.json").read_text()):
            sys.exit(f"{f} is missing: the scoring and the verdict have to be tested first")
    if missing := [f"{s}-{a}{x}" for s in F.games() for a in ARMS for x in (".f64", ".json") if not (RUNS / f"{s}-{a}{x}").exists()]:
        sys.exit(f"{len(missing)} of 60 files are missing, nothing is opened: {missing[:4]}")
    if time.time() - max((RUNS / f"{s}-{a}.json").stat().st_mtime for s in F.games() for a in ARMS) < 20:
        sys.exit("the last file is still warm: try again in a moment")
    score("new", RUNS)
    return True


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("old", "new"):
        sys.exit(__doc__)
    F.wait_for_the_clock(60)
    began = time.time()
    ok = dict(old=old, new=new)[what]()
    (HOME / "cpu").mkdir(parents=True, exist_ok=True)
    (HOME / "cpu" / f"{int(began)}-score-{what}.json").write_text(json.dumps(dict(what=f"score {what}", cpu=time.process_time())))
    sys.exit(not ok)
