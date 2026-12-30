"""Runs the arms of topic T54. Finished games are kept, so a stopped part goes on where it was.

    python th54_run.py draw trial|test EACH              names -> results/th54-draws-KIND.csv
    python th54_run.py run  trial|test PART PARTS        kept games, four arms and UC -> HOME/runs-KIND-PART.jsonl
    python th54_run.py built trial|test PART PARTS       built games, six arms -> HOME/built-KIND-PART.jsonl
    python th54_run.py easy  trial|test PART PARTS       games that DCFR had solved after 100 passes, four arms -> HOME/easy-KIND-PART.jsonl
    python th54_run.py time PART PARTS                   seconds a pass, on the first four test games of each family -> HOME/time-test-PART.jsonl

ARMS. In th54_run.rs: `pull` (c = 5 log10(t + 1)), `c23` (c = 23), `half` (half prediction), `restart` (half prediction with restarts from the average, RESTART below in the lab's words),
and for built games `none` (the pull's rule with p = 0: no pull, no prediction). In the lab's program: `uc`. th54_tests.py shows that `half` and `restart` are the lab's own.
A row holds the curves of errors over the payoff range at LOOKS. Lab: `at` are the passes really spent. The checks of restarts and UC count as passes. Our looks are free for all arms."""
import csv
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import th_games as G
import th54_games as X

EXE = X.HOME / "run.exe"
MOST = 10_000
UCS = 30                                                                                            # UC runs on the first so many games of each family: it takes most of the time
HALF = "pdcfr+/guess:cur:1:0.5"
RESTART = HALF + "/restart-avg:0.25:2"
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
LAB = {"uc": UC, "lab-half": HALF, "lab-restart": RESTART}
OURS = {"pull": "log 5 0 0", "c23": "const 23 0 0", "half": "guess 0.5 0 0", "restart": "restart 0.25 2 0"}
NONE = {"none": "guess 0 0 0"}
SUMS, HEAD = 10, 5                                                                                  # slides alone: each player's sum at the solution, and on top of it on each losing move
CELLS = [(s, l) for s in (1, 10, 100) for l in (0.1, 0.01, 0.001)]                                  # spread of the rotations, loss of the losing moves


def looks(most, step=1.05):
    a = [1]
    while a[-1] < most:
        a.append(min(most, max(a[-1] + 1, int(a[-1] * step))))
    return a


def ours(g, arms, most, at, unused=None, begin=None):
    """{arm: dict(at, last, average, third, seconds, late, early)}. at: passes spent. third, early: see th54_run.rs. late: last pass with a losing move in play"""
    job = X.HOME / f"{os.getpid()}.job"
    A = g.A.tocoo()
    num = lambda v: " ".join(map(str, v))
    with open(job, "w") as f:
        f.write(f"{most} {len(at)} {num(at)}\n")
        for s in g.side:
            f.write(f"{s.m} {s.n} {num(s.parent.tolist())} {num(s.start.tolist())} {num(s.count.tolist())}\n")
        f.write(f"{len(A.data)} " + " ".join(f"{i} {j} {v!r}" for i, j, v in zip(A.row.tolist(), A.col.tolist(), A.data.tolist())) + "\n")
        for q, s in enumerate(g.side):
            f.write(num((np.zeros(s.n, int) if unused is None else unused[q].astype(int)).tolist()) + "\n")
        f.write("0\n" if begin is None else "1 " + " ".join(num(b.tolist()) for b in begin) + "\n")
        f.write(f"{len(arms)} " + " ".join(f"{k} {v}" for k, v in arms.items()) + "\n")
    done = job.with_suffix(".out")
    try:
        subprocess.run([str(EXE), str(job), str(done)], check=True, creationflags=0x40)
        rows = [x.split() for x in open(done)]
    finally:
        for p in (job, done):
            p.unlink(missing_ok=True)
    out = {}
    for r in rows:
        spent, last, av, third = np.array(r[4:], float).reshape(-1, 4).T
        out[r[0]] = dict(at=spent.astype(int).tolist(), last=last / g.range, average=av / g.range, third=third / g.range, seconds=float(r[1]), late=int(r[2]), early=float(r[3]))
    return out


def lab(g, algo, most, at):
    """(passes spent, last, average) of a rule of the lab's program. With restarts `average` is the better one of the t^5 average and the last restart point"""
    path = X.HOME / f"{os.getpid()}.tree"
    g.save(path)
    try:
        text = G.lab("run", "--games", f"file:{path}", "--algos", algo, "--est", "full", "--steps", most, "--at", ",".join(map(str, at)), "--jobs", 1).split()
    finally:
        path.unlink()
    head, rows = text[0].split(","), {}
    for x in text[1:]:
        r = dict(zip(head, x.split(",")))
        rows[int(r["steps"])] = (float(r["nash_conv_last"]) / g.range, float(r["nash_conv"]) / g.range)
    k = sorted(rows)
    return k, [rows[t][0] for t in k], [rows[t][1] for t in k]


short = lambda v: [float(f"{x:.4g}") for x in v]


def row(g, more=None, unused=None, labs=("uc",), begin=None):
    at = looks(MOST)
    out = {"at": at, "arms": {}, "seconds": {}}
    for k, r in ours(g, OURS | (more or {}), MOST, at, unused, begin).items():
        a = dict(last=short(r["last"]), average=short(r["average"])) | (dict(third=short(r["third"])) if k in ("pull", "c23", "restart") else {})
        out["arms"][k] = a | (dict(at=r["at"]) if k == "restart" else {}) | (dict(late=r["late"], early=float(f"{r['early']:.4g}")) if unused else {})
        out["seconds"][k] = r["seconds"]
    for k in labs:
        t0 = time.perf_counter()
        a, last, av = lab(g, LAB[k], MOST, at)
        out["seconds"][k] = time.perf_counter() - t0
        out["arms"][k] = dict(at=a, last=short(last), average=short(av))
    return out


def seen(path):
    done = set()
    if path.exists():
        for x in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(x)["game"])
            except ValueError:
                pass
    return done


def add(path, r):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(r) + "\n")


def names(kind):
    with open(X.RESULTS / f"th54-draws-{kind}.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["became"] == "kept"]


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "draw":
        rows = X.draw(args[0], int(args[1]), X.Known(), [])
        X.write(args[0], rows)
        for f in X.FAMILIES:
            became = [r["became"].split(" of ")[0] for r in rows if r["family"] == f]
            print(f, len(became), {b: became.count(b) for b in sorted(set(became))})
    elif what == "run":
        kind, part, parts = args[0], int(args[1]), int(args[2])
        path = X.HOME / f"runs-{kind}-{part}.jsonl"
        done, within = seen(path), {}
        for i, r in enumerate(names(kind)):
            within[r["family"]] = within.get(r["family"], 0) + 1
            if i % parts != part or r["name"] in done:
                continue
            t0 = time.perf_counter()
            g = X.game(r["name"], 1_040_000 + i)
            add(path, dict(game=r["name"], family=r["family"], nodes=len(g.nodes)) | row(g, labs=("uc",) if within[r["family"]] <= UCS else ()))
            print(r["name"], len(g.nodes), f"{time.perf_counter() - t0:.1f}s", flush=True)
    elif what == "built":
        kind, part, parts = args[0], int(args[1]), int(args[2])
        each, first = {"trial": (6, 9_000), "test": (20, 0)}[kind]
        path = X.HOME / f"built-{kind}-{part}.jsonl"
        done = seen(path)
        for i, (c, k) in enumerate((c, k) for c in range(len(CELLS)) for k in range(each)):
            spread, loss = CELLS[c]
            g, unused = X.built(spread, loss, first + 100 * c + k)
            if i % parts == part and g.name not in done:
                r = dict(game=g.name, spread=spread, loss=loss) | row(g, NONE, unused)
                if spread == 1 and loss < 0.1:                      # the same table once more, all arms from the same large sums: the slide alone
                    begin = X.at_solution(g, unused, SUMS, HEAD)
                    r["slide"] = {k: v["late"] for k, v in ours(g, OURS | NONE, MOST, [MOST], unused, begin).items()}
                add(path, r)
    elif what == "easy":                                             # games that the filter threw out because DCFR had solved them: the first of each family in the order drawn
        kind, part, parts, each = args[0], int(args[1]), int(args[2]), {"trial": 3, "test": 12}[args[0]]
        with open(X.RESULTS / f"th54-draws-{kind}.csv", encoding="utf-8") as f:
            rows, within = [r for r in csv.DictReader(f) if r["became"] == "DCFR is exact"], {}
        path = X.HOME / f"easy-{kind}-{part}.jsonl"
        done = seen(path)
        for i, r in enumerate(rows):
            within[r["family"]] = within.get(r["family"], 0) + 1
            if within[r["family"]] <= each and i % parts == part and r["name"] not in done:
                done.add(r["name"])
                g = X.game(r["name"], 1_045_000 + i)
                add(path, dict(game=r["name"], family=r["family"], nodes=len(g.nodes)) | row(g, labs=()))
    elif what == "time":
        part, parts, each, most = int(args[0]), int(args[1]), 4, 4000
        path, within = X.HOME / f"time-test-{part}.jsonl", {}
        done = seen(path)
        for i, r in enumerate(names("test")):
            within[r["family"]] = within.get(r["family"], 0) + 1
            if within[r["family"]] > each or i % parts != part or r["name"] in done:
                continue
            g, per = X.game(r["name"], 1_040_000 + i), {}
            for k, v in ours(g, OURS, most, [most]).items():
                per[k] = v["seconds"] / v["at"][-1]
            for k, algo in LAB.items():
                t = []
                for n in (100, 100 + most):
                    t0 = time.perf_counter()
                    lab(g, algo, n, [n])
                    t.append(time.perf_counter() - t0)
                per[k] = (t[1] - t[0]) / most
            add(path, {"game": r["name"], "nodes": len(g.nodes), "pass": per})
