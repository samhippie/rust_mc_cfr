"""Runs of topic T55 (topics/theory/side-3/T55.md): solve a small change large first.

    th55_run.py run  trial|test|more PART PARTS       every case, sizes 1e-4 and 1e-5 (the plain pull also 1e-2, 1e-3) -> HOME/runs-KIND-PART.jsonl. Goes on after a stop
    th55_run.py ends trial PART PARTS                 how much the end of a rung matters: a third of q x size, ten times sooner, ten times later -> HOME/ends-KIND-PART.jsonl
Known games with a known small change: th55_known.py.

ARMS. By th55_run.rs: `ladder` (the pull, 1e-2, 1e-3, .. to the size, each rung to a third of Q x its size), `ladder-half` (half prediction), `jump` (1e-2, then the true size at once),
`ladder-blind` (rare card only: the sums of the places that only the card opens aren't shrunk with its chance). By the lab's program: `pull`, `uc`, `quiet` (UC with /warmup:100).
"There": the first look, 5% apart, from which on the better of last strategy and average stays at or below Q x size, in the game of the true size. These looks are free for all.
A ladder pays two passes for each look of its own, a factor 1.2 apart, up to that point (critic's price). UC's checks count as the lab counts them."""
import csv
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np
import th55_games as X

EXE = X.HOME / "run.exe"
Q, BIG, MOST = 1e-2, 1e-2, 10_000
SIZES = (1e-4, 1e-5)
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = {"half": "pdcfr+/guess:cur:1:0.5", "pull": "pdcfr+/pull:23", "uc": UC, "quiet": UC + "/warmup:100"}
short = lambda v: [float(f"{x:.4g}") for x in v]


def looks(most, step=1.05):
    a = [1]
    while a[-1] < most:
        a.append(min(most, max(a[-1] + 1, int(a[-1] * step))))
    return a


def settles(at, err, e):
    """The first look from which on the error stays at or below e. inf: never"""
    above = np.flatnonzero(np.asarray(err, float) > e)
    k = above[-1] + 1 if len(above) else 0
    return float(at[k]) if k < len(at) else np.inf


def paid(n):
    return n + 2 * sum(t <= n for t in looks(MOST, 1.2)) if np.isfinite(n) else n


def lab(games, rule, most, stop):
    """[(at, better error, seconds up to each look, microseconds a pass)], errors as shares of the range. A run ends once an error is under `stop`"""
    paths = [X.HOME / f"{os.getpid()}-{i}.tree" for i in range(len(games))]
    for g, p in zip(games, paths):
        g.name = p.stem
        g.save(p)
    out = []
    try:
        for g, p in zip(games, paths):
            text = X.G.lab("run", "--games", f"file:{p}", "--algos", RULES[rule], "--est", "full", "--steps", most, "--at", ",".join(map(str, looks(most))), "--nc", "plain", "--stop", repr(float(stop * g.range)), "--jobs", 1)
            r = sorted(((int(x["steps"]), min(float(x["nash_conv_last"]), float(x["nash_conv"])) / g.range, float(x["seconds"])) for x in csv.DictReader(text.splitlines())))
            grid = set(looks(most))                                          # the lab adds looks of its own (100, 178, 316, ..), which the ladders don't have
            at, err, sec = map(list, zip(*(x for x in r if x[0] in grid or x is r[-1])))
            out.append((at, err, sec, 1e6 * sec[-1] / at[-1]))
    finally:
        for p in paths:
            p.unlink(missing_ok=True)
    return out


def ours(games, sizes, new, arms, most=MOST):
    """{arm: dict(at, last, average, us: microseconds a pass, look: an own look over a pass, rungs)}"""
    path = X.HOME / f"{os.getpid()}.job"
    path.write_text(X.job(games, sizes, new, most, arms), encoding="ascii")
    done = path.with_suffix(".out")
    try:
        subprocess.run([str(EXE), str(path), str(done)], check=True, creationflags=0x40)
        rows = [x.split() for x in open(done)]
    finally:
        for p in (path, done):
            p.unlink(missing_ok=True)
    out = {}
    for r in rows:
        k = int(r[5])
        us = 1e6 * float(r[1]) / int(r[2])
        at, last, mean = np.array(r[6 + 2 * k:], float).reshape(-1, 3).T
        out[r[0]] = dict(at=at, best=np.minimum(last, mean), us=us, look=1e6 * float(r[3]) / max(int(r[4]), 1) / us, rungs=[(int(a), int(b)) for a, b in zip(r[6:6 + 2 * k:2], r[7:6 + 2 * k:2])])
    return out


def climb(games, new, know=True, more=()):
    """The ladders on one case. games: {size: game} for 1e-2 down to 1e-5. {size: {arm: there, rungs, ..}}"""
    sizes = sorted(games, reverse=True)
    out = {}
    for size in SIZES:
        n = sizes.index(size)
        arms = {"ladder": f"pull 0 {n} 1 {1 / 3!r} 1 {Q}", "ladder-half": f"half 0 {n} 1 {1 / 3!r} 1 {Q}", "jump": f"pull 0 {n} 0 {1 / 3!r} 1 {Q}"}
        if any(x.any() for x in new):
            arms["ladder-blind"] = f"pull 0 {n} 1 {1 / 3!r} 0 {Q}"
        for name, end in more:
            arms[name] = f"pull 0 {n} 1 {end!r} 1 {Q}"
        got = ours([games[z] for z in sizes], sizes, new, arms)
        out[size] = {k: dict(there=settles(v["at"], v["best"], Q * size), rungs=v["rungs"], us=v["us"], look=v["look"]) for k, v in got.items()}
    return out


def plain(game, rule, e, most=MOST):
    at, err, sec, us = lab([game], rule, most, e / 3)[0]
    n = settles(at, err, e)
    return dict(there=n, us=us, seconds=sec[at.index(int(n))] if np.isfinite(n) else sec[-1])


def add(path, r):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(r) + "\n")


def rows(what):
    out = []
    for p in sorted(X.HOME.glob(f"{what}-[0-9].jsonl")):
        out += [json.loads(x) for x in open(p, encoding="utf-8")]
    return out


def one(r, kind, make, easy):
    games = {z: make(z) for z in (1e-2, 1e-3, 1e-4, 1e-5)}
    g = games[1e-4]
    base = X.G.Game.lab(r["name"])
    new = X.new_places(g, len(base.owner))
    out = dict(tree=r["name"], group=r["group"], family=r["family"], kind=kind, nodes=len(g.nodes), easy=easy, runs={repr(z): v for z, v in climb(games, new).items()})
    for z in (1e-2, 1e-3, 1e-4, 1e-5):
        o = out["runs"].setdefault(repr(z), {})
        for a in ("pull", "uc", "quiet"):
            if a == "pull" or z in SIZES:
                o[a] = plain(games[z], a, Q * z)
    return out


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what in ("run", "ends"):
        kind, part, parts = args[0], int(args[1]), int(args[2])
        path = X.HOME / f"{what}s-{kind}-{part}.jsonl".replace("endss", "ends")
        have = {(r["tree"], r["kind"]) for r in rows(path.stem.rsplit("-", 1)[0])}
        easy = {}
        for i, (r, k, make) in enumerate(X.cases(kind)):
            if X.names(kind).index(r) % parts != part or (r["name"], k) in have:
                continue
            if what == "ends":
                games = {z: make(z) for z in (1e-2, 1e-3, 1e-4, 1e-5)}
                got = climb(games, X.new_places(games[1e-4], len(X.G.Game.lab(r["name"]).owner)), more=(("sooner", 10 / 3), ("later", 1 / 30)))
                add(path, dict(tree=r["name"], kind=k, runs={repr(z): v for z, v in got.items()}))
                continue
            if r["name"] not in easy:                                       # the easy game, the plain pull, to the errors that are asked of the changed ones
                at, err, _, _ = lab([X.G.Game.lab(r["name"])], "pull", MOST, Q * 1e-5 / 3)[0]
                easy[r["name"]] = {repr(z): settles(at, err, Q * z) for z in (1e-2, 1e-3, 1e-4, 1e-5)}
            add(path, one(r, k, make, easy[r["name"]]))
