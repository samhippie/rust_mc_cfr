"""T50: passes until the error is below a line, by the lab's program (full passes). Trees go to HOME and are deleted afterwards."""
import csv
import io
import os

import numpy as np

import th_games as G

HOME = "F:/claude-hdd-scratch/theory/T50"
END = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = {"HALF": "pdcfr+/guess:cur:1:0.5", "FULL": "pdcfr+", "UC": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100" + END, "RSHALF": "pdcfr+/guess:cur:1:0.5" + END}


def solve(games, rules, passes, unit, points=80, lines=(1e-2, 1e-4, 1e-6, 1e-9)):
    """games: {key: Game}, unit: {key: what errors are divided by}. -> [dict(key, rule, line -> first stored pass with an error at most this, for good
    (the better of the average and the last strategy, NashConv), end = the last error)]. inf: not within `passes`"""
    os.makedirs(HOME, exist_ok=True)
    files = {}
    for i, (key, g) in enumerate(games.items()):
        path = f"{HOME}/tmp-{os.getpid()}-{i}.tree"
        g.save(path)
        files["file:" + path] = key
    names = {v: k for k, v in rules.items()}
    text = G.lab("run", "--games", ",".join(files), "--algos", ",".join(rules.values()), "--est", "full", "--steps", passes, "--points", points, "--stop", "1e-13", "--jobs", 1)
    rows = {}
    for r in csv.DictReader(io.StringIO(text)):
        rows.setdefault((files[r["game"]], names[r["rule"]]), []).append((int(r["steps"]), min(float(r["nash_conv"]), float(r["nash_conv_last"]))))
    for f in files:
        os.remove(f[5:])
    out = []
    for (key, rule), v in rows.items():
        v = np.array(sorted(v))
        e = v[:, 1] / unit[key]
        d = dict(key=key, rule=rule, end=e[-1], last=int(v[-1, 0]))
        for x in lines:
            above = np.flatnonzero(e > x)
            d[x] = v[0, 0] if not len(above) else v[above[-1] + 1, 0] if above[-1] + 1 < len(v) else np.inf
        out.append(d)
    return out


def spread(t):
    """largest less smallest payoff of a tree"""
    ends = []

    def walk(t):
        if t[0] == "end":
            ends.append(t[1])
        else:
            for x in t[-1]:
                walk(x[1] if t[0] == "chance" else x)
    walk(t)
    return max(ends) - min(ends)


def eased(game, kids, rule, passes, unit, every=10, line=1e-6, size=1.0):
    """The split twin from a start that needs no solution: the first decision ("the dear one or not") begins with the share 1/D of the dear one and
    with regret sums of D^2 x r, D = the dear secret's payoff range over r, the largest of the others. All other decisions begin empty, as usual.
    -> passes to the line (inf: not within `passes`), by the toolkit"""
    r = [spread(t) for t in kids]
    D, r = r[0] / max(r[1:]), max(r[1:])
    sigma, sums = game.uniform(), [np.zeros(side.m) for side in game.side]
    side = game.side[0]
    k = side.keys.index("rare or not")
    sigma[0][side.find("rare or not", 0)], sigma[0][side.find("rare or not", 1)] = 1 / D, 1 - 1 / D
    sums[0][k] = size * D * D * r
    hit = []

    def look(t, z):
        if t % every == 0 and min(z.errors()) <= line * unit:
            hit.append(t)
            return True
    G.run(game, rule, passes, look, start=G.State(game, rule, sigma, sums))
    return hit[0] if hit else np.inf
