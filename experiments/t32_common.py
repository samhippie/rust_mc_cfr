"""Topic 32: tree files for small games, and iterations to 1e-12 with the pinned lab binary

Every game here is a one-shot Bayesian game: chance deals each player a type, then player 1 and
player 2 choose at once, player 1 first in the tree. A matrix game has one type each. Payoffs are
player 1's and are scaled to a range of 1, so that 1e-12 in raw NashConv is 1e-12 of the range.
"""
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t32")
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t20/bin/lab-814bb49+t20.exe"
LOW = 0x40  # Idle priority: the training on this machine goes first (the lab binary raises itself to below normal)
TOL = 1e-12

T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
H, PACE = "pdcfr+/gainp:10:0.6", "/pace:0.1:undo/pacecap:100:0.001"
RULES = {
    "full": "pdcfr+",
    "half": "pdcfr+/guess:cur:1:0.5",
    "UCF": H + PACE + T,
    "noundo": H + "/pace:0.1/pacecap:100:0.001" + T,
    "fitskip": H + "/fitskip" + PACE + T,
    "nopace": H + T,
    "R/sparse": "pdcfr+" + T,
}


def save(path, name, prior, pay):
    """prior: types1 x types2 probabilities. pay[t1][t2]: matrix of player 1's payoffs. The number of
    actions may differ by type (rows: player 1's at t1, columns: player 2's at t2). One type each: no chance node"""
    prior = np.asarray(prior, float)
    nodes, children, chance, player, ids = [], [], [], [], {}

    def add(kind, infoset, edges, value=0.0, probs=None):
        nodes.append([kind, edges, infoset, value, len(children)])
        children.extend([0] * edges)
        chance.extend(probs if probs is not None else [0.0] * edges)
        return len(nodes) - 1

    def decision(p, t, n):
        if (p, t) not in ids:
            ids[p, t] = len(player)
            player.append(p)
        return add(2 + p, ids[p, t], n)

    deals = [(a, b) for a in range(prior.shape[0]) for b in range(prior.shape[1]) if prior[a, b] > 0]
    root = add(1, 0xFFFFFFFF, len(deals), 0.0, [float(prior[d]) for d in deals]) if len(deals) > 1 else None
    for k, (a, b) in enumerate(deals):
        m = np.asarray(pay[a][b], float)
        d1 = decision(0, a, m.shape[0])
        if root is not None:
            children[nodes[root][4] + k] = d1
        for i in range(m.shape[0]):
            d2 = decision(1, b, m.shape[1])
            children[nodes[d1][4] + i] = d2
            for j in range(m.shape[1]):
                children[nodes[d2][4] + j] = add(0, 0xFFFFFFFF, 0, float(m[i, j]))
    out = bytearray(b"CFRTREE1")
    out += struct.pack("<4Q", len(name.encode()), len(nodes), len(children), len(player)) + name.encode()
    for kind, edges, infoset, value, _ in nodes:
        out += struct.pack("<BIId", kind, edges, infoset, value)
    out += struct.pack(f"<{len(children)}I", *children) + struct.pack(f"<{len(chance)}d", *chance) + bytes(player)
    out += struct.pack(f"<{len(player)}Q", *range(1, len(player) + 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return len(nodes)


def unit(m):
    """A matrix game's payoffs scaled to a range of 1"""
    m = np.asarray(m, float)
    return m / np.ptp(m)


def square(x, y):
    """The 2 x 2 game with equilibrium (x, y): the shares of row 0 and column 0 (32-pilot.py's `game`)"""
    return unit([[1 - x - y, -y], [-x, 0.0]])


def cai(d):
    return unit([[0.5 + d, 0.5], [0.0, 1.0]])


def grid(most):
    """Checkpoints: every iteration to 200, then about 1% apart"""
    g = [np.arange(1, min(200, most) + 1)]
    if most > 200:
        g.append(np.unique(np.round(np.geomspace(200, most, int(np.log(most / 200) / 0.01) + 2)).astype(int)))
    return np.unique(np.concatenate(g))


def solve(games, rules, most, out, stop=True, points=None):
    """`lab run` on tree files (name -> path) and copies: {(game, copy, rule): curve}, kept in OUT.
    games: list of (path relative to HOME, copy)"""
    out = Path(out)
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        names = [f"file:{p}" + ("" if k == 0 else f"+scale:{1 + k * 1e-10:.10f}") for p, k in games]
        at = ",".join(map(str, grid(most) if points is None else points))
        args = [LAB, "run", "--jobs", "1", "--games", ",".join(names), "--algos", ",".join(RULES.get(r, r) for r in rules), "--est", "full",
                "--steps", str(most), "--at", at, "--out", str(tmp)] + (["--stop", str(TOL)] if stop else [])
        r = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=HOME, creationflags=LOW if os.name == "nt" else 0)
        if r.returncode:
            raise RuntimeError(r.stderr[-600:])
        tmp.replace(out)
    d = pd.read_csv(out, usecols=["game", "rule", "steps", "nash_conv", "nash_conv_last"])
    back = {v: k for k, v in RULES.items()}
    d["rule"] = d.rule.map(lambda r: back.get(r, r))
    return d


def times(d, which="best"):
    """(game, rule) -> first checkpoint at or below 1e-12 (inf without one); best: answer or last iterate"""
    v = d[["nash_conv", "nash_conv_last"]].min(axis=1) if which == "best" else d[which]
    hit = d[v <= TOL].groupby(["game", "rule"]).steps.min()
    every = d.groupby(["game", "rule"]).steps.max()
    return hit.reindex(every.index).astype(float).fillna(np.inf)
