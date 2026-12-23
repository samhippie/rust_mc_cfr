"""Topic 32, P4: shrinks duel:seed=24 while UCF fails and /fitskip works

    python experiments/t32_shrink.py run ORDER       -> F:/.../t32/shrink/ORDER.json (every game kept, with its counts)
    python experiments/t32_shrink.py report          -> results/t32-shrink.json: the games kept last, on unused copies

The game is kept as a table: the chance of each pair of types and, for each pair, a matrix of player 1's payoffs. It starts from
the duel with its last chance move replaced by its mean (d24_pay.npy: 53 nodes, range 1). One cut at a time, first the
structural ones in a random order (drop an action at one infoset, drop a type, merge two types of a player), then the
payoffs (all to one digit, every payoff of one value to one digit, one payoff to one digit, one to the nearest other value). Only
cuts that make the game smaller are tried: fewer action slots, or as many and a lower sum of distinct payoffs and payoffs of more
than one digit. (The first version did not ask this, and its payoff cuts undid each other until it was stopped.) A cut stays if
UCF solves at most 4 and /fitskip at least 9 of copies 1 to 11, and then at most 15 and at least 35 of copies 201 to 241, at
50,000 iterations. After a kept cut the pass starts again; it ends when no cut is left. The final game is scored on copies
301 to 341.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import t32_common as C  # noqa: E402

HOME = C.HOME / "shrink"
PAIR = ["UCF", "fitskip"]
SCREEN, CONFIRM, REPORT = range(1, 12), range(201, 242), range(301, 342)


def start():
    p = np.load(C.HOME / "d24_pay.npy")
    return np.full((2, 2), 0.25), [[p[a, b] for b in range(2)] for a in range(2)]


def values(g):
    return np.concatenate([m.ravel() for row in g[1] for m in row])


def slots(g):
    return sum(row[0].shape[0] for row in g[1]) + sum(m.shape[1] for m in g[1][0])


def nodes(g):
    k = g[0].size
    return (k > 1) + sum(1 + m.shape[0] + m.size for row in g[1] for m in row)


def norm(g):
    return g[0] / g[0].sum(), g[1]


def structural(g):
    p, a = g
    n1, n2 = p.shape
    for t in range(n1):
        for i in range(a[t][0].shape[0]):
            if a[t][0].shape[0] > 1:
                yield f"P1 type {t} drops action {i}", (p, [[np.delete(m, i, 0) if s == t else m for m in row] for s, row in enumerate(a)])
    for t in range(n2):
        for j in range(a[0][t].shape[1]):
            if a[0][t].shape[1] > 1:
                yield f"P2 type {t} drops action {j}", (p, [[np.delete(m, j, 1) if s == t else m for s, m in enumerate(row)] for row in a])
    for t in range(n1):
        if n1 > 1:
            yield f"P1 loses type {t}", norm((np.delete(p, t, 0), [row for s, row in enumerate(a) if s != t]))
    for t in range(n2):
        if n2 > 1:
            yield f"P2 loses type {t}", norm((np.delete(p, t, 1), [[m for s, m in enumerate(row) if s != t] for row in a]))
    if n1 == 2 and a[0][0].shape[0] == a[1][0].shape[0]:
        q = p.sum(0, keepdims=True)
        yield "P1's types merged", (q, [[(p[0, t] * a[0][t] + p[1, t] * a[1][t]) / q[0, t] for t in range(n2)]])
    if n2 == 2 and a[0][0].shape[1] == a[0][1].shape[1]:
        q = p.sum(1, keepdims=True)
        yield "P2's types merged", (q, [[(p[t, 0] * a[t][0] + p[t, 1] * a[t][1]) / q[t, 0]] for t in range(n1)])


def replaced(g, s, t, i, j, v):
    a = [[m.copy() for m in row] for row in g[1]]
    a[s][t][i, j] = v
    return g[0], a


def payoffs(g):
    r = [[np.round(m, 1) for m in row] for row in g[1]]
    if any((x != y).any() for u, w in zip(r, g[1]) for x, y in zip(u, w)):
        yield "all payoffs to one digit", (g[0], r)
    every = np.unique(values(g))
    for v in every:
        if round(v, 1) != v:
            yield f"every {v:.4f} to one digit", (g[0], [[np.where(m == v, round(float(v), 1), m) for m in row] for row in g[1]])
    for s, row in enumerate(g[1]):
        for t, m in enumerate(row):
            for (i, j), v in np.ndenumerate(m):
                if round(v, 1) != v:
                    yield f"payoff {s}{t}{i}{j} {v:.4f} to one digit", replaced(g, s, t, i, j, round(float(v), 1))
                others = every[every != v]
                if len(others):
                    w = others[np.argmin(np.abs(others - v))]
                    yield f"payoff {s}{t}{i}{j} {v:.4f} to the nearest, {w:.4f}", replaced(g, s, t, i, j, w)


def score(g, copies, tag, rules=PAIR, most=50_000):
    """How many copies each rule solves, and the times"""
    p, a = g
    size = np.ptp(values(g))
    if size == 0:
        return {r: (0, []) for r in rules}
    tree = f"shrink/{tag}.tree"
    C.save(C.HOME / tree, tag, p, [[m / size for m in row] for row in a])
    raw = HOME / f"{tag}.csv"
    raw.unlink(missing_ok=True)
    t = C.times(C.solve([(tree, k) for k in copies], rules, most, raw)).unstack()
    raw.unlink()
    return {r: (int(np.isfinite(t[r]).sum()), sorted(float(v) if np.isfinite(v) else None for v in t[r])) if np.isfinite(t[r]).all()
            else (int(np.isfinite(t[r]).sum()), sorted(float(v) for v in t[r] if np.isfinite(v))) for r in rules}


def measure(g):
    v = values(g)
    return slots(g), len(np.unique(v)) + int((np.round(v, 1) != v).sum())


def key(g):
    return g[0].tobytes() + b"".join(str(m.shape).encode() + m.tobytes() for row in g[1] for m in row)


def dump(g):
    return {"prior": g[0].tolist(), "pay": [[m.tolist() for m in row] for row in g[1]], "nodes": nodes(g), "slots": slots(g), "distinct": len(np.unique(values(g)))}


def load(d):
    return np.array(d["prior"]), [[np.array(m) for m in row] for row in d["pay"]]


def run(order):
    HOME.mkdir(exist_ok=True)
    rng, begin = np.random.default_rng(order), time.time()
    g, tag, bad, log, tried = start(), f"o{order}", set(), [], 0
    while True:
        kept = False
        for cuts in (structural, payoffs):
            options = list(cuts(g))
            for n in rng.permutation(len(options)):
                what, h = options[n]
                if key(h) in bad or measure(h) >= measure(g):
                    continue
                tried += 1
                s = score(h, SCREEN, tag)
                if s["UCF"][0] <= 4 and s["fitskip"][0] >= 9:
                    c = score(h, CONFIRM, tag)
                    if c["UCF"][0] <= 15 and c["fitskip"][0] >= 35:
                        g, kept = h, True
                        log.append({"cut": what, "screen": [s[r][0] for r in PAIR], "confirm": [c[r][0] for r in PAIR], **dump(g)})
                        print(f"{time.time() - begin:5.0f} s  {tried:4d} tried  {what:45s} UCF {c['UCF'][0]:2d} fitskip {c['fitskip'][0]:2d} of 41   nodes {nodes(g)} slots {slots(g)} values {log[-1]['distinct']}", flush=True)
                        (HOME / f"{order}.json").write_text(json.dumps(log, indent=1))
                        break
                bad.add(key(h))
            if kept:
                break
        if not kept:
            break
    print(f"order {order} ended after {tried} cuts tried, {len(log)} kept, {time.time() - begin:.0f} s", flush=True)
    log.append({"cut": "end", "tried": tried, "seconds": time.time() - begin, **dump(g)})
    (HOME / f"{order}.json").write_text(json.dumps(log, indent=1))


def report():
    out = {}
    for f in sorted(HOME.glob("[0-9]*.json")):
        log = json.loads(f.read_text())
        g = load(log[-1])
        s = score(g, REPORT, f"report{f.stem}", list(C.RULES))
        out[f.stem] = {**dump(g), "cuts": [e["cut"] for e in log], "solved of 41": {r: v[0] for r, v in s.items()}, "times": {r: v[1] for r, v in s.items()}}
        print(f.stem, {k: v for k, v in out[f.stem].items() if k not in ("times", "cuts")})
    (C.ROOT / "results" / "t32-shrink.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else report()
