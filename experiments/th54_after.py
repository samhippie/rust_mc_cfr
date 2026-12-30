"""Topic T54, looks taken AFTER the one reading by the lines: nothing here can change an answer. -> results/th54-after.md
    python th54_after.py again    pull, c23 and half once more on all 400 test games, with another noise of the same size -> HOME/again-test-0.jsonl
    python th54_after.py          reads; also writes results/th54-passes-test.csv, the passes of every game and arm, for a recount"""
import csv
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

import th54_games as X
import th54_read as D
import th54_run as R

AGAIN = X.HOME / "again-test-0.jsonl"
if sys.argv[1:] == ["again"]:
    done = R.seen(AGAIN)
    for i, r in enumerate(R.names("test")):
        if r["name"] not in done:
            g, at = X.game(r["name"], 1_047_000 + i), R.looks(R.MOST)
            got = R.ours(g, {k: R.OURS[k] for k in ("pull", "c23", "half")}, R.MOST, at)
            R.add(AGAIN, dict(game=r["name"], family=r["family"], nodes=len(g.nodes), at=at,
                              arms={k: dict(last=R.short(v["last"]), average=R.short(v["average"])) for k, v in got.items()}))
    sys.exit()

load = lambda what: [json.loads(x) for f in sorted(X.HOME.glob(f"{what}-test-*.jsonl")) for x in open(f, encoding="utf-8")]
rows = load("runs")
P = {a: D.passes(rows, a).astype(int) for a in ("pull", "c23", "half", "restart")}
with open(X.RESULTS / "th54-passes-test.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["game", "family", "nodes", "arm", "to_1e-3", "to_1e-4", "to_1e-6", "to_1e-8"])
    for i, r in enumerate(rows):
        for a in P:
            w.writerow([r["game"], r["family"], r["nodes"], a, *P[a][i]])
        if "uc" in r["arms"]:
            w.writerow([r["game"], r["family"], r["nodes"], "uc", *D.passes([r], "uc")[0].astype(int)])
D.tell("SEEN AFTERWARDS\n\n1. Another noise of 1e-10 on all payoffs, all 400 games")
b = {r["game"]: r for r in load("again")}
second = [b[r["game"]] for r in rows]
D.main_line(second, "pull", "pull, second run")
D.main_line(second, "c23", "c = 23, second run")
Q = {a: D.passes(second, a) for a in ("pull", "c23", "half")}
side = lambda A, a: np.where(A["half"][:, 2] > 2 * A[a][:, 2], 1, np.where(2 * A["half"][:, 2] < A[a][:, 2], -1, 0))
x, y = side(P, "pull"), side(Q, "pull")
D.tell("  first run (rows: pull quicker, neither, slower) against second (same order):", [[int(((x == i) & (y == j)).sum()) for j in (1, 0, -1)] for i in (1, 0, -1)])
for a in Q:
    v = Q[a][:, 2] / P[a][:, 2]
    D.tell(f"  {a}: second over first run to 1e-6, over 2 times apart in {int(((v > 2) | (v < .5)).sum())} of 400")
D.tell("\n2. By nodes, thirds of the 400: apart, pull quicker; median half / pull at 1e-6")
n = np.array([r["nodes"] for r in rows])
cut = [*np.quantile(n, [0, 1 / 3, 2 / 3]), n.max() + 1]
for lo, hi in zip(cut[:-1], cut[1:]):
    k = (n >= lo) & (n < hi)
    q, s = D.apart(P["half"][k, 2], P["pull"][k, 2])
    D.tell(f"  {int(np.ceil(lo))} to {int(np.ceil(hi)) - 1} ({k.sum()}): {q + s}, {q};", D.b(D.middle(P["half"][k, 2] / P["pull"][k, 2])))
D.tell("\n3. How slow the game is (the quicker one's passes to 1e-6): games, pull over 2 times quicker / slower")
quick = np.minimum(P["pull"][:, 2], P["half"][:, 2])
for lo, hi in ((0, 100), (100, 500), (500, 2000), (2000, 10002)):
    k = (quick >= lo) & (quick < hi)
    D.tell(f"  {lo} to {hi}: {k.sum()}, {'/'.join(map(str, D.apart(P['half'][k, 2], P['pull'][k, 2])))}")
D.tell("\n4. The games in which the pull was over 2 times slower: pull, c23, half, restart")
for i in np.flatnonzero(x < 0):
    D.tell(f"  {rows[i]['game']} ({rows[i]['nodes']}):", *(int(P[a][i, 2]) for a in P), "| second run", int(Q["pull"][i, 2]), int(Q["c23"][i, 2]), int(Q["half"][i, 2]))
both = [r for r in rows if "uc" in r["arms"]]
u, c = D.passes(both, "uc")[:, 2], D.passes(both, "c23")[:, 2]
k = np.maximum(u, c) >= 500
D.tell(f"\n5. UC over c = 23 where either needs 500 passes ({k.sum()}):", D.b(D.middle(u[k] / c[k])))
D.tell("\n6. c = 23 against the restarts:", D.ratios(rows, "restart", "c23"))
D.tell("   half prediction over c = 23:", D.ratios(rows, "half", "c23"))
(X.RESULTS / "th54-after.md").write_text("\n".join(D.say) + "\n", encoding="utf-8", newline="\n")
