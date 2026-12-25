"""Topic 63, amendment 4: eight controls out of E4's stored games, chosen before any run -> results/t63-controls.csv

For each of the eight in the plan's order: a game of the same family (the name up to the first colon) whose stored ratio (dcfr:2:0.5:1, os:0.6/predict over es/predict, mean
ln error of 5 seeds at the last reading, 10^8 nodes) is under 2, the nearest in ln nodes; ties by name; none twice.
"""

import gzip
import csv
import math

import t63_lib as T

OLD = {"es/predict": 1, "os:0.6/predict": 0}

if __name__ == "__main__":
    logs = {}
    with gzip.open(T.RESULTS / "e4-sampled.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["rule"] == T.RULE and r["estimator"] in OLD and int(r["touches"]) >= 10**8:
                logs.setdefault(r["game"], ([], []))[OLD[r["estimator"]]].append(math.log(float(r["nash_conv"])))
    corpus = {r["game"]: r for r in csv.DictReader(open(T.RESULTS / "e4-corpus.csv", newline=""))}
    assert set(logs) == set(corpus) and all(len(a) == len(b) == 5 for a, b in logs.values()) and not set(corpus) & T.HELD_BACK
    old = {g: math.exp((sum(a) - sum(b)) / 5) for g, (a, b) in logs.items()}
    nodes = {g: int(r["nodes"]) for g, r in corpus.items()}
    family = lambda g: g.split(":")[0]  # noqa: E731
    rows, taken = [], set()
    for g in T.EIGHT:
        fit = sorted((abs(math.log(nodes[c] / nodes[g])), c) for c in corpus if family(c) == family(g) and old[c] < 2 and c not in T.EIGHT and c not in taken)
        if not fit:
            print("no control left for", g)
            continue
        c = fit[0][1]
        taken.add(c)
        rows.append(dict(game=g, nodes=nodes[g], old_ratio=f"{old[g]:.4g}", control=c, control_nodes=nodes[c], control_old_ratio=f"{old[c]:.4g}", next_best=fit[1][1] if len(fit) > 1 else ""))
        print(rows[-1])
    with open(T.RESULTS / "t63-controls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
