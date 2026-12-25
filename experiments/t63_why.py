"""Topic 63, after A2 came out against: what the built game may lack. A LOOK AFTER THE FACT, no line; only trees, solutions and runs that were already there

    python experiments/t63_why.py       -> results/t63-why.csv

1. First decisions of the two plain duels: is the solution's move also the best one while everybody still plays uniformly (as a run starts), and by how much? In the built
   settled game it is, by the same lead: the stages only add up.
2. The infosets the solution reaches, by stage: the last visit at which the solution's move wasn't played for sure, in nodes (geometric mean over infosets and seeds, from
   HOME/places-runs at 1e8 nodes).
"""

import csv

import t63_lib as T
from t63_check import Tree, equilibria, floats
from t63_places import PLAIN, SOLUTIONS, slug


def worths(t, s):
    """infoset -> each move's worth to its player if everybody goes on by s, over the range"""
    n = len(t.nodes)
    value, reach = [0.0] * n, [[1.0, 1.0] for _ in range(n)]
    p_of = lambda i, k: t.chance[t.nodes[i][1] + k] if t.nodes[i][0] == 1 else s[t.start[t.nodes[i][3]] + k]  # noqa: E731
    for i, (kind, first, edges, infoset, payoff) in enumerate(t.nodes):
        for k in range(edges):
            reach[t.children[first + k]] = [r * (1.0 if kind == 2 + q else p_of(i, k)) for q, r in enumerate(reach[i])]
    for i in range(n - 1, -1, -1):
        kind, first, edges, infoset, payoff = t.nodes[i]
        value[i] = payoff if kind == 0 else sum(p_of(i, k) * value[t.children[first + k]] for k in range(edges))
    pay = [x[4] for x in t.nodes if x[0] == 0]
    out = {}
    for infoset, nodes in t.members.items():
        p, total = t.nodes[nodes[0]][0] - 2, None
        total = sum(reach[h][p] for h in nodes)
        if total > 0:
            out[infoset] = [(1 - 2 * p) * sum(reach[h][p] * value[t.children[t.nodes[h][1] + k]] for h in nodes) / total / (max(pay) - min(pay)) for k in range(t.count[infoset])]
    return out


def main():
    first = {(r["game"], int(r["infoset"])) for r in csv.DictReader(open(T.RESULTS / "t63-lead.csv"))}
    rows = []
    for g in PLAIN:
        t = Tree(equilibria.load(T.HOME / f"check-{slug(g)}.tree"))
        s = floats(SOLUTIONS / f"{slug(g)}.f64")
        u = [0.0] * len(s)
        for i, c in t.count.items() if isinstance(t.count, dict) else enumerate(t.count):
            u[t.start[i]:t.start[i] + c] = [1 / c] * c
        end, begin = worths(t, s), worths(t, u)
        places = {(way, x, int(r["infoset"])): r for way in ("one", "every") for x in T.SEEDS for r in csv.DictReader(open(T.HOME / "places-runs" / f"{slug(g)}-{way}-{x}.places.csv")) if r["budget"] == "100000000"}
        for i in sorted(k for h, k in first if h == g):
            best = max(range(len(end[i])), key=lambda k: end[i][k])
            lead = lambda q: q[best] - max(x for k, x in enumerate(q) if k != best)  # noqa: E731
            when = {way: T.geo(max(1.0, float(places[way, x, i]["last_wrong"])) * per for x in T.SEEDS) for way, per in (("one", 11), ("every", 106))}
            rows.append(dict(game=g, infoset=i, lead_solution=lead(end[i]), lead_uniform=lead(begin[i]), last_wrong_one=when["one"], last_wrong_every=when["every"]))
            print(f"{g} infoset {i:5}: lead under the solution {lead(end[i]):8.4f}, under uniform play {lead(begin[i]):8.4f}   last wrong play at {when['one']:.2g} / {when['every']:.2g} nodes, {when['one'] / when['every']:.1f} times")
        for stage in ("0", "1", "2"):
            mine = sorted({k[2] for k, r in places.items() if r["stage"] == stage and float(r["own"]) > 0 and float(r["others"]) > 0})
            both = [i for i in mine if i in end and max(begin[i]) > min(begin[i])]
            turned = sum(max(range(len(end[i])), key=lambda k: end[i][k]) != max(range(len(begin[i])), key=lambda k: begin[i][k]) for i in both)
            when = {way: T.geo(max(1.0, float(places[way, x, i]["last_wrong"])) * per for x in T.SEEDS for i in mine if (way, x, i) in places) for way, per in (("one", 11), ("every", 106))}
            print(f"  stage {int(stage) + 1}: {len(mine)} infosets the solution reaches; another move is best under uniform play at {turned} of {len(both)}; last wrong play at {when['one']:.2g} / {when['every']:.2g} nodes, {when['one'] / when['every']:.1f} times")
    with open(T.RESULTS / "t63-why.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    T.settle()
    with T.lock():
        main()
