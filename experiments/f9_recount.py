"""Follow-up F9: a second count of the numbers the lines hang on                                             (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f9_recount.py [used]       compares with results/f9-verdicts.json (used: with the rehearsal's)

Shares no code with f9_runs.py, t70_core.py, t70_runs.py and t70_count.py: from the raw files it takes ns a node, the marks and the readings again, with exact fractions, and multiplies errors instead of adding logarithms.
What it can't check: the errors the lab's program printed, and the settled check, whose numbers it takes from f9-games.csv.
"""
import csv
import json
import sys
from fractions import Fraction as F

USED = sys.argv[1:] == ["used"]
HOME, RESULTS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f9", "C:/Users/Sam/repos/rust_mc_cfr-lab/results"
SMALL, RAW, PRE = (f"{HOME}/used", f"{HOME}/used/runs", "used-") if USED else (RESULTS, f"{HOME}/runs", "")


def middle(xs):
    xs = sorted(xs)
    return (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2]) / 2


def price(tree, way):
    """Seconds a node at T3 and at T10, the median of the ten long runs"""
    runs = [r for part in "01" for r in json.load(open(f"{HOME}/time/{PRE}{tree}_{way}_l{part}.json"))]
    assert len(runs) == 10
    return [middle([F(str(r[k][2])) / r[k][0] for r in runs]) for k in (0, 1)]


def root(xs):
    """Geometric mean, by a product of numbers near one"""
    xs, p = list(xs), 1.0
    for x in xs:
        p *= x ** (1 / len(xs))
    return p


def table(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(x for x in f if x.strip() and not x.startswith("#")))


def error(group, g, way, share):
    """Geometric mean over seeds of the error when `share` nodes a node of the tree were affordable, and the passes; None if a seed has under ten holds a player"""
    runs, got, nodes = {}, [], int(g["nodes"])
    for r in table(f"{RAW}/{group}/{g['key']}_{way}.csv"):
        runs.setdefault(r["seed"], []).append(r)
    assert len(runs) == (1 if way == "half" else 4)
    its = None
    for rows in runs.values():
        if way == "half":                                                   # the last whole pass for each player that fits
            its = int(share / 2)
            e = [r["nash_conv"] for r in rows if int(r["steps"]) == its]
            assert len(e) == 1 and its * 2 * nodes == [int(r["touches"]) for r in rows if int(r["steps"]) == its][0]
            e = e[0]
        else:                                                               # the first traversal that reaches it; a target rounded from floats can lie a node off
            r = min((r for r in rows if int(r["touches"]) >= share * nodes - 1), key=lambda r: int(r["touches"]))
            assert int(r["touches"]) - share * nodes < 8 * int(r["touches"]) / int(r["steps"])
            if int(r["steps"]) < 200:                                       # ten holds of ten traversals for each of two players
                return None, None
            e = r["nash_conv"]
        got.append(max(float(e), 1e-12 * float(g["range"])))
    return root(got), its


def main():
    games = table(f"{SMALL}/f9-games.csv")
    for g in games:
        assert (g["dropped"] == "settled") == (g["cfr_last"] != "" and float(g["cfr_last"]) <= 1e-12)
    use = {k: [g for g in games if g["group"] == k and not g["dropped"]] for k in ("long", "short")}
    assert USED or [len(use["long"]), len(use["short"])] == [10, 4]
    if not USED:                                                            # the first ten draws from 411 on, none skipped
        draws = [int(g["key"].split("-")[1]) for g in games if g["group"] == "long"]
        assert draws == list(range(411, 411 + len(draws))) and len({g["tree"] for g in games}) == len(games)
    tree = lambda k, g: "hidden-8" if k == "long" else g["key"]             # noqa: E731
    full = {"long": price("hidden-8", "half"), "short": [root(float(price(g["key"], "half")[t]) for g in use["short"]) for t in (0, 1)]}
    ok = all(x < F(8, 10**9) for x in full["long"]) and all(x > F(11, 10**9) for g in use["short"] for x in price(g["key"], "half"))
    print("price of a full pass, ns a node, T3 and T10:", {k: [round(float(x) * 1e9, 3) for x in v] for k, v in full.items()}, "- condition", "met" if ok else "NOT MET")
    theirs, worst, mean = json.load(open(f"{SMALL}/f9-verdicts.json")), 0.0, {}
    for k, other in (("long", "short"), ("short", "long")):
        for name in ("every over half", "every over half at the other price", "one over half", "every over one"):
            by, left, passes = {}, 0, set()
            for g in use[k]:
                one, own = price(tree(k, g), "one"), {w: price(tree(k, g), w) for w in ("one", "every", "half")}
                r = []
                for t, size in enumerate((3, 10)):
                    a, b = ("one" if name.startswith("one") else "every"), ("one" if name.endswith("one") else "half")
                    x, _ = error(k, g, a, size * one[t] / own[a][t])
                    dear = F(full[other][t]) if "other" in name else own[b][t]
                    y, its = error(k, g, b, size * one[t] / dear)
                    passes.add((size, its))
                    if x is None or y is None:
                        left += 1
                    else:
                        r.append(x / y)
                if r:
                    by[g["key"]] = root(r)
            n, first = root(by.values()), theirs["numbers"][f"{k}: {name}"]
            mean[k, name] = n
            assert (len(by), sum(x < 1 for x in by.values()), left) == (first["games"], first["first_ahead"], first["marks_left_out"]), (k, name)
            worst = max([worst, abs(n / first["number"] - 1)] + [abs(x / first["by_game"][q]["both"] - 1) for q, x in by.items()])
            print(f"  {k:5} {name:36} {n:.4f} (first count {first['number']:.4f}), {len(by)} games, {sum(x < 1 for x in by.values())} under 1" + (f", passes that fit {sorted(passes)}" if name.startswith("every over half") else ""))
    a, b, c = mean["long", "every over half"], mean["short", "every over half"], mean["long", "every over half at the other price"]
    if a >= 1.25 and b <= 0.8:
        row = ("1", "The price." if c <= 0.8 else "Nodes a place, by price and by ease together.")
    elif a <= 0.8 and b >= 1.25:
        row = ("2", "Length.")
    elif a <= 0.8 and b <= 0.8:
        row = ("3", "Either is enough.")
    elif a >= 1.25 and b >= 1.25:
        row = ("4", "It takes both.")
    else:
        row = ("5", "Sizes only.")
    same = worst < 1e-9 and theirs["row"] == row[0] and theirs["says"].startswith(row[1]) and ok
    print(f"row {row[0]}: {row[1]} First count: row {theirs['row']}: {theirs['says']}\nlargest difference of a number: {worst:.1e}", "- the same" if same else "- NOT THE SAME")
    sys.exit(not same)


if __name__ == "__main__":
    import t70_core as C                                                    # only for the processor, the lock and the clock
    C.HOME, C.MOST = C.DATA / "f9", 0.2 * 3600
    C.begin("recount")
    with C.lock(10):
        main()
