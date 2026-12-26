"""Topic 70: a second count of the numbers the lines hang on                                               (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t70_recount.py          compares with results/t70-verdicts.json

Shares no reader and no arithmetic with t70_core.py, t70_runs.py and t70_count.py: it takes the raw files under HOME/runs and HOME/time and the list of games apart with string operations, works out nodes,
ns a node and every target again, walks each run for the reading that belongs to it, and multiplies errors instead of adding logarithms. Bands are redrawn with another generator.
"""
import fractions
import json
import math
import os
import random
import sys

sys.dont_write_bytecode = True
HOME, RESULTS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t70", "C:/Users/Sam/repos/rust_mc_cfr-lab/results"
F = fractions.Fraction


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [x.rstrip("\n") for x in f if x.strip() and not x.startswith("#")]


def runs(path, seeds):
    """{seed: [(steps, nodes visited, error)] in the order of the file}"""
    head, *body = lines(path)
    at = {n: k for k, n in enumerate(head.split(","))}
    out = {}
    for x in body:
        f = x.split(",")
        out.setdefault(f[at["seed"]], []).append((int(f[at["steps"]]), int(f[at["touches"]]), float(f[at["nash_conv"]])))
    assert len(out) == seeds, path
    return out


def middle(tree, way, short=False):
    """Median ns a node of the long runs at each T, or of the short ones, as an exact fraction of what the files say"""
    f = f"{HOME}/time/{tree}_{way}_l0.json"
    if os.path.exists(f) and not short:
        v = json.load(open(f))
        if any(r[0][2] < 0.01 for r in v):                                  # the clock's last digit is 0.1 ms: too coarse for small trees
            return middle(tree, way, True)
        out = {}
        for k, t in enumerate((3, 10, 30)):
            x = sorted(F(str(r[k][2])) / r[k][0] for r in v)
            out[t] = (x[(len(x) - 1) // 2] + x[len(x) // 2]) / 2
        return out
    for r in "ba":
        f = [f"{HOME}/time/{tree}_{way}_{r}{p}.json" for p in "01"]
        if all(map(os.path.exists, f)):
            v = sorted(F(str(s)) / t for x in f for t, _, s in json.load(open(x)))
            k = len(v)
            return dict.fromkeys((3, 10, 30), (v[(k - 1) // 2] + v[k // 2]) / 2)
    raise SystemExit(f"no times for {tree} {way}")


def product(xs):
    m, e = 1.0, 0
    for x in xs:
        m, k = math.frexp(m * x)
        e += k
    return m, e


def root(xs):
    """Geometric mean by one long product"""
    xs = list(xs)
    m, e = product(xs)
    return 2 ** ((e + math.log2(m)) / len(xs))


def error(part, name, way, nodes, span, kind, size, one, own):
    """The geometric mean over the seeds at one mark, or None if a sampled reading has under 10 holds a player"""
    full = way not in ("one", "every", "control")
    share = F(size) if kind == "w" else F(size) * one[max(size, 3)] / own[max(size, 3)]
    got = []
    for rows in runs(f"{HOME}/runs/{part}/{name}_{way}.csv", 1 if full else 4).values():
        best = None
        if full:                                                            # the last whole iteration (two passes) that fits
            its = int(share / 2 + F(1, 10 ** 9))
            for steps, seen, e in rows:
                if steps == its:
                    best = e
            if not its:
                return None
            assert best is not None and its * 2 <= share + F(1, 10 ** 8)
            error.its = its
        else:
            need = math.ceil(float(share * nodes)) if kind == "T" else size * nodes
            hold = 10 if way != "control" else json.load(open(f"{HOME}/runs/{part}/{name}_{way}.json"))["batch"][1]
            for steps, seen, e in rows:
                if seen >= need - (kind == "T"):                            # a float and an exact target can differ by a node
                    if steps < 20 * hold:
                        return None
                    best = e
                    assert seen - need < 2 * seen / steps * 8
                    break
        got.append(max(best, 1e-12 * span))
    return root(got)


def games():
    head, *body = lines(f"{RESULTS}/t70-games.csv")
    at = {n: k for k, n in enumerate(head.split(","))}
    for x in body:
        f = x.split(",")
        if f[at["dropped"]] == "":
            name = "".join(c if c.isalnum() or c in ".=" else "-" for c in f[at["game"]])
            while "--" in name:
                name = name.replace("--", "-")
            yield f[at["part"]], name, name, int(f[at["nodes"]]), float(f[at["range"]]), f[at["family"]], name
    for n in (8, 9):
        for d in range(391, 411):
            yield "A", f"chain-{d}-{n}", f"chain-{n}", 8 * 4 ** n - 3, 2.0, "chains", str(d)


def main():
    rule = {k: v["rule"] for k, v in json.load(open(f"{RESULTS}/t70-rule.json")).items()}
    P = {}                                                                  # what -> {unit: [ratio a game]}
    left = {}
    for part, name, tree, nodes, span, family, unit in games():
        full = rule[family]
        ns = {w: middle(tree, w) for w in ("one", "every", full)}
        e = lambda way, kind, size: error(part, name, way, nodes, span, kind, size, ns["one"], ns[way])       # noqa: E731
        eq = [(e("every", "w", w), e("one", "w", w)) for w in (3, 10, 30)]
        ok = [a / b for a, b in eq if a is not None and b is not None]
        what = "P2" if part == "A" else f"P1 {part}"
        left[what] = left.get(what, 0) + 3 - len(ok)
        if ok:
            P.setdefault(what, {}).setdefault(unit, []).append(root(ok))
        for short in (False, True)[: 1 + (part != "B")]:
            ms = {w: middle(tree, w, short) for w in ("one", "every", full)}
            at = lambda way, t: error(part, name, way, nodes, span, "T", t, ms["one"], ms[way])       # noqa: E731
            for w in ("one", "every"):
                v = [at(w, t) / at(full, t) for t in (3, 10, 30)]
                P.setdefault((f"P3 {w}" if part == "A" else f"P3 on {part}, {w}") + ", short timing" * short, {}).setdefault(unit, []).append(root(v))
        if part == "B":
            a, b, c, d = e("every", "w", 100), e("one", "w", 100), e("every", "w", 30), e("one", "w", 30)
            if None not in (a, b, c, d):
                P.setdefault("rise", {}).setdefault(unit, []).append(a / b / (c / d))
    theirs, worst = json.load(open(f"{RESULTS}/t70-verdicts.json")), 0.0
    rng = random.Random("t70 recount")
    for what, by in P.items():
        flat = [x for v in by.values() for x in v]
        x = root(flat)
        units, reps = list(by.values()), []
        for _ in range(4000):
            z = [y for _ in units for y in units[int(rng.random() * len(units))]]
            reps.append(root(z))
        reps.sort()
        own = theirs["numbers"].get(what) if what != "rise" else math.exp(theirs["rise"])
        if own is None:
            print(f"  {what:16} {x:.4f}, {len(flat)} games (not in the first count)")
            continue
        worst = max(worst, abs(x / own - 1))
        assert left.get(what, 0) == theirs["left_out"].get(what, 0) and len(flat) == (theirs["games"].get(what) or theirs["rise_games"])
        print(f"  {what:16} {x:.4f} ({reps[200]:.3f} to {reps[3800]:.3f}), {len(flat)} games, {sum(y < 1 for y in flat)} under 1, {left.get(what, 0)} marks left out; first count {own:.4f}"
              + (f" ({theirs['bands'][what][0]:.3f} to {theirs['bands'][what][1]:.3f})" if what in theirs["bands"] else ""))
    # the table by the number of full passes that fit
    cells = {}
    more = [("A", f"chain-{d}-{n}", f"chain-{n}", 8 * 4 ** n - 3, 2.0, "chains", str(d)) for n in (2, 4, 6) for d in range(391, 411)]
    for part, name, tree, nodes, span, family, unit in [*games(), *more]:
        full = rule[family]
        ns = {w: middle(tree, w) for w in ("one", "every", full)}
        for t in (1, 3, 10, 30):
            b = error(part, name, full, nodes, span, "T", t, ns["one"], ns[full])
            if b is None:
                continue
            k = "under 5" if error.its < 5 else "5 to 14" if error.its < 15 else "15 to 49" if error.its < 50 else "50 and more"
            for w in ("one", "every", "control")[: 2 + (part == "B")]:
                a = error(part, name, w, nodes, span, "T", t, ns["one"], ns["one" if w == "one" else "every"])
                if a is not None:
                    cells.setdefault((f"chains, {tree[6:]} stages" if part == "A" else part, w, k), []).append(a / b)
    first = {(s, w, k): v for s, x in theirs["by_passes"].items() for w, y in x.items() for k, v in y.items()}
    assert set(first) == set(cells), set(first) ^ set(cells)
    for c, v in cells.items():
        assert [len(v), sum(y < 1 for y in v)] == first[c][1:], (c, len(v), first[c])
        worst = max(worst, abs(root(v) / first[c][0] - 1))
    print(f"  table by full passes: {len(cells)} fields, {sum(map(len, cells.values()))} readings, compared one by one")
    print(f"largest difference of a number: {worst:.1e}", "- the same" if worst < 1e-6 else "- NOT THE SAME")
    sys.exit(worst >= 1e-6)


if __name__ == "__main__":
    import t70_core as C                                                    # only for the processor, the lock and the clock
    C.begin("recount")
    with C.lock(40):
        main()
