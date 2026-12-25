"""Topic 56, step 2, counted a second time: from the kept policies of small and large games. Imports t56_recount.py (its NashConv and its ways to draw games) and nothing else of the lab

    python experiments/t56_small_recount.py few        nodes a game passes, by 20,000 played games of uniform play, against results/t56-small-kinds.csv; few and early from its own arithmetic
    python experiments/t56_small_recount.py            results/t56-small-recount.csv: every number beside the one in results/t56-small-verdicts.json; both verdicts

BANDS. All 1,225 ways to draw the small games times all 1,225 to draw the large ones, each with its probability.
"""

import csv
import ctypes
import json
import math
import os
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

import t56_recount as C

HOME, RESULTS = C.HOME, C.RESULTS
UNIFORM = {r: d[3] for r, d in C.DESIGN.items()}


def stem_of(game):
    return "".join(c if c.isdigit() or c.islower() or c == "." else "_" for c in game)


def rows(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- the errors


def errors_of(games, folder, tag, wanted):
    """{reading: {game: {recipe: (seed 1, seed 2)}}}, and the largest relative difference from the trainer's readings"""
    out, worst = {w: {} for w in wanted}, 0.0
    for g in games:
        s = C.Scorer(HOME / "games" / f"{stem_of(g)}.json")
        assert s.name == g
        for r in C.DESIGN:
            f = HOME / folder / f"{stem_of(g).replace('.', 'p')}{tag}-r{r}"
            m, d = C.kept(f)
            pull, passes, rate, share = (v[h] for v, h in zip(((0.1, 0.4), (1, 4), (0.001, 0.003), (0, 0.05)), C.DESIGN[r]))
            text = f"pull:{pull},passes:{passes},rate:{rate},share:{share}"
            assert m["game"] == g and m["settings"] == text + (f",games:{games[g][tag]}" if tag else "") and m["rounds"] == 800, m["settings"]
            read = {(x["what"], int(x["seed"]), int(x["t"])): float(x["value"]) for x in csv.DictReader(open(f"{f}.csv"))}
            for w, (who, at) in wanted.items():
                t = games[g]["early"] if at == "early" else at
                e = tuple(s.error(d[who, k, t]) for k in (1, 2))
                worst = max(worst, *(abs(x / read[who, k, t] - 1) for x, k in zip(e, (1, 2))))
                out[w].setdefault(g, {})[r] = e
    return out, worst


# ---------------------------------------------------------------- the counting


class Against:
    """Large games, predicted from small ones"""

    def __init__(self, small, large, family_small, family_large):
        self.small, self.large = C.Counted(small, family_small), C.Counted(large, family_large)

    def use(self, g, same):
        return [p for p in self.large.clear[g] if not same or UNIFORM[p[0]] == UNIFORM[p[1]]]

    def one(self, g, bag, same):
        pairs = self.use(g, same)
        if not pairs:
            return None
        score = 0
        for p in pairs:
            guess = C.plus(math.fsum(n * self.small.gap[h][p] for h, n in bag.items()))
            score += 1 if guess == C.plus(self.large.gap[g][p]) else 0.5 if guess == 0 else 0
        return Fraction(score) / len(pairs)

    def share(self, same=False, family=None):
        """family: True, only small games of the large one's family; False: only of the other"""
        out = []
        for g in self.large.games:
            bag = {h: 1 for h in self.small.games if family is None or (self.small.family[h] == self.large.family[g]) == family}
            out.append(self.one(g, bag, same))
        return self.large.average(out)

    def forward(self, same=False):
        """[pairs of recipes, pairs in the large games, fitting ones] for wins of 1.25 to 1.5, 1.5 to 2, 2 to 3 and more; and how many pairs of recipes are below"""
        out, below = [[0, 0, 0] for _ in range(4)], 0
        for p in self.small.pairs:
            if same and UNIFORM[p[0]] != UNIFORM[p[1]]:
                continue
            product = math.prod(self.small.err[h][p[0]][s] / self.small.err[h][p[1]][s] for h in self.small.games for s in (0, 1))
            win = max(product, 1 / product) ** (1 / 16)
            place = sum(win >= edge for edge in (1.25, 1.5, 2, 3)) - 1
            if place < 0:
                below += 1
                continue
            out[place][0] += 1
            for g in self.large.games:
                r = math.prod(self.large.err[g][p[0]][s] / self.large.err[g][p[1]][s] for s in (0, 1))
                out[place][1] += 1
                out[place][2] += (r > 1) == (product > 1)
        return out, below

    def drawn(self, same=False):
        """Matrix: a way to draw the small games x a way to draw the large ones; and both sides' probabilities"""
        small, large = list(self.small.draws()), list(self.large.draws())
        x = np.array([[float("nan") if (y := self.one(g, bag, same)) is None else float(y) for g in self.large.games] for bag, _ in small])
        times = np.array([[bag.get(g, 0) for g in self.large.games] for bag, _ in large], float)
        there = ~np.isnan(x[0])
        return x[:, there] @ times[:, there].T / times[:, there].sum(1), np.array([float(w) for _, w in small]), np.array([float(w) for _, w in large])


def reached(x, a, b):
    """The points where 5% and 95% of the probability are reached"""
    w = np.outer(a, b).ravel()
    order = np.argsort(x.ravel(), kind="stable")
    so_far, v = np.cumsum(w[order]), x.ravel()[order]
    return [float(v[np.searchsorted(so_far, q * so_far[-1] - 1e-12)]) for q in (0.05, 0.95)]


def main():
    kinds = rows("t56-small-kinds.csv")
    small = {r["game"]: {"-many": 4000, "-few": int(float(r["few"])), "early": int(float(r["early"]))} for r in kinds if r["size"] == "small"}
    fs, fl = ({r["game"]: r["family"] for r in kinds if r["size"] == size} for size in ("small", "large"))
    assert list(fs) == [r["game"] for r in rows("t56-small-games.csv")] and list(fl) == [r["game"] for r in rows("t56-games.csv")]
    ends = {"decides": ("last", 800), "early": ("last", 200), "averaged": ("avg", 800)}
    large, a = errors_of(dict.fromkeys(fl, {}), "parts", "", ends)
    many, b = errors_of(small, "small", "-many", ends | {"at_equal_visits": ("last", "early")})
    few, c = errors_of(small, "small", "-few", ends)
    print(f"NashConv of {8 * 8 * 2 * (3 + 4 + 3)} kept policies against the trainer's: the largest relative differences are {a:.1e} (large), {b:.1e} (many), {c:.1e} (few)")
    said, out = json.loads((RESULTS / "t56-small-verdicts.json").read_text()), []
    for reading in ends:
        v, values, drawn = said[reading], {}, {}
        put = lambda what, here, there: out.append((reading, what, float(here), float(there)))      # noqa: E731
        for kind, e in (("many", many[reading]), ("few", few[reading])) + ((("early", many["at_equal_visits"]),) if reading == "decides" else ()):
            x = Against(e, large[reading], fs, fl)
            for same, key in ((False, "share"), (True, "same_share")):
                values[kind, same] = x.share(same)
                put(f"{kind}: {key}", values[kind, same], v[kind][key])
                m, w, u = drawn[kind, same] = x.drawn(same)
                for q, here, there in zip(("5%", "95%"), reached(m, w, u), v[kind]["same_share_band" if same else "band"]):
                    put(f"band, {kind}: {key}, {q}", here, there)
            for same, key in ((False, "all"), (True, "same")):
                classes, below = x.forward(same)
                there = v[kind]["forward"][key]
                put(f"{kind}, forward, {key}: below 1.25", below, there["below_all"])
                for mine, c in zip(classes, there["classes"]):
                    for n, k in zip(mine, ("recipe_pairs", "pairs", "fit")):
                        put(f"{kind}, forward, {key}, from {c['least']:g}: {k}", n, c[k])
            put(f"{kind}: own family", x.share(family=True), v[kind]["own_family"])
            put(f"{kind}: other family", x.share(family=False), v[kind]["other_family"])
            for k, name in enumerate(("pull", "passes", "rate", "share")):
                (_, s), (_, l) = x.small.switch(k), x.large.switch(k)
                e_large = [math.fsum((1 if C.DESIGN[r][k] else -1) * math.log(y) for r in C.DESIGN for y in x.large.err[g][r]) for g in fl]
                put(f"{kind}, {name}: effect in small games", s, v["switches"][kind][k]["small"]["effect"])
                put(f"{kind}, {name}: effect in large games", l, v["switches"][kind][k]["large"]["effect"])
                put(f"{kind}, {name}: fits", sum(C.plus(math.log(s)) == C.plus(y) for y in e_large), v["switches"][kind][k]["right"])
        gaps = {}
        for same, key in ((False, "all"), (True, "same")):
            gaps[same] = values["few", same] - values["many", same]
            put(f"few less many, {key}", gaps[same], v["difference"][key]["value"])
            m, w, u = drawn["few", same]
            band = reached(m - drawn["many", same][0], w, u)
            for q, here, there in zip(("5%", "95%"), band, v["difference"][key]["band"]):
                put(f"band, few less many, {key}, {q}", here, there)
        x, y, cents = values["many", False], values["few", False], lambda n: Fraction(n, 100)      # noqa: E731
        first = "few" if y >= cents(70) and y - x >= cents(15) else "before" if x >= cents(70) else "stop" if max(x, y) < cents(60) else "between"
        second = "few" if gaps[True] >= cents(15) and band[0] > 0 else "same" if -cents(5) <= gaps[True] <= cents(5) else "open"
        mine = [r for r in out if r[0] == reading]
        off = [max(abs(p - q) for _, what, p, q in mine if what.startswith("band") == is_band) for is_band in (False, True)]
        print(f"{reading}: many {float(x):.4f}, few {float(y):.4f}, same share {float(values['many', True]):.4f} and {float(values['few', True]):.4f}, difference {float(gaps[True]):+.4f} with the exact band {band[0]:+.3f} to {band[1]:+.3f}; "
              f"first line {first}, second {second}: {'the same verdicts' if (first, second) == (v['first'], v['second']) else 'OTHER VERDICTS'}; {len(mine)} numbers, off by at most {off[0]:.0e}, bands by {off[1]:.1e}")
    with open(RESULTS / "t56-small-recount.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("reading", "what", "recounted", "in_the_tables"))
        w.writerows(out)


# ---------------------------------------------------------------- games a round


def few():
    """Plays uniformly down the program's own printed tree"""
    kinds, passed, worst = rows("t56-small-kinds.csv"), {}, 0.0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import t25_curve                                                        # only to read the exported tree
    for r in kinds:
        nodes, children, chance, _ = t25_curve.t04.export(r["game"])
        assert len(nodes) == int(r["nodes"])
        rng, total, n = random.Random(1), 0, 20_000
        for _ in range(n):
            u, seen = 0, 1
            while nodes[u][0]:
                kind, first, edges = nodes[u][:3]
                e = rng.choices(range(edges), chance[first:first + edges])[0] if kind == 1 else rng.randrange(edges)
                u, seen = children[first + e], seen + 1
            total += seen
        passed[r["game"]] = total / n
        worst = max(worst, abs(passed[r["game"]] / float(r["passed"]) - 1))
    print(f"nodes a game passes, {n:,} played games each: off by at most {worst:.2%} in {len(kinds)} games")
    large = [4000 * float(r["passed"]) / int(r["nodes"]) for r in kinds if r["size"] == "large"]
    goal = math.prod(large) ** (1 / 8)
    for r in kinds:
        if r["size"] == "small":
            x = goal * int(r["nodes"]) / float(r["passed"])
            assert abs(float(r["few"]) - x) <= 8 and float(r["few"]) % 16 == 0 and float(r["few"]) >= 16 and abs(float(r["early"]) - x / 5) <= 0.5, r
    print(f"goal {goal:.3f}; all eight `few` are the nearest multiples of 16, all early rounds the nearest rounds")


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << int(os.environ.get("T56_CORES", "22").split(",")[0])))
    few() if sys.argv[1:] == ["few"] else main()
