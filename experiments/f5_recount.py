"""Follow-up F5: everything that is reported, counted a second time from the kept policies alone (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f5_recount.py make       for `f5_runs.py checks`: stored policies of topic 56's networks on two used duels, put together as if they were a part, and a made-up "right" policy
    python experiments/f5_recount.py compare    on these: this script's error, visits, worth of moves, rare places and dropped moves against f5_learn.py's scorer and against dropped_moves.py
    python experiments/f5_recount.py all        every number of results/f5-numbers.json again, compared with it
    python experiments/f5_recount.py look       the same for results/f5-look.json, what was seen after the verdict

Own reading of the game file, own lists of places, own means and bands. Nothing is imported from the trainer, the scorers or f5_tables.py; dropped_moves.py only in `compare`.
How it counts: for one player, sums over the ends give each last move its weight (chance x the opponent's plan) and its payoff; everything before that is a walk over the player's own places, written as a recursion:
the best answer takes the largest, the play as it is takes the mean. Bands: 200,000 redrawings with other draws, so they agree to about 0.01 and not to the last digit.
"""

import csv
import json
import math
import statistics
import sys

sys.dont_write_bytecode = True
import f5_core as F
from f5_core import C

import numpy as np

OLD = {3035: "duel_seed_3035", 1938: "duel_seed_1938"}


class Duel:
    def __init__(self, path):
        g = json.loads(open(path).read())
        self.k, self.owner, self.can = g["actions"], g["player"], g["legal"]
        self.places = range(len(self.owner))
        self.p, self.pay = np.array(g["chance"]), np.array(g["value"])
        self.unit = self.pay.max() - self.pay.min()                          # the payoff range
        self.next, self.first = {}, ([], [])                                # places that follow a move, and each player's places without an own move before
        for i, b in enumerate(g["before"]):
            if b < 0:
                self.first[self.owner[i]].append(i)
            else:
                self.next.setdefault(b, []).append(i)
        self.from_ = g["before"]
        ends = [[(o[seat][-1] if o[seat] else len(self.owner) * self.k) for o in g["own"]] for seat in (0, 1)]
        self.end = [np.array(e) for e in ends]

    def weight(self, play):
        """How likely a player's own moves are to take each (place, move), without chance and the opponent"""
        w = {}

        def down(i, x):
            for a in self.can[i]:
                s = i * self.k + a
                w[s] = x * play[i][a]
                for j in self.next.get(s, ()):
                    down(j, w[s])

        for seat in (0, 1):
            for i in self.first[seat]:
                down(i, 1.0)
        return w

    def sums(self, play, seat):
        """What ends right after each of a player's moves: chance x the opponent's plan, times the player's payoff and by itself; the last entry: ends without a move of this player"""
        size = len(self.owner) * self.k + 1
        w = np.zeros(size)
        for s, x in self.weight(play).items():
            w[s] = x
        w[-1] = 1.0
        r = self.p * w[self.end[1 - seat]]
        return np.bincount(self.end[seat], r * self.pay * (1 if seat == 0 else -1), size), np.bincount(self.end[seat], r, size)

    def error(self, play):
        total = 0.0
        for seat in (0, 1):
            money, _ = self.sums(play, seat)

            def best(i):
                return max(money[i * self.k + a] + sum(best(j) for j in self.next.get(i * self.k + a, ())) for a in self.can[i])

            total += money[-1] + sum(best(i) for i in self.first[seat])
        return float(total / self.unit)

    def look(self, play):
        """Visits a game of every place, and what each move is worth there (in payoffs with range 2; None where the opponent never lets it happen)"""
        mine, visits, worth = self.weight(play), [0.0] * len(self.owner), [{} for _ in self.owner]
        for seat in (0, 1):
            money, mass = self.sums(play, seat)
            both = {}

            def after(i, a):
                s = i * self.k + a
                if s not in both:
                    x, y = money[s], mass[s]
                    for j in self.next.get(s, ()):
                        for b in self.can[j]:
                            u, v = after(j, b)
                            x, y = x + play[j][b] * u, y + play[j][b] * v
                    both[s] = x, y
                return both[s]

            for i in self.places:
                if self.owner[i] == seat:
                    came = 1.0 if self.from_[i] < 0 else mine[self.from_[i]]
                    for a in self.can[i]:
                        x, y = after(i, a)
                        visits[i] += came * play[i][a] * y
                        worth[i][a] = x / y * 2 / self.unit if y > 1e-12 else None
        return visits, worth

    def gone(self, play):
        """(dropped moves, places with such a lead, places with 10 visits or more)"""
        visits, worth = self.look(play)
        dropped = lead = often = 0
        for i in self.places:
            if visits[i] * F.GAMES < 10:
                continue
            often += 1
            x = sorted(((v, a) for a, v in worth[i].items() if v is not None), reverse=True)
            if len(self.can[i]) > 1 and len(x) > 1 and x[0][0] - x[1][0] >= 0.1:
                lead += 1
                dropped += play[i][x[0][1]] < 0.001
        return dropped, lead, often


def policies(stem, who="net"):
    m = json.load(open(f"{stem}.json"))
    x = np.fromfile(f"{stem}.f64").reshape(len(m["index"]), m["infosets"], m["actions"])
    return {(s, t): p.tolist() for (w, s, t), p in zip(m["index"], x) if w == who}


def rare(game, d):
    """Under 1 visit a pass, median over passes 800, 900, 1,000 and both seeds"""
    v = [game.look(d[s, t])[0] for s in (1, 2) for t in (800, 900, 1000)]
    return [i for i in game.places if statistics.median(x[i] for x in v) * F.GAMES < 1]


def put(play, places, right):
    out = list(play)
    for i in places:
        out[i] = right[i]
    return out


# ---------------------------------------------------------------- the check before the runs


def make():
    folder = F.HOME / "checks"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for seed, name in OLD.items():
        game = Duel(F.DATA / f"t56/games/{name}.json")
        x = [p for r in ("r1", "r3") for (_, t), p in sorted(policies(F.DATA / f"t56/parts/{name}-{r}", "last").items()) if t >= 300]
        index = [["net", s, t] for s in (1, 2) for t in (800, 900, 1000)]
        np.array(x[:len(index)]).tofile(folder / f"{seed}.f64")
        (folder / f"{seed}.json").write_text(json.dumps(dict(game=name, infosets=len(game.owner), actions=game.k, index=index)))
        right = rng.random((len(game.owner), game.k)) * np.array([[a in c for a in range(game.k)] for c in game.can])
        (right / right.sum(1, keepdims=True)).tofile(folder / f"{seed}-right.f64")
        (folder / f"{seed}-right.json").write_text(json.dumps(dict(good=False)))


def compare():
    import dropped_moves as M
    for seed, name in OLD.items():
        path, folder, ok, off, found = F.DATA / f"t56/games/{name}.json", F.HOME / "checks", [], 0.0, []
        game, other = Duel(path), M.Game(path)
        d, right = policies(folder / str(seed)), np.fromfile(folder / f"{seed}-right.f64").reshape(len(game.owner), game.k).tolist()
        r = rare(game, d)
        rows = {(int(x["seed"]), int(x["t"])): x for x in csv.DictReader(open(folder / f"{seed}.csv"))}
        assert set(rows) == set(d) and len(d) == 6
        for k, play in d.items():
            x, q = rows[k], np.array(play)
            e, visits, worth = game.error(play), *game.look(play)
            v, w = other.visits(q, F.GAMES), other.worth(q)
            off = max(off, abs(e - other.error(q)), abs(e - float(x["as_is"])), abs(other.error(q) - float(x["as_is"])), abs(game.error(put(play, r, right)) - float(x["exact"])),
                      max(abs(a * F.GAMES - b) for a, b in zip(visits, v)) / F.GAMES, max(abs(worth[i][a] - w[i, a]) for i in game.places for a in game.can[i] if worth[i][a] is not None))
            gone, there, _, _, n = M.dropped(other, q, F.GAMES)
            mine = game.gone(play)
            ok += [int(x["rare"]) == len(r), int(x["rare_now"]) == sum(y * F.GAMES < 1 for y in visits), mine == (gone.sum(), there.sum(), (n >= 10).sum()), all((worth[i][a] is None) == bool(np.isnan(w[i, a])) for i in game.places for a in game.can[i])]
            found.append(mine)
        print(f"{'ok  ' if all(ok) and off < 1e-10 else 'FAIL'} {name}: {len(game.owner)} places, {len(r)} of them rare; 6 stored policies with errors {min(float(x['as_is']) for x in rows.values()):.3f} to {max(float(x['as_is']) for x in rows.values()):.3f}. "
              f"f5_learn's scorer, dropped_moves.Game and this script agree to {off:.0e} (error, the same with other play at the rare places, visits, worth of moves); dropped of places with a lead {', '.join(f'{a} of {b}' for a, b, _ in found)}, alike in both")


    # topic 61's arm a, where there are dropped moves to be found
    name, ok, found = "signal_seed_68386_ranks_5_cap_3_suits_1_rounds_2_independent_0", [], []
    game, other, d = Duel(F.DATA / f"t61/games/{name}.json"), M.Game(F.DATA / f"t61/games/{name}.json"), policies(F.DATA / "t61/parts/68386-a")
    for k in ((s, t) for s in (1, 2) for t in (100, 300, 1000)):
        gone, there, _, _, n = M.dropped(other, np.array(d[k]), F.GAMES)
        found.append(game.gone(d[k]))
        ok += [found[-1] == (gone.sum(), there.sum(), (n >= 10).sum()), abs(game.error(d[k]) - other.error(np.array(d[k]))) < 1e-12]
    print(f"{'ok  ' if all(ok) and sum(a for a, _, _ in found) > 20 else 'FAIL'} topic 61's 68386-a, passes 100, 300 and 1,000 of both seeds: dropped of places with a lead {', '.join(f'{a} of {b}' for a, b, _ in found)}, alike in this script and dropped_moves.py")


# ---------------------------------------------------------------- all numbers


def band(x, draws=200_000):
    x, r = np.array(x), np.random.default_rng(2025)
    m = np.sort(np.concatenate([x[r.integers(0, len(x), (draws // 10, len(x)))].sum(1) / len(x) for _ in range(10)]))
    return math.exp(m[int(0.05 * draws)]), math.exp(m[int(0.95 * draws)])


def gm(x):
    x = list(x)
    return math.exp(math.fsum(map(math.log, x)) / len(x))


def everything():
    want, seeds = json.loads((F.RESULTS / "f5-numbers.json").read_text()), [int(r["seed"]) for r in csv.DictReader(open(F.WALK)) if r["dropped"] == ""]
    traits = {int(r["seed"]): r for r in csv.DictReader(open(F.WALK)) if r["dropped"] == ""}
    e, x, r, m, good = {}, {}, {}, {}, {s: json.loads((F.EXACT / f"{s}.json").read_text()).get("file", 1) < 1e-4 for s in seeds}
    right_error = {}

    def count(s):
        game = Duel(F.json_of(s))
        right = np.fromfile(F.EXACT / f"{s}.f64").reshape(len(game.owner), game.k).tolist()
        right_error[s] = game.error(right)
        for a in F.ARMS:
            d = policies(F.PARTS / f"{s}-{a}")
            assert len(d) == 28
            r[a, s] = rare(game, d)
            for (seed, t), play in d.items():
                e[a, s, seed, t], m[a, s, seed, t] = game.error(play), game.gone(play)
                x[a, s, seed, t] = game.error(put(play, r[a, s], right)) if good[s] else None

    C.in_turns(seeds, count, 25)
    assert all((right_error[s] < 1e-4) == good[s] for s in seeds)
    n, known = {}, [s for s in seeds if good[s]]
    stage = {(a, s, k): sum(e[a, s, k, t] for t in (960, 980, 1000)) / 3 for a in F.ARMS for s in seeds for k in (1, 2)}
    clean = {(a, s, k): sum(x[a, s, k, t] for t in (960, 980, 1000)) / 3 for a in F.ARMS for s in known for k in (1, 2)}
    last = {(a, s, k): e[a, s, k, 1000] / x[a, s, k, 1000] for a in F.ARMS for s in known for k in (1, 2)}

    def three(name, values):                                                # one number a game
        n[name] = gm(values)
        n[f"{name} low"], n[f"{name} high"] = band([math.log(v) for v in values])

    apart = lambda f: math.sqrt(sum(math.log(f(s, 1) / f(s, 2)) ** 2 for s in seeds) / len(seeds))      # noqa: E731
    for a in F.ARMS:
        three(f"stage {a}", [gm(stage[a, s, k] for k in (1, 2)) for s in seeds])
        three(f"hole {a}", [gm(last[a, s, k] for k in (1, 2)) for s in known])
        n[f"runs with a hole {a}"], n[f"runs counted {a}"] = sum(last[a, s, k] >= 1.5 for s in known for k in (1, 2)), 2 * len(known)
        n[f"seeds apart {a}"] = apart(lambda s, k: stage[a, s, k])          # noqa: B023
        for s in seeds:
            n[f"rare places {a} {s}"] = len(r[a, s])
            for k in (1, 2):
                n[f"stage {a} {s} {k}"], n[f"dropped {a} {s} {k}"], n[f"lead {a} {s} {k}"] = stage[a, s, k], *m[a, s, k, 1000][:2]
                if good[s]:
                    n[f"hole {a} {s} {k}"] = last[a, s, k]
        for t in F.KEPT:
            runs = [(s, k) for s in seeds for k in (1, 2)]
            n[f"error {a} {t}"], n[f"hole {a} at {t}"] = gm(e[a, s, k, t] for s, k in runs), gm(e[a, s, k, t] / x[a, s, k, t] for s, k in runs if good[s])
            for j, w in enumerate(("dropped", "lead", "often")):
                n[f"{w} {a} {t}"] = sum(m[a, s, k, t][j] for s, k in runs) / 20
            n[f"runs with dropped {a} {t}"] = sum(m[a, s, k, t][0] > 0 for s, k in runs)
    kinds = {"hidden types": lambda g: g["types"] != "1", "no hidden types": lambda g: g["types"] == "1", "choices are shown": lambda g: g["see"].lower() == "true", "choices stay hidden": lambda g: g["see"].lower() == "false"}
    kinds |= {f"{v} stages": lambda g, v=v: g["stages"] == v for v in "123"} | {f"{v} moves": lambda g, v=v: g["actions"] == v for v in "23"}
    for one, other in (("b", "a"), ("tb", "ta"), ("a", "ta"), ("b", "tb")):
        name, q = f"{one}/{other}", {(s, k): stage[one, s, k] / stage[other, s, k] for s in seeds for k in (1, 2)}
        g = {s: math.sqrt(q[s, 1] * q[s, 2]) for s in seeds}
        three(name, list(g.values()))
        three(f"{name} exact at rare places", [gm(clean[one, s, k] / clean[other, s, k] for k in (1, 2)) for s in known])
        n[f"{name} lower in"], n[f"{name} seeds apart"] = sum(v < 1 for v in g.values()), apart(lambda s, k: q[s, k])      # noqa: B023
        for s in seeds:
            n[f"{name} {s}"], n[f"{name} without {s}"] = g[s], gm(v for z, v in g.items() if z != s)
            n |= {f"{name} {s} {k}": q[s, k] for k in (1, 2)}
        n |= {f"{name} seed {k}": gm(q[s, k] for s in seeds) for k in (1, 2)}
        for kind, has in kinds.items():
            if some := [g[s] for s in seeds if has(traits[s])]:
                n[f"{name} {kind}"] = gm(some)
    # the crossing from the trainer's readings, which at the kept passes are this script's errors
    level = {(a, s): {(int(z["seed"]), int(z["t"])): float(z["level"]) for z in csv.DictReader(open(F.PARTS / f"{s}-{a}.csv"))} for a in F.ARMS for s in seeds}
    off = max(abs(level[a, s][k, t] - v) for (a, s, k, t), v in e.items() if (k, t) in level[a, s])
    passes = sorted({t for _, t in level["a", seeds[0]]})
    lower = [math.fsum(math.log(level["b", s][k, t] / level["a", s][k, t]) for s in seeds for k in (1, 2)) < 0 for t in passes]
    n["b under a since pass"] = None if not lower[-1] else passes[len(passes) - next((i for i, z in enumerate(lower[::-1]) if not z), len(passes))]
    n["verdict"] = "support" if n["b/a"] <= 0.8 and n["b/a high"] < 1 else "against" if n["b/a"] >= 1 else "between"
    bands = [k for k in want if k.endswith((" low", " high"))]
    alike = lambda p, q: p == q if not isinstance(p, float) or not isinstance(q, (int, float)) else abs(p - q) <= 1e-9 * max(1, abs(q))      # noqa: E731
    bad = [k for k in want if k not in bands and (k not in n or not alike(n[k], want[k]))]
    wide = max(abs(math.log(n[k] / want[k])) for k in bands)
    extra = sorted(set(n) - set(want))
    print(f"{'ok  ' if not bad and not extra and wide < 0.03 and off < 1e-9 else 'FAIL'} {len(want) - len(bands)} numbers the same to 1e-9, but for {bad[:8]}; only here: {extra[:8]}; {len(bands)} ends of bands with other draws differ by at most {100 * wide:.1f}%; "
          f"the trainer's {len(e)} readings at kept passes are off by {off:.0e}")
    print(f"b over a {n['b/a']:.4f} ({n['b/a low']:.3f} to {n['b/a high']:.3f}), lower in {n['b/a lower in']} of 10: {n['verdict']}")
    return not bad and not extra and wide < 0.03 and off < 1e-9


def look():
    want, rows = json.loads((F.RESULTS / "f5-look.json").read_text()), [r for r in csv.DictReader(open(F.WALK)) if r["dropped"] == ""]
    seeds, e, n = [int(r["seed"]) for r in rows], {}, {}

    def count(s):
        game = Duel(F.json_of(s))
        for a in F.ARMS:
            for who in ("net", "avg"):
                e.update({(who, a, s, k, t): game.error(play) for (k, t), play in policies(F.PARTS / f"{s}-{a}", who).items() if who == "net" or t in (960, 980, 1000)})

    C.in_turns(seeds, count, 15)
    stage = {(w, a, s, k): sum(e[w, a, s, k, t] for t in (960, 980, 1000)) / 3 for w in ("net", "avg") for a in F.ARMS for s in seeds for k in (1, 2)}

    def three(name, f):
        x = [gm(f(s, k) for k in (1, 2)) for s in seeds]
        n[name] = gm(x)
        n[f"{name} low"], n[f"{name} high"] = band([math.log(v) for v in x])
        return x

    for t in F.KEPT:
        n[f"b/a lower in at {t}"] = sum(v < 1 for v in three(f"b/a at {t}", lambda s, k: e["net", "b", s, k, t] / e["net", "a", s, k, t]))      # noqa: B023
        three(f"tb/ta at {t}", lambda s, k: e["net", "tb", s, k, t] / e["net", "ta", s, k, t])      # noqa: B023
    for a in F.ARMS:
        three(f"averaged {a}", lambda s, k: stage["avg", a, s, k])          # noqa: B023
        three(f"averaged over last {a}", lambda s, k: stage["avg", a, s, k] / stage["net", a, s, k])      # noqa: B023
    three("averaged b/a", lambda s, k: stage["avg", "b", s, k] / stage["avg", "a", s, k])
    q = lambda one, other, s, k: stage["net", one, s, k] / stage["net", other, s, k]      # noqa: E731
    both = lambda one, other, s: math.sqrt(q(one, other, s, 1) * q(one, other, s, 2))      # noqa: E731

    def ranks(x, y):
        """Spearman's, ties at their mean rank"""
        r = [[sum(w < v for w in z) + (sum(w == v for w in z) + 1) / 2 for v in z] for z in (x, y)]
        a, b = ([v - sum(z) / len(z) for v in z] for z in r)
        return sum(i * j for i, j in zip(a, b)) / math.sqrt(sum(i * i for i in a) * sum(j * j for j in b))

    for k in (1, 2):
        n[f"rank correlation, b/a of seed {k} with a/ta of seed {3 - k}"] = ranks([q("b", "a", s, k) for s in seeds], [q("a", "ta", s, 3 - k) for s in seeds])
    far = sorted(s for s in seeds if both("a", "ta", s) >= 2)
    n["games with a/ta of 2 or more"], n["b/a in these games"], n["b/a in the others"] = far, gm(both("b", "a", s) for s in far), gm(both("b", "a", s) for s in seeds if s not in far)
    for c in ("cfr_last", "spread", "edge", "nodes", "infosets"):
        n[f"rank correlation, b/a with {c}"] = ranks([both("b", "a", s) for s in seeds], [float(r[c]) for r in rows])
    bands = [k for k in want if k.endswith((" low", " high"))]
    bad = [k for k in want if k not in bands and (n[k] != want[k] if not isinstance(want[k], float) else abs(n[k] - want[k]) > 1e-9 * max(1, abs(want[k])))]
    wide = max(abs(math.log(n[k] / want[k])) for k in bands)
    good = not bad and set(n) == set(want) and wide < 0.03
    print(f"{'ok  ' if good else 'FAIL'} {len(want) - len(bands)} numbers seen afterwards the same to 1e-9, but for {bad}; {len(bands)} ends of bands differ by at most {100 * wide:.1f}%")
    return good


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("make", "compare", "all", "look"):
        sys.exit(__doc__)
    C.settle()
    if what in ("make", "compare"):
        dict(make=make, compare=compare)[what]()                            # f5_runs.py holds the lock and counts the time
        sys.exit()
    meter = C.Meter("recount")
    good = dict(all=everything, look=look)[what]()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all")
    sys.exit(not good)
