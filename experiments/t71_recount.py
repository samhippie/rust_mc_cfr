"""Topics 71 and 72: the second count. Plain Python; it imports nothing of the first count but the lock and the clock (t71_core.py), reads the raw files itself and works everything out in another way

    python t71_recount.py rules       topic 71's two games written down again from the plan's words, walked through and compared end by end with the exported trees
    python t71_recount.py lines       topic 71: P1 and P2 from the solver's own rows (HOME/solved) -> beside results/t71-verdicts.json
    python t71_recount.py errors TOPIC [EVERY]     whole, open, hidden error, vanished moves and places, dropped moves, seldom places of the kept policies from the learner's files -> beside results/TOPIC-learned.csv. EVERY: only every nth policy
    python t71_recount.py kinds       topic 72: the words of the kinds and the distance of the tables, from its own errors (`errors t72` first) -> beside results/t72-verdicts.json

The first count works with arrays level by level, from the last decisions up (t68_score.py, dropped_moves.py). Here a perfect answer is a recursion over a player's own decisions, and what a move is worth is a walk over the ends.
"""

import json
import math
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t71_core as C

UNIFORM = 49_880


def lines_of(path):
    head, *rest = Path(path).read_text(encoding="utf-8").strip().split("\n")
    head = head.split(",")
    return [dict(zip(head, x.split(","))) for x in rest]


# ---------------------------------------------------------------- the rules again


def ends(turns_count, raise_=(2, 4), cards=8):
    """Every end in the order in which the tree has them: what player 1 gets. `turns_count`: whether a pair with the shown card wins"""
    out = []

    def pay(one, two, shown):
        a, b = one // 2, two // 2
        if turns_count and a != b and shown // 2 in (a, b):
            return 1 if shown // 2 == a else -1
        return (a > b) - (a < b)

    def bet(one, two, shown, round_, put, before):
        """before: the moves of this round. Moves in the tree's order: fold, check or call, raise"""
        who = len(before) % 2
        behind = put[who] < put[1 - who]
        for move in (["fold"] if behind else []) + ["call"] + ([] if "raise" in before else ["raise"]):
            now = list(put)
            if move == "fold":
                out.append((-now[0]) if who == 0 else now[1])
                continue
            now[who] = max(put) + (raise_[round_] if move == "raise" else 0)
            over = move == "call" and (before[-1:] == ["raise"] or before == ["call"])
            if not over:
                bet(one, two, shown, round_, now, before + [move])
            elif round_ == 1:
                out.append(pay(one, two, shown) * now[0])
            else:
                for card in range(cards):
                    if card not in (one, two):
                        bet(one, two, card, 1, now, [])

    for one in range(cards):
        for two in range(cards):
            if one != two:
                bet(one, two, None, 0, [1, 1], [])
    return out


def tree_ends(game):
    """The payoffs of a tree's ends in their order, straight from the file `lab export` writes"""
    out = C.HOME / "recount.tree"
    C.program("export", game, out)
    b = out.read_bytes()
    out.unlink()
    name, nodes = struct.unpack_from("<2Q", b, 8)
    kinds = {}

    def node(k):
        return struct.unpack_from("<BIId", b, 40 + name + 17 * k)
    first, at = [], 0
    for k in range(nodes):
        first.append(at)
        at += node(k)[1]
    start = 40 + name + 17 * nodes
    values, stack = [], [0]
    while stack:                                                            # depth first, the first edge first
        k = stack.pop()
        kind, edges, _, value = node(k)
        kinds[kind] = kinds.get(kind, 0) + 1
        if edges == 0:
            values.append(value)
        stack += reversed(struct.unpack_from(f"<{edges}I", b, start + 4 * first[k]))
    return values


def rules():
    ok = []
    for text, turns_count, key in (("real", True, ""), ("blank", False, ":turn=0")):
        mine, theirs = ends(turns_count), tree_ends(f"leduc:ranks=4:cap=1{key}")
        ok.append(mine == theirs and len(mine) == 5152)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {text}: {sum(a == b for a, b in zip(mine, theirs))} of {len(theirs)} ends pay what the rules written down again say")
    a, b = ends(True), ends(False)
    print(f"the two differ at {sum(x != y for x, y in zip(a, b))} ends, every time by the sign: {all(x == -y for x, y in zip(a, b) if x != y)}")
    d = sum(1 for one in range(8) for two in range(8) for c in range(8) if len({one, two, c}) == 3 and one // 2 == two // 2), sum(1 for one in range(8) for two in range(8) for c in range(8) if len({one, two, c}) == 3 and one // 2 != two // 2 and c // 2 == min(one, two) // 2)
    print(f"of 336 deals with the shown card {d[0]} are split and {d[1]} turned")
    ok += [d == (48, 48)]
    return all(ok)


# ---------------------------------------------------------------- the lines of topic 71


def quantile_band(x, draws=20_000):
    """Another generator and other quantiles than the first count: a multiply-with-carry stream"""
    n, state, means = len(x), 0x9E3779B97F4A7C15, []
    for _ in range(draws):
        total = 0.0
        for _ in range(n):
            state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            total += x[(state >> 33) % n]
        means.append(total / n)
    means.sort()
    return 2 ** means[round(0.05 * (draws - 1))], 2 ** means[round(0.95 * (draws - 1))]


def lines():
    games = lines_of(C.RESULTS / "t71-games.csv")
    said, mine = json.loads((C.RESULTS / "t71-verdicts.json").read_text()), {}
    for g in games:
        assert g["dropped"] == ""
        span, d = float(g["range"]), {}
        for r in lines_of(C.HOME / "solved" / f"{C.file_of(g['game'])}.csv"):
            d.setdefault((r["rule"], r["copy"]), []).append(r)
        took = []
        for k in "123":
            good = [int(r["steps"]) for r in d["UC", k] if float(r["nash_conv"]) <= 1e-11 * span or float(r["nash_conv_last"]) <= 1e-11 * span]
            took.append(min(good) if good else math.inf)
        middle = sorted(took)[1]
        errors = {w: [max(1e-12, float(d[w, s][0]["nash_conv"]) / span) for s in "1234"] for w in ("one", "every")}
        mine[int(g["pair"]), g["mode"]] = dict(passes=middle, settled=g["settled"] == "1", **{w: math.prod(v) ** 0.25 for w, v in errors.items()})
    count = [p for p in range(1, 41) if not (mine[p, "real"]["settled"] or mine[p, "blank"]["settled"])]
    ratio = [math.log2(min(mine[p, "real"]["passes"], 50_000) / min(mine[p, "blank"]["passes"], 50_000)) for p in count]
    way = min(("one", "every"), key=lambda w: math.prod(mine[p, m][w] ** (1 / 80) for p in count for m in ("real", "blank")))
    noise = [math.log2(mine[p, "real"][way] / mine[p, "blank"][way]) for p in count]
    out = dict(P1=(2 ** (sum(ratio) / len(ratio)), quantile_band(ratio)), P2=(2 ** (sum(noise) / len(noise)), quantile_band(noise)))
    late = sum(mine[p, "real"]["passes"] > 5000 for p in count) / len(count)
    good = said["P2"]["way"] == way and abs(late - said["P1"]["open5000_real"]) < 1e-12 and said["P1"]["pairs"] == len(count) and said["P1"]["unsolved_real"] == sum(mine[p, "real"]["passes"] > 50_000 for p in count)
    for x, (value, (lo, hi)) in out.items():
        close = abs(value / said[x]["value"] - 1) < 1e-9 and abs(lo / said[x]["band"][0] - 1) < 0.02 and abs(hi / said[x]["band"][1] - 1) < 0.02
        good &= close
        print(f"{'ok  ' if close else 'FAIL'} {x}: {value:.4f}, band {lo:.3f} to {hi:.3f}; the first count {said[x]['value']:.4f}, {said[x]['band'][0]:.3f} to {said[x]['band'][1]:.3f}")
    print(f"{len(count)} pairs count, the better way is {way}, {late:.1%} of the real games are open after 5,000 passes: {'as' if good else 'NOT as'} in the first count. Real took longer in {sum(x > 0 for x in ratio)} pairs, less in {sum(x < 0 for x in ratio)}")
    return good


# ---------------------------------------------------------------- errors of policies


class Game:
    def __init__(self, path):
        g = json.loads(Path(path).read_text())
        self.A, self.who, self.legal, self.n = g["actions"], g["player"], g["legal"], len(g["player"])
        top, least = max(g["value"]), min(g["value"])
        assert g["game"].startswith("goofspiel") or abs(top - least - 2) < 1e-12      # cards and dice have a range of 2 in their files, Goofspiel its own payoffs (amendment 10): nothing is scaled here
        self.ends = [(c, v, o[0], o[1]) for c, v, o in zip(g["chance"], g["value"], g["own"])]
        self.after = {}                                                     # a player's own move (or the start, by player) -> its next places
        for i, b in enumerate(g["before"]):
            self.after.setdefault(b if b >= 0 else ("start", self.who[i]), []).append(i)

    def paths(self, q):
        """For every end: each player's own chance of it"""
        A = self.A
        return [[math.prod(q[s // A][s % A] for s in own) for own in e[2:]] for e in self.ends]

    def answer(self, q, p, allowed, paths):
        """What player p gets with the best moves among `allowed` against q"""
        at = {}
        for (c, v, *own), w in zip(self.ends, paths):
            at.setdefault(own[p][-1] if own[p] else ("start", p), []).append((v if p == 0 else -v) * c * w[1 - p])

        def after(slot):
            return math.fsum(at.get(slot, ())) + math.fsum(max(after(i * self.A + a) for a in allowed[i]) for i in self.after.get(slot, ()))
        return after(("start", p))

    def visits(self, paths):
        out = [[] for _ in range(self.n)]
        for (c, _, *own), w in zip(self.ends, paths):
            for s in own[0] + own[1]:
                out[s // self.A].append(c * w[0] * w[1])
        return [UNIFORM * math.fsum(x) for x in out]

    def worth(self, q):
        """Of every move: what its player gets on average after it, both going on as they play; None if the other one never lets it happen"""
        A = self.A
        up, down = {}, {}
        for c, v, *own in self.ends:
            for p in (0, 1):
                other, rest = c * math.prod(q[s // A][s % A] for s in own[1 - p]), 1.0
                for s in reversed(own[p]):
                    up.setdefault(s, []).append(other * rest * (v if p == 0 else -v))
                    down.setdefault(s, []).append(other * rest)
                    rest *= q[s // A][s % A]
        return {s: math.fsum(up[s]) / math.fsum(down[s]) if math.fsum(down[s]) > 1e-12 else None for s in up}

    def measure(self, q):
        paths = self.paths(q)
        n, worth = self.visits(paths), self.worth(q)
        lists = dict(err=self.legal, open=[[a for a in l if q[i][a] >= 1e-3] for i, l in enumerate(self.legal)])
        lists["moves"] = [l if n[i] >= 1 else lists["open"][i] for i, l in enumerate(self.legal)]
        lists["places"] = [l if n[i] < 1 else lists["open"][i] for i, l in enumerate(self.legal)]
        out = {k: self.answer(q, 0, l, paths) + self.answer(q, 1, l, paths) for k, l in lists.items()}
        drop = lead = seldom = 0
        for i, l in enumerate(self.legal):
            w = sorted(((worth[i * self.A + a], a) for a in l if worth.get(i * self.A + a) is not None), reverse=True)
            if len(w) > 1 and w[0][0] - w[1][0] >= 0.1:
                lead += n[i] >= 10
                drop += n[i] >= 10 and q[i][w[0][1]] < 1e-3
                seldom += n[i] < 10
        return dict(err=out["err"], open=out["open"], hidden=out["err"] - out["open"], moves=out["moves"] - out["open"], places=out["places"] - out["open"], rare=sum(len(l) > 1 and n[i] < 1 for i, l in enumerate(self.legal)), drop=drop, lead=lead, seldom=seldom)


def policy(stem, key):
    j = json.loads(Path(f"{stem}.json").read_text())
    k, size = j["index"].index(list(key)), j["infosets"] * j["actions"]
    with open(f"{stem}.f64", "rb") as f:
        f.seek(8 * size * k)
        x = struct.unpack(f"<{size}d", f.read(8 * size))
    return [x[i:i + j["actions"]] for i in range(0, size, j["actions"])]


def errors(topic, every=1):
    rows, turn, off, mine = lines_of(C.RESULTS / f"{topic}-learned.csv"), C.Turn(), {}, []
    games = {}
    for r in rows[::int(every)]:
        turn.piece(3)
        name = C.file_of(r["game"])
        if name not in games:
            games = {name: Game(C.HOME / "games" / f"{name}.json")}
        x = games[name].measure(policy(C.HOME / "parts" / f"{name}-{r['player']}", (r["who"], int(r["seed"]), int(r["t"]))))
        for k, v in x.items():
            off[k] = max(off.get(k, 0.0), abs(v - float(r[k])))
        mine.append({k: v for k, v in r.items() if k not in x} | x)
    turn.end()
    C.write(C.HOME / "recount.json", json.dumps(mine))
    good = max(off.values()) < 1e-10
    print(f"{'ok  ' if good else 'FAIL'} {len(mine)} of {len(rows)} policies counted again; the largest differences: " + ", ".join(f"{k} {v:.0e}" for k, v in off.items()))
    return good


# ---------------------------------------------------------------- topic 72


def kinds():
    mine, said, ok = json.loads((C.HOME / "recount.json").read_text()), json.loads((C.RESULTS / "t72-verdicts.json").read_text()), []
    d, seldom, names = {}, {}, {}
    for r in mine:
        if r["who"] == "avg":
            d.setdefault((r["kind"], r["seed_of"], r["player"]), []).append(r["hidden"])
            names[r["kind"], r["seed_of"]] = r["game"]
            if r["player"] == "table" and r["t"] == "1000":
                seldom.setdefault((r["kind"], r["seed_of"]), []).append(r["seldom"])
    assert all(len(x) == 6 for x in d.values()) and all(len(x) == 2 for x in seldom.values())
    apart = {}
    for kind in ("K3", "K1", "K3s", "D3", "D4", "G"):
        keys = [k for k in names if k[0] == kind]
        nets, tables = ([sum(d[(*k, p)]) / 6 for k in keys] for p in ("net", "table"))
        high = [t for n, t in zip(nets, tables) if n >= 0.02]
        fails, unclear = sum(t < 0.005 for t in high), sum(t >= 0.005 for t in high)
        few = sum(min(seldom[k]) > 0 for k in keys)
        r = said[kind]
        ok.append((fails, unclear, few, len(keys)) == (r["fails"], r["unclear"], r["seldom"], r["games"]))
        x = []
        for k in keys:
            stem, g = C.HOME / "parts" / f"{C.file_of(names[k])}-table", Game(C.HOME / "games" / f"{C.file_of(names[k])}.json")
            two = [policy(stem, ("avg", s, 1000)) for s in (1, 2)]
            p = [[(a + b) / 2 for a, b in zip(u, v)] for u, v in zip(*two)]
            x.append((p, g.visits(g.paths(p))))
        for which in ("choice", "all"):
            far = []
            for a in range(len(x)):
                for b in range(a):
                    w = [(u + v) * (which == "all" or len(l) > 1) for u, v, l in zip(x[a][1], x[b][1], g.legal)]
                    far.append(sum(u * sum(max(0.0, s - t) for s, t in zip(p, q)) for u, p, q in zip(w, x[a][0], x[b][0])) / sum(w))
            far.sort()
            apart[kind, which] = (far[(len(far) - 1) // 2] + far[len(far) // 2]) / 2
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {kind}: {fails} fail, {unclear} unclear, {few} of {len(keys)} with a seldom place; tables {apart[kind, 'choice']:.4f} apart, over all places {apart[kind, 'all']:.4f}")
    # the kept chances of a place come from single precision and sum to 1 but for 1e-7; half the summed difference (first count) and the sum of the positive ones (here) agree only so far
    off = [abs(apart[r["kind"], w] - float(r[c])) for r in lines_of(C.RESULTS / "t72-apart.csv") for w, c in (("choice", "apart"), ("all", "all_places"))]
    print(f"the distances differ by {max(off):.0e} at most")
    ok += [x < 1e-6 for x in off]
    ok.append((apart["G", "choice"] < apart["K3", "choice"] / 2) == said["G"]["alike"])
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(ok)} of {len(ok)} as in the first count")
    return all(ok)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(rules=rules, lines=lines, errors=errors, kinds=kinds)
    if what not in stages:
        sys.exit(__doc__)
    C.use("t72" if what == "kinds" or rest[:1] == ["t72"] else "t71")
    C.begin(f"recount {what} {' '.join(rest)}")
    if what == "errors":
        good = errors(*rest)
    else:
        with C.lock(60):
            good = stages[what](*rest)
    sys.exit(good is False)
