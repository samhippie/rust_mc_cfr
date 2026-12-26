"""Topics 71 and 72: the checks of the new key and of the learner's files, the choice of fresh games, and the files for the learner            (C:/Users/Sam/.venvs/cfr-lab)

    python t71_games.py check         the new program against the old ones on used games (trees byte for byte, runs row by row); learner's files of topics 61 and 68 rebuilt byte for byte; places that look alike and leaks
    python t71_games.py used          every tree known to the lab -> HOME/known.json (topic 61's own search, against every table and every topic's list, 68 and 69 included)
    python t71_games.py pairs         topic 71: 40 seeds, each for `real` and `blank` -> results/t71-games.csv; the structure of every pair; files of the first pairs for the learner (eight were made; four are used)
    python t71_games.py kinds         topic 72: eight fresh draws of each kind -> results/t72-games.csv (every seed looked at, and why it was passed over); files of all for the learner

PAIRS. `leduc:ranks=4:cap=1` (real) and the same with turn=0 (blank), then +skew:0.5:S+noise:0.1:S. The seeds are random.Random("t71 pairs").randrange(10000, 100000) in their order, without repeats; the first 40 where neither
tree is known. Settled: plain CFR's last strategy after 5,000 full passes is at 1e-12 of the payoff range or below. Settled ones stay in the list (amendment 4).
KINDS. The seeds of a kind come from its label in the same way: the first eight that are new by tree and unsettled. K1 and K3 share a label, so a seed counts if both are.
The structure of a pair: the same kinds of nodes, edges, places and chances, bit for bit, and other payoffs at exactly the showdowns where the shown card has the rank of the lower own card.
"""

import contextlib
import io
import json
import os
import random
import sys
import tempfile

sys.dont_write_bytecode = True
import t71_core as C
import t72_core as K

os.environ["T61_CORE"] = str(C.CORE)

BASE, TURN, NOISE = "leduc:ranks=4:cap=1", ":turn=0", 0.1
PAIRS, LEARNED = 40, 4                                                   # eight pairs would have cost 0.30 core-hours, over the 0.25 of amendment 9
TABLE = C.RESULTS / "t71-games.csv"
MODES = ("real", "blank")


def name_of(mode, seed):
    return f"{BASE}{TURN if mode == 'blank' else ''}+skew:0.5:{seed}+noise:{NOISE}:{seed}"


def json_of(game, home=None):
    return (home or C.HOME) / "games" / (C.file_of(game) + ".json")


def pairs():
    """[(seed, real's row, blank's row)] in their order"""
    d = {(int(r["seed"]), r["mode"]): r for r in C.rows_of(TABLE) if r["dropped"] == ""}
    return [(s, d[s, "real"], d[s, "blank"]) for s in dict.fromkeys(s for s, _ in d)]


def seeds(label):
    rng, had = random.Random(label), set()
    while True:
        s = rng.randrange(10_000, 100_000)
        if s not in had:
            had.add(s)
            yield s


def tree(game):
    """-> (hash as t25_curve.tree_id's, t08's tree)"""
    import t25_curve
    import t27_noise
    import t71_views                                                        # sets t27_noise's program
    t25_curve.t04.LAB = str(C.LAB)
    assert game not in C.HELD
    return t25_curve.tree_id(game)[0][:16], t27_noise.tree_of(game)


def last_errors(games):
    """Plain CFR's last strategy after 5,000 full passes, in the game's own payoffs"""
    d = csv_rows(C.program("run", "--games", ",".join(games), "--algos", "cfr", "--est", "full", "--steps", 5000, "--points", 1, "--jobs", 1))
    out = {r["game"]: float(r["nash_conv_last"]) for r in d if r["steps"] == "5000"}
    assert set(out) == set(games)
    return out


def csv_rows(text):
    import csv
    return list(csv.DictReader(x for x in text.splitlines() if x and not x.startswith("#")))


# ---------------------------------------------------------------- checks


OLD = ["leduc", "leduc:ranks=4:cap=1", "kuhn", "kuhn:13", "kuhn:3", "signal:seed=68386:ranks=5:cap=3:suits=1:rounds=2:independent=0", "signal:seed=92502", "signal:seed=58333:ranks=5:cap=3:suits=1:rounds=2:independent=0", "signal:seed=63", "leduc:bets=2-4+noise:0.1:10001",
       "leduc:hint2=0.7", "leduc:table=4127", "duel:seed=57", "liars-dice:4", "goofspiel:4:info=winners"]


def check():
    ok = []

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)

    import t71_views as V
    with C.lock(100), tempfile.TemporaryDirectory(dir=C.HOME) as d:
        same, tables, one = [], [], lambda exe, g: (C.program("export", g, f"{d}/x", exe=exe), open(f"{d}/x", "rb").read())[1]      # noqa: E731
        for g in OLD:
            same.append(one(C.OLD_LAB, g) == one(C.LAB, g))
            if g.startswith("signal"):
                tables.append("table: Some" in V.states(g)[0])
        say("trees, old program and new", all(same), f"{sum(same)} of {len(OLD)} used games byte for byte; {sum(tables)} of the {len(tables)} signal games have a strength table")
        content = lambda b: b[40 + int.from_bytes(b[8:16], "little"):]     # noqa: E731, without the name
        say("turn=1 is the game without the key", content(one(C.LAB, f"{BASE}:turn=1")) == content(one(C.LAB, BASE)))
        strip = lambda text: [{k: v for k, v in r.items() if k not in ("seconds",)} for r in csv_rows(text)]      # noqa: E731
        runs = [["--algos", C.UC, "--est", "full", "--steps", 3000], ["--algos", "cfr", "--est", "full", "--steps", 500],
                *(["--algos", C.RULE, "--est", e, "--batch", C.BATCH, "--touches", 1_000_000, "--seeds", "1-2"] for e in C.SAMPLED.values())]
        a, b = ([strip(C.program("run", "--games", f"{BASE},signal:seed=92502", *r, "--jobs", 1, exe=x)) for r in runs] for x in (C.OLD_LAB, C.LAB))
        say("runs, topic 35's program and new", a == b and all(a), f"{sum(map(len, a))} rows of UC, plain CFR and both sampled calls, the same but for the seconds")
        for g, home in ((OLD[5], C.DATA / "t61"), (OLD[6], C.DATA / "t68")):
            stored = home / "games" / f"{C.file_of(g)}.json"
            V.prepare(g, f"{d}/y.json")
            new, old = open(f"{d}/y.json").read(), stored.read_text()
            if home.name == "t68":                                          # topic 68 wrote the tree behind it for its own trainer
                old = json.dumps({k: v for k, v in json.loads(old).items() if k != "tree"})
            say(f"the learner's file of {g}", new == old, f"rebuilt by the new code and the new views program, byte for byte as {home.name} has it" + (", but for the tree that topic 68 added" if home.name == "t68" else ""))
            say("the views themselves", V.states(g, C.OLD_VIEWS)[1] == V.states(g)[1], "every decision's line as topic 29's program writes it")
        for g in ("liars-dice:3", "liars-dice:4", "goofspiel:4:info=winners"):
            t = V.prepare(g, f"{d}/y.json")
            j = json.load(open(f"{d}/y.json"))
            say(f"{g}", True, f"{t.NI} places ({sum(len(x) > 1 for x in j['legal'])} with a choice), {j['actions']} kinds of move, {len(j['inputs'][0])} inputs, no two places alike; {V.leaks(g):,} states with something hidden changed, no input moved")
        refused = 0
        for g in (f"{BASE}:turn=0:table=3", f"{BASE}:turn=2"):
            try:
                C.program("info", g)
            except SystemExit:
                refused += 1
        say("turn=0 with a table and turn=2 are refused", refused == 2)
    print(f"{sum(ok)} of {len(ok)} hold")
    C.write(C.HOME / "games-checked.json", json.dumps(all(ok)))
    sys.exit(not all(ok))


def used():
    """Topic 61's search for known trees, with this topic's folder. `known` also hashes the used signal and Leduc games that have no hash yet"""
    import t61_core
    import t61_games as G
    import t71_views                                                        # noqa: F401
    import t25_curve
    t25_curve.t04.LAB = str(C.LAB)
    t61_core.HOME, t61_core.TABLE = C.HOME, TABLE
    with C.lock(100):
        have, _, _ = G.known()
        import t35_games
        names = sorted(t35_games.used())
        more = [n for n in names if n.startswith(("kuhn", "liars-dice", "goofspiel")) and "+" in n and n not in set(have.values())]
        for n in more:
            h, k, _, _ = t35_games.look(n)
            if k:
                have.setdefault(h, n)
    print(f"{len(more)} changed dice, Kuhn and Goofspiel games hashed besides; {len(have)} trees in all")
    C.write(C.HOME / "known.json", json.dumps(dict(trees=have, names=names)))


# ---------------------------------------------------------------- the choice


class Plain:
    """The two games without noise and skew: payoffs are whole, and every end is known by its cards and whether it is a fold"""

    def __init__(self):
        import numpy as np
        import t71_views as V
        (_, self.real), (_, self.blank) = tree(BASE), tree(BASE + TURN)
        t, moves = self.real, {int(r[0]): r[3].split(",") for r in V.states(BASE)[1]}
        same_shape(t, self.blank)
        deals = [(a, b) for a in range(8) for b in range(8) if a != b]      # as poker.rs deals: card c has rank c // 2
        fold, deal, shown = np.zeros(t.n, bool), np.full(t.n, -1), np.full(t.n, -1)
        for e in range(len(t.echild)):
            u, v = t.eparent[e], t.echild[e]
            fold[v], deal[v], shown[v] = fold[u], deal[u], shown[u]
            if t.kind[u] == 1 and deal[u] < 0:
                deal[v] = t.eact[e]
            elif t.kind[u] == 1:
                shown[v] = [c for c in range(8) if c not in deals[deal[u]]][t.eact[e]]
            elif moves[u][t.eact[e]] == "f":
                fold[v] = True
        self.ends = z = np.flatnonzero(t.kind == 0)
        a, b = (np.array([deals[d][p] // 2 for d in deal[z]]) for p in (0, 1))
        self.show = ~fold[z]
        assert (shown[z][self.show] >= 0).all()
        self.turned = self.show & (a != b) & (shown[z] // 2 == np.minimum(a, b))
        r, k = t.value[z], self.blank.value[z]
        assert np.array_equal(r != k, self.turned) and np.array_equal(r[self.turned], -k[self.turned])
        assert np.array_equal(self.show & (r == 0), self.show & (a == b)) and np.array_equal(self.show & (k == 0), self.show & (a == b))
        assert np.array_equal(np.sign(k[self.show]), np.sign(a - b)[self.show])       # blank: the higher own card wins
        self.split = self.show & (a == b)
        self.counts = dict(showdowns=int(self.show.sum()), split=int(self.split.sum()), turned=int(self.turned.sum()), turned_to_1=int((self.turned & (r > 0)).sum()))

    def judge(self, real, blank):
        """Stops if a pair isn't what it should be"""
        import numpy as np
        same_shape(real, blank)
        same_shape(real, self.real, chances=False)
        r, k = real.value[self.ends], blank.value[self.ends]
        assert np.array_equal(r != k, self.turned)
        assert np.abs((r - k) - (self.real.value[self.ends] - self.blank.value[self.ends])).max() < 1e-12      # the noise is the same amount in both


def same_shape(a, b, chances=True):
    import numpy as np
    for k in ("kind", "nedges", "infoset", "echild", "player") + ("cprob",) * chances:
        assert np.array_equal(getattr(a, k), getattr(b, k)), k


def pairs_():
    have = json.loads((C.HOME / "known.json").read_text())
    trees, names, rows = have["trees"], set(have["names"]), []
    with C.lock(60):
        plain = Plain()
    draw, n = seeds("t71 pairs"), 0
    while n < PAIRS:
        with C.lock(50):
            for _ in range(8):
                s = next(draw)
                games = [name_of(m, s) for m in MODES]
                both = [tree(g) for g in games]
                known = next((trees[h] for h, _ in both if h in trees), None) or next((g for g in games if g in names), None)
                plain.judge(both[0][1], both[1][1])
                last = last_errors(games)
                n += known is None
                for m, g, (h, t) in zip(MODES, games, both):
                    trees.setdefault(h, g)
                    rows.append(dict(pair=n if known is None else "", seed=s, mode=m, game=g, nodes=t.n, places=t.NI, tree=h, range=t.range, cfr_last=last[g] / t.range, settled=int(last[g] / t.range <= 1e-12),
                                     dropped="" if known is None else f"not new: {known}"))
                if n == PAIRS:
                    break
    C.table(TABLE, rows)
    print(f"{len(rows) // 2} seeds, {n} pairs; settled: real {sum(r['settled'] for r in rows if r['mode'] == 'real')}, blank {sum(r['settled'] for r in rows if r['mode'] == 'blank')}")
    print("ends of the tree, the same in every pair (each deal and each shown card alike):", plain.counts)
    files([r[m]["game"] for r in [dict(real=a, blank=b) for _, a, b in pairs()[:LEARNED]] for m in MODES])


def files(games):
    import t71_views as V
    C.turns([g for g in games if not json_of(g).exists()], lambda g: V.prepare(g, json_of(g)), 2)
    for g in games:
        j = json.loads(json_of(g).read_text())
        wide = max(j["value"]) - min(j["value"])
        assert j["game"] == g and (2 < wide < 3.6 if g.startswith("goofspiel") else abs(wide - 2) < 1e-12)      # Goofspiel's payoffs stay its own (topic 72, amendment 10)
    print(f"{len(games)} files for the learner")


def kinds():
    have, rows, turn = json.loads((C.DATA / "t71/known.json").read_text()), [], C.Turn()
    trees, names = have["trees"] | {r["tree"]: r["game"] for r in C.rows_of(TABLE)}, set(have["names"])

    def look(k, s):
        g = K.name_of(k, s)
        h, t = tree(g)
        if k != K.BESIDE:
            assert t.NI == K.KINDS[k][3] and int((t.nact > 1).sum()) == K.KINDS[k][4]
        last = last_errors([g])[g] / t.range
        rows.append(dict(kind=k, seed=s, game=g, nodes=t.n, places=t.NI, tree=h, range=t.range, cfr_last=last, dropped=f"not new: {trees[h]}" if h in trees else "not new by name" if g in names else "settled" if last <= 1e-12 else ""))
        trees.setdefault(h, g)
        return rows[-1]
    for label in dict.fromkeys(k[2] for k in K.KINDS.values()):
        kinds, draw, n = [k for k, v in K.KINDS.items() if v[2] == label], seeds(label), 0
        while n < K.FRESH:
            turn.piece(5)
            s = next(draw)
            new = [look(k, s) for k in kinds]
            if any(r["dropped"] for r in new):
                for r in new:
                    r["dropped"] = r["dropped"] or "the same seed's other game was passed over"
            else:
                n += 1
            if len(rows) > 400:
                sys.exit("too many seeds passed over; look at them first: " + str(rows[-1]))
        print(label, f"{n} of {sum(r['kind'] == kinds[0] for r in rows)} seeds count", flush=True)
    turn.piece(5)
    look(K.BESIDE, next(r["seed"] for r in rows if r["kind"] == "G" and r["dropped"] == ""))
    turn.end()
    C.table(K.TABLE, rows)
    files([g for _, _, g in K.chosen()])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = dict(check=check, used=used, pairs=pairs_, kinds=kinds)
    if what not in stages:
        sys.exit(__doc__)
    C.use("t72" if what == "kinds" else "t71")
    C.begin(f"games {what}")
    stages[what]()
