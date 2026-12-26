"""Topic 69: everything the lines need, counted a second time            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t69_recount.py test     topic 61's arm a on three of its games, against what t69_score.py wrote for them (HOME/known), and a game of one decision worked out by hand
    python experiments/t69_recount.py          P1 to P4, the table and the outcome's words from the kept policies, against results/t69-scores.csv, t69-moves.csv.gz and t69-verdicts.json

Shares no reader, scorer or verdict code with t69_score.py, t68_score.py, dropped_moves.py and t69_verdict.py: plain Python, without numpy. Where things lie comes from t69_core.py. The rules are written out again from the plan.
It walks each player's own decisions backwards: what a move brings is the sum over the ends right after it plus what the player's next places bring, weighed by chance and the opponent.
"""

import array
import csv
import json
import sys
from fractions import Fraction

sys.dont_write_bytecode = True
import t69_core as K


class Rules:
    def __init__(self, g):
        self.moves, self.who, self.n = g["legal"], g["player"], len(g["player"])
        self.width, self.from_ = g["actions"], g["before"]
        self.ends = [(c, v, tuple(o[-1] if o else None for o in own)) for c, v, own in zip(g["chance"], g["value"], g["own"])]
        order, known = [], {}

        def deep(i):
            if i not in known:
                known[i] = 0 if self.from_[i] < 0 else 1 + deep(self.from_[i] // self.width)
            return known[i]
        order = sorted(range(self.n), key=deep)
        self.down = [[i for i in order if self.who[i] == p] for p in (0, 1)]

    def way(self, q):
        """The player's own chance to come to each place, and to make each move"""
        come, make = [1.0] * self.n, {}
        for places in self.down:
            for i in places:
                if self.from_[i] >= 0:
                    come[i] = make[self.from_[i]]
                for a in self.moves[i]:
                    make[i * self.width + a] = come[i] * q[i * self.width + a]
        return come, make

    def straight(self, make, p):
        """For each move of player p: chance times the opponent's way, and the same times the payoff, over the ends that follow at once; None: no own move at all"""
        there, pays = {}, {}
        for c, v, last in self.ends:
            z = c * (1.0 if last[1 - p] is None else make[last[1 - p]])
            there[last[p]] = there.get(last[p], 0.0) + z
            pays[last[p]] = pays.get(last[p], 0.0) + z * (v if p == 0 else -v)
        return there, pays

    def look(self, q):
        """place -> (visits in 49,880 games, {move: worth})"""
        come, make = self.way(q)
        out = {}
        for p in (0, 1):
            there, pays = self.straight(make, p)
            for i in reversed(self.down[p]):
                s, worth = [i * self.width + a for a in self.moves[i]], {}
                for a, k in zip(self.moves[i], s):
                    if there.get(k, 0.0) > 1e-12:
                        worth[a] = pays[k] / there[k]
                t = sum(q[k] * there.get(k, 0.0) for k in s)
                out[i] = 49_880 * come[i] * t, worth
                up = self.from_[i] if self.from_[i] >= 0 else None
                there[up] = there.get(up, 0.0) + t
                pays[up] = pays.get(up, 0.0) + sum(q[k] * pays.get(k, 0.0) for k in s)
        return out

    def loses(self, q, least=0.0):
        """What perfect answers win, both seats together, with moves only that have this chance or more"""
        _, make = self.way(q)
        total = 0.0
        for p in (0, 1):
            _, pays = self.straight(make, p)
            for i in reversed(self.down[p]):
                up = self.from_[i] if self.from_[i] >= 0 else None
                pays[up] = pays.get(up, 0.0) + max(pays.get(k, 0.0) for k in (i * self.width + a for a in self.moves[i]) if q[k] >= least)
            total += pays[None]
        return total

    def best(self, look):
        """{place: move} where a move is worth 0.1 more than every other one and the place has 10 visits"""
        out = {}
        for i, (n, worth) in look.items():
            if n >= 10 and len(worth) > 1:
                x = sorted(((w, a) for a, w in worth.items()), reverse=True)
                if x[0][0] - x[1][0] >= 0.1:
                    out[i] = x[0][1]
        return out


def policies(stem):
    m = json.load(open(f"{stem}.json"))
    x, size = array.array("d"), m["infosets"] * m["actions"]
    with open(f"{stem}.f64", "rb") as f:
        x.frombytes(f.read())
    assert len(x) == size * len(m["index"])
    return {(w, s, t): x[k * size:(k + 1) * size] for k, (w, s, t) in enumerate(m["index"])}


def game(path):
    g = json.load(open(path))
    assert max(g["value"]) - min(g["value"]) == 2
    return Rules(g)


def one(rules, d, who, seed):
    """All that the lines need of one run"""
    first = d[who, seed, 300]
    look = rules.look(first)
    gone = {(i, a) for i, (n, _) in look.items() if n >= 10 for a in rules.moves[i] if first[i * rules.width + a] < 0.001}
    good, wide = set(), set()
    for t in range(400, 1001, 100):
        x = {(i, a) for i, a in rules.best(rules.look(d[who, seed, t])).items()} & gone
        wide |= x
        if t <= 900:
            good |= x
    end = d[who, seed, 1000]
    lead = rules.best(rules.look(end))
    whole, open_ = rules.loses(end), rules.loses(end, 0.001)
    return dict(gone=gone, turned=good, back={(i, a) for i, a in good if end[i * rules.width + a] >= 0.1}, wide=wide, lead=len(lead), drop=sum(end[i * rules.width + a] < 0.001 for i, a in lead.items()), whole=whole, open=open_, hidden=whole - open_)


def against(run, scores, moves, key):
    """The first count's lines for this run: how far apart, and are the moves the same ones?"""
    line, = [r for r in scores if (r["game"], r["arm"], r["who"], r["seed"], r["t"]) == (*map(str, key), "1000")]
    at300, = [r for r in scores if (r["game"], r["arm"], r["who"], r["seed"], r["t"]) == (*map(str, key), "300")]
    mine = [r for r in moves if (r["game"], r["arm"], r["who"], r["seed"]) == tuple(map(str, key))]
    name = lambda r: (int(r["place"]), int(r["move"]))                      # noqa: E731
    early = {name(r) for r in mine if any(x and int(x) <= 900 for x in r["good"].split("+"))}
    same = [{name(r) for r in mine} == run["gone"], int(at300["gone"]) == len(run["gone"]), early == run["turned"], {name(r) for r in mine if name(r) in early and float(r["p1000"]) >= 0.1} == run["back"], {name(r) for r in mine if r["good"]} == run["wide"],
            float(line["drop"]) == run["drop"], float(line["lead"]) == run["lead"]]
    return max(abs(float(line[c]) - run[k]) for c, k in (("err", "whole"), ("open", "open"), ("hidden", "hidden"))), same


def table(path):
    import gzip
    return list(csv.DictReader(gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)))


def test():
    ok = []

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}")
    # one coin only player 1 sees; player 1 stops (0) or bets 1; player 2 gives up (loses 0.5) or calls. By hand: heads bet, called +1; tails bet, called -1; bet and given up +0.5; stop 0
    g = Rules(dict(actions=2, legal=[[0, 1]] * 3, player=[0, 0, 1], before=[-1, -1, -1], chance=[0.5] * 6, value=[0, 0.5, 1, 0, 0.5, -1],
                   own=[[[0], []], [[1], [4]], [[1], [5]], [[2], []], [[3], [4]], [[3], [5]]]))
    q = [0.0, 1.0, 0.5, 0.5, 0.9995, 0.0005]                                # heads always bets, tails half; player 2 calls in one case of 2,000
    look = g.look(q)
    # worth: heads bet 0.5 * 0.9995 + 0.0005; tails bet 0.5 * 0.9995 - 0.0005; player 2's call: 2/3 heads, so -1/3; giving up -0.5
    n = [look[i][0] for i in range(3)]
    want = {0: {0: 0.0, 1: 0.50025}, 1: {0: 0.0, 1: 0.49925}, 2: {0: -0.5, 1: -1 / 3}}
    good = all(abs(look[i][1][a] - want[i][a]) < 1e-12 for i in want for a in want[i]) and all(abs(a - b) < 1e-9 for a, b in zip(n, (24940, 24940, 37410)))
    # perfect answers: player 1 against it 0.5 * 0.50025 + 0.5 * 0.49925 = 0.49975; player 2 calls for -1/3 * 3/4 = -0.25, or plays only what has 0.1% and gives up for -0.375
    whole, open_ = g.loses(q), g.loses(q, 0.001)
    good2 = abs(whole - (0.49975 - 0.25)) < 1e-12 and abs(open_ - (0.49975 - 0.375)) < 1e-12
    say("a game of three places by hand: visits, worth, leads", good and g.best(look) == {0: 1, 1: 1, 2: 1}, f"{[round(x) for x in n]}, call {look[2][1][1]:.4f}")
    say("its whole and its open error", good2, f"{whole:.5f}, {open_:.5f}")
    s, m = [], []
    for k in (68386, 86192, 33981):
        s += table(K.HOME / f"known/{k}-a.csv")
        m += table(K.HOME / f"known/{k}-a-moves.csv")
        rules, d = game(K.C.json_of(k, home=K.T61)), policies(K.stem(k, "a", K.T61 / "parts"))
        for seed in (1, 2):
            run = one(rules, d, "net", seed)
            off, same = against(run, s, m, (k, "a", "net", seed))
            say(f"topic 61's {k}-a, seed {seed}, against t69_score.py", off < 1e-12 and all(same), f"gone {len(run['gone'])}, turned {len(run['turned'])}, back {len(run['back'])}, dropped {run['drop']} of {run['lead']}, hidden {run['hidden']:.4f}; errors off by {off:.0e}, the same moves {sum(same)} of 7")
    words = [say_back(10, 20), say_back(9, 20), say_back(2, 20), say_back(3, 20), say_back(19, 19), say_hidden(0.02, 0.005), say_hidden(0.02, 0.0051), say_hidden(0.02, 0.012), say_hidden(0.02, 0.0119), say_hidden(0.0199, 0)]
    say("its own lines", words == ["holds", "between", "against", "between", "too few moves", "holds", "between", "against", "between", "no verdict"])
    h, a = "holds", "against"
    say("its table and its outcomes", [say_table(*x) for x in ((0.04, 0.01), (0.04, 0.0101), (0.04, 0.0239), (0.04, 0.0241), (0.0199, 0), (0.0199, 1), (0.02, 0))] == ["clean", "between", "between", "has the fault", "says nothing", "says nothing", "clean"]
        and [say_all(*x) for x in ((h, h, "clean"), (h, a, "clean"), (a, h, "clean"), (a, a, "clean"), (a, a, "has the fault"), (a, a, "between"), (a, a, "says nothing"), ("between", a, "clean"), (h, "no verdict", "clean"))]
        == ["takes both", "Inputs in common", "Luck is what it needs", "later layers or the network itself", "the method, after all", "doesn't settle which", "doesn't settle which", "Size and band", "Size and band"])
    print(f"{sum(ok)} of {len(ok)} hold")
    K.say("recount-test", all(ok))
    return all(ok)


def say_back(back, turned):
    if turned < 20:
        return "too few moves"
    x = Fraction(back, turned)
    return "holds" if x >= Fraction(1, 2) else "against" if x <= Fraction(1, 10) else "between"


def say_hidden(base, x):
    if base < 0.02:
        return "no verdict"
    return "holds" if x <= 0.25 * base else "against" if x >= 0.6 * base else "between"


def say_table(base, x):
    """Points 10 and 11, on the five fresh games"""
    if base < 0.02:
        return "says nothing"
    return "clean" if 4 * x <= base else "has the fault" if x >= 0.6 * base else "between"


def say_all(own, exact, table):
    """The table of outcomes, from the plan's words"""
    if own in ("holds", "against") and exact in ("holds", "against"):
        if own == exact == "holds":
            return "takes both"
        if own == "holds":
            return "Inputs in common"
        if exact == "holds":
            return "Luck is what it needs"
        return {"clean": "later layers or the network itself", "has the fault": "the method, after all"}.get(table, "doesn't settle which")
    return "Size and band"


def main():
    scores, moves, runs, off, same = table(K.ALL), table(K.MOVES), {}, 0.0, []
    begun = json.loads(K.VERDICTS.read_text())
    for s in K.games():
        rules = game(K.json_of(s))
        for arm in ("a", "exact", "own", "ta"):
            d = policies(K.source(s, arm))
            for who in ("net", "avg"):
                for seed in (1, 2):
                    runs[arm, s, who, seed] = r = one(rules, d, who, seed)
                    x, y = against(r, scores, moves, (s, arm, who, seed))
                    off = max(off, x)
                    same += y
    print(f"{len(runs)} runs: errors at pass 1,000 off by at most {off:.0e}; the same counts and the same moves in {sum(same)} of {len(same)}")
    good = [off < 1e-9, all(same)]                                          # the tables are written with ten digits
    for title, games, who in (("lines", K.games(), "net"), ("without 68386", K.fresh(), "net"), ("averaged weights", K.games(), "avg"), ("averaged weights, without 68386", K.fresh(), "avg")):
        v = begun[title]
        pick = lambda arm, gs: [runs[arm, s, who, k] for s in gs for k in (1, 2)]      # noqa: E731
        mean = lambda arm, c, gs: sum(r[c] for r in pick(arm, gs)) / (2 * len(gs))      # noqa: E731
        base, slow = mean("a", "hidden", games), mean("own", "open", games) > 2 * mean("a", "open", games)
        words = {}
        for p, arm in (("P1", "exact"), ("P2", "own")):
            t, b = (sum(len(r[c]) for r in pick(arm, games)) for c in ("turned", "back"))
            words[p] = say_back(b, t)
            good.append((t, b, say_back(b, t)) == (v[p]["turned"], v[p]["back"], v[p]["verdict"]))
            print(f"{title}, {p}: {b} of {t}, {say_back(b, t)}{'' if good[-1] else '   NOT as in t69-verdicts.json'}")
        for p, arm in (("P3", "exact"), ("P4", "own")):
            x = mean(arm, "hidden", games)
            word = "learned too slowly to tell" if arm == "own" and slow and base >= 0.02 else say_hidden(base, x)
            words[p] = word
            good.append(word == v[p]["verdict"] and abs(x - v[p]["value"]) < 1e-9 and abs(base - v[p]["base"]) < 1e-9)
            print(f"{title}, {p}: {x:.4f} over {base:.4f}, {word}{'' if good[-1] else '   NOT as in t69-verdicts.json'}")
        x, y = mean("ta", "hidden", K.fresh()), mean("a", "hidden", K.fresh())
        good.append(say_table(y, x) == v["table"]["verdict"] and abs(x - v["table"]["value"]) < 1e-9)
        print(f"{title}, table on the fresh games: {x:.4f} over {y:.4f}, {say_table(y, x)}{'' if good[-1] else '   NOT as in t69-verdicts.json'}")
        clash = any({words[a], words[b]} == {"holds", "against"} for a, b in (("P1", "P3"), ("P2", "P4")))
        good.append(say_all(words["P4"], words["P3"], say_table(y, x)) in v["outcome"] and clash == ("contradict" in v["outcome"]))
        print(f"{title}, outcome: {say_all(words['P4'], words['P3'], say_table(y, x))}{', but P1 or P2 contradicts it' if clash else ''}{'' if good[-1] else '   NOT as in t69-verdicts.json'}")
    print("the second count agrees" if all(good) else "FAIL: the two counts differ")
    return all(good)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["test"]):
        sys.exit(__doc__)
    K.C.settle()
    meter = K.Meter("recount")
    with K.turn(60):
        fine = test() if sys.argv[1:] else main()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds")
    sys.exit(not fine)
