"""Known games with a small change that people would recognise, for topic T55: an illustration without a line.

    th55_known.py test       the games without a change against known values and the lab's own games
    th55_known.py run        -> HOME/known.jsonl
    th55_known.py read       -> results/th55-known.md

Kuhn poker, Leduc, liar's dice with one four-sided die each (the highest face is wild). Cards are dealt by rank, so the trees are smaller than the lab's, the games are the same.
CHANGES of size z: house  player 1 is the house and keeps a share z of every pot (liar's dice: every bid costs the bidder a share z of the stake)
                   tie    Leduc's equal hands: player 1 gets a share z of the pot
                   joker  once in 1/z deals a joker lies beside the deck. The lowest hand wins then, and player 1 alone sees it"""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np
import th55_run as R
import th55_read as D

G = R.X.G
End, Chance, Decision = G.End, G.Chance, G.Decision


def kuhn(pay, tag=""):
    def dealt(a, b):
        end = lambda pot: End(pay(np.sign(a - b), pot, "end"))
        fold = lambda w: End(pay(w, 1, "fold"))
        late = Decision(0, f"{tag}{a}pb", {"fold": fold(-1), "call": end(2)})
        return Decision(0, f"{tag}{a}", {"pass": Decision(1, f"{b}p", {"pass": end(1), "bet": late}), "bet": Decision(1, f"{b}b", {"fold": fold(1), "call": end(2)})})
    return Chance([(1 / 6, dealt(a, b)) for a in range(3) for b in range(3) if a != b])


def leduc(pay, tag=""):
    def play(a, b, c, r, h, put, turn, raises, quiet):
        """h: the moves so far. put: chips of each. quiet: the last move was a check or this is the start"""
        me = (a, b)[turn]
        def move(m):
            if m == "fold":
                return End(pay(1 if turn else -1, put[turn], "fold"))
            if m == "raise":
                new = list(put)
                new[turn] = put[1 - turn] + (2, 4)[r]
                return play(a, b, c, r, h + "r", new, 1 - turn, raises + 1, False)
            level = [max(put)] * 2
            if quiet == "start":
                return play(a, b, c, r, h + "c", put, 1 - turn, raises, "checked")
            if r == 0:
                left = [2 - (k == a) - (k == b) for k in range(3)]
                return Chance([(left[k] / 4, play(a, b, k, 1, h + "c/", level, 0, 0, "start")) for k in range(3) if left[k]])
            score = lambda x: 10 if x == c else x
            return End(pay(np.sign(score(a) - score(b)), level[0], "end"))
        moves = (["fold"] if put[turn] < put[1 - turn] else []) + ["call"] + (["raise"] if raises < 2 else [])
        return Decision(turn, f"{tag if turn == 0 else ''}{me}{'' if c is None else c}:{h}", {m: move(m) for m in moves})
    return Chance([((2 * 2 if a != b else 2) / 30, play(a, b, None, 0, "", [1, 1], 0, 0, "start")) for a in range(3) for b in range(3)])


def dice(pay, tag="", sides=4):
    def play(a, b, bids):
        turn = len(bids) % 2
        moves = {}
        if bids:
            q, f = bids[-1] // sides + 1, bids[-1] % sides
            holds = sum(d == f or d == sides - 1 for d in (a, b)) >= q
            moves["liar"] = End(pay((1 if holds else -1) * (-1 if turn == 0 else 1), len(bids), "end"))      # the last bidder is the other one
        for k in range(bids[-1] + 1 if bids else 0, 2 * sides):
            moves[k] = play(a, b, (*bids, k))
        return Decision(turn, f"{tag if turn == 0 else ''}{(a, b)[turn]}:{bids}", moves)
    return Chance([(1 / sides ** 2, play(a, b, ())) for a in range(sides) for b in range(sides)])


won = lambda w, pot, how: float(w * pot)
bids = lambda w, n, how: float(w)
house = lambda z: lambda w, pot, how: w * pot + z * 2 * pot
tie = lambda z: lambda w, pot, how: w * pot + (z * 2 * pot if w == 0 else 0.0)
low = lambda w, pot, how: float(w * pot * (-1 if how == "end" else 1))
bidding = lambda z: lambda w, n, how: w - z * (n % 2)                       # player 1 has made one bid more than player 2 if their number is odd, else as many


def joker(game, usual, other):
    return lambda z: Chance([(1 - z, game(usual)), (z, game(other, "joker "))])


KNOWN = {"Kuhn poker, joker": joker(kuhn, won, low), "Kuhn poker, house": lambda z: kuhn(house(z)),
         "Leduc, joker": joker(leduc, won, low), "Leduc, house": lambda z: leduc(house(z)), "Leduc, tie-break": lambda z: leduc(tie(z)),
         "Liar's dice, joker": joker(dice, bids, lambda w, n, how: float(-w)), "Liar's dice, bids cost": lambda z: dice(bidding(z))}


def build(name, z):
    return G.Game.from_tree(KNOWN[name](z), "known")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "test":
        for g, lab, value in ((kuhn(won), "kuhn", -1 / 18), (leduc(won), "leduc", -0.085606424078), (dice(bids), "liars-dice:sides=4:dice=1-1", None)):
            a, b = G.Game.from_tree(g), G.Game.lab(lab)
            sets = [[(s.m, s.n) for s in x.side] for x in (a, b)]
            va, vb = (G.solve(x).value for x in (a, b))
            print(f"{lab}: {len(a.nodes)} nodes (the lab's {len(b.nodes)}), sets and moves the same: {sets[0] == sets[1]} {sets[0]}, value {va:.10f}, the lab's {vb:.10f}, known {value}")
        for name in KNOWN:
            g = build(name, 1e-4)
            print(name, g)
    elif what == "run":
        for name in KNOWN:
            games = {z: build(name, z) for z in (1e-2, 1e-3, 1e-4, 1e-5)}
            g = games[1e-4]
            new = [np.array([False] + [str(s.keys[k]).startswith("joker") for k in s.info[1:]]) for s in g.side]
            row = dict(game=name, nodes=len(g.nodes), runs={"0.0001": R.climb(games, new)[1e-4]})
            for a in ("pull", "uc", "quiet"):
                row["runs"]["0.0001"][a] = R.plain(games[1e-4], a, R.Q * 1e-4)
            R.add(R.X.HOME / "known.jsonl", row)
        for name, game, pay in (("Kuhn poker", kuhn, won), ("Leduc", leduc, won), ("Liar's dice", dice, bids)):
            g = G.Game.from_tree(game(pay))
            R.add(R.X.HOME / "known.jsonl", dict(game=name, nodes=len(g.nodes), runs={"0": {a: R.plain(g, a, R.Q * 1e-4) for a in ("pull", "uc", "quiet")}}))
    elif what == "read":
        rows = [json.loads(x) for x in open(R.X.HOME / "known.jsonl", encoding="utf-8")]
        out = ["| Game, change 1/10,000 | Nodes | Ladder (paid) | Its rungs done at | Half prediction's ladder (paid) | Quiet UC | UC | Plain pull |", "|---|---|---|---|---|---|---|---|"]
        n = lambda v: "over 10,000" if not np.isfinite(v) or v > R.MOST else f"{v:,.0f}"
        for r in rows:
            o = next(iter(r["runs"].values()))
            lad = [n(o[a]["there"]) + (f" ({n(R.paid(o[a]['there']))})" if np.isfinite(o[a]["there"]) else "") if a in o else "" for a in ("ladder", "ladder-half")]
            out.append(f"| {r['game']} | {r['nodes']:,} | {lad[0]} | {', '.join(str(t) for t, _ in o['ladder']['rungs']) if 'ladder' in o else ''} | {lad[1]} | " + " | ".join(n(o[a]["there"]) for a in ("quiet", "uc", "pull")) + " |")
        print("\n".join(out))
        (R.X.RESULTS / "th55-known.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
