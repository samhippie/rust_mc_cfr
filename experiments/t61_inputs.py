"""Topic 61, arms s and w: the learner's files with two more inputs at each place, the chance to win and to tie with this hand on this board

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/t61_inputs.py          -> HOME/games-s, HOME/games-w (as HOME/games, but for `inputs`), HOME/inputs.csv; then the checks

s   Over the cards the other player can still hold, each equally likely: the share that this hand beats at a showdown, and the share that it ties with. Before the board is known, the mean over the boards
    that are still possible. With one suit and no replacement a hand and a board leave three cards, a hand alone four boards times three cards.
    Who wins comes from the learner's file: the sign of the payoff at every showdown with these cards.
w   The same pairs in the wrong places: among the places of one player and one round, one random order a game (random.Random("topic 61, wrong hands, GAME")). Both seeds of a run get the same.
    Then (amendment 16) every place that got its own pair again swaps with a random place where the swap leaves neither with its own. Where there is none left, one pair is the right one at more than half of
    the group's places, and as few as possible keep theirs: twice their number less the size of the group.

CHECKS   ends    at every place of every game: all ends of the game that pass through it and come to a showdown, each deal of the other card and the board once, counted. Nothing of the way above is used
         rules   the same from the game's rules, with the program's own rule for the strength of a hand (`strength` in src/lab/games/poker.rs, its random table included) written in Python
         by hand three places of the first game, with the order of the cards beside them
"""

import json
import random
import sys
from collections import Counter
from fractions import Fraction

sys.dont_write_bytecode = True
import t61_core as C

RANKS, ROUNDS = 5, 2


def cards(x):
    """(player, round, own card, board or None) of a place, from its inputs as t29_views.poker writes them"""
    one = lambda v: v.index(1) if 1 in v else None                          # noqa: E731
    return x[0], one(x[1:3]), one(x[3:8]), one(x[8:13])


def showdowns(g):
    """(card of player 1, card of player 2, board) -> 1, 0 or -1 for player 1"""
    A, at, out = g["actions"], [cards(x) for x in g["inputs"]], {}
    for v, own in zip(g["value"], g["own"]):
        last = [o[-1] for o in own if o]
        if len(last) == 2 and all(z % A for z in last) and all(at[z // A][1] == ROUNDS - 1 for z in last):       # nobody folded, both decided in the last round
            (_, _, one, board), (_, _, two, same) = (at[z // A] for z in last)
            assert at[last[0] // A][0] == 0 and at[last[1] // A][0] == 1 and board == same is not None
            sign = (v > 0) - (v < 0)
            assert out.setdefault((one, two, board), sign) == sign
    assert set(out) == {(a, b, c) for a in range(RANKS) for b in range(RANKS) for c in range(RANKS) if len({a, b, c}) == 3}
    return out


def strength(beats, player, own, board):
    """(share won, share tied) as fractions"""
    boards = [b for b in range(RANKS) if b != own] if board is None else [board]
    parts = []
    for b in boards:
        others = [c for c in range(RANKS) if c not in (own, b)]
        signs = [beats[own, c, b] if player == 0 else -beats[c, own, b] for c in others]
        parts.append((Fraction(sum(s > 0 for s in signs), len(others)), Fraction(sum(s == 0 for s in signs), len(others))))
    return tuple(sum(p[k] for p in parts) / len(parts) for k in (0, 1))


def pairs(g):
    beats = showdowns(g)
    return [strength(beats, p, own, board) for p, _, own, board in map(cards, g["inputs"])]


def wrong(g, right):
    """The pairs in the wrong places; and which place each one came from"""
    source, draw = list(range(len(right))), random.Random(f"topic 61, wrong hands, {g['game']}")
    for player in (0, 1):
        for r in range(ROUNDS):
            here = [i for i, x in enumerate(g["inputs"]) if cards(x)[:2] == (player, r)]
            mixed = here[:]
            draw.shuffle(mixed)
            for i, j in zip(here, mixed):
                source[i] = j
            for i in here:
                if right[source[i]] == right[i] and (fit := [j for j in here if right[source[j]] != right[i] != right[j]]):
                    j = draw.choice(fit)
                    source[i], source[j] = source[j], source[i]
            most = max(Counter(right[i] for i in here).values(), default=0)
            assert sum(right[source[i]] == right[i] for i in here) == max(0, 2 * most - len(here))
    assert sorted(source) == list(range(len(right)))
    return [right[j] for j in source], source


# ---------------------------------------------------------------- the checks


def from_ends(g):
    """Every place's pair, counted over the ends of the game"""
    A, deals = g["actions"], [{} for _ in g["player"]]
    show = [any(x[1 + r] for r in (ROUNDS - 1,)) for x in g["inputs"]]
    for v, own in zip(g["value"], g["own"]):
        if not own[0] or not own[1] or any(o[-1] % A == 0 or not show[o[-1] // A] for o in own):
            continue
        for p in (0, 1):
            other, board = own[1 - p][-1] // A, own[p][-1] // A
            deal = tuple(g["inputs"][other][3:8]), tuple(g["inputs"][board][8:13])       # the other's card and the board
            for z in own[p]:
                deals[z // A][deal] = v if p == 0 else -v
    return [(Fraction(sum(v > 0 for v in d.values()), len(d)), Fraction(sum(v == 0 for v in d.values()), len(d))) for d in deals], [len(d) for d in deals]


def mix(words):
    """src/lab/tree.rs"""
    all_, h = (1 << 64) - 1, 0x243F6A8885A308D3
    for w in words:
        h = ((h ^ w) + 0x9E3779B97F4A7C15) & all_
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & all_
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & all_
        h ^= h >> 31
    return h


def from_rules(table):
    """The showdowns by the rules: with a table a random strength for each card and board, else the higher card (one suit without replacement: a card never equals the board)"""
    power = (lambda c, b: mix([table, c, b])) if table is not None else lambda c, b: c
    return {(one, two, b): (power(one, b) > power(two, b)) - (power(one, b) < power(two, b)) for one in range(RANKS) for two in range(RANKS) for b in range(RANKS) if len({one, two, b}) == 3}


def show(g, table):
    """Three places of a game: before the board, on the board with a middling hand, and a hand that can't lose"""
    beats, right = showdowns(g), pairs(g)
    at = [cards(x) for x in g["inputs"]]
    order = {b: sorted((c for c in range(RANKS) if c != b), key=lambda c: sum(beats[c, d, b] > 0 for d in range(RANKS) if d not in (b, c))) for b in range(RANKS)}
    print("  cards on each board, the weakest first: " + "; ".join(f"board {b}: {' '.join(map(str, order[b]))}" for b in order))
    picks = [next(i for i, x in enumerate(at) if x[1] == 0 and x[0] == 1), next(i for i, x in enumerate(at) if x[1] == 1 and x[0] == 0 and 0 < right[i][0] < 1), next(i for i, x in enumerate(at) if x[1] == 1 and x[0] == 1 and right[i][0] == 1)]
    for i in picks:
        p, r, own, board = at[i]
        moves = "".join("-cr"[1 * a + 2 * b] for a, b in zip(g["inputs"][i][13::2], g["inputs"][i][14::2]))
        print(f"  place {i}: player {p + 1}, round {r + 1}, card {own}, board {'not known' if board is None else board}, moves so far {moves}, legal {['fold', 'call', 'raise'][3 - len(g['legal'][i]):]}: wins {right[i][0]}, ties {right[i][1]}")


def main():
    import csv
    rows, table = [], {int(r["seed"]): r["table"] for r in csv.DictReader(open(C.TABLE)) if r["dropped"] == ""}
    fine = []

    def one(seed):
        g = json.loads(C.json_of(seed).read_text())
        right = pairs(g)
        other, source = wrong(g, right)
        count, deals = from_ends(g)
        number = int(table[seed]) if table[seed] != "none" else None
        good = dict(ends=count == right, rules=from_rules(number) == showdowns(g))
        fine.append(all(good.values()))
        for folder, x in (("games-s", right), ("games-w", other)):
            out = C.json_of(seed, folder)
            out.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(g | dict(inputs=[a + [float(w), float(t)] for a, (w, t) in zip(g["inputs"], x)]))
            if not out.exists() or out.read_text() != text:
                out.write_text(text)
            back = json.loads(out.read_text())
            assert {k: v for k, v in back.items() if k != "inputs"} == {k: v for k, v in g.items() if k != "inputs"} and [x[:-2] for x in back["inputs"]] == g["inputs"]
        fold = [i for i, legal in enumerate(g["legal"]) if 0 in legal]
        rows.append(dict(seed=seed, table=table[seed], places=len(right), values=len(set(right)), ties=sum(t > 0 for _, t in right), sure_with_fold=sum(right[i][0] + right[i][1] == 1 for i in fold), strong_not_sure=sum(right[i][0] > 0.8 and right[i][0] + right[i][1] < 1 for i in fold),
                         same_place=sum(i == j for i, j in enumerate(source)), same_pair=sum(a == b for a, b in zip(right, other)), sure_told_so=sum(right[i][0] + right[i][1] == 1 and sum(other[i]) == 1 for i in fold), deals=f"{min(deals)}-{max(deals)}", by_ends=good["ends"], by_rules=good["rules"]))
        if seed == C.draws()[0]:
            print(f"{g['game']}")
            show(g, number)

    C.in_turns(C.draws(), one, 5)
    with open(C.HOME / "inputs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print((C.HOME / "inputs.csv").read_text())
    print("ok" if all(fine) else "FAIL")
    return all(fine)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter("inputs")
    good = main()
    meter.write()
    sys.exit(not good)
