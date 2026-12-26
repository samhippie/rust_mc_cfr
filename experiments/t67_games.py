"""Topic 67, part 1: the built games, their exact play and their error from the closed form. Plain Python, so that both environments can import it

    python experiments/t67_games.py          writes HOME/games/*.json (the format of t29_views.py, which the trainer reads) and prints the list with its counts

Two questions. In each, player 1 holds a strong or a weak hand. Strong always bets (no place to decide), weak gives up or bluffs. Player 2 sees the bet and the question, not the hand, and folds or calls.
To player 1: giving up -a, a fold +a, a called bet +1 with the strong hand and -1 with the weak one. With s the chance of the strong hand: right call 2a/(1+a), right bluff s(1-a) / ((1-s)(1+a)) of the weak hands.

  CELLS    the seldom question: cost a, chance s of the strong hand, the question's share of all games, and the learner's pull. B is A's game with another pull
  COMMON   the common question: alike (a = 0.777, s = 0.5: call 87.5%, bluff 12.5%) or low (a = 1/15, s = 0.1: call 12.5%, bluff 10%)
  PLACES   0 player 1 with the weak hand, common question (action 0 gives up, 1 bluffs); 1 player 2 after a bet, common question (0 folds, 1 calls); 2 and 3 the same in the seldom one
  INPUTS   one-hot: seat (2), question (2), own hand (2: strong, weak; both 0 for player 2, who has none)
  LEAVES   of a question, in this order: strong and fold, strong and call, weak gives up, weak bluffs and fold, weak bluffs and call; the common question first
"""

import json
import sys

import t67_core as C

GAMES, RANGE = 49_880, 2.0
CELLS = {"A": dict(a=0.6, strong=4.8e-5, share=0.5, pull=0.045), "B": dict(a=0.6, strong=4.8e-5, share=0.5, pull=0.1), "C": dict(a=0.85, strong=1.48e-4, share=0.5, pull=0.045),
         "D": dict(a=0.6, strong=4.8e-3, share=0.5, pull=0.045), "E": dict(a=0.6, strong=0.5, share=4.8e-5, pull=0.045)}
COMMON = {"alike": (0.777, 0.5), "low": (1 / 15, 0.1)}                     # a, chance of the strong hand
GAME_OF = {"B": "A"}                                                        # cells that differ in the pull alone
ALL = [("A", "alike"), ("C", "alike"), ("D", "alike"), ("E", "alike"), ("A", "low")]
WEAK, AFTER_BET = 0, 1                                                     # place within a question
STRONG_LEAVES, BLUFF_LEAVES = (5, 6), (8, 9)                               # of the seldom question


def right(a, s):
    """(call, bluff) at exact play"""
    return 2 * a / (1 + a), s * (1 - a) / ((1 - s) * (1 + a))


def error(call, bluff, a, s):
    """What best answers to both sides gain in one question, given that it is asked, over the range"""
    one = s * (call + (1 - call) * a) + (1 - s) * max(-a, -call + (1 - call) * a)
    folds = s * a + (1 - s) * (bluff * a - (1 - bluff) * a)
    calls = s + (1 - s) * (-bluff - (1 - bluff) * a)
    return (one - min(folds, calls)) / RANGE


def questions(cell, common):
    """((share, a, s) of the common question, the same of the seldom one)"""
    c = CELLS[cell]
    return (1 - c["share"], *COMMON[common]), (c["share"], c["a"], c["strong"])


def errors(cell, common, policy):
    """(whole game, common question if asked, seldom question if asked); policy: chance of action 1 at the four places"""
    (k0, a0, s0), (k1, a1, s1) = questions(cell, common)
    e0, e1 = error(policy[1], policy[0], a0, s0), error(policy[3], policy[2], a1, s1)
    return k0 * e0 + k1 * e1, e0, e1


def exact(cell, common):
    """Chance of action 1 at the four places"""
    out = []
    for _, a, s in questions(cell, common):
        call, bluff = right(a, s)
        out += [bluff, call]
    return out


def value(cell, common):
    """Player 1's payoff at exact play: player 2 always folds, player 1 bluffs rightly"""
    return sum(k * (s * a + (1 - s) * (2 * right(a, s)[1] - 1) * a) for k, a, s in questions(cell, common))


def counts(cell):
    """A pass at exact play, seldom question: how often it is asked, strong hands, weak hands, right bluffs"""
    c = CELLS[cell]
    n = GAMES * c["share"]
    return n, n * c["strong"], n * (1 - c["strong"]), n * (1 - c["strong"]) * right(c["a"], c["strong"])[1]


def name(cell, common):
    return f"t67_{GAME_OF.get(cell, cell)}_{common}"


def path(cell, common):
    return C.HOME / "games" / (name(cell, common) + ".json")


def build(cell, common):
    chance, value_, own = [], [], []
    for q, (k, a, s) in enumerate(questions(cell, common)):
        slot = lambda place, action: 2 * (2 * q + place) + action           # noqa: B023, E731
        for hand, first, second, pays in ((s, None, 0, a), (s, None, 1, 1.0), (1 - s, 0, None, -a), (1 - s, 1, 0, a), (1 - s, 1, 1, -1.0)):
            chance.append(k * hand)
            value_.append(pays)
            own.append([[] if first is None else [slot(WEAK, first)], [] if second is None else [slot(AFTER_BET, second)]])
    # seat 1, seat 2, common, seldom, strong, weak
    inputs = [[1, 0, 1, 0, 0, 1], [0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 1], [0, 1, 0, 1, 0, 0]]
    return dict(game=name(cell, common), actions=2, player=[0, 1, 0, 1], before=[-1] * 4, legal=[[0, 1]] * 4, inputs=inputs, chance=chance, value=value_, own=own)


def write():
    for cell, common in ALL:
        p, text = path(cell, common), json.dumps(build(cell, common))
        if p.exists():
            assert p.read_text() == text, f"{p} is there and says something else"
        else:
            C.write(p, text)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.begin("games")
    write()
    print("cell  common  pull   seldom: asked a pass  strong hands  weak hands  right bluffs   right call, bluff (seldom)   (common)")
    for cell, common in [(c, "alike") for c in CELLS] + [("A", "low")]:
        n, strong, weak, bluffs = counts(cell)
        x = exact(cell, common)
        print(f"{cell:5} {common:6} {CELLS[cell]['pull']:6} {n:20.2f} {strong:13.3f} {weak:11.1f} {bluffs:13.3f}   {x[3]:.4f}, {x[2]:.3e}            {x[1]:.4f}, {x[0]:.4f}")
