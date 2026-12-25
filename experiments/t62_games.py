"""Topic 62, "The question that is seldom asked": the built games, their exact play and the error of one copy, from the closed form. Plain Python, so that both environments can import it

    python experiments/t62_games.py          writes HOME/games/*.json (the format of t29_views.py, which the trainer reads) and prints the list

One copy of the game: player 1 holds a strong or a weak hand, half each. Strong always bets, weak bluffs or gives up. Player 2 sees the bet and calls or folds. Giving up costs player 1 `a`, a fold brings `a`,
a called bet 1 to the better hand. Right: call 2a/(1+a), bluff (1-a)/(1+a) of the weak hands. Chance picks the copy; the rare one comes with chance `share_of_rare`, so that it sees `bluffs` a pass of 49,880
games at exact play. The strong hand is no place to decide.

  KINDS    same: both copies with a = 0.777. opposite: the common copy has a = 1/15 (call 12.5%, bluff 87.5%). cost96, cost90, cost33: the rare copy has
           a = 0.96 (P4), 0.9 (P5) and 1/3 (beside P4), and only the rare copy changes, as in t62_imitation.py
  PLACES   0 player 1 with the weak hand, common copy (action 0 gives up, 1 bluffs); 1 player 2 after a bet, common copy (0 folds, 1 calls); 2 and 3 the same in the rare copy
  INPUTS   one-hot: seat (2), copy (2), own hand (2: strong, weak; both 0 for player 2, who has none)
  LEAVES   of a copy, in this order: strong and fold, strong and call, weak gives up, weak bluffs and fold, weak bluffs and call; the common copy first
"""

import json
import os
import sys
from pathlib import Path

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t62")
GAMES, RANGE = 49_880, 2.0
PLAN = 0.777
KINDS = {"same": (PLAN, PLAN), "opposite": (1 / 15, PLAN), "cost96": (PLAN, 0.96), "cost90": (PLAN, 0.9), "cost33": (PLAN, 1 / 3)}      # a of the common copy, a of the rare one
LEVELS = (300, 10, 1, 0.3, 0.1)
WEAK, AFTER_BET = 0, 1                                                     # place within a copy
BLUFFS = (3, 4)                                                            # leaves of a copy in which the weak hand bluffs


def right(a):
    """(call, bluff) at exact play"""
    return 2 * a / (1 + a), (1 - a) / (1 + a)


def share_of_rare(kind, bluffs):
    return bluffs / (GAMES * 0.5 * right(KINDS[kind][1])[1])


def visits_of(kind, bluffs):
    """How often a pass player 2 is asked in the rare copy at exact play"""
    return GAMES * share_of_rare(kind, bluffs) * 0.5 * (1 + right(KINDS[kind][1])[1])


def gains(call, bluff, a):
    """What a best answer of player 1 to `call` and one of player 2 to `bluff` gain over exact play, given that this copy is played, in payoffs"""
    value = 0.5 * a - 0.5 * a * (1 - 2 * right(a)[1])                       # of exact play: player 2 always folds, player 1 bluffs rightly
    strong, weak = call + (1 - call) * a, max(-a, -call + (1 - call) * a)
    folds = 0.5 * a + 0.5 * (bluff * a - (1 - bluff) * a)
    calls = 0.5 + 0.5 * (-bluff - (1 - bluff) * a)
    return 0.5 * (strong + weak) - value, value - min(folds, calls)


def error(call, bluff, a):
    """Both gains over the range: the copy's part of NashConv, given that it is played"""
    return sum(gains(call, bluff, a)) / RANGE


def errors(kind, policy):
    """(common, rare); policy: chance of action 1 at the four places"""
    return tuple(error(policy[2 * c + AFTER_BET], policy[2 * c + WEAK], KINDS[kind][c]) for c in (0, 1))


def exact(kind):
    """Chance of action 1 at the four places"""
    out = []
    for a in KINDS[kind]:
        call, bluff = right(a)
        out += [bluff, call]
    return out


def name(kind, bluffs):
    return f"t62_{kind}_{str(bluffs).replace('.', 'p')}"                     # no other dot in the name


def path(kind, bluffs):
    return HOME / "games" / (name(kind, bluffs) + ".json")


def build(kind, bluffs):
    k, chance, value, own = share_of_rare(kind, bluffs), [], [], []
    for c, (part, a) in enumerate(zip((1 - k, k), KINDS[kind])):
        slot = lambda place, action: 2 * (2 * c + place) + action           # noqa: B023, E731
        for first, second, pays in ((None, 0, a), (None, 1, 1.0), (0, None, -a), (1, 0, a), (1, 1, -1.0)):
            chance.append(part / 2)
            value.append(pays)
            own.append([[] if first is None else [slot(WEAK, first)], [] if second is None else [slot(AFTER_BET, second)]])
    # seat 1, seat 2, common, rare, strong, weak
    inputs = [[1, 0, 1, 0, 0, 1], [0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 1], [0, 1, 0, 1, 0, 0]]
    return dict(game=name(kind, bluffs), actions=2, player=[0, 1, 0, 1], before=[-1] * 4, legal=[[0, 1]] * 4, inputs=inputs, chance=chance, value=value, own=own)


ALL = [(k, h) for k in ("same", "opposite") for h in LEVELS] + [(k, 0.3) for k in ("cost96", "cost90", "cost33")]


def write():
    for kind, h in ALL:
        p, text = path(kind, h), json.dumps(build(kind, h))
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            assert p.read_text() == text, f"{p} is there and says something else"
            continue
        q = p.with_suffix(".tmp")
        q.write_text(text)
        os.replace(q, p)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    write()
    print("game                 chance of rare   bluffs  visits of player 2 a pass   right call, bluff (rare)   (common)")
    for kind, h in ALL:
        r = [right(a) for a in KINDS[kind]]
        print(f"{name(kind, h):20} {share_of_rare(kind, h):14.3e} {h:8} {visits_of(kind, h):12.1f}                 {r[1][0]:.4f}, {r[1][1]:.4f}            {r[0][0]:.4f}, {r[0][1]:.4f}")
