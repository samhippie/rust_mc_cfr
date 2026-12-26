"""Liar's dice written from OpenSpiel's rules, to pin src/game/liars_dice.rs from outside: NashConv of even play.

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/review_liars_dice.py [ITERATIONS]        (1000: about half a minute)

The rules are read from open_spiel/games/liars_dice/liars_dice.cc and .h (`liars_dice` with its defaults), not from our Rust code: one
six-sided die each, rolled one after the other; bids 0 to 11 are quantity 1 + b // 6 of face 1 + b % 6, each higher than the last;
12 is "Liar", allowed once there is a bid; a die counts for the bid if it shows its face or a 6; the bidder wins 1 if at least the
quantity is there, else the caller. A player knows the own die and every bid. OpenSpiel publishes no NashConv of even play, but two
other numbers, which this file is held to: 294,883 histories (algorithms/history_tree_test.cc) and the value -0.027131782945736 for
the first player (python/algorithms/sequence_form_lp_test.py). No strategy can prove a value outside its two best responses, so
CFR+ here has to close them around that number.

A sequence of bids is a bit mask m, bit b for bid b; its last bid is the highest bit, whose turn it is the number of bits. Per
sequence there are arrays over the dice, so one row is six infosets.
"""

import sys

import numpy as np

FACES, BIDS = 6, 12
HISTORIES, VALUE = 294_883, -0.027131782945736
M = 1 << BIDS
TURN = np.array([bin(m).count("1") % 2 for m in range(M)])
START = [0, *(1 << b for b in range(BIDS)), M]                             # sequences START[k] to START[k + 1] end in bid k - 1; none at k = 0
LIAR = BIDS                                                                # its column in a strategy

quantity, face = 1 + np.arange(BIDS) // FACES, 1 + np.arange(BIDS) % FACES
die = np.arange(1, FACES + 1)
shows = (die[None, :] == face[:, None]) | (die[None, :] == FACES)          # [bid, die]
HOLDS = shows[:, :, None].astype(int) + shows[:, None, :] >= quantity[:, None, None]      # [bid, one die, other die]; symmetric in the dice


def legal():
    """[sequence, move]: every higher bid, and "Liar" after a bid"""
    ok = np.zeros((M, BIDS + 1), bool)
    for k in range(BIDS + 1):
        ok[START[k]:START[k + 1], k:BIDS] = True
        ok[START[k]:START[k + 1], LIAR] = k > 0
    return ok


LEGAL = legal()


def even():
    return np.repeat((LEGAL / LEGAL.sum(1, keepdims=True))[:, :, None], FACES, 2)


def values(s, player, best):
    """For `player`, by sequence and own die: the value weighted by chance's and the other's reach, following s or answering best; the
    same for each move; and the own reach under s"""
    reach, own = np.zeros((M, FACES)), np.zeros((M, FACES))                # the other's, by the other's die, with chance's 1/36; the own
    reach[0], own[0] = 1 / FACES**2, 1
    mine = TURN == player
    for k in range(BIDS + 1):
        rows = slice(START[k], START[k + 1])
        for b in range(k, BIDS):
            to = slice(START[k] + (1 << b), START[k + 1] + (1 << b))
            reach[to] = np.where(mine[rows, None], reach[rows], reach[rows] * s[rows, b])
            own[to] = np.where(mine[rows, None], own[rows] * s[rows, b], own[rows])
    v, q = np.zeros((M, FACES)), np.zeros((M, BIDS + 1, FACES))
    for k in range(BIDS, -1, -1):
        rows = slice(START[k], START[k + 1])
        me = mine[rows, None]
        for b in range(k, BIDS):
            q[rows, b] = v[START[k] + (1 << b):START[k + 1] + (1 << b)]
        if k:
            bidder = np.where(HOLDS[k - 1], 1.0, -1.0)                     # what the bidder gets when called, [own die, other's die]
            called = np.where(me, reach[rows], reach[rows] * s[rows, LIAR])
            q[rows, LIAR] = np.where(me, -1, 1) * (called @ bidder.T)
        choose = np.where(LEGAL[rows, :, None], q[rows], -np.inf).max(1) if best else (q[rows] * s[rows]).sum(1)
        v[rows] = np.where(me, choose, q[rows].sum(1))                     # the other's moves are weighted in `reach` already
    return v, q, own


def best_responses(s):
    return [float(values(s, p, True)[0][0].sum()) for p in (0, 1)]


def solve(rounds):
    """CFR+: floored regrets, players in turn, the average weighted by the round"""
    regrets, total = np.zeros((M, BIDS + 1, FACES)), np.zeros((M, BIDS + 1, FACES))
    for t in range(1, rounds + 1):
        for p in (0, 1):
            s = played(regrets)
            v, q, own = values(s, p, False)
            mine = TURN == p
            regrets[mine] = np.maximum(regrets[mine] + np.where(LEGAL[:, :, None], q - v[:, None], 0)[mine], 0)
            total[mine] += t * (own[:, None] * s)[mine]
    return played(total)


def played(weights):
    n = weights.sum(1, keepdims=True)
    return np.where(n > 0, weights / np.where(n > 0, n, 1), even())


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    histories = 1 + FACES + FACES**2 * (M + int(LEGAL[:, LIAR].sum()))     # the root, the first roll, and per roll of both dice the turns and the ends
    assert histories == HISTORIES, histories
    a, b = best_responses(even())
    print(f"{histories:,} histories, as OpenSpiel's; {FACES * M:,} infosets")
    print(f"even play: best responses {a:.12f} and {b:.12f}, NashConv {a + b:.12f}")
    low, high = (lambda r: (-r[1], r[0]))(best_responses(solve(rounds)))
    print(f"after {rounds} rounds of CFR+ the first player's value lies in [{low:.9f}, {high:.9f}]; OpenSpiel has {VALUE:.9f}")
    assert low <= VALUE <= high and high - low < 1e-3, "not OpenSpiel's game"
