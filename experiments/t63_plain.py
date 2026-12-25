"""Topic 63: the built games once more in plain Python, from their rules and not from the tree files

    python experiments/t63_plain.py

For each game: the solution by backward induction over 3 x 3 matrix games (the last stage first), its NashConv, and the NashConv of a strategy given as {(player, history): [3 probabilities]}.
"""

import sys
from functools import cache

import t63_lib as T
from t63_built import BUILT, GAMES


def chance_of_winning(name, L, history):
    p = .5
    for a, b in history:
        if name.startswith("settled"):
            p += L * ((a == 0 and b != 0) - (b == 0 and a != 0))
        else:
            wins = {(1, 0), (2, 1), (0, 2)}
            size = L / 4 if name.startswith("lopsided") and {a, b} == {1, 2} else L
            p += size * (((a, b) in wins) - ((b, a) in wins))
    return p


def solution(name):
    """The stages don't touch each other: every stage is played by the same 3 x 3 matrix"""
    mix = [1.0, 0, 0] if name.startswith("settled") else [1 / 9, 4 / 9, 4 / 9] if name.startswith("lopsided") else [1 / 3] * 3
    return lambda p, history: mix


def nash_conv(name, L, strategy):
    """Both best responses' payoffs added up (the game's payoffs add to 0). Player 2 doesn't see player 1's move of the running stage"""
    stages = GAMES[name][1]

    @cache
    def best(me, history):
        if len(history) == stages:
            v = 2 * chance_of_winning(name, L, history) - 1
            return v if me == 0 else -v
        other = strategy(1 - me, history)
        return max(sum(q * best(me, history + (((x, y) if me == 0 else (y, x)),)) for y, q in enumerate(other)) for x in range(3))

    return best(0, ()) + best(1, ())


def main():
    L = float((BUILT / "lead.txt").read_text())
    for name in GAMES:
        print(f"{name}: lead {L:.6f}, NashConv of the solution {nash_conv(name, L, solution(name)):.2e}, of uniform play {nash_conv(name, L, lambda p, h: [1 / 3] * 3):.6f}")


if __name__ == "__main__":
    T.settle()
    main()
