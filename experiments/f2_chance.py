"""Follow-up F2, step 2: what the fourth line can see. Written and run before the new runs were opened; uses topic 55's stored runs alone

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f2_chance.py

A made-up second program whose errors are really `true` times the old one's, in all games alike. A game's ln ratio of two means over two seeds each then differs from ln(true) by chance as much as one run does:
the old runs' difference between two seeds over the root of 2. Drawn: for each game such a difference of a random game, with a random sign. 4,000 made-up follow-ups each, judged by f2_verdict.judge_same.
"""
import math

import f2_verdict as V
import numpy as np


def main():
    old, rng = V.read("old"), np.random.default_rng(9)
    i = V.redrawn(10)[:2000]
    for arm in V.ARMS:
        x = V.level(old, "old", arm).unstack("seed")
        d = ((x[1] - x[2]) / math.sqrt(2)).to_numpy()
        cells = []
        for true in (1, 1.1, 1.25, 1.5, 2):
            words = []
            for _ in range(4000):
                y = math.log(true) + rng.choice(d, 10) * rng.choice((-1, 1), 10)
                low, high = np.quantile(y[i].mean(1), (0.05, 0.95))
                words.append(V.judge_same(math.exp(y.mean()), math.exp(low), math.exp(high)))
            cells.append(f"{true}: " + ", ".join(f"{w} {100 * words.count(w) / 4000:.0f}%" for w in ("agrees", "between", "doesn't")))
        print(f"arm {arm}, one run's spread {math.sqrt((d ** 2).mean()):.2f} in ln; true ratio " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
