"""Follow-up F5 of side batch 2: does the pull help sampled runs? The reckoning, on one rotation with luck, worked out before any run. Page: topics/theory/side-2/F5.md in the docs repository.

    python experiments/th5f_reckon.py

One mixing place a player. X, Y: the sums' distance from the solution, across the mix. Step n is one hold of each player, player 2 after player 1:
    X <- X + k y s + s z,   y = (Y + g Dy) / S,   S = s sqrt(n)        (regret matching: the squared sum grows by each hold's squared regret, and that is mostly luck)
s: luck of a hold's regrets. k: what a full tilt of the other player changes in them, in units of s. z: luck of size 1, independent from hold to hold, or paid back: z_n = (e_n - e_{n-1}) / sqrt 2 (even draws at their best).
D holds the recent regrets: D <- m D + r, where m = (1 - p)^2, p = c / (n + 2c), so about the last n / (2c + 1) holds. g = 1 is the pull, g = 0 none, "last" is half of the last hold's regret.
The state is linear in the luck, so its spread is carried on exactly (no random numbers). Error: spread of the average play's distance, weights n^w (w = 0 plain call, w = 1 today's), summed over both players.
Turn = 2 k sqrt(N): how far the rotation has turned after N holds, in radians.
"""
import numpy as np

N = 3000


def spread(k, kind, w, even):
    """(spread of the average's distance, of the play's last distance, share of the average's variance that is luck no rule can take off)"""
    # state: X, Y, Dx, Dy, average x, average y, last luck of each player
    C = np.zeros((8, 8))
    total = 0.0
    for n in range(1, N + 1):
        S = np.sqrt(n)
        if kind == "none":
            g, m = 0.0, 0.0
        elif kind == "last":
            g, m = 0.5, 0.0
        else:
            p = kind / (n + 2 * kind)
            g, m = 1.0, (1 - p) ** 2
        total += n ** w
        for me in (0, 1):
            you, sign = 1 - me, 1 if me == 0 else -1
            A = np.eye(8)
            row = np.zeros(8)                                    # this hold's regret: the other's present play and luck
            row[you], row[2 + you] = sign * k / S, sign * k * g / S
            B = np.zeros(8)
            if even:
                row[6 + me] = -1 / np.sqrt(2)
                B[me] = B[2 + me] = 1 / np.sqrt(2)
                A[6 + me] = 0
                B[6 + me] = 1
            else:
                B[me] = B[2 + me] = 1
            # the play that is met here goes into the other's average
            A[4 + you] += n ** w * np.eye(8)[you] / S + n ** w * g * np.eye(8)[2 + you] / S
            A[me] += row
            A[2 + me] = m * np.eye(8)[2 + me] + row
            C = A @ C @ A.T + np.outer(B, B)
    return np.sqrt((C[4, 4] + C[5, 5]) / 2) / total, np.sqrt((C[0, 0] + C[1, 1]) / 2 / N)


if __name__ == "__main__":
    turns = (1, 2, 4, 8, 16, 32, 64)
    kinds = ("last", 23, 5, 2, 1)
    for even in (False, True):
        for w in (0, 1):
            print(f"\nluck {'paid back in the next hold' if even else 'independent'}, average weighed by n^{w}: spread of the average over that without a pull (swing of the sums over that without)")
            print("turn    " + "".join(f"{('c=' + str(x)) if x != 'last' else 'half last':>16}" for x in kinds) + "    none: average x k sqrt(N), swing")
            for turn in turns:
                k = turn / 2 / np.sqrt(N)
                a, b = spread(k, "none", w, even)
                line = [spread(k, x, w, even) for x in kinds]
                print(f"{turn:5}   " + "".join(f"{f'{x / a:.2f} ({y / b:.2f})':>16}" for x, y in line) + f"    {a * k * np.sqrt(N):.2f}, {b:.3f}")
