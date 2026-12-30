"""T56, proof 7 (A2) by numbers: the floor in the time mean for many places, without any condition on how the places' sums compare.
Card games: each player gets one of 3 cards and has one choice of 2 moves, random payoffs, stakes of the cards up to 10,000 times apart. Plain regret matching, plain averages, players in turn, exact regrets.
Checks, for every game: (a) t x error >= sum over places of rho x phi(play) at every turn; (b) sum of t x error >= floor - 4 sum over places of rho_T max|D|; (c) t x error <= sum over places of rho"""
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(1_116_052)
C, T, N = 3, 4000, 60


def polytope(M):
    """max over x (C cards x 2 moves) of the sum over the other's cards of the least of M's entries: matrices for linprog, variables x, v"""
    n = 2 * C
    A = np.hstack([-M.T, np.repeat(np.eye(C), 2, 0)])                      # v_j <= x M[:, (j, b)]
    E = np.hstack([np.repeat(np.eye(C), 2, 0).T, np.zeros((C, C))])
    return A, np.zeros(n), E, np.ones(C), [(0, 1)] * n + [(None, None)] * C


def solve(M):
    """the maximizer's play, or None if it isn't the only one"""
    A, b, E, e, box = polytope(M)
    c = np.r_[np.zeros(2 * C), -np.ones(C)]
    s = linprog(c, A, b, E, e, box, method="highs")
    A, b = np.vstack([A, c]), np.r_[b, s.fun + 1e-9 * np.abs(M).max()]
    ends = [linprog(np.r_[k * np.eye(2 * C)[2 * i], np.zeros(C)], A, b, E, e, box, method="highs").x[2 * i] for i in range(C) for k in (1, -1)]
    x = np.array(ends).reshape(C, 2)
    return None if np.ptp(x, 1).max() > 1e-4 else np.c_[x.mean(1), 1 - x.mean(1)]


def main():
    slack, ratio, apart, square, rows, mixed_games = [], [], [], [], 0, 0
    while rows < N:
        stake = 10 ** rng.uniform(-2, 2, (C, 1, 1, 1)) * 10 ** rng.uniform(-2, 2, (1, C, 1, 1)) if rows % 2 else 10 ** rng.uniform(-2, 2, (C, 1, 1, 1))
        G = rng.dirichlet(np.ones(C * C)).reshape(C, C, 1, 1) * stake * rng.uniform(-1, 1, (C, C, 2, 2))
        M = G.transpose(0, 2, 1, 3).reshape(2 * C, 2 * C)
        M /= np.abs(M).max()
        x0, y0 = solve(M), solve(-M.T)
        if x0 is None or y0 is None:
            continue
        star = np.stack([x0, y0])
        phi0 = star.max(-1) - (star ** 2).sum(-1)
        if (phi0 > .02).sum() < 2:
            continue
        rows += 1
        play, R, bar, last = np.full((2, C, 2), .5), np.zeros((2, C, 2)), np.zeros((2, C, 2)), None
        D, most, floor, now, total, S = np.zeros((2, C, 2)), np.zeros((2, C)), 0.0, 0.0, 0.0, np.zeros((2, C))
        worst = [np.inf] * 2
        for t in range(1, T + 1):
            for p, W in ((0, M), (1, -M.T)):
                if p == 1:
                    bar[0] += play[0]                                       # each player's plays as the other met them
                else:
                    bar[1] += play[1]
                q = (W @ play[1 - p].ravel()).reshape(C, 2)
                R[p] += q - (play[p] * q).sum(1, keepdims=True)
                z = np.maximum(R[p], 0)
                n = z.sum(1, keepdims=True)
                play[p] = np.where(n > 0, z / np.where(n > 0, n, 1), .5)
            rho = np.sqrt((np.maximum(R, 0) ** 2).sum(-1))
            D += play - star                                                # sums of the plays that the sums of now give, less the solution
            most = np.maximum(most, np.sqrt((D ** 2).sum(-1)))
            error = (M @ bar[1].ravel()).reshape(C, 2).max(1).sum() + (-M.T @ bar[0].ravel()).reshape(C, 2).max(1).sum()
            phi = play.max(-1) - (star * play).sum(-1)
            worst = [min(worst[0], (error - (rho * phi).sum()) / (1 + error)), min(worst[1], (rho.sum() - error) / (1 + error))]
            total += error
            S += rho
            floor += (phi0 * rho).sum()
        lose = 4 * (rho * most).sum()
        slack.append((*worst, (total - floor + lose) / floor))
        ratio.append(total / floor)
        on = phi0 > .02
        apart.append(rho.max() / rho[on].min())
        square.append((rho[on] ** 2 / rho.max()).min())
    slack = np.array(slack)
    print(f"{N} card games with one solution and two or more mixed places, {T} turns")
    print(f"(a) smallest slack of 't x error >= sum of rho phi(play)', relative: {slack[:, 0].min():.1e}; (c) of 't x error <= sum of rho': {slack[:, 1].min():.1e}; (b) of the theorem, over the floor: {slack[:, 2].min():.2f}")
    print(f"sum of t x error over the floor: smallest {min(ratio):.2f}, middle {np.median(ratio):.2f}")
    print(f"largest rho over the smallest at a mixed place, at the end: middle {np.median(apart):.1f}, largest {max(apart):.0f}; games with more than 100 times: {sum(a > 100 for a in apart)}, the floor's ratio among them at least {min([r for r, a in zip(ratio, apart) if a > 100], default=np.nan):.2f}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
