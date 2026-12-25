"""Topic 56, step 2: chance with the large games left as they are. Reads results/t56-errors.csv and t56-small-errors.csv.

t56_small_tables.py shuffles the recipes in the large games, too, each game on its own. That removes the large games' agreement with each other, so its band is too narrow
for the question "do small games say anything about the large ones?". Here only the small games are shuffled, each on its own. Run: python experiments/t56_small_chance.py"""
import itertools, math, pathlib
import numpy as np, pandas as pd

R = pathlib.Path(__file__).resolve().parent.parent / "results"
PAIRS, LIMIT, SHUFFLED = list(itertools.combinations(range(8), 2)), math.log(1.25), 2000
SHARE = [-1, 1, 1, -1, 1, -1, -1, 1]


def errors(t):
    return np.stack([g.pivot(index="recipe", columns="seed", values="error").to_numpy() for _, g in t.groupby("game", sort=False)])


def share(large, v, same):
    m, out = large.mean(2), []
    for i in range(8):
        d = [(x, y) for x, y in PAIRS if (not same or SHARE[x] == SHARE[y]) and abs(m[i, x] - m[i, y]) >= LIMIT and (large[i, x, 0] - large[i, y, 0]) * (large[i, x, 1] - large[i, y, 1]) > 0]
        if d:
            out.append(np.mean([(v[x] - v[y]) * (m[i, x] - m[i, y]) > 0 for x, y in d]))
    return np.mean(out)


if __name__ == "__main__":
    rng, large, small = np.random.default_rng(56), np.log(errors(pd.read_csv(R / "t56-errors.csv"))), pd.read_csv(R / "t56-small-errors.csv")
    for same in (False, True):
        for kind in ("many", "few"):
            s = np.log(errors(small[small.kind == kind])).mean(2)
            value = share(large, s.mean(0), same)
            r = np.array([share(large, np.stack([x[rng.permutation(8)] for x in s]).mean(0), same) for _ in range(SHUFFLED)])
            lo, hi = np.quantile(r, [.05, .95])
            print(f"{'same share' if same else 'all pairs':10} {kind:4} {value:.3f}; chance {r.mean():.2f} ({lo:.2f} to {hi:.2f}), as high in {np.mean(r >= value - 1e-12):.3f}")
