"""T56, looked at after the lines were read (nothing here counts for a line).
    th56_after.py test      where the misses sit, how many readings are repeats, the reading times the trial's 1.08, the online gap by medians
    th56_after.py online    one step in Lan, Nemirovski, Shapiro 2012 by simulation: f(x) = x^2/2 on [-1, 1], noise 1, steps 1/sqrt(N)"""
import sys

import numpy as np

import th56_read as R


def test():
    d = R.load("test")
    m = d[d.group.isin(["small", "large"]) & d.look.isin(R.LOOKS) & ~d.settled].copy()
    m["l"] = R.logs(m, "told")
    m["out"] = m.l.abs() > np.log(1.5)
    for arm in ("today", "ci", "es"):
        x = m[m.arm == arm]
        one = x.drop_duplicates(["game", "seed", "visited"])
        print(f"\n{arm}: outside 1.5 times {x.out.sum()} of {len(x)}. Different readings only (small trees repeat one at the first looks): {one.out.sum()} of {len(one)}, within {1 - one.out.mean():.1%}")
        print(x.groupby("family").agg(readings=("out", "size"), outside=("out", "sum"), typical_miss=("l", lambda v: np.exp(v.abs().median()))).round(2).to_string())
        rest = x[x.family != "duel"]
        print(f"without the duels within 1.5 times: {1 - rest.out.mean():.1%} of {len(rest)}")
        moved = x.l + np.log(1.08)
        print(f"reading times 1.08 (from the trial): within 1.5 times {(moved.abs() <= np.log(1.5)).mean():.1%}, miss by look", [round(float(np.exp(moved[x.look == k].abs().median())), 2) for k in R.LOOKS])
        print("online gap over error, medians by look", [round(float((x[x.look == k].online / x[x.look == k].error).median()), 2) for k in R.LOOKS])
    x = m[m.arm == "today"]
    r = x.error / x.told
    one = ~x.duplicated(["game", "seed", "visited"])
    print(f"\nband 0.8 to 1.5, different readings only: {((r >= R.LOW) & (r <= R.HIGH))[one].mean():.1%}")
    print("today, games with a reading outside, lowest and highest reading over error")
    print(np.exp(x[x.game.isin(x[x.out].game)].groupby("game").l.agg(["min", "max"])).round(2).to_string())
    print(f"usual bound over error, without a factor, median {np.exp(np.log(x.bound / x.error).median()):.1f}")
    big = d[(d.arm == "today") & (d.look == 30) & d.group.isin(["large", "huge"])].groupby("game", sort=False).median(numeric_only=True)
    for name, v in (("exact scoring over reading", big.sec_score / big.sec_read), ("fresh samples over reading", big.sec_fresh / big.sec_read), ("exact scoring in visits", big.sec_score / (big.sec_run / 30))):
        print(f"{name}: {v.min():.3g} to {v.max():.3g}, median {v.median():.3g} ({len(v)} large and huge trees)")


def online():
    r = np.random.default_rng(1_119_990)
    for N in (100, 1000, 10000):
        M, g = 4000, 1 / np.sqrt(N)
        x, noisy, true, c, cost = (np.zeros(M) for _ in range(5))
        for _ in range(N):
            xi = r.normal(size=M)
            noisy, true, c, cost = noisy + x + xi, true + x, c - x * x / 2, cost + x * x / 2 + xi * x      # F - G x = f - g x = -x^2/2
            x = np.clip(x - g * (x + xi), -1, 1)
        low, valid = (c - np.abs(noisy)) / N, (c - np.abs(true)) / N
        s = np.sqrt(N)
        print(f"N {N}, all times sqrt N: lower bound from the run's own numbers {low.mean() * s:.3f}, from the true ones {valid.mean() * s:.3f}, difference {(low - valid).mean() * s:.3f} +- {2 * (low - valid).std() / np.sqrt(M) * s:.3f}; the optimum is 0")


if __name__ == "__main__":
    {"test": test, "online": online}[sys.argv[1]]()
