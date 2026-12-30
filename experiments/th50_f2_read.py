"""F2, the reader. The lines are the review's (topics/theory/side-1/review-batch.md, section 5), the choices F2.md's.

    th50_f2_read.py groups test       the three groups by the exact solutions, before any run
    th50_f2_read.py lines  test       the lines, and what has none
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

HOME = "F:/claude-hdd-scratch/theory/F2"
CAP, CARE = 300000, 100000
GROUPS = ["never right (0)", "rarely right (up to 0.1)", "often right (above 0.1)"]


def band(v):
    """median and its order-statistic band of at least 95%"""
    v = np.sort(np.asarray(v, float))
    n, k = len(v), 0
    while binom.cdf(k, n, 0.5) <= 0.025:
        k += 1
    return (float(np.median(v)), v[k - 1], v[n - k]) if k else (float(np.median(v)) if n else np.nan, -np.inf, np.inf)


def say(v):
    return "{:.2f} [{:.2f}, {:.2f}] n = {}".format(*band(v), len(v)) if len(v) else "no game"


def files(kind, step):
    parts = [""] if step == "sort" else range(6 if kind == "test" else 4)
    return pd.concat([pd.read_csv(f"{HOME}/{kind}-{b}-{step}{k}.csv") for b in ("stash", "aside") for k in parts], ignore_index=True)


def sorted_games(kind):
    d = files(kind, "sort")
    share = (d["least"] + d["most"]) / 2                                       # the same in all solutions, or the middle
    d["group"] = [GROUPS[0] if x < 1e-9 else GROUPS[1] if x <= 0.1 else GROUPS[2] for x in share]
    d["right"], d["wide"] = share, d["most"] - d["least"]
    return d


def groups(kind):
    d = sorted_games(kind)
    print(pd.crosstab(d["group"], d["builder"], margins=True).to_string())
    print("largest error of a solution", d["conv"].max(), "| games whose right share isn't the same in all solutions:", int((d["wide"] > 1e-7).sum()))
    print(d.loc[d["wide"] > 1e-7, ["builder", "seed", "price", "least", "most", "group"]].to_string() if (d["wide"] > 1e-7).any() else "")
    print("right shares above 0:", {b: np.round(np.sort(x.loc[x["right"] > 1e-9, "right"].to_numpy()), 4).tolist() for b, x in d.groupby("builder")})
    return d


def lines(kind):
    d = sorted_games(kind)
    for step, names in (("plain", dict(passes="plain", at100="at100")), ("uc", dict(passes="uc")), ("care", dict(share="share", care="care", look="look"))):
        d = d.merge(files(kind, step).rename(columns=names)[["builder", "seed", *names.values()]], on=["builder", "seed"], validate="one_to_one")
    d["starts"] = d["share"] <= 0.1                                            # the look says: rare, so begin again with the careful start
    d["look"] = np.where(d["starts"], d["look"], d["plain"])
    lost, inf = np.isinf(d["look"]), np.inf
    top = np.where(d["starts"], CARE + 100, CAP)                               # a look that isn't done took more than this
    # every unfinished run counts against the answer that is tested
    d["uc_yes"] = np.where(lost, 0, d["uc"].clip(upper=CAP) / d["look"])
    d["uc_no"] = np.where(np.isinf(d["uc"]), inf, d["uc"] / np.where(lost, top, d["look"]))
    d["plain_yes"] = np.where(~d["starts"], 1, np.where(lost, 0, d["plain"].clip(upper=CAP) / d["look"]))
    d["plain_no"] = np.where(~d["starts"], 1, np.where(np.isinf(d["plain"]), inf, d["plain"] / np.where(lost, top, d["look"])))
    g = {k: d[d["group"] == k] for k in GROUPS}
    small, others = g[GROUPS[1]], (GROUPS[0], GROUPS[2])
    enough = {k: len(x) >= 15 for k, x in g.items()}
    print("LINE, rarely right: UC over look, above 2 yes, below 1 no:", say(small["uc_yes"]), "" if (small["uc_yes"] == small["uc_no"]).all() else "| read against no: " + say(small["uc_no"]))
    for k in others:
        print(f"LINE, {k}: plain over look, above 0.6 yes, below 0.6 no:", say(g[k]["plain_yes"]), "" if (g[k]["plain_yes"] == g[k]["plain_no"]).all() else "| read against no: " + say(g[k]["plain_no"]))
    yes = [enough[GROUPS[1]] and band(small["uc_yes"])[1] > 2, *(enough[k] and band(g[k]["plain_yes"])[1] > 0.6 for k in others)]
    no = [enough[GROUPS[1]] and band(small["uc_no"])[2] < 1, *(enough[k] and band(g[k]["plain_no"])[2] < 0.6 for k in others)]
    print("part by part:", ["yes" if y else "NO" if n else "undecided" if enough[k] else "no verdict, too few games" for y, n, k in zip(yes, no, (GROUPS[1], *others))])
    print("ANSWER:", "YES" if all(yes) else "NO" if any(no) else "UNDECIDED" if all(enough.values()) else "NO VERDICT")
    print("\nNo line from here on.")
    for k, x in g.items():
        for b, y in [("both", x), *x.groupby("builder")]:
            r = lambda a, c: say((y[a].clip(upper=CAP) / y[c].clip(upper=CAP)))
            print(f"{k:26} {b:6} n {len(y):3} | median passes plain {y['plain'].median():.0f}, careful {y['care'].median():.0f}, look {y['look'].median():.0f}, UC {y['uc'].median():.0f}"
                  f" | not done {[int(np.isinf(y[a]).sum()) for a in ('plain', 'care', 'look', 'uc')]} | look says rare {int(y['starts'].sum())}"
                  f" | plain/careful {r('plain', 'care')} | plain/look {r('plain', 'look')} | UC/look {r('uc', 'look')} | plain/UC {r('plain', 'uc')}")
    print("done within the 100 passes, but begun again:", int(((d["plain"] <= 100) & d["starts"]).sum()))
    print("the look's mean share:", {k: np.round(np.sort(x["share"].to_numpy()), 3).tolist() for k, x in g.items()})
    return d


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    dict(groups=groups, lines=lines)[sys.argv[1]](sys.argv[2])
