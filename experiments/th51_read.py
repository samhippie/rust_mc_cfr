"""Topic T51 of the theory branch: reads the runs by the lines of the plan (topics/theory/side-1/T51.md in the docs repository), then prints tables.

    python experiments/th51_read.py trial|test
    python experiments/th51_read.py chance           how often the lines say yes if the truth is as in the trial, and what luck alone would do

A game's gain = geometric mean of the error with the draws as dealt over that with other draws, after 3 million nodes. Told: the same of the forecasts. Bands: 95%, t over games
for means of logarithms, exact order statistics for medians. Natural games: every one has a base of its own, so each counts once. Built: each draw counts once.
"""
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress, t as student

OUT = Path(__file__).resolve().parents[1] / "results"


def mean_band(v):
    """Of logarithms, given back as factors: (mean, low, high)"""
    v = np.asarray(v, float)
    half = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return tuple(np.exp([v.mean(), v.mean() - half, v.mean() + half]))


def median_band(v):
    """(median, low, high): the narrowest pair of order statistics k-th from below and above that holds the median with at least 95%"""
    v, n = np.sort(np.asarray(v, float)), len(v)
    k = max([j for j in range(1, n // 2 + 1) if 1 - 2 * sum(comb(n, i) for i in range(j)) / 2 ** n >= 0.95], default=0)
    return (float(np.median(v)), *((float(v[k - 1]), float(v[n - k])) if k else (np.nan, np.nan)))


def show(b, digits=2):
    return f"{b[0]:.{digits}f} ({b[1]:.{digits}f} to {b[2]:.{digits}f})"


def table(half):
    told = pd.read_csv(OUT / f"th51-told-{half}.csv").set_index("id")
    games = pd.read_csv(OUT / f"th51-games-{half}.csv").set_index("id")
    runs = pd.read_csv(OUT / f"th51-found-{half}.csv.gz")
    last = runs[runs.nodes > 0.9 * runs.nodes.max()].assign(log=lambda d: np.log(d.error.clip(lower=1e-300)))
    rows = []
    for (i, call), d in last.groupby(["id", "call"], sort=False):
        by = {arm: e.log.to_numpy() for arm, e in d.groupby("arm")}
        time = d.groupby("arm").seconds.median()
        for arm, v in by.items():
            if arm != "dealt":
                noise = np.sqrt(v.var(ddof=1) / len(v) + by["dealt"].var(ddof=1) / len(by["dealt"]))
                rows.append(dict(id=i, family=games.family[i], call=call, arm=arm, gain=by["dealt"].mean() - v.mean(), noise=noise, told=np.log(told[f"{call} dealt"][i] / told[f"{call} {arm}"][i]),
                                 error=np.exp(by["dealt"].mean()) / told.range[i], level=by["dealt"].mean() - np.log(told[f"{call} dealt"][i] * told.range[i]), time=np.log(time[arm] / time["dealt"]),
                                 bound=told.bound[i], dial=float(i.split("-")[1]) if games.name[i].startswith("built") else np.nan))
    return pd.DataFrame(rows)


def lines(d):
    """The lines of the plan"""
    pick = lambda call, arm, built=False: d[(d.call == call) & (d.arm == arm) & (d.dial.notna() == built)]
    a = pick("plain", "best")
    miss, none = abs(a.gain - a.told), abs(a.gain)
    same = abs(a.gain - np.median(a.gain))                       # the harder rival: one gain for all games, fitted to what was found
    m, lead, other = median_band(np.exp(miss)), mean_band(none - miss), mean_band(same - miss)
    yes, no = m[0] <= 1.2 and lead[1] > 1 and other[0] > 1, m[0] > 1.35 or lead[0] <= 1 or other[2] < 1
    print(f"MAIN. Natural games, plain call, best draws ({len(a)} games): typical miss {show(m)}; 'no gain' misses {show(lead)} times more, closer in {(miss < none).mean():.0%}; "
          f"'the same gain for all' {show(other)} times more: {'YES' if yes else 'NO' if no else 'UNDECIDED'}")
    b = mean_band(pick("today", "based").gain)
    print(f"S1. Natural games, today's call, best draws: gain {show(b)}: {'WORTH IT' if b[0] >= 1.25 and b[1] > 1.1 else 'NOT WORTH IT' if b[2] < 1.25 else 'UNDECIDED'}")
    c = pick("plain", "best", True)
    fit = linregress(c.told, c.gain)
    half = student.ppf(0.975, len(c) - 2) * fit.stderr
    b, ratio = (fit.slope, fit.slope - half, fit.slope + half), mean_band(c.gain - c.told)
    print(f"S2. Built games, plain call, best draws ({len(c)}): found gain grows with the foretold one with power {show(b)}, over it {show(ratio)}: "
          f"{'YES' if b[1] >= 0.75 and b[2] <= 1.33 else 'NO' if b[1] > 1.33 or b[2] < 0.75 else 'UNDECIDED'}")
    b = mean_band(pick("today", "raw").gain)
    print(f"S3. Natural games, today's call, draws by p x spread of raw payoffs: gain {show(b)}: {'USEFUL' if b[0] >= 1.1 and b[1] > 1 else 'USELESS' if b[2] < 1.1 else 'UNDECIDED'}")


def tables(d):
    pd.set_option("display.width", 200)
    print("\nGain by call and arm: found (95%), told, median, games; typical noise of one game's gain; seconds over the dealt arm's")
    for built in (False, True):
        for (call, arm), a in d[d.dial.notna() == built].groupby(["call", "arm"], sort=False):
            print(f"  {'built  ' if built else 'natural'} {call:6}{arm:6} {show(mean_band(a.gain))}  told {np.exp(a.told.mean()):.2f}  median {show(median_band(np.exp(a.gain)))}  {len(a)}  "
                  f"noise {np.exp(a.noise.median()):.2f}  miss {np.exp(abs(a.gain - a.told).median()):.2f}  correlation {np.corrcoef(a.gain, a.told)[0, 1]:.2f}  seconds {np.exp(a.time.mean()):.2f}")
    print("\nBy family (geometric means): found / told")
    d = d.assign(key=d.call + " " + d.arm)
    for family, a in d.groupby("family", sort=False):
        print(f"  {family:10}" + "  ".join(f"{k}: {np.exp(e.gain.mean()):.2f}/{np.exp(e.told.mean()):.2f}" for k, e in a.groupby("key", sort=False)))
    print("\nBuilt games by who sees the card and dial: found / told")
    for (family, dial), a in d[d.dial.notna()].groupby(["family", "dial"], sort=False):
        print(f"  {family:7} {dial:4}  " + "  ".join(f"{k}: {np.exp(e.gain.mean()):.2f}/{np.exp(e.told.mean()):.2f}" for k, e in a.groupby("key", sort=False)))
    print("\nEach natural game: error as dealt (share of the range), found over foretold error; gains found/told; r")
    for i, a in d[d.dial.isna()].groupby("id", sort=False):
        p = a[a.call == "plain"].iloc[0]
        print(f"  {i:12} {p.error:.1e} {np.exp(p.level):5.2f}  " + "  ".join(f"{k}: {np.exp(e.gain.iloc[0]):.2f}/{np.exp(e.told.iloc[0]):.2f}" for k, e in a.groupby("key", sort=False)) + f"  r {p.bound:.2f}")


def chance():
    """Made-up tests from the trial's games: families as in the test, drawn with replacement, the runs' noise added once more. Then with the forecasts dealt to the wrong games"""
    d, rng = table("trial"), np.random.default_rng(1_019_990)
    many = dict(signal=10, duel=10, leduc=8, dice=6, goofspiel=4)
    a = d[(d.call == "plain") & (d.arm == "best") & d.dial.isna()]
    b = d[(d.call == "today") & (d.arm == "based") & d.dial.isna()]
    for name, mixed in (("as in the trial", False), ("forecasts dealt to the wrong games", True)):
        out = []
        for _ in range(2000):
            i = np.concatenate([rng.choice(np.flatnonzero(a.family == f), n) for f, n in many.items()])
            gain, told = a.gain.to_numpy()[i] + a.noise.to_numpy()[i] * rng.normal(size=len(i)), a.told.to_numpy()[i]
            told = rng.permutation(told) if mixed else told
            miss = abs(gain - told)
            m, lead, other = np.exp(np.median(miss)), mean_band(abs(gain) - miss), np.exp((abs(gain - np.median(gain)) - miss).mean())
            t = mean_band(b.gain.to_numpy()[i] + b.noise.to_numpy()[i] * rng.normal(size=len(i)))
            out.append([m <= 1.2 and lead[1] > 1 and other > 1, m > 1.35 or lead[0] <= 1, t[0] >= 1.25 and t[1] > 1.1, t[2] < 1.25])
        print(f"{name}: main yes {np.mean(out, 0)[0]:.0%}, no {np.mean(out, 0)[1]:.0%}" + ("" if mixed else f"; S1 worth it {np.mean(out, 0)[2]:.0%}, not {np.mean(out, 0)[3]:.0%}"))


if __name__ == "__main__":
    if sys.argv[1] == "chance":
        sys.exit(chance())
    data = table(sys.argv[1])
    lines(data)
    tables(data)
