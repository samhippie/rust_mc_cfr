"""Topic T4 of the theory branch: reads results/th04-passes.csv.gz and results/th04-rare.csv by the lines of the plan (topics/theory/batch-01/T4.md in
the docs repository). Written and committed before the runs.

    python experiments/th04_read.py              the lines, then the tables without a line
    python experiments/th04_read.py look         the same for the look games (results/th04-look*)
    python experiments/th04_read.py chance       how often each line would say yes, no or undecided for made-up truths

Passes are first looks with an error below the line. A run that didn't get there counts with its last look, and is counted as missing. All ratios are
geometric means over games, with bands by the t distribution. "a over b" above 1: b needs fewer passes.
"""
import csv
import functools
import gzip
import os
import sys

import numpy as np
from scipy.stats import t as student

RESULTS = os.path.dirname(os.path.abspath(__file__)) + "/../results"
ALIKE = ["smooth 0.1", "smooth 0.3", "smooth 1", "first-price", "all-pay", "duel", "mixture"]
HIDDEN, CONTROLS = ["two auctions", "two shots", "hidden sizes"], ["one-unlike", "more-seen sizes", "more-dice"]
ARMS = ["fitted", "derived", "halving", "lot", "forget", "warm"]


width = functools.cache(lambda level, n: student.ppf((1 + level) / 2, n - 1) / n ** 0.5)


def ends(logs, level=0.95):
    logs = np.asarray(logs, float)
    half = width(level, len(logs)) * logs.std(ddof=1)
    return logs.mean(), logs.mean() - half, logs.mean() + half


def band(logs, level=0.95):
    return "{:.2f} ({:.2f} to {:.2f})".format(*np.exp(ends(logs, level)))


def verdict(logs, yes, floor, no, level=0.95):
    """yes: the mean at least `yes` and the band above `floor`. no: the band below `no`"""
    mean, low, high = ends(logs, level)
    return "yes" if mean >= np.log(yes) - 1e-12 and low > np.log(floor) else "no" if high < np.log(no) else "undecided"


MAIN = dict(yes=1.5, floor=1.0, no=1.5, level=0.98)               # the better rival over fitted, 84 games
WORK = dict(yes=1.25, floor=1.0, no=1.25)                         # the same with the work of finding the groups
HELPS = dict(yes=2.0, floor=1.5, no=2.0)                          # flat over fitted, the same games
AGAIN = dict(yes=1.5, floor=1.0, no=1.5)                          # flat over fitted, and over halving, several decisions, 72 games
ONESIDE = dict(yes=1.3, floor=1.0, no=1.3)                        # flat over fitted, one side's actions alike, 12 games


class Passes:
    def __init__(self, name):
        self.v, self.missing, self.seconds, self.law = {}, {}, {}, {}
        for r in csv.DictReader(gzip.open(f"{RESULTS}/th04-{name}.csv.gz", "rt")):
            for which in ("better", "average", "last"):
                key, x = (r["part"], int(r["actions"]), r["arm"], float(r["line"]), which), float(r[which])
                self.v.setdefault(key, []).append(np.log(min(x, float(r["end"]))))
                self.missing.setdefault(key, []).append(np.isinf(x))
            if r["log gain foretold"] and key[3] == 1e-3:
                self.law[key[:3]] = np.append(self.law.get(key[:3], []), float(r["log gain foretold"]))
            self.seconds[key[:3]] = float(r["seconds to draw"]), float(r["seconds a pass"])

    def logs(self, parts, n, arm, line=1e-3, which="better", missing=False):
        return np.concatenate([(self.missing if missing else self.v)[p, n, arm, line, which] for p in parts])

    def ratio(self, parts, n, slow, fast, line=1e-3, which="better"):
        return self.logs(parts, n, slow, line, which) - self.logs(parts, n, fast, line, which)


def read(name):
    p = Passes(name)
    alike, one = [f"one-{f}" for f in ALIKE], 64
    say = lambda what, logs, answer="", level=0.95: print(f"{what:92} {band(logs, level):24} {answer}")
    print("THE MAIN LINE. 64 actions, seven families with alike actions, 0.1% of the range. The better of the two rivals over fitted, 98% band")
    rival = min(("forget", "warm"), key=lambda a: p.logs(alike, one, a).mean())
    for a in ("forget", "warm"):
        r = p.ratio(alike, one, a, "fitted")
        say(f"  {a} over fitted{', the better rival' if a == rival else ''}", r, verdict(r, **MAIN) if a == rival else "", 0.98)
    both = np.minimum(p.logs(alike, one, "forget"), p.logs(alike, one, "warm"))
    say("  no line: whichever rival is better in this very game", both - p.logs(alike, one, "fitted"), "", 0.98)
    say("  no line: the same to 1%", p.ratio(alike, one, rival, "fitted", 1e-2), "", 0.98)

    print("\nSECOND LINES, 95% bands, 0.1% of the range")
    r = p.ratio(alike, one, "flat", "fitted")
    say("  it helps: flat over fitted, the same games", r, verdict(r, **HELPS))
    paid = lambda a, extra: np.log(np.exp(p.logs(alike, one, a)) + extra)
    r = paid(rival, 32 * (rival == "warm")) - paid("fitted", 32)
    say("  with the work of finding the groups (n/2 = 32 passes): the better rival over fitted", r, verdict(r, **WORK))
    harm = {c: p.ratio([c], 64 if c == "one-unlike" else 0, "flat", "fitted") for c in CONTROLS}
    for c, r in harm.items():
        say(f"  no harm: flat over fitted, {c.split('-')[1]}", r)
    print("    ->", "yes" if all(r.mean() >= np.log(0.8) for r in harm.values()) else "no" if any(ends(r)[2] < np.log(0.8) for r in harm.values()) else "undecided")
    several = [f"more-{f}" for f in HIDDEN]
    for a in ("fitted", "halving"):
        r = p.ratio(several, 0, "flat", a)
        say(f"  also with several decisions: flat over {a}, two auctions, two shots, hidden sizes", r, verdict(r, **AGAIN))
    r = p.ratio(["one-one side"], one, "flat", "fitted")
    say("  one side's actions alike: flat over fitted", r, verdict(r, **ONESIDE))
    r = p.ratio(alike, one, "fitted", "derived")
    low, high = np.exp(ends(r)[1:])
    say("  the law's step 0.71 against the hand-set 0.5: fitted over derived", r, "as good" if 0.8 < low and high < 1.25 else "better" if low > 1 else "worse" if high < 1 else "undecided")
    say("    and on unlike actions: flat over derived (no line)", p.ratio(["one-unlike"], one, "flat", "derived"))
    eps, near, gain = [0.1, 0.2, 0.4, 0.7, 1.0, 1.4, 2.0, 3.0], [], {}
    print("\n  Planted groups, members so many times as far apart as the groups. Flat over groups asked first, and what the law says beforehand")
    for part, n, line in (("dial-16", 16, 1e-6), ("dial-64", 64, 1e-3)):
        print(f"    {n} actions, to {line:g}{'' if n == 16 else ' (no line)'}")
        for i, e in enumerate(eps):
            cells = []
            for a in ("one", "both"):
                r, law = (v.reshape(len(eps), -1)[i] for v in (p.ratio([part], n, "flat", a, line), p.law[part, n, a]))
                gain[n, a, e] = r
                near += [abs(r.mean() - law.mean()) <= np.log(1.5)] * (a == "one" and n == 16)
                cells.append(f"{a + ' side' if a == 'one' else 'both sides'} {band(r)}, foretold {np.exp(law.mean()):.2f}")
            gone = p.logs([part], n, "flat", line, missing=True).reshape(len(eps), -1)[i].sum()
            print(f"      {e}: {'; '.join(cells)}; flat not there {gone} of {len(r)}")
    a, b = gain[16, "one", 0.7], gain[16, "one", 2.0]
    print("  the law's threshold (16 actions, one side): a split helps at 0.7 and harms at 2.0 ->", "yes" if ends(a)[1] > 0 > ends(b)[2] else "no" if ends(a)[2] < 0 or ends(b)[1] > 0 else "undecided")
    print(f"  the law's number (16 actions, one side): {sum(near)} of 8 gains within 1.5 times ->", "yes" if sum(near) >= 7 else "no" if sum(near) <= 4 else "undecided")

    print("\nALL FAMILIES (no lines). Median passes to 0.1% and flat over each arm; then the same to 1%")
    parts = [k for k in dict.fromkeys(k[:2] for k in p.v) if k[0][:3] in ("one", "mor")]
    for line in (1e-3, 1e-2):
        for part, n in parts:
            arms = [a for a in ARMS if (part, n, a, line, "better") in p.v]
            gone = {a: int(p.logs([part], n, a, line, missing=True).sum()) for a in ["flat"] + arms}
            print(f"  {part:20} {n or '':4} flat {np.exp(np.median(p.logs([part], n, 'flat', line))):6.0f}  " + "  ".join(
                f"{a} {np.exp(np.median(p.logs([part], n, a, line))):.0f}, x{band(p.ratio([part], n, 'flat', a, line))}" for a in arms) + f"   missing {({a: g for a, g in gone.items() if g})}")
    print("\nAVERAGE AND LAST STRATEGY APART. Flat over fitted, better rival over fitted, 64 actions, alike families")
    for which in ("average", "last"):
        for line in (1e-2, 1e-3):
            gone = {a: int(p.logs(alike, one, a, line, which, True).sum()) for a in ("flat", rival, "fitted")}
            print(f"  {which:8} to {line:.1%}: {band(p.ratio(alike, one, 'flat', 'fitted', line, which))}, {band(p.ratio(alike, one, rival, 'fitted', line, which))}, missing {gone}")
    print("\nUC, flat over fitted (no line)")
    for n, parts in ((16, [f"uc-{f}" for f in ALIKE]), (64, [f"uc-{f}" for f in ALIKE if f not in ("first-price", "all-pay")]), (16, ["uc-unlike"]), (64, ["uc-unlike"])):
        print(f"  {n} actions, {'unlike' if len(parts) == 1 else f'{len(parts)} families'}: " + ", ".join(f"to {line:g}: {band(p.ratio(parts, n, 'UC flat', 'UC fitted', line))}" for line in (1e-3, 1e-6))
              + f", missing {int(p.logs(parts, n, 'UC flat', 1e-6, missing=True).sum())} and {int(p.logs(parts, n, 'UC fitted', 1e-6, missing=True).sum())}")
    print("\nTIME. Finding both players' trees, in seconds a game and in passes of this program (median family)")
    for n, parts in ((16, alike), (64, alike), (256, alike), (0, several)):
        t = np.array([(p.seconds[q, n, "fitted"][0], p.seconds[q, n, "flat"][1]) for q in parts if (q, n, "fitted") in p.seconds])
        if len(t):
            print(f"  {n or 'several decisions'}: {np.median(t[:, 0]):.2g} s, {np.median(t[:, 0] / t[:, 1]):.0f} passes")


def rare(name):
    rows = list(csv.DictReader(open(f"{RESULTS}/th04-{name}rare.csv")))
    get = lambda who, eps, c, arm="one move": np.array([float(r[c]) for r in rows if r["who"] in who and float(r["eps"]) == eps and r["arm"] == arm])
    sizes = lambda who: sorted({float(r["eps"]) for r in rows if r["who"] in who})
    near = lambda r: abs(np.log(np.maximum(r, 1e-9))) <= np.log(1.25)
    answer = lambda share: f"{share:.0%} -> " + ("yes" if share >= 0.75 else "no" if share < 0.5 else "undecided")
    power = lambda who, c, eps: np.log(get(who, eps, c) / get(who, 0.1, c)) / np.log(0.1 / eps)
    middle = []
    print("\nRARE EVENTS. The event's error, in shares of the event's payoffs")
    for title, who, eps in (("Both have a blind question", ["LN", "NL", "NN"], 0.0316), ("Only one has", ["EN", "NE"], 0.01)):
        if eps not in sizes(who):
            eps = sizes(who)[-1]
        digit = lambda w: get([w], eps, "last 1e-05") - get([w], eps, "last 0.0001")
        end = lambda w: get([w], eps, "last 1e-05") >= get([w], eps, "end")
        r = np.concatenate([np.where(end(w), np.inf, digit(w) / get([w], eps, "foretold")) for w in who])
        print(f"  {title} ({', '.join(who)}), eps {eps}. Passes of the last strategy from 1e-4 to 1e-5 over formula (d): within 1.25 times in {int(near(np.minimum(r, 1e9)).sum())} of {len(r)}, {answer(near(np.minimum(r, 1e9)).mean())}")
        for w in who:
            print(f"    {w}: formula (d) {np.median(get([w], eps, 'foretold')):.0f} passes (median), the law with the sums reached {np.median(get([w], eps, 'law')):.0f}. Measured over (d): "
                  f"{np.round(np.sort(np.where(end(w), np.inf, digit(w) / get([w], eps, 'foretold'))), 2).tolist()}, over the law: {np.round(np.sort(np.where(end(w), np.inf, digit(w) / get([w], eps, 'law'))), 2).tolist()} (inf: not there)")
        for c, e in (("average 0.01", 0.01), ("last 0.01", 0.01 if len(who) == 2 else 0.0316)):
            if e in sizes(who):
                v = power(who, c, e)
                middle += [np.median(v)] * (c[0] == "a")
                print(f"    power of the wait in 1/eps, {c.split()[0]} strategy to 1%, from eps 0.1 to {e}: median {np.median(v):.2f}, all {np.round(np.sort(v), 2).tolist()}"
                      + (f"   between 0.8 and 1.2 in {answer(((v >= 0.8) & (v <= 1.2)).mean())}" if c[0] == "l" and len(who) == 2 else ""))
        for e in sizes(who):
            both, late = ("average 0.01", "last 0.01"), sizes(who)[0]
            off = max(abs(get(who, e, c, "split") - get(who, late, c, "split")).max() for c in both)
            split = [f"{np.median(get(who, e, c, 'split')):.0f}" for c in both]
            print(f"    eps {e}: median passes to 1% (average, last): in one move {', '.join(f'{np.median(get(who, e, c)):.0f}' for c in both)}; the usual question first "
                  f"{', '.join(split)}, at most {off:.0f} from those at eps {late}")
    if middle:
        print("  the average's power, median in both classes ->", "yes" if all(0.8 <= m <= 1.2 for m in middle) else "no" if any(not 0.6 <= m <= 1.4 for m in middle) else "undecided")


def chance():
    """Made-up truths. The spread of the logarithms between games: 0.87 and 1.06 as in the draft's first look, or the look games' own logarithms"""
    rng, p, one = np.random.default_rng(935099), Passes("look"), [f"one-{f}" for f in ALIKE]
    own, several = p.ratio(one, 64, "forget", "fitted"), np.concatenate([p.ratio([f"more-{f}"], 0, "flat", "fitted") for f in HIDDEN])
    work = np.log((np.exp(p.logs(one, 64, "forget")) + 32) / (np.exp(p.logs(one, 64, "fitted")) + 32))
    normal = lambda s: lambda n: rng.normal(0, s, n)
    again = lambda v: lambda n: rng.choice(v - v.mean(), n)
    truths, times = (0.8, 1.0, 1.25, 1.5, 2.0, 2.7, 4.0), 4000
    percent = lambda said: " ".join(f"{100 * said.count(v) / times:3.0f}" for v in ("yes", "no", "undecided"))
    print("% yes, no, undecided if the truth is           " + "".join(f"{t:>14}" for t in truths))
    for what, line, games, draw in (("main, spread 0.87", MAIN, 84, normal(0.87)), ("main, spread 1.06", MAIN, 84, normal(1.06)), (f"main, look games' own ({own.std(ddof=1):.2f})", MAIN, 84, again(own)),
                                    ("it helps, spread 1.06", HELPS, 84, normal(1.06)), (f"with the work, look games' own ({work.std(ddof=1):.2f})", WORK, 84, again(work)),
                                    (f"several decisions, own ({several.std(ddof=1):.2f})", AGAIN, 72, again(several)), ("one side alike, spread 0.5", ONESIDE, 12, normal(0.5))):
        print(f"  {what:44}", "".join(f"{percent([verdict(np.log(t) + draw(games), **line) for _ in range(times)]):>14}" for t in truths))
    for truth in (0.6, 0.7, 0.8, 0.9, 1.0):
        said = []
        for _ in range(times):
            r = [np.log(truth) + rng.normal(0, s, n) for s, n in ((0.3, 12), (0.6, 24), (0.6, 24))]
            said.append("yes" if all(v.mean() >= np.log(0.8) for v in r) else "no" if any(ends(v)[2] < np.log(0.8) for v in r) else "undecided")
        print(f"  no harm, if all three controls are truly {truth}: {percent(said)}")
    for share in (0.4, 0.5, 0.65, 0.75, 0.85, 0.95):
        hits = [rng.binomial(n, share, times) / n for n in (36, 24)]
        print(f"  rare events, if truly {share:.0%} of the draws fit: " + ", ".join(f"{n} draws {100 * (h >= 0.75).mean():.0f} {100 * (h < 0.5).mean():.0f}" for n, h in zip((36, 24), hits)) + " (yes, no)")


if __name__ == "__main__":
    if sys.argv[1:] == ["chance"]:
        chance()
    else:
        look = sys.argv[1:] == ["look"]
        read("look" if look else "passes")
        rare("look-" if look else "")
