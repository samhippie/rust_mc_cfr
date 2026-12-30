"""T52: reads the counts by the lines of the plan (topics/theory/side-1/T52.md). Written and committed before the first test seed.

    python th52_read.py COUNTS.jsonl [COUNTS.jsonl ...]
"""
import json
import sys
from math import comb

import numpy as np

rows = {}
for path in sys.argv[1:]:
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rows[r["arm"], r["bets"], r["R"], r["k"]] = r
ARMS = list(dict.fromkeys(k[0] for k in rows))
DECKS = sorted({k[2] for k in rows})
KS = sorted({k[3] for k in rows})
CARDS = [a for a in ARMS if a.startswith("cards")]
LEVEL_ARMS = [a for a in ("independent", "one deck", "smooth 1", "smooth 0.3", "smooth 0.1") if a in ARMS]


def band(v):
    """(median, lower, upper, how sure): exact band from order statistics, at least 95%"""
    v, n = np.sort(np.asarray(v, float)), len(v)
    k = 0
    while 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n <= 0.05:
        k += 1
    if k == 0:
        return float(np.median(v)), -np.inf, np.inf, 1.0
    return float(np.median(v)), float(v[k - 1]), float(v[n - k]), 1 - 2 * sum(comb(n, i) for i in range(k)) / 2 ** n


def cell(arm, bets, R, what="rotations"):
    return [r[what] for k in KS if (r := rows.get((arm, bets, R, k))) and r["ok"]]


def pool(arms, bets, R):
    return [x for a in arms for x in cell(a, bets, R)]


def verdict(arms, bets):
    """level: medians at the two largest decks at most 1 above the one at 16 (two bets) or 32 (three). grows: at the largest at least 1.5 times"""
    base = 16 if bets == 2 else 32
    m = {R: np.median(pool(arms, bets, R)) for R in (base, *DECKS[-2:])}
    if any(len(pool(arms, bets, R)) < 0.85 * len(arms) * len(KS) for R in m):
        return "no verdict, too many games left out"
    if all(m[R] <= m[base] + 1 for R in DECKS[-2:]):
        return "LEVEL"
    return "GROWS" if m[DECKS[-1]] >= 1.5 * m[base] else "UNDECIDED"


def f(x):
    return "-" if not np.isfinite(x) else f"{x:g}" if x == int(x) else f"{x:.2f}"


print("ROTATIONS, median [band, at least 95%] largest")
for bets in (2, 3):
    for a in ARMS:
        out = []
        for R in DECKS:
            v = cell(a, bets, R)
            m, lo, hi, _ = band(v)
            out.append(f"{R}: {f(m)} [{f(lo)}, {f(hi)}] {max(v)}")
        print(f"  {bets} bets, {a:22}", " | ".join(out), "|", verdict([a], bets))
print("left out as unreliable:", {k: r["why"] for k, r in rows.items() if not r["ok"]} or "none", "of", len(rows))
print("cells short of games:", [(a, b, R) for a in ARMS for b in (2, 3) for R in DECKS if sum((a, b, R, k) in rows for k in KS) < len(KS)] or "none")

big = DECKS[-1]
for name, one, two in (("MAIN LINE. One deck, ordinary bets", "one deck", "independent"), ("SIDE LINE 1. One deck, small first bet", "small bet one deck", "small bet independent")):
    if one not in ARMS:
        continue
    print(name)
    for bets in (2, 3):
        pairs = [(rows[one, bets, big, k], rows[two, bets, big, k]) for k in KS if (one, bets, big, k) in rows and (two, bets, big, k) in rows]
        pairs = [(a["rotations"], b["rotations"]) for a, b in pairs if a["ok"] and b["ok"]]
        far = sum(a >= 1.5 * b and a >= b + 3 for a, b in pairs)
        print(f"  {bets} bets: {verdict([one], bets)}, its independent twin {verdict([two], bets)}. At {big} hands far above its twin (1.5 times and 3 more): {far} of {len(pairs)}. "
              f"Difference to the twin: median {f(band([a - b for a, b in pairs])[0])} {[f(x) for x in band([a - b for a, b in pairs])[1:3]]}")
if CARDS:
    print("SIDE LINE 2. A public card after the betting, all numbers of orders together")
    for bets in (2, 3):
        print(f"  {bets} bets: {verdict(CARDS, bets)}.", " | ".join(f"{R}: {f(band(pool(CARDS, bets, R))[0])} {[f(x) for x in band(pool(CARDS, bets, R))[1:3]]}" for R in DECKS))
        q = np.median(cell(CARDS[-1], bets, big)) / np.median(cell(CARDS[0], bets, big))
        print(f"     {CARDS[-1]} over {CARDS[0]} at {big} hands: {q:.2f}:", "GROWS WITH THE ORDERS" if q >= 1.5 else "DOESN'T" if q <= 1.2 else "UNDECIDED")
print("SIDE LINE 3. The smallest spread, by tree: geometric mean over the arms of spread at", big, "over spread at 16")
for name, arms in (("arms foretold level", LEVEL_ARMS), ("small bet one deck", ["small bet one deck"]), ("small bet independent", ["small bet independent"]), ("cards", CARDS)):
    q = []
    for bets in (2, 3):
        for k in KS:
            l = [np.log((rows[a, bets, big, k]["spread"] or 1) / (rows[a, bets, 16, k]["spread"] or 1)) for a in arms
                 if all((a, bets, R, k) in rows and rows[a, bets, R, k]["ok"] for R in (16, big))]
            q += [np.exp(np.mean(l))] if l else []
    if q:
        m, lo, hi, c = band(q)
        print(f"  {name}: median {m:.2f} [{lo:.2f}, {hi:.2f}] over {len(q)} trees ({100 * c:.0f}%):", "LEVEL" if m <= 1.25 else "GROWS" if m >= 1.5 else "UNDECIDED")
print("  medians of the smallest spread:")
for a in ARMS:
    print(f"    {a:22}", " | ".join(f"{R}: {np.median([x or 1 for b in (2, 3) for x in cell(a, b, R, 'spread')]):.1f}" for R in DECKS))
print("cards on which both mix in front of a fold (one deck):")
for a in ("one deck", "small bet one deck"):
    if a in ARMS:
        print(f"    {a:22}", " | ".join(f"{R}: {f(np.median(cell(a, 2, R, 'own')))}, {f(np.median(cell(a, 3, R, 'own')))}" for R in DECKS), "(two bets, three bets)")
