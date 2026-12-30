"""Seen afterwards, no lines: a second count of the main line of side-2/F4.md with code of its own, and questions that came up when reading.
    f4_quiet_after.py    -> results/f4-quiet-after.md, from the stored runs on the 150 fresh trees (F:/claude-hdd-scratch/theory/F4/runs-fresh-*.jsonl)"""
import glob
import json
import math

import numpy as np

R = [json.loads(x) for f in sorted(glob.glob("F:/claude-hdd-scratch/theory/F4/runs-fresh-*.jsonl")) for x in open(f, encoding="utf-8")]
MARKS = (1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10)
say = ["# F4, seen afterwards: 150 fresh trees", ""]


def to(a, m, most, average=False):
    """From the end backwards: the first look of the last stretch at or below m"""
    ans = most + 1
    for t, x, y in reversed(list(zip(a["at"], a["last"], a["average"]))):
        if (y if average else min(x, y)) > m:
            break
        ans = t
    return ans


def med(v):
    """Median and its exact 95% band"""
    v, n, k, p = sorted(v), len(v), 0, 0.0
    while p + math.comb(n, k) / 2 ** n <= .025:
        p, k = p + math.comb(n, k) / 2 ** n, k + 1
    return f"{np.median(v):.3f} [{v[k - 1]:.3f}, {v[n - k]:.3f}]"


T = {(a, m): np.array([to(r["arms"][a], m, r["most"]) for r in R], float) for a in R[0]["arms"] for m in MARKS}
say.append(f"**Counted again.** To 1e-3 over half prediction {med(T['q100', 1e-3] / T['half', 1e-3])}, to 1e-6 over UC {med(T['q100', 1e-6] / T['uc', 1e-6])}, not at 1e-10: " + ", ".join(f"{a} {int((T[a, 1e-10] > 10000).sum())}" for a in R[0]["arms"]))
say.append("\n**Games that only one of two arms misses** (quiet UC : the other)")
for m in (1e-6, 1e-8, 1e-10):
    x = T["q100", m] > 10000
    say.append(f"- to {m:.0e}: " + ", ".join(f"{c} {int((x & ~(T[c, m] > 10000)).sum())} : {int((~x & (T[c, m] > 10000)).sum())}" for c in ("uc", "c23", "half")))
say.append("\n**Only the average (or last restart point) is read,** quiet UC over UC and over half prediction read the same way")
for m in MARKS[:4]:
    V = {a: np.array([to(r["arms"][a], m, r["most"], True) for r in R], float) for a in ("uc", "q100", "half")}
    say.append(f"- to {m:.0e}: over UC {med(V['q100'] / V['uc'])}, over half prediction {med(V['q100'] / V['half'])}, over quiet UC read both ways {med(V['q100'] / T['q100', m])}")

# A user who stops at an error must know it. UC's own checks tell it. Quiet UC and half prediction are looked at from outside after 1, 2, 3, 4, 6, 9, 13, ... passes, UC's own steps
looks = [1]
while looks[-1] < 10000:
    looks.append(max(looks[-1] + 1, int(looks[-1] * 1.5)))


def known(a, m, most, each):
    for n, t in enumerate(looks, 1):
        if t > a["at"][-1]:
            break
        i = np.searchsorted(a["at"], t, side="right") - 1
        if (a["average"][i] if each == 1 else min(a["last"][i], a["average"][i])) <= m:
            return t + each * n
    return most + 1


def uc_knows(a, m, most):
    """A check works out the error of the average and of the projection. That of the last strategy is only logged"""
    for e in a["early"]:
        if e[0] < 100 and np.nanmin(e[4:6]) <= m:
            return e[1] + e[3] - 1
    return max(to(a, m, most), a["early"][-1][1])


say.append("\n**The run ends when it knows that it is there.** UC knows by its own checks. The others are looked at after 1, 2, 3, 4, 6, 9, 13, 19, ... passes, and a look costs 1 pass (at the average) or 2 (at the last strategy, too)")
for m in (1e-2, 1e-3):
    u = np.array([uc_knows(r["arms"]["uc"], m, r["most"]) for r in R], float)
    for each in (1, 2):
        q, h = (np.array([known(r["arms"][a], m, r["most"], each) for r in R], float) for a in ("q100", "half"))
        say.append(f"- to {m:.0e}, {each} a look: quiet UC over UC {med(q / u)}, over half prediction {med(q / h)}; median passes UC {np.median(u):.0f}, quiet {np.median(q):.0f}, half {np.median(h):.0f}; sums {u.sum():.0f}, {q.sum():.0f}, {h.sum():.0f}")
open("results/f4-quiet-after.md", "w", encoding="utf-8", newline="\n").write("\n".join(say) + "\n")
print("\n".join(say))
