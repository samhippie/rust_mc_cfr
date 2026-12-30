"""F1, seen afterwards (no line): the stored runs again. Also writes the small table results/th52-f1.jsonl (everything but the curves)

    python th52_f1_after.py FOLDER
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

from th52_f1_read import band, show                                                       # it prints its reading once more first

d = {}
for p in sorted(glob.glob(f"{sys.argv[1]}/*.jsonl")):
    for r in map(json.loads, open(p, encoding="utf-8")):
        d[r["rule"], r["ranks"], r["k"]] = r
S = lambda rule, ranks, arm, m=2, kind="stays": np.array([d[rule, ranks, k][arm][kind][m] for k in range(20)], float)
C = lambda ranks, arm: np.array([d["count", ranks, k][arm]["rotations"] for k in range(20)], float)
end = lambda rule, ranks, arm: np.array([d[rule, ranks, k][arm]["end"] for k in range(20)])
print("\nSEEN AFTERWARDS, 20 trees")
for arm in ("real", "independent"):
    print(f"{arm}: half prediction over UC, 24 cards, by tree:", ", ".join(f"to {x} {show(S('half', 6, arm, m) / S('uc', 6, arm, m))}" for m, x in enumerate(("1e-3", "1e-4", "1e-5"))), "| UC slower in", int((S("uc", 6, arm) > S("half", 6, arm)).sum()))
    print(f"{arm}: half prediction, 52 cards over 24, by tree:", ", ".join(f"to {x} {show(S('half', 13, arm, m) / S('half', 6, arm, m))}" for m, x in enumerate(("1e-3", "1e-4", "1e-5"))), "| rotations 52 over 24", show(C(13, arm) / C(6, arm)))
    for rule, ranks in (("half", 6), ("half", 13), ("uc", 6)):
        e = end(rule, ranks, arm)
        print(f"   {rule} {4 * ranks} cards, error at pass 10,000: median {np.median(e):.0e}, largest {e.max():.0e}, below 1e-12 in {int((e < 1e-12).sum())}; rank correlation of rotations and passes to 1e-5",
              round(float(spearmanr(C(ranks, arm), S(rule, ranks, arm))[0]), 2))
print("how often the error rises above 1e-5 again after it was reached:", {f"{rule} {4 * ranks} {arm}": int((S(rule, ranks, arm) > S(rule, ranks, arm, 2, "reached")).sum()) for rule, ranks in (("half", 6), ("half", 13), ("uc", 6)) for arm in ("real", "independent")})
r = d["uc", 6, 13]["real"]
at, e = np.array(r["at"]), np.array(r["log10"])
print("UC, tree 13, real deal: reached 1e-3, 1e-4, 1e-5 at", r["reached"], "stays from", r["stays"], "| log10 of the error at", [(int(at[i]), float(e[i])) for i in range(49, len(at), 95)], "| largest after pass 3,000", float(e[at > 3000].max()))
for k in (8, 10):
    r = d["half", 6, k]["real"]
    print(f"half prediction, 24 cards, tree {k}, real deal: reached {r['reached']}, stays {r['stays']}, last looks {r['log10'][-6:]}")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/th52-f1.jsonl")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for key in sorted(d):
        row = {a: ({b: c for b, c in v.items() if b not in ("log10", "at")} if isinstance(v, dict) and a != "size" else v) for a, v in d[key].items()}
        f.write(json.dumps(row) + "\n")
print("written", len(d), "lines,", os.path.getsize(out), "bytes")
