"""F2, seen afterwards: nothing here had a line. Writes results/th50-f2-runs.csv, too (one row a test game).    th50_f2_after.py"""
import contextlib
import io
import os

import pandas as pd

import th50_f2_read as F

D = {}
for k in ("test", "trial"):
    with contextlib.redirect_stdout(io.StringIO()):
        D[k] = F.lines(k)
t = D["test"]
t[["builder", "seed", "price", "right", "group", "share", "starts", "plain", "care", "look", "uc", "at100"]].sort_values(["builder", "seed"]).to_csv(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/th50-f2-runs.csv"), index=False, float_format="%.8g")
print("F2, seen afterwards. No line.")
print("the look says rare where the right share is at most 0.1, and only there:", {k: f"{((d['starts'] == (d['right'] <= 0.1)).sum())} of {len(d)}" for k, d in D.items()})
for q in (0.02, 0.05, 0.2, 0.5):
    print("  with another border,", q, ": wrong in", {k: int(((d["share"] <= q) != (d["right"] <= 0.1)).sum()) for k, d in D.items()})
for g in F.GROUPS[:2]:
    x = t[t["group"] == g]
    print(g, "| look slower than plain in", int((x["plain_yes"] < 1).sum()), "of", len(x), ", worst plain over look", round(x["plain_yes"].min(), 2),
          "| UC faster than look in", int((x["uc_yes"] < 1).sum()), ", least UC over look", round(x["uc_yes"].min(), 2))
x = pd.concat(D.values())
x = x[x["group"] == F.GROUPS[1]]
print("rarely right, test and trial games together: UC over look", F.say(x["uc_yes"]), ", UC faster in", int((x["uc_yes"] < 1).sum()), "| plain over look", F.say(x["plain_yes"]),
      "| right shares", f"{x['right'].min():.5f} to {x['right'].max():.4f}, prices {x['price'].min():.2f} to {x['price'].max():.2f}")
x = t[t["group"] == F.GROUPS[2]]
print("the careful start alone where the dear pick is best: over plain", F.say(x["care"] / x["plain"]), "| passes more: median", (x["care"] - x["plain"]).median(), ", most", (x["care"] - x["plain"]).max())
for k, d in D.items():
    y = d[(d["builder"] == "stash") & d["price"].between(-0.25, 0.3)]
    print(f"stash, {k}, prices from -0.25 to 0.3: a rare share in", int((y["group"] == F.GROUPS[1]).sum()), "of", len(y))
