"""Follow-up F6, looked at after the test was read (topics/theory/side-2/F6.md): simpler calls, the hump, where the theory failed -> results/f6-after.md, and the map with bands -> results/f6-map.csv"""
import csv
import sys
from collections import Counter

sys.dont_write_bytecode = True

import numpy as np

import f6_test as Q
import f6_theory as T

C = [c for c in Q.cases() if c["read"] == "best" and c["size"] > 0 and c["easy"] is not None and c["error"] == 1e-6]
for c in C:
    c["w"], c["ratio"], c["table"] = c["told"]["width"], c["passes"] / c["easy"], c["game"].split(":")[0] in Q.F.USED
    c["long"], c["called"], c["over"] = T.long(c["passes"] - c["easy"], c["easy"]), Q.called(c), c["size"] * c["w"] / 1e-6
trees, tables, say = [c for c in C if not c["table"]], [c for c in C if c["table"]], []


def tell(*a):
    say.append(" ".join(map(str, a)))


tell("All of this was looked at after the test had been read. Error 1e-6, better of last and average.\n\nSimpler calls: long ones called, short ones called short")
for title, S in (("trees", trees), ("tables", tables)):
    L = np.array([c["long"] for c in S])
    for name, f in (("as planned", lambda c: c["called"]), ("without the rotation term", lambda c: c["over"] > 1 and T.long(1 / c["size"], c["easy"])), ("size x width > error", lambda c: c["over"] > 1), ("width > 0", lambda c: c["w"] > 0)):
        g = np.array([bool(f(c)) for c in S])
        tell(f"  {title:7s}{name:28s}{g[L].mean():.2f} {(~g[~L]).mean():.2f}")
tell("\nThe hump: by size x width / error, share of long ones, median of passes over the easy game's [band by order statistics, cases taken as independent], number")
for title, S in (("trees", trees), ("tables", tables)):
    for lo, hi in ((0, 1e-9), (1e-9, 1), (1, 3), (3, 10), (10, 100), (100, 1000), (1000, 1e9)):
        for arm in Q.R.ARMS:
            s = [c for c in S if c["arm"] == arm and lo <= c["over"] < hi]
            tell(f"  {title:7s}{lo:g} to {hi:g} {arm:5s}{np.mean([c['long'] for c in s]):.2f}  {Q.show(Q.band([c['ratio'] for c in s]))}  {len(s)}" if s else f"  {title} {lo:g} to {hi:g} none")
tell("\nLong without a width, trees: game, kind, free directions, cases, first (size, rule, easy passes, passes)")
for (game, kind), n in Counter((c["game"], c["kind"]) for c in trees if c["w"] == 0 and c["long"]).items():
    s = [c for c in trees if c["game"] == game and c["kind"] == kind and c["long"]]
    tell(f"  {game} {kind} {s[0]['told']['free']} {n}", sorted((c["size"], c["arm"], c["easy"], c["passes"]) for c in s)[0])
missed, false = [c for c in trees if c["long"] and not c["called"]], [c for c in trees if c["called"] and not c["long"]]
tell(f"\nMissed on trees: {len(missed)}:", dict(Counter("no width" if c["w"] == 0 else "size x width below the error" if c["over"] <= 1 else "right end" for c in missed)))
tell(f"False alarms on trees: {len(false)}, median of passes over the easy game's {np.median([c['ratio'] for c in false]):.2f}", dict(Counter(c["kind"] for c in false)))
tell("By family: long, cases, long ones called, short ones called short")
for f in Q.X.FAMILIES:
    s = [c for c in trees if c["game"].startswith(f)]
    L, g = np.array([c["long"] for c in s]), np.array([c["called"] for c in s])
    tell(f"  {f:12s}{L.sum():4d} {len(s)} {g[L].mean():.2f} {(~g[~L]).mean():.2f}")
tell("Runs on trees that never came within 10,000 passes:", dict(Counter(c["arm"] for c in trees if c["capped"])), "of", len(trees) // 3, "each")
with open(Q.RESULTS / "f6-map.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["games", "kind", "size", "rule", "cases", "times_the_easy_passes", "low", "high", "long", "never"])
    for title, S, part in [("trees, width above 0", [c for c in trees if c["w"] > 0], lambda c: True), ("trees, width 0", [c for c in trees if c["w"] == 0], lambda c: True)] + [(f"tables, free: {on}", tables, lambda c, on=on: c["game"].startswith(on + ":")) for on in Q.F.USED]:
        for key in sorted({(c["kind"], -c["size"], c["arm"]) for c in S if part(c)}):
            s = [c for c in S if part(c) and (c["kind"], -c["size"], c["arm"]) == key]
            b = Q.band([c["ratio"] for c in s])
            w.writerow([title, key[0], f"{-key[1]:g}", key[2], len(s), *(f"{x:.3g}" for x in b), f"{np.mean([c['long'] for c in s]):.2f}", sum(c["capped"] for c in s)])
(Q.RESULTS / "f6-after.md").write_text("```\n" + "\n".join(say) + "\n```\n", encoding="utf-8", newline="\n")
print("\n".join(say))
