"""Follow-ups of batch 14, looked at after the reading, no line.   python b14_after.py [rest]      (in experiments)
nothing: F26, game T, the holes at moves under 0.5% by pass, eased against stored; the seven, runs whose latest weights hide 0.3 or more of the error, by pass. rest: pairs in game T that no line is set for"""
import csv, math, sys
from collections import defaultdict
import numpy as np
import b12_lib as L
if "rest" in sys.argv:
    E = {}
    for f in ("t94", "b14-f26t", "b14-f25", "b14-f27"):
        for r in csv.DictReader(open(f"../results/{f}.csv")): E[r["arm"], r["bet"], r["seed"], r["who"], int(r["t"])] = float(r["error"])
    B = sorted({k[1] for k in E}); end = lambda a, who="net": np.array([np.mean([math.log(np.mean([E[a, b, s, who, t] for t in (960, 980, 1000)])) for s in "12"]) for b in B])
    for x, y in (("L75-V", "L75-H"), ("L75-V", "V"), ("L75-V", "L95"), ("L75-H", "L95"), ("L75-H", "V"), ("L0-H", "V"), ("L0-H", "L75"), ("L75-H", "L0"), ("L75-V", "L0")): d = end(x) - end(y); print(f"{x} over {y}: end {L.text(L.band(d))}, better on {(d < 0).sum()} of 8 | averaged {L.text(L.band(end(x, 'avg') - end(y, 'avg')))}")
    k = [i for i, b in enumerate(B) if b != "1_1_3"]; print("without 1-1-3, where the stored L75 is the best of its neighbours:", {f"{x}/{y}": L.text(L.band((end(x) - end(y))[k])) for x, y in (("L75-V", "L75"), ("L75-H", "L75"))}); print("1-1-3, ends:", {a: round(float(np.exp(end(a)[0])), 4) for a in ("L0", "L60", "L75", "L95", "L75-V", "L75-H", "L75-E")})
    m = (end("L60") + end("L95") + end("L75")) / 3; print("against the mean of L60, L75 and L95 (a rival with less luck of its own), no line:", {x: L.text(L.band(end(x) - m)) for x in ("L75-V", "L75-H", "L75-E")}); sys.exit()
E = defaultdict(float)
for f in ("t94", "b14-f26t"):
    for r in csv.DictReader(open(f"../results/{f}.csv")): E[r["arm"], r["bet"], r["seed"], r["who"], int(r["t"])] = float(r["error"]), float(r["hole"])
B = sorted({k[1] for k in E}); T = (300, 400, 500, 600, 700, 800, 900, 960, 980, 1000)
for a in ("L75", "L75-E"): print(f"T, {a:6s} holes under 0.5%, mean of 16 runs:", " ".join("%d: %.4f" % (t, np.mean([E[a, b, s, "net", t][1] for b in B for s in "12"])) for t in T), "| runs with more than 0.005 at 1,000:", sum(E[a, b, s, "net", 1000][1] > .005 for b in B for s in "12"))
rest = lambda a, b, s: np.mean([E[a, b, s, "net", t][0] - E[a, b, s, "net", t][1] for t in (960, 980, 1000)]); hole = lambda a, b, s: np.mean([E[a, b, s, "net", t][1] for t in (960, 980, 1000)])
print("T, end: error less those holes, eased over stored", L.text(L.band(np.array([np.mean([math.log(rest("L75-E", b, s) / rest("L75", b, s)) for s in "12"]) for b in B]))), "| holes add %.4f of the %.4f that the error adds (plain means)" % (np.mean([hole("L75-E", b, s) - hole("L75", b, s) for b in B for s in "12"]), np.mean([hole("L75-E", b, s) + rest("L75-E", b, s) - hole("L75", b, s) - rest("L75", b, s) for b in B for s in "12"])))
D = {}
for r in csv.DictReader(open("../results/b14-f26s.csv")): D[r["arm"], r["who"], r["game"], r["seed"], int(r["t"])] = float(r["hidden"]) / float(r["error"])
for a in ("S", "SE"):
    for w in ("net", "avg"): print(f"the seven, {a:2s} {w}: runs of 14 with a hidden share of 0.3 or more", {t: sum(v >= .3 for k, v in D.items() if k[:2] == (a, w) and k[4] == t) for t in (500, 600, 700, 800, 900, 1000)})
