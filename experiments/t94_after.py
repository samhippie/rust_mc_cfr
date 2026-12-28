"""Topic 94, looked at after the reading, no line: saves results/t94.csv and t94-gates.csv, holds the helper's gates against the coordinator's, then pairs the plan has no line for.   python t94_after.py SCRATCH (the folder with t94-errors.csv and t94-gates.csv, in experiments)"""
import csv, json, math, sys
from collections import defaultdict
import numpy as np
S = sys.argv[1]; R = list(csv.DictReader(open(S + "/t94-errors.csv"))); G = list(csv.DictReader(open(S + "/t94-gates.csv")))
def save(rows, path):
    with open(path, "w", newline="\n") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows: f.write(",".join(v if k in ("bet", "arm", "seed", "who", "t") else f"{float(v):.9g}" for k, v in r.items()) + "\n")
save(R, "../results/t94.csv"); save(G, "../results/t94-gates.csv")
H = [json.loads(l) for l in open("F:/claude-hdd-scratch/rust_mc_cfr-lab/t94/gates.jsonl")]; print("helper's gates:", len(H), "lines, keys", list(H[0]))
D = {(r["bet"], r["arm"], int(r["seed"]), r["who"], int(r["t"])): float(r["error"]) for r in R}
B, A = sorted({k[0] for k in D}), sorted({k[1] for k in D}); T = sorted({k[4] for k in D if k[3] == "net"}); E100 = [t for t in T if t % 100 == 0]
end = lambda b, a, s: np.mean([D[b, a, s, "net", t] for t in (960, 980, 1000)]); best = lambda b, a, s: min(D[b, a, s, "net", t] for t in E100); at = lambda t: lambda b, a, s: D[b, a, s, "net", t]
def ratio(x, y, f, g=None):
    d = np.array([np.mean([math.log(f(b, x, s)) - math.log((g or f)(b, y, s)) for s in (1, 2)]) for b in B]); h = 1.895 * d.std(ddof=1) / math.sqrt(len(B))
    return "%.3f (%.2f to %.2f), under 1 in %d of 8" % (*np.exp([d.mean(), d.mean() - h, d.mean() + h]), (d < 0).sum())
for x, y in (("V", "L75"), ("V", "L95"), ("V", "L60"), ("L95", "L60"), ("L75", "L0"), ("L95", "L0"), ("L95", "L95-n"), ("L60", "R"), ("L95", "R")): print(f"{x} over {y}: end {ratio(x, y, end)} | best {ratio(x, y, best)}")
for a in A: print(f"{a:6s} end over its own error at 300: {ratio(a, a, end, at(300))} | last over best {ratio(a, a, end, best)} | runs whose end is over 1.5 times their best: {sum(end(b, a, s) > 1.5 * best(b, a, s) for b in B for s in (1, 2))} of 16")
print("worst end of the 16 runs:", {a: round(max(end(b, a, s) for b in B for s in (1, 2)), 4) for a in A})
M = {(r["bet"], r["arm"], r["seed"], r["t"]): r for r in G}; off = defaultdict(float)
for h in H:
    m = M[h["part"].split("-")[1], h["arm"], str(h["seed"]), str(h["t"])]
    w = "_bare" if h["arm"].endswith("-n") else ""                       # the helper prices the arms without a coin both ways, the coordinator without one
    for k, v in (("off", h["guesses"]["all"]), ("first", h["price" + w]["0.6/0"]), ("second", h["price" + w]["0.95/0.75"]), ("scatter", h["scatter" + w]), ("bare", h["price_bare"]["0.6/0"]), ("credit_off", h["credit_off"])): off[k] = max(off[k], abs(v - float(m[k])) / abs(v))
print("two scripts, largest relative difference over 384 lines:", {k: float("%.1e" % v) for k, v in off.items()})
for t in (300, 1000): p = [math.log(h["price"]["0.95/0"]) for h in H if h["arm"] == "L0" and h["t"] == t]; print(f"price of 0.95 over 0 on L0's player, pass {t}: {math.exp(np.mean(p)):.2f} ({math.exp(min(p)):.2f} to {math.exp(max(p)):.2f} over runs)")
