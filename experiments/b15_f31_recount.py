"""Follow-up F31 of batch 15, "Is it the pull or its even share that helps?": the coordinator's reading by the plan and amendment 1, written before any run (own count: b12_lib).
    python b15_f31_recount.py         A = pull 0.1 without the even share, B = pull 0.045 with a share of 20%; rivals stored: S = pull 0.1, P = pull 0.045, both with 5%
    python b15_f31_recount.py try     P stands in for A and S for B. Its words mean nothing, but S over P 0.24 (0.08 to 0.70) and 0.715 (0.64 to 0.79) have to come out
ERROR, each kind by its own stored measure: the seven (topic 98's high games, seeds 3 and 4) averaged weights, mean of passes 800, 900, 1,000; thin poker (F14's six, seeds 1 and 2) latest weights, mean of 960, 980, 1,000. Seeds by geometric mean, 90% t-band on logs over games.
LINES BY KIND (amendment 1).   A over S: THE SHARE IS NEEDED at 1.5 (thin 1.2) or more, band over 1; NOT NEEDED at 1.1 (thin 1.05) or less; else size only.   B over P: THE SHARE IS ENOUGH at 0.67 (thin 0.85) or less, band under 1; NOT ENOUGH at 0.9 (thin 0.95) or more; else size only.
All thirteen with the plan's marks (1.5 and 1.1, 0.67 and 0.9) beside.   B over S beside (AS GOOD AS THE PULL at 1.1 or less in both kinds), the other weights, each seed, every hundred, and HIDDEN: the part of the error that a best answer wins only through moves played under 0.1% (topic 98)."""
import csv, glob, json, os, sys
import numpy as np
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; gm = lambda x: float(np.exp(np.mean(np.log(x)))); HUND = tuple(range(200, 1001, 100))
SEVEN = [f"leduc_ranks_5_suits_1_rounds_1_bets_2_cap_3_skew_0.5_{s}_noise_0.14_{s}" for s in (67190, 89593, 93884, 98152)] + [f"liars_dice_3_skew_0.5_{s}_noise_0.02_{s}" for s in (71988, 96749, 98223)]; THIN = ("1_1", "1_2", "2_4", "1_4", "2_2", "3_3")
KIND = {n: "seven" for n in SEVEN} | {b: "thin" for b in THIN}; HOW = dict(seven=("avg", (800, 900, 1000), (3, 4)), thin=("net", (960, 980, 1000), (1, 2))); PULL = dict(S=(.1, .05), P=(.045, .05), A=(.1, 0.), B=(.045, .2)); LABEL = lambda n: n.split("_")[-1] if n in SEVEN else n.replace("_", "-")


def answer(g, q, may):
    """what the best answer among the moves `may` wins from q over q's own play, both seats, share of the range"""
    c = g.chances(q); come = [x.prod(1) for x in c]; root = g.n * g.A; tot = 0.
    for p in (0, 1):
        on = (g.way[p] < root).sum(1); last = np.where(on > 0, g.way[p][np.arange(g.N), np.maximum(on - 1, 0)], root); w = g.luck * come[1 - p] * g.pay * (1 - 2 * p) / 2; T = np.bincount(last, w, root + 1); mine = np.flatnonzero(g.seat == p)
        for k in range(g.step[mine].max(), -1, -1): at = mine[g.step[mine] == k]; np.add.at(T, np.where(g.before[at] < 0, root, g.before[at]), np.where(may[at], T[:-1].reshape(g.n, g.A)[at], -np.inf).max(1))
        tot += T[-1] - (w * come[p]).sum()
    return tot


def where(n, a):
    """(stem, game file)"""
    if TRY: a = dict(A="P", B="S").get(a, a)
    if KIND[n] == "seven": return (f"{H}t98/parts/{n}-{a}" if a in "PS" else f"{H}b15-f31/parts-98/{n}-{a}"), f"{H}t72/games/{n}.json"
    if a in "AB": return f"{H}b15-f31/parts-thin/thin-{n}-{a}", f"{H}{'t64' if n in THIN[:3] else 'b11-f14'}/games/thin_{n}.json"
    return (f"{H}t64/parts/thin-{n}-net-{'0p1' if a == 'S' else '0p045'}", f"{H}t64/games/thin_{n}.json") if n in THIN[:3] else (f"{H}b11-f14/parts/thin-{n}-{a}", f"{H}b11-f14/games/thin_{n}.json")


E, rows = {}, []
for n in KIND:
    start = None
    for a in ("S", "P", "A", "B"):
        stem, path = where(n, a); g = L.Game(path); o, x = L.plays(stem, g); seeds = HOW[KIND[n]][2]; assert {k[1] for k in x} == set(seeds), stem
        assert (o["rate"], o["end"], o["clip"], o["every"], o["avg_from"], o["games"], o["fall"]) == (.001, .1, .2, 100, 200, 49880 if n in SEVEN else 2000, 0) and (o.get("brake") or 0, o.get("turned") or 0) == (0, 0) and (TRY or (o["alpha"], o["share"], o["share_end"]) == (*PULL[a], PULL[a][1])), (stem, o)
        if ("net", seeds[0], 0) in x: start = start or x; assert all((x["net", s, 0] == start["net", s, 0]).all() for s in seeds), stem
        for (who, s, t), q in x.items():
            if t in HUND or t in (960, 980): q = np.where(g.ok, q, 0); e = g.loss(q)[0]; h = e - answer(g, q, g.ok & (q >= 1e-3)); E[n, a, who, s, t] = e, h; rows.append(dict(game=LABEL(n), kind=KIND[n], arm=a, who=who, seed=s, t=t, error=float(e), hidden=float(h)))


def cell(n, a, who=None, ts=None, i=0): w, T, seeds = HOW[KIND[n]]; return np.array([np.mean([E[n, a, who or w, s, t][i] for t in ts or T]) for s in seeds])
def ratio(a, r, kind=None, **k): return np.array([(np.log(cell(n, a, **k)) - np.log(cell(n, r, **k))) for n in KIND if kind in (None, KIND[n])])
def word(b, up, no, needed): return ("NEEDED" if b[0] >= up and b[1] > 1 else "NOT NEEDED" if b[0] <= no else "SIZE ONLY") if needed else ("ENOUGH" if b[0] <= up and b[2] < 1 else "NOT ENOUGH" if b[0] >= no else "SIZE ONLY")
MARK = {("A", "seven"): (1.5, 1.1), ("A", "thin"): (1.2, 1.05), ("A", None): (1.5, 1.1), ("B", "seven"): (.67, .9), ("B", "thin"): (.85, .95), ("B", None): (.67, .9)}
for n in KIND: print(f"{KIND[n]:5s} {LABEL(n):6s}", " | ".join(f"{a} {' '.join('%.4f' % v for v in cell(n, a))} hidden {(cell(n, a, i=1) / cell(n, a)).mean():.2f}" for a in "SPAB"), "| A/S %.2f, B/P %.2f, B/S %.2f, S/P %.2f" % tuple(np.exp(np.log(cell(n, a)).mean() - np.log(cell(n, r)).mean()) for a, r in ("AS", "BP", "BS", "SP")))
for a, r in ("AS", "BP"):
    for kind in ("seven", "thin", None):
        z = ratio(a, r, kind); b = L.band(z.mean(1)) if len(z) < 13 else None
        if b is None: h = 1.782 * z.mean(1).std(ddof=1) / 13 ** .5; b = np.exp([z.mean(), z.mean() - h, z.mean() + h])                  # t for 12 degrees of freedom
        print(f"\n{a} OVER {r}, {kind or 'all thirteen (beside)'}: {'the share is ' if kind else ''}{word(b, *MARK[a, kind], a == 'A')}\n   {L.text(b)} = {b[0]:.4f} | {(z.mean(1) < 0).sum()} of {len(z)} under 1 | seeds alone {np.exp(z[:, 0].mean()):.2f}, {np.exp(z[:, 1].mean()):.2f}", end="")
        print("" if kind is None else f" | the other weights {np.exp(ratio(a, r, kind, who='net' if kind == 'seven' else 'avg').mean()):.2f} | without its most telling game {np.exp(np.delete(z.mean(1), np.abs(z.mean(1)).argmax()).mean()):.2f}")
print("\nbeside, no line")
for a, r in ("BS", "SP", "AP"): print(f"   {a} over {r}: seven {L.text(L.band(ratio(a, r, 'seven').mean(1)))}, thin {L.text(L.band(ratio(a, r, 'thin').mean(1)))}")
q = [np.exp(ratio("B", "S", k).mean()) for k in ("seven", "thin")]; print("   share as good as the pull (B over S at most 1.1 in both kinds):", "yes" if max(q) <= 1.1 else "no")
for kind in ("seven", "thin"):
    N = [n for n in KIND if KIND[n] == kind]; print(f"   {kind}: part of the pull's gain in logs: A keeps {ratio('A', 'P', kind).mean() / ratio('S', 'P', kind).mean():.2f}, B brings {ratio('B', 'P', kind).mean() / ratio('S', 'P', kind).mean():.2f} | hidden part of the error:", ", ".join(f"{a} {np.mean([(cell(n, a, i=1) / cell(n, a)).mean() for n in N]):.2f}" for a in "SPAB"), "| open part (error less hidden):", ", ".join(f"{a} {gm([np.mean(cell(n, a) - cell(n, a, i=1)) for n in N]):.4f}" for a in "SPAB"))
    for a in "SPAB": print(f"      {a} by hundred:", " ".join(f"{t}: {gm([gm(cell(n, a, ts=(t,))) for n in N]):.4f}" for t in HUND))
if not TRY:
    with open("../results/b15-f31.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
