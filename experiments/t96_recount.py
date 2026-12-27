"""Topic 96 (its own tries, or its neighbours?), the coordinator's reading by the plan of 2026-12-27 with its amendments 1 to 11, written before any run.
    python t96_recount.py [bets]        six fresh bets, or those named (1_2: the look, for the gates only, prints no number of a network arm)
    python t96_recount.py phase1        after phase 1 of all six, before any phase 2: which bets stay (15 places under 2% in each half, mean of both seeds, by the main arms' player). At least four must, else every line says size only
Rise: ln chance of the raise, latest weights, pass 100 of phase 2 less the turn; mean over the counting places of both seeds together, then over bets, 90% t band.
Counting places, by phase-1 player and seed: in the tenth, raise under 2% at the turn (1% before the look on 1-2, LIMIT=0.01 gives that beside it, without a line; tables: no limit, as their raises hardly sink), leads its rival by 0.04 or more in both games at the turn's play, half a visit a pass or more (exact, 2,000 games).
Line 1: Scattered / All (geometric; a rise under 0.05 of All's counts as that). At most 0.5, band under 1: neighbours. At least 0.8: own place.
Line 2, each half against Scattered at the same places, over All's rise at all counting places: (Tries - Scattered) at the half with tries; spillover: the same at the half without; own tries: the one less the other. At least 0.3, band over 0: tries help. At most 0.1: they don't.
The statement is refuted by own tries of 0.1 or more, at 2% with the band over 0 or at 20% with the band over 0.03; it holds in this test if own tries at 20% are under 0.05 and the band ends under 0.1. Foretold (t96_sum2.py): line 2 0.022 and 0.22, spillover 0.021 and 0.21, own 0.001 and 0.01, Scattered 0.
Payoffs are taken as the files have them (old range 2), never rescaled."""
import hashlib, json, os, sys
import numpy as np
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t96/"; FEE = os.environ.get("FEE", "f0p3"); LIMIT = float(os.environ.get("LIMIT", .02)); BETS = tuple(a for a in sys.argv[1:] if a != "phase1") or ("1_5", "2_6", "3_5", "4_2", "4_3", "5_2"); LOOK = "1_2" in BETS; T = (0, 50, 100, 150, 200, 250, 300)
FAM = {"One": ("All", "Scattered", "Tries", "Tries-20"), "One-0": ("All-0", "Scattered-0"), "One-T": ("All-T", "Scattered-T")}; WANT = {"One": ("net", .001, .05), "One-0": ("net", .001, 0.), "One-T": ("table", .003333, .05)}
num = lambda t: int(hashlib.sha256(t.encode()).hexdigest(), 16)


def game(b, which): p = f"{H}games/thin_{b}{which and '-' + FEE + '-' + which}.json"; g = L.Game(p); g.pay = np.array(json.load(open(p))["value"], float); return g


def band(v): v = np.asarray(v, float); h = L.T95[len(v)] * v.std(ddof=1) / len(v) ** .5 if len(v) > 1 else np.nan; return v.mean(), v.mean() - h, v.mean() + h


R, GATE, ENOUGH, OUT, PHASE1 = {}, [], {}, [], "phase1" in sys.argv
for b in BETS:
    plain, every, some = game(b, ""), game(b, "all"), game(b, "scattered"); n = plain.n; r = np.flatnonzero(plain.ok[:, 2] & plain.free); o = np.where(plain.ok[r, 1], 1, 0); B = b.replace("_", "-"); ten = np.array([num(f"t96 {B} {i}") % 10 == 0 for i in r]); half = np.array([num(f"t96 try {B} {i}") % 2 == 0 for i in r])
    m = json.load(open(f"{H}games/thin_{b}-marks.json")); assert (m["raise"], m["tenth"], m["tries"]) == (r.tolist(), r[ten].tolist(), r[ten & half].tolist()) and (plain.ok[r].sum(1) == 2).all()
    for one, arms in FAM.items():
        def part(a): s, x = L.plays(f"{H}parts/thin-{b}-{FEE}-{a}", plain); assert (s["kind"], round(s["rate"], 6), s["share"], s["alpha"], s["clip"], s["games"], s["every"], s["end"]) == (*WANT[one], .1, .2, 2000, 100, 1), (b, a, s); return x
        P = {one: part(one)} if one == "One" or not PHASE1 else {}; C = []
        if not P: continue
        for s in (1, 2):
            q = P[one]["net", s, 300]; lead, vis = [], None
            for g in (every, some): W, vis = g.worths(q); lead.append(W[r, 2] - W[r, o])
            good = ten & (np.minimum(*lead) >= .04) & (2000 * vis[r] >= .5); c = good & (q[r, 2] < (LIMIT if one != "One-T" else 2)); C.append(c); GATE.append((b, one, s, (c & half).sum(), (c & ~half).sum(), np.abs(lead[0] - lead[1])[c].mean() / np.mean(lead, 0)[c].mean(), np.median(q[r, 2][c]), (2000 * vis[r])[c].mean(), np.mean(lead, 0)[c].mean()))
            if one == "One": k = good & (q[r, 2] < .02); ENOUGH.setdefault(b, []).append(((k & half).sum(), (k & ~half).sum()))
        if one == "One" and min(np.mean(ENOUGH[b], 0)) < 15: print(f"LEFT OUT, too few places under 2% after phase 1: {b}", ENOUGH[b]); OUT.append(b); break
        if PHASE1: continue
        for a in arms: P[a] = part(a); assert all((P[a]["net", s, 0] == P[one]["net", s, 300]).all() for s in (1, 2)), (b, a)
        for a in arms:
            for t in T:
                d = [np.log(P[a]["net", s, t][r, 2] / P[a]["net", s, 0][r, 2]) for s in (1, 2)]; mean = lambda w: np.concatenate([d[k][C[k] & w] for k in (0, 1)]).mean(); R[b, a, t] = mean(half | ~half), mean(half), mean(~half), np.mean([(P[a]["net", s, t][r, 2][C[s - 1]] >= .05).mean() for s in (1, 2)])
    if b in OUT or PHASE1: continue
    for a in ("Tries", "Tries-20"):
        k = np.fromfile(f"{H}parts/thin-{b}-{FEE}-{a}-tries.i16", "<i2").reshape(300, 2, n); assert not k[:, :, np.setdiff1d(np.arange(n), r[ten & half])].any(); v = np.fromfile(f"{H}parts/thin-{b}-{FEE}-{a}-seen.i64", "<i8").reshape(7, 2, n)[2][:, r[ten & half]].sum(); print(f"{B} {a}: tries a pass, passes 1 to 100 {k[:100].sum() / 200:.1f}, by visit {k[:100].sum() / v:.4f}")

print("\n== gates: bet, phase-1 player, seed | places with tries, without | leads apart | median chance at the turn, visits a pass, lead"); [print(f"{b} {one:5s} {s} | {x} {y} | {z:.3f} | {c:.5f} {v:.1f} {l:.2f}") for b, one, s, x, y, z, c, v, l in GATE]
if PHASE1: print("bets that stay:", [b for b in BETS if b not in OUT], "| left out:", OUT); sys.exit()
BETS = tuple(b for b in BETS if b not in OUT); FEW = len(BETS) < 4 and not LOOK; print("bets read:", BETS, "FEWER THAN FOUR: EVERY LINE SAYS SIZE ONLY" if FEW else ""); bad = set()
if not BETS: sys.exit("no bet is left")
for b in BETS:
    for one in FAM:
        z = np.array([g[3:6] for g in GATE if g[:2] == (b, one)], float).mean(0); short = one != "One-T" and (z[0] + z[1] < 30 or min(z[:2]) < 15)
        if short or z[2] > .1: print("GATE FAILS:", b, one, z.round(3)); bad.add((b, one))
    if R[b, "All", 100][0] < np.log(2): print("GATE FAILS: All rises by less than ln 2", b); bad.add((b, "One"))
tab = [R[b, "Scattered-T", 100][0] / R[b, "All-T", 100][0] for b in BETS]; g = np.exp(np.log(np.maximum(tab, .05)).mean()); print("tables, Scattered / All by bet", np.round(tab, 3), "geometric mean %.3f" % g, "" if .8 <= g <= 1.25 else "GATE FAILS: outside 0.8 to 1.25", "| rise of All-T", np.round([R[b, "All-T", 100][0] for b in BETS], 2), "| All rises by over ln 2 in", [b for b in BETS if R[b, "All", 100][0] >= np.log(2)])
if LOOK: sys.exit("the look: no ratio between network arms is printed")

print("\n== rise by pass, mean over bets (all counting places | half with tries | half without | share back at 5%)")
for a in sum(FAM.values(), ()): print(f"{a:12s}", " ".join("%d: %.2f|%.2f|%.2f|%.2f " % (t, *np.mean([R[b, a, t] for b in BETS], 0)) for t in T[1:]))


def lines(t, say):
    A = np.array([R[b, "All", t][0] for b in BETS]); S = np.array([R[b, "Scattered", t] for b in BETS]); q = S[:, 0] / A; f = np.maximum(q, .05); m = np.exp(band(np.log(f))); w = "NEIGHBOURS" if m[0] <= .5 and m[2] < 1 else "OWN PLACE" if m[0] >= .8 else "size only"
    print(f"pass {t} | line 1, Scattered / All {m[0]:.3f} ({m[1]:.2f} to {m[2]:.2f})", w if say else "", "| by bet", q.round(3), "| counted as 0.05:", [b for b, x in zip(BETS, q) if x < .05]); keep = {}
    for a in ("Tries", "Tries-20"):
        D = np.array([R[b, a, t] for b in BETS]); two, spill = (D[:, 1] - S[:, 1]) / A, (D[:, 2] - S[:, 2]) / A; own = two - spill
        for name, v in (("line 2, half with tries", two), ("spillover, half without", spill), ("own tries", own)): m = keep[a, name] = band(v); w = "" if name != "line 2, half with tries" else "TRIES HELP" if m[0] >= .3 and m[1] > 0 else "THEY DON'T" if m[0] <= .1 else "size only"; print(f"   {a:8s} {name:24s} {m[0]:.3f} ({m[1]:.3f} to {m[2]:.3f})", w if say else "", "| by bet", v.round(3))
    x, y = keep["Tries", "own tries"], keep["Tries-20", "own tries"]; print("   the statement:", "REFUTED" if x[0] >= .1 and x[1] > 0 or y[0] >= .1 and y[1] > .03 else "HOLDS in this test" if y[0] < .05 and y[2] < .1 else "open") if say else None
    print("   dose, 20%% over 2%%: line 2 %.1f, spillover %.1f" % tuple(keep["Tries-20", k][0] / keep["Tries", k][0] for k in ("line 2, half with tries", "spillover, half without")))


print(("\n== THE LINES" if not FEW else "\n== FEWER THAN FOUR BETS, SIZE ONLY: no word below counts") if LIMIT == .02 else f"\n== BESIDE THE LINES, places under {LIMIT}", "(gates failed: " + str(sorted(bad)) + ")" if bad else "(all gates hold)"); lines(100, LIMIT == .02 and not FEW); print("\n== beside it"); [lines(t, False) for t in (50, 200, 300)]
for x, y in (("All-0", "All"), ("Scattered-0", "All-0"), ("Scattered-T", "All-T")): m = band([R[b, x, 100][0] / R[b, y, 100][0] for b in BETS]); print(f"{x} over {y}, pass 100: {m[0]:.3f} ({m[1]:.3f} to {m[2]:.3f}) | by bet", np.round([R[b, x, 100][0] / R[b, y, 100][0] for b in BETS], 3), "(places chosen by each arm's own phase-1 player)")
