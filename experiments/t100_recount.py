"""Topic 100, "Why do extra lessons for the value help?": the coordinator's reading by the plan and Amendment 1, written before any run. Own count of errors and guesses (b12_lib, b13_lib), nothing from the helper but its spread of the credit.
    python t100_recount.py         all parts have to be whole
    python t100_recount.py try     stand-ins from topic 94 on its eight bets (X = L60, XV = L95, V1 = V, R75 = R; the first four bets play the fresh ones). Its words mean nothing
WINDOW: mean exact error of passes 200, 280, 290 and 300, latest weights. Seeds by geometric mean, 90% t-band on logs over the twelve bets.
LINES: YES at 0.95 or less with the band under 1, NO at 0.98 or more, else SIZE ONLY.   XV over X (do lessons work through the player's own weights), X over L75 (does truer credit help; no YES if the geometric mean of the four fresh bets is over 1),
       V1 over L75 (does one round of lessons do), R75 over L75 (are lessons only more steps: a YES takes XV's and V1's reading away, SIZE ONLY is told with them).
VOID: a run whose error in the window is over twice its rival's (X, V1, R75, V75: L75; XV: X) is named; the words are given with and without its bet.   Beside, no line: V75 over L75 (all, stored, fresh), V75 over R75, V1 over V75, XV over V75; every kept pass; each seed;
averaged weights; the credit's spread over L75's; how far the own guesses are off at pass 300 (root mean square over the places after a choice, by visits, worths under the player's own play, no coin)."""
import csv, json, sys
import numpy as np
import b12_lib as L, b13_lib as M
TRY = sys.argv[1:] == ["try"]; D = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; OLD = ("1_1_3", "1_2_3", "1_3_2", "2_1_1", "2_1_3", "2_2_1", "1_1_4", "1_3_4"); FRESH = ("2_3_2", "3_1_1", "3_1_2", "3_2_2") if not TRY else OLD[:4]; BETS = (OLD if not TRY else OLD[4:]) + FRESH
ARMS = ("L75", "V75", "X", "XV", "V1", "R75"); STAND = dict(L75="L75", V75="V", X="L60", XV="L95", V1="V", R75="R"); WINDOW = (200, 280, 290, 300); gm = lambda x: float(np.exp(np.mean(np.log(x))))


def stem(b, a):
    if TRY: return f"{D}t94/parts/T-{b}-{STAND[a]}"
    if b in OLD and a in ("L75", "V75"): return f"{D}t94/parts/T-{b}-L75" if a == "L75" else f"{D}b14/parts-T/T-{b}-L75-V"
    return f"{D}t100/parts/T-{b}-{a}"


E, off, spread, rows = {}, {}, {}, []
for b in BETS:
    path = f"{D}{'t94' if b in OLD else 't100'}/games/T_{b}.json"; g = L.Game(path); X = np.array(json.load(open(path))["inputs"], float); follows = np.flatnonzero([u >= 0 and g.free[u // g.A] for u in g.before]); first = None
    for a in ARMS:
        z = stem(b, a); j = json.load(open(z + ".json")); o, x = L.plays(z, g); want = dict(share=.05, rate=.001, end=.1, clip=.2, brake=0, turned=0, avg=.99, avg_from=200, games=2000, noise=1, every=100, width=64, alpha=.1, fall=0)
        assert all(o[k] == v for k, v in want.items()) and j["coin"] == .6 and j["file"].replace("\\", "/").lower() == path.lower(), (z, o)
        if not TRY:
            assert (j["lambda"], j["lambda_value"], o["rounds"]) == (.75, .75, 6 if a == "R75" else 2) and (j.get("extra") or {}).get("rounds") == {"V75": 4, "XV": 4, "V1": 1}.get(a), (z, j.get("extra"))
            if "t100" in z: assert (j["arm"], j["credit"]) == (a, "exact" if a in ("X", "XV") else "own"), z
        first = first if first is not None else x; assert all((x["net", s, 0] == first["net", s, 0]).all() for s in (1, 2)), z                    # the same start
        for (who, s, t), q in x.items():
            if 0 < t <= 300: e, c, A, _ = g.loss(q); E[a, b, s, who, t] = e; rows.append(dict(bet=b, arm=a, seed=s, who=who, t=t, error=float(e), hole=float(A[c < 5e-3].sum())))
        w = M.weights(z, 300)
        for r, s in enumerate((1, 2)): q, V = M.net(g, X, w, r); assert abs(q - x["net", s, 300]).max() < 2e-5, z; W, vis = g.worths(q); off[a, b, s] = float((vis[follows] @ (V[follows] - (W[follows] * q[follows]).sum(1)) ** 2 / vis[follows].sum()) ** .5)
        if not TRY and "t100" in z:
            for r in csv.DictReader(open(z + "-credit.csv")): spread[a, b, int(r["seed"]), int(r["t"])] = float(r["spread"])
win = lambda a, who="net", bets=BETS, ts=WINDOW: np.array([[np.mean([E[a, b, s, who, t] for t in ts]) for s in (1, 2)] for b in bets]); ratio = lambda a, r, **k: np.log(win(a, **k)) - np.log(win(r, **k))
def word(b, veto=False): w = "YES" if b[0] <= .95 and b[2] < 1 else "NO" if b[0] >= .98 else "SIZE ONLY"; return "NO YES, the fresh bets alone say over 1" if w == "YES" and veto else w


both = [t for t in (50, 100, 150, 200, 250, 280, 290, 300) if all((a, b, 1, "net", t) in E for a in ARMS for b in BETS)]; new = [t for t in (50, 150, 250) if all((a, b, 1, "net", t) in E for a in ("X", "XV", "V1", "R75") for b in BETS)]
print("course, geometric means over bets and seeds, passes", both)
for a in ARMS: print(f"  {a:4s}", " ".join("%.4f" % gm(win(a, ts=(t,))) for t in both), "| window %.4f, averaged weights %.4f | own guesses off %.4f" % (gm(win(a)), gm(win(a, "avg")), gm([off[a, b, s] for b in BETS for s in (1, 2)])))
void = [(a, BETS[i], s + 1) for a, r in (("X", "L75"), ("V1", "L75"), ("R75", "L75"), ("V75", "L75"), ("XV", "X")) for i, s in zip(*np.nonzero(ratio(a, r) > np.log(2)))]; print("\nover twice the rival's error:", void or "none"); W = {}
for a, r, what in (("XV", "X", "lessons through the player's own weights"), ("X", "L75", "truer credit"), ("V1", "L75", "one round of lessons"), ("R75", "L75", "only more steps")):
    z = ratio(a, r); b = L.band(z.mean(1)); f = float(np.exp(ratio(a, r, bets=FRESH).mean())); W[a] = word(b, a == "X" and f > 1)
    print(f"\n{a} OVER {r} ({what}): {W[a]}\n   window {L.text(b)} = {b[0]:.5f} | better on {(z.mean(1) < 0).sum()} of 12 | fresh four {f:.3f}, stored eight {np.exp(ratio(a, r, bets=[x for x in BETS if x not in FRESH]).mean()):.3f} | by bet {({x: round(float(np.exp(v)), 2) for x, v in zip(BETS, z.mean(1))})} | scatter {z.mean(1).std(ddof=1):.3f}")
    print("   seeds alone:", ", ".join(L.text(L.band(z[:, k])) for k in (0, 1)), "| averaged weights:", L.text(L.band(ratio(a, r, who="avg").mean(1))))
    print("   by pass:", " | ".join(f"{t}: {L.text(L.band(ratio(a, r, ts=(t,)).mean(1)))}" for t in both), "" if r == "L75" or not new else "| " + " | ".join(f"{t}: {L.text(L.band(ratio(a, r, ts=(t,)).mean(1)))}" for t in new))
    if any(v[0] in (a, r) for v in void): keep = [i for i, x in enumerate(BETS) if x not in {v[1] for v in void if v[0] in (a, r)}]; print("   without the void bets:", L.text(L.band(z.mean(1)[keep])), word(L.band(z.mean(1)[keep])))
print("\nbeside, no line")
for a, r in (("V75", "L75"), ("V75", "R75"), ("V1", "V75"), ("XV", "V75")): z = ratio(a, r); print(f"   {a} over {r}: {L.text(L.band(z.mean(1)))}, better on {(z.mean(1) < 0).sum()} of 12 | fresh four {L.text(L.band(ratio(a, r, bets=FRESH).mean(1)))} | by pass", " ".join(f"{t}: {np.exp(ratio(a, r, ts=(t,)).mean()):.3f}" for t in both))
for a in ("X", "XV", "V1", "R75"): z = np.array([[np.log(off[a, b, s] / off["L75", b, s]) for s in (1, 2)] for b in BETS]).mean(1); print(f"   own guesses off, {a} over L75: {L.text(L.band(z))}", end="")
print()
if not TRY:
    for a in ("V75", "X", "XV", "V1", "R75"): z = [np.mean([spread[a, b, s, t] / spread["L75", b, s, t] for s in (1, 2) for t in range(201, 301)]) for b in FRESH]; print(f"   spread of the credit in use over L75's, passes 201 to 300, fresh bets: {a} {np.mean(z):.3f}")
print("\nWHAT IT SAYS:", {("YES", "NO"): "the weights: the reading on stored games is dropped as a gate for the bot", ("NO", "YES"): "credit: read first on the bot's stored games", ("YES", "YES"): "both: a bad reading doesn't rule lessons out", ("NO", "NO"): "neither: look for an error first, V75 over L75 is above"}.get((W["XV"], W["X"]), f"no row of the table: XV over X {W['XV']}, X over L75 {W['X']}"), "|", "R75 says YES: lessons may be just steps, XV and V1 lose their reading" if W["R75"] == "YES" else f"R75 over L75 {W['R75']}")
if not TRY:
    with open("../results/t100.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    with open("../results/t100-guesses.csv", "w", newline="\n") as f: f.write("arm,bet,seed,off\n" + "".join(f"{a},{b},{s},{v:.9g}\n" for (a, b, s), v in off.items()))
