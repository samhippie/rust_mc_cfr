"""Topic 94, "Does better credit still pay under a battle's luck?", the coordinator's reading by the plan and its amendments, written before any run of the topic. Own count of errors, guesses and prices (b12_lib, b13_lib), nothing taken from the helper's gates
    python t94_recount.py look     2-2-3 (used): prices, scatter and V's guesses alone, no error of a player
    python t94_recount.py          the fresh bets (all in HOME/parts; every arm has to be whole)
    python t94_recount.py try      stand-ins on the eight used bets, no coin: topic 89's P-short, P-long, A, B, C, D and F23's ten in the arms' places, so that every line below runs. Its words mean nothing
END: mean exact error of passes 960, 980, 1,000, latest weights. BEST: the lowest of passes 100, 200, ... 1,000 (from 100, because the weak pull with guessed credit is best there: amendment). Seeds by geometric mean, 90% t-band on logs over bets.
A PAIR (L60 over L0, L95 over L75, V over L0, R over L0; L95-n over L0-n by the same rule): PAYS if end and best are at most 0.90 with bands under 1; LATE ONLY if just the end is; NO GAIN if both bands lie above 0.90; else SIZE ONLY. With the pull of 0.045 best decides alone.
V OVER R by the end: at most 0.90 and band under 1 = the lessons, at least 1.11 and band over 1 = ordinary steps, else level.
GATES, geometric means over bets and seeds: price = variance of the credit at the real choices, same player, lambda swapped, coin included: L0's player 0.6 over 0 in 1.6 to 2.7, L75's 0.95 over 0.75 in 1.4 to 2.2 (amendment), passes 300 and 1,000; one result scatters by 0.7 to 0.9; V's guesses at pass 995 off by at most 0.9 of L0's"""
import glob, json, os, sys
import numpy as np, pandas as pd
import b12_lib as L, b13_lib as M
MODE = (sys.argv[1:] or [""])[0]; ROOT = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; H = ROOT + "t94/"; COIN = .6
LAM = {"L0": 0., "L60": .6, "L75": .75, "L95": .95, "V": 0., "R": 0., "L0-n": 0., "L95-n": .95}; ARMS = list(LAM) if MODE != "look" else ["L0", "L75", "V"]; STAND = dict(zip(LAM, ("P-short", "B", "C", "D", "ten", "A", "P-short", "P-long")))
if MODE == "try": BETS = ("1_1_1", "1_1_2", "1_2_2", "1_2_4", "1_3_3", "2_1_2", "2_2_2", "2_3_4"); STEM = lambda b, a: f"{ROOT}b13-f23/parts/T-{b}-ten" if a == "V" else f"{ROOT}t89/parts2/T-{b}-{STAND[a]}"
elif MODE == "look": BETS = ("2_2_3",); STEM = lambda b, a: f"{H}look/T-{b}-{a}"
else: BETS = tuple(sorted({os.path.basename(f).split("-")[1] for f in glob.glob(H + "parts/T-*-L0.json")})); STEM = lambda b, a: f"{H}parts/T-{b}-{a}"; assert len(BETS) == 8 and not set(BETS) & {"1_1_1", "1_1_2", "1_2_2", "1_2_4", "1_3_3", "2_1_2", "2_2_2", "2_3_4", "2_2_3", "2_2_4", "2_3_3", "1_4_4", "2_4_4"}, BETS
KEYS = dict(share=.05, rate=.001, end=.1, clip=.2, brake=0, turned=0, avg=.99, avg_from=200, games=2000, noise=1, every=100, width=64); SAVED = (300, 995, 1000) if MODE != "try" else (300, 1000)


def spread_of(g, q, V, lam, m):
    """variance of what the trainer credits at the real choices with, over games of this play: every end counted, a toss of m at each empty place added by its weight. lam 1: also the scatter of a result round the worth of the play at the place"""
    c = g.chances(q); come = [x.prod(1) for x in c]; full = g.luck * come[0] * come[1]; root = g.n * g.A; W, _ = g.worths(q); worth = np.append((W * q).sum(1), 0.); Vn = np.append(V, 0.); free = np.append(g.free, False); s = np.zeros(4)
    for p in (0, 1):
        w = g.way[p]; aim, luck = g.pay * (1 - 2 * p), np.zeros(g.N)
        for k in range(w.shape[1] - 1, -1, -1):
            on = w[:, k] < root; at = np.where(on, w[:, k] // g.A, g.n); luck = np.where(on & ~free[at], luck + m * m, luck); here = full * free[at]; x = aim - Vn[at]
            s += [here.sum(), here @ x, here @ (x * x + luck), here @ ((aim - worth[at]) ** 2 + luck)]; aim = np.where(on, (1 - lam) * Vn[at] + lam * aim, aim); luck = np.where(on, lam * lam * luck, luck)
    return s[2] / s[0] - (s[1] / s[0]) ** 2, (s[3] / s[0]) ** .5


rows, gate, seen = [], [], []; ALPHA = set()
for b in BETS:
    for a in ARMS:
        stem = STEM(b, a); j = json.load(open(stem + ".json")); path = j["file"]
        if a == ARMS[0]: g = L.Game(path); X = np.array(json.load(open(path))["inputs"], float); follows = np.array([u >= 0 and g.free[u // g.A] for u in g.before])
        assert j["file"] == path and [tuple(k) for k in j["index"] if k[0] == "net" and k[2] == 1000] == [("net", 1, 1000), ("net", 2, 1000)]
        o, x = L.plays(stem, g); ALPHA.add(o["alpha"]); m = 0. if MODE == "try" or a.endswith("-n") else COIN
        if MODE != "try": assert all(o[k] == v for k, v in KEYS.items()) and (j["lambda"], j["lambda_value"], j["coin"], o["rounds"]) == (LAM[a], LAM[a], m, 6 if a == "R" else 2) and (j.get("extra") is not None) == (a == "V"), (stem, o)
        for (who, s, t), q in x.items():
            if t and MODE != "look": e, c, A, _ = g.loss(q); rows.append(dict(bet=b, arm=a, seed=s, who=who, t=t, error=e, hole=A[c < 5e-3].sum()))
        for t in SAVED:
            w = M.weights(stem, t)
            for r, s in enumerate((1, 2)):
                q, V = M.net(g, X, w, r); assert ("net", s, t) not in x or abs(q - x["net", s, t]).max() < 2e-5; W, vis = g.worths(q); k = np.flatnonzero(follows); off = (vis[k] @ (V[k] - (W[k] * q[k]).sum(1)) ** 2 / vis[k].sum()) ** .5; d = dict(bet=b, arm=a, seed=s, t=t, off=off); z = {l: spread_of(g, q, V, l, m) for l in (0., .6, .75, .95, 1.)}
                S, far = M.sight(g, q, M.credit(g, q, V, j["lambda"])); gate.append(d | dict(first=z[.6][0] / z[0.][0], second=z[.95][0] / z[.75][0], scatter=z[1.][1], bare=spread_of(g, q, V, .6, 0.)[0] / spread_of(g, q, V, 0., 0.)[0], credit_off=far, **{n + v: S[i][u] for i, n in enumerate(("all", "u05")) for u, v in enumerate(("_hole", "_shown"))}))
d, G = pd.DataFrame(rows), pd.DataFrame(gate); assert len(ALPHA) == 1 or MODE == "try"; PULL = max(ALPHA); LATE = MODE != "try" and PULL == .045; OUT = f"C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t94{'-' + MODE if MODE else ''}"; len(d) and d.to_csv(OUT + "-errors.csv", index=False); G.to_csv(OUT + "-gates.csv", index=False)
gm = lambda x: float(np.exp(np.log(x).mean())); print(f"pull {PULL}, {len(BETS)} bets {BETS}")
for a, col, lo, hi in (("L0", "first", 1.6, 2.7), ("L75", "second", 1.4, 2.2)):
    for t in (300, 1000): v = G[(G.arm == a) & (G.t == t)][col]; print(f"GATE price, {a}'s player at pass {t}, {'0.6 over 0' if a == 'L0' else '0.95 over 0.75'}: {gm(v):.2f} ({v.min():.2f} to {v.max():.2f})", "in" if lo <= gm(v) <= hi else "OUTSIDE", f"| without a coin {gm(G[(G.arm == a) & (G.t == t)].bare):.2f}" if a == "L0" else "")
for a in ARMS: v = G[(G.arm == a) & (G.t == 1000)].scatter; print(f"GATE scatter of a result, {a:6s} {gm(v):.3f} ({v.min():.2f} to {v.max():.2f})", "" if a.endswith("-n") else "in" if .7 <= gm(v) <= .9 else "OUTSIDE")
for t in SAVED: v = G[G.t == t].groupby(["arm", "bet"]).off.apply(gm).unstack("arm"); r = gm(v.V / v.L0); print(f"GATE guesses at pass {t}: V over L0 {r:.4f}", ("IT ACTED" if r <= .9 else "NO WORD ON LESSONS") if t == 995 else "", "| by bet", (v.V / v.L0).round(2).to_dict(), "| off by", v.mean().round(4).to_dict())
if MODE == "look": sys.exit()
N = d[d.who == "net"]; end = N[N.t.isin((960, 980, 1000))].groupby(["bet", "arm", "seed"]).error.mean(); K = N[N.t % 100 == 0]; best = K.groupby(["bet", "arm", "seed"]).error.min(); at = K.loc[K.groupby(["bet", "arm", "seed"]).error.idxmin()].set_index(["bet", "arm", "seed"]).t
late = lambda who, ts: d[(d.who == who) & d.t.isin(ts)].groupby(["bet", "arm", "seed"]).error.mean()
print("\nCOURSE, geometric means"); print(N.assign(l=np.log(N.error)).groupby(["arm", "t"]).l.mean().unstack("t").reindex(ARMS).pipe(np.exp).round(4).to_string()); print("best at pass", {a: sorted(at.xs(a, level="arm").tolist()) for a in ARMS}); print("guessed or not, end over the lowest", {a: round(gm(end.xs(a, level="arm") / best.xs(a, level="arm")), 2) for a in ARMS})
def ratio(x, u, v): z = np.log(x).groupby(["bet", "arm"]).mean().unstack("arm"); z = z[u] - z[v]; return L.band(z), np.exp(z).round(2).to_dict()
WORD = {}; passes = lambda q: q[0] <= .9 and q[2] < 1
for u, v in (("L60", "L0"), ("L95", "L75"), ("V", "L0"), ("R", "L0"), ("L95-n", "L0-n"), ("L95", "L0")):
    (e, eb), (k, kb) = ratio(end, u, v), ratio(best, u, v)
    if LATE: word = "PAYS" if passes(k) else "NO GAIN" if k[1] > .9 else "SIZE ONLY"
    else: word = "PAYS" if passes(e) and passes(k) else "LATE ONLY" if passes(e) else "NO GAIN" if e[1] > .9 and k[1] > .9 else "SIZE ONLY"
    WORD[u, v] = word; beside = (u, v) == ("L95", "L0"); print(f"\n{'beside, no line: ' if beside else ''}{u} OVER {v}: {word if not beside else ''}\n   end  {L.text(e)} = {e[0]:.5f} by bet {eb}\n   best {L.text(k)} = {k[0]:.5f} by bet {kb}")
    for n, y in (("pass 300", late("net", (280, 290, 300))), ("averaged weights, end", late("avg", (960, 980, 1000))), ("hole under 0.5%, end", N[N.t.isin((960, 980, 1000))].groupby(["bet", "arm", "seed"]).hole.mean())):
        if n.startswith("hole"): y = y.groupby("arm").mean(); print(f"   {n}: {y[u]:.4f} against {y[v]:.4f}")
        else: print(f"   {n}: {L.text(ratio(y, u, v)[0])}")
q, by = ratio(end, "V", "R"); k, kb = ratio(best, "V", "R"); vr = "THE LESSONS" if passes(q) else "ORDINARY STEPS" if q[0] >= 1.11 and q[1] > 1 else "LEVEL"; print(f"\nV OVER R: {vr}\n   end  {L.text(q)} = {q[0]:.5f} by bet {by}\n   best {L.text(k)} by bet {kb}")
c, cn = (np.log(end).groupby(["bet", "arm"]).mean().unstack("arm")[u] - np.log(end).groupby(["bet", "arm"]).mean().unstack("arm")[v] for u, v in (("L95", "L0"), ("L95-n", "L0-n"))); print("\nbeside: (L95 over L0 with the coin) over (without), end", L.text(L.band(c - cn)), "| L0 over L0-n (the coin's spread divides L0's push, too: not what luck costs)", L.text(ratio(end, "L0", "L0-n")[0]))
one, two = WORD["L60", "L0"], WORD["L95", "L75"]; n = WORD["L95-n", "L0-n"]
say = "at least one pair is only a size or late only: nothing moves on the list, the sizes are told" if {one, two} & {"SIZE ONLY", "LATE ONLY"} else {("PAYS", "PAYS"): "longer credit goes on the list first, whatever the bot's credit shows", ("PAYS", "NO GAIN"): "only if the bot's own credit is found to be poor; the count on the card comes first", ("NO GAIN", "NO GAIN"): "luck eats it, longer credit leaves the list" if n == "PAYS" else "it doesn't pay in this recipe even without the coin, so it isn't shown to be the luck", ("NO GAIN", "PAYS"): "shouldn't happen: look for a fault"}[one, two]
print(f"\nTHE TABLE: L60 over L0 {one}, L95 over L75 {two} -> {say}\nLESSONS: V {WORD['V', 'L0']}, R {WORD['R', 'L0']}, V over R {vr}")
print("\nsight by the arm's own credit, pass 300 and 1,000: shown over hole, all and best move under 0.5%; credit off at moves of 10 to 50%")
for a in ARMS: print(f"  {a:6s}", " | ".join(f"{z.all_shown.sum() / z.all_hole.sum():.2f} {z.u05_shown.sum() / max(z.u05_hole.sum(), 1e-12):.2f} (hole {z.all_hole.mean():.4f}, {z.u05_hole.mean():.4f}) off {(z.credit_off ** 2).mean() ** .5:.3f}" for t in (300, 1000) for z in (G[(G.arm == a) & (G.t == t)],)))
