"""Follow-ups F25 to F28 of batch 14: the coordinator's reading by the plan (research_topics_14/follow-ups.md) and the points agreed after the check of 2026-12-28, written before any run. Own count (b12_lib, b13_lib), nothing from the helper.
    python b14_recount.py f26t|f26s|f25|f27|f28      the reading of that follow-up; its arms have to be whole
    python b14_recount.py try                        all five on stand-ins from topics 94, 98 and 96. Its words mean nothing
GAME T (F25, F26 in T, F27): eight bets of topic 94, seeds 1 and 2, latest weights, exact error, mean of passes 960, 980, 1,000. Seeds by geometric mean, 90% t-band on logs over bets. The rivals' errors are topic 94's (results/t94.csv, same code).
  F25  L75-V over L75: at most 0.90, band under 1 = YES; 0.95 or more = NO; else size only
  F26  L75-E over L75: at most 0.90, band under 1 = YES; 1.00 or more = NO; else size only
  F27  L75-H over L75 and L0-H over L0: at most 0.85, band under 1 = YES; 0.95 or more = NO; else size only. L75-H over L0-H: at most 0.90, band under 1 = CREDIT STILL PAYS; else not shown
F26, THE SEVEN (topic 98's high games, seeds 3 and 4), SE over S: averaged weights at pass 1,000 (amendment 1; 0.7% of the average is older than pass 501; one stored S run scatters by 0.109 there, by 0.103 with topic 98's mean of passes 800, 900, 1,000, by 0.677 and 0.585 with latest weights). HIDDEN SHARE of a game: mean over its two seeds of the part of the error that a perfect answer wins only with moves under 0.1%.
  PAYS: at most 0.70, band under 1. SAFE: share under 0.1 in six of seven or more. UNDOES THE CURE: share 0.3 or more in three or more. Latest weights and topic 98's mean of three passes stand beside, no line
F28 (topic 96's six bets, seeds 1 and 2, places and rise as in t96_recount.py: tenth, raise under 2% at the turn, lead 0.04 or more in both games, half a visit a pass), pass 100: (new - Scattered) over All, all counting places, plain means, 90% t-band over bets
  0.3 or more, band over 0 = HELD DOWN; 0.1 or less = MISSING HELP; else size only. ARM THAT DECIDES (amendment 7): Hush (the other raise places give neither gain nor pull; the cap on the norm from the full gradient, Adam's divider the larger of the full and the silenced one, amendment 8: its steps can be shorter than Scattered's, not longer. Step lengths, root mean square over the rate, passes 2 to 100, stand beside it; MISSING HELP with steps under 0.8 of Scattered's is told as such in the same line).
  Beside it, no line: Quiet (the same silence, divider and cap from what is left, so the tenth may take larger steps) and Neutral (a raise there neither pays nor earns): at the turn those places push raises up with 0.21 of All's push (b14_sum.py). Leads of the raise at the turn and at pass 100, by each arm's own play in its own game, are listed (amendment 2)"""
import csv, hashlib, json, sys
from collections import defaultdict
import numpy as np
import b12_lib as L, b13_lib as M
WHAT = sys.argv[1]; TRY = WHAT == "try"; assert WHAT in ("try", "f25", "f26t", "f26s", "f27", "f28"); D = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; H = D + "b14/"; gm = lambda x: float(np.exp(np.mean(np.log(x))))


def save(rows, name):
    if TRY or not rows: return
    with open(f"../results/{name}.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def word(b, yes, no): return "YES" if b[0] <= yes and b[2] < 1 else "NO" if no and b[0] >= no else "SIZE ONLY"


def game_t(new, pairs):
    """new: arm -> (lambda, settings that differ, stand-in). pairs: (name, arm, rival, yes, no)"""
    E, C, S, rows, sight = {}, defaultdict(list), {}, [], []
    for r in csv.DictReader(open("../results/t94.csv")): E[r["arm"], r["bet"], int(r["seed"]), r["who"], int(r["t"])] = float(r["error"]), float(r["hole"])
    B = sorted({k[1] for k in E}); assert len(B) == 8
    for r in csv.DictReader(open("../results/t94-gates.csv")): S[r["arm"], r["bet"], int(r["seed"]), int(r["t"])] = [float(r[k]) for k in ("all_hole", "all_shown", "u05_hole", "u05_shown", "credit_off", "off")]
    for b in B:
        rival = json.load(open(f"{D}t94/parts/T-{b}-L75.json")); g = L.Game(rival["file"]); X = np.array(json.load(open(rival["file"]))["inputs"], float); follows = np.array([u >= 0 and g.free[u // g.A] for u in g.before])
        for a, (lam, other, stand) in new.items():
            stem = f"{D}t94/parts/T-{b}-{stand}" if TRY else f"{H}parts-T/T-{b}-{a}"; j = json.load(open(stem + ".json")); o, x = L.plays(stem, g); base = a.split("-")[0]
            if not TRY:
                want = dict(share=.05, rate=.001, end=.1, clip=.2, brake=0, turned=0, avg=.99, avg_from=200, games=2000, noise=1, every=100, width=64, alpha=.1, fall=0) | other; assert all(o[k] == v for k, v in want.items()) and (j["file"], j["lambda"], j["lambda_value"], j["coin"], o["rounds"]) == (rival["file"], lam, lam, .6, 2) and (j.get("extra") is not None) == (a == "L75-V"), (stem, o)
                old = L.plays(f"{D}t94/parts/T-{b}-{base}", g)[1]; assert set(old) == set(x) and all((x["net", s, 0] == old["net", s, 0]).all() for s in (1, 2)); same = [k for k in x if (x[k] == old[k]).all()]
                if a == "L75-E": assert set(same) == {k for k in x if k[2] <= 500}, (stem, sorted(same)[-3:])
                else: assert {k[2] for k in same} == {0}, (stem, same)
            for (who, s, t), q in x.items():
                if t: e, c, A, _ = g.loss(q); E[a, b, s, who, t] = e, A[c < 5e-3].sum(); rows.append(dict(bet=b, arm=a, seed=s, who=who, t=t, error=float(e), hole=float(A[c < 5e-3].sum())))
            for t in (300, 1000):
                w = M.weights(stem, t)
                for r, s in enumerate((1, 2)): q, V = M.net(g, X, w, r); assert abs(q - x["net", s, t]).max() < 2e-5; W, vis = g.worths(q); k = np.flatnonzero(follows); off = (vis[k] @ (V[k] - (W[k] * q[k]).sum(1)) ** 2 / vis[k].sum()) ** .5; z, far = M.sight(g, q, M.credit(g, q, V, lam if not TRY else j["lambda"])); S[a, b, s, t] = [z[0][0], z[0][1], z[1][0], z[1][1], far, off]; sight.append(dict(bet=b, arm=a, seed=s, t=t, all_hole=float(z[0][0]), all_shown=float(z[0][1]), u05_hole=float(z[1][0]), u05_shown=float(z[1][1]), credit_off=float(far), off=float(off)))
    save(rows, f"b14-{WHAT}"); save(sight, f"b14-{WHAT}-sight")
    def end(a, who="net", ts=(960, 980, 1000), i=0): return np.array([[np.mean([E[a, b, s, who, t][i] for t in ts]) for s in (1, 2)] for b in B])
    names = list(dict.fromkeys(n for p in pairs for n in p[1:3])); show = (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000); print("\ncourse, geometric means, passes", show)
    for a in names: print(f"  {a:6s}", " ".join("%.4f" % gm(end(a, ts=(t,))) for t in show), "| end %.4f, averaged %.4f, holes under 0.5%% %.4f" % (gm(end(a)), gm(end(a, "avg")), end(a, i=1).mean()), "| end over lowest of the hundreds %.2f" % gm(end(a) / np.min([end(a, ts=(t,)) for t in show], 0)))
    for name, a, r, yes, no in pairs:
        z = np.log(end(a)) - np.log(end(r)); b = L.band(z.mean(1)); print(f"\n{name}, {a} OVER {r}: {word(b, yes, no) if no else 'CREDIT STILL PAYS' if word(b, yes, no) == 'YES' else 'NOT SHOWN'}   (yes at {yes} or less, band under 1; no at {no or 'no mark'})\n   end {L.text(b)} = {b[0]:.5f} | better on {(z.mean(1) < 0).sum()} of 8 | by bet", dict(zip(B, np.exp(z.mean(1)).round(2).tolist())), f"| scatter {z.mean(1).std(ddof=1):.3f}")
        for n, v in [("seed 1 alone", z[:, 0]), ("seed 2 alone", z[:, 1])] + [(f"pass {t}", (np.log(end(a, ts=(t,))) - np.log(end(r, ts=(t,)))).mean(1)) for t in (500, 700)] + [("averaged weights, end", (np.log(end(a, "avg")) - np.log(end(r, "avg"))).mean(1))]: print(f"   {n}: {L.text(L.band(v))}")
        v = np.log(np.min([end(a, ts=(t,)) for t in show], 0)) - np.log(np.min([end(r, ts=(t,)) for t in show], 0)); print(f"   lowest of the hundreds: {L.text(L.band(v.mean(1)))}")
    print("\nsight by the arm's own credit, passes 300 and 1,000: shown over hole, all and best move under 0.5% (holes); credit off at moves of 10 to 50%; guesses off")
    for a in names: print(f"  {a:6s}", " | ".join("%.2f %.2f (%.4f, %.4f) %.3f %.4f" % (v[:, 1].sum() / v[:, 0].sum(), v[:, 3].sum() / max(v[:, 2].sum(), 1e-12), v[:, 0].mean(), v[:, 2].mean(), (v[:, 4] ** 2).mean() ** .5, gm(v[:, 5])) for t in (300, 1000) for v in (np.array([S[a, b, s, t] for b in B for s in (1, 2)]),)))


def seven():
    import types; src = open("t98_recount.py", encoding="utf-8").read().split("\ndef forecast")[0]; T = types.ModuleType("t98"); argv, sys.argv = sys.argv, ["x"]; exec(compile(src, "t98_recount.py", "exec"), T.__dict__); sys.argv = argv       # its games, `answer`
    G = [n for n in T.NAMES if T.cls(n) == "high"]; assert len(G) == 7; Z, rows = {}, []; TS = (500, 600, 700, 800, 900, 1000)
    for n in G:
        g = L.Game(f"{D}t72/games/{n}.json"); old = f"{D}t98/parts/{n}-S"; new = f"{D}t98/parts/{n}-P" if TRY else f"{H}parts-98/{n}-SE"; plays = {}
        for a, stem in (("S", old), ("SE", new)):
            o, x = L.plays(stem, g); plays[a] = x; assert (o["share"], o["games"], o["every"], o["avg_from"], o["rate"], o["end"]) == (.05, 49880, 100, 200, .001, .1) and {k[1] for k in x} == {3, 4}, (stem, o); assert TRY or (o["alpha"], o["fall"]) == ((.1, 0) if a == "S" else (.1, 501)) and (a == "S" or o["alpha_end"] == .045), (stem, o)
            for who in ("avg", "net"):
                for s in (3, 4):
                    for t in TS: q = x[who, s, t]; whole, part = T.answer(g, q, g.ok), T.answer(g, q, g.ok & (q >= 1e-3)); Z[n, a, who, s, t] = whole, whole - part; rows.append(dict(game=n, arm=a, who=who, seed=s, t=t, error=float(whole), hidden=float(whole - part)))
        if not TRY: x, y = plays["SE"], plays["S"]; assert set(x) == set(y) and {k for k in x if (x[k] == y[k]).all()} == {k for k in x if k[2] <= 500}, n
    save(rows, "b14-f26s"); last = (800, 900, 1000); end = lambda a, who, ts=last: np.array([[np.mean([Z[n, a, who, s, t] for t in ts], 0) for s in (3, 4)] for n in G]); kd = np.array([T.kind(n) for n in G])     # game x seed x (error, hidden)
    F = {T.short(r["game"]): r for r in csv.DictReader(open("../results/t98-forecast.csv"))}
    for who, ts, t in (("avg", (1000,), ""), ("net", (1000,), " (latest weights, no line)"), ("avg", last, " (averaged, passes 800 to 1,000, no line)"), ("net", last, " (latest, passes 800 to 1,000, no line)")):
        x, y = end("SE", who, ts), end("S", who, ts); z = np.log(x[..., 0] / y[..., 0]).mean(1); b = L.band(z); share = (x[..., 1] / x[..., 0]).mean(1); safe, undone = (share < .1).sum(), (share >= .3).sum(); pays = b[0] <= .7 and b[2] < 1
        say = "UNDOES THE CURE" if undone >= 3 else "PAYS AND IS SAFE" if pays and safe >= 6 else "PAYS, SAFETY OPEN" if pays else "SAFE, SIZE ONLY" if safe >= 6 else "SIZE ONLY, SAFETY OPEN"
        print(f"\nF26, THE SEVEN, SE OVER S{t}: {say if not t else ''}\n   {L.text(b)} = {b[0]:.5f} | poker {np.exp(z[kd == 'poker'].mean()):.2f}, dice {np.exp(z[kd == 'dice'].mean()):.2f} | better in {(z < 0).sum()} of 7 | share under 0.1 in {safe}, 0.3 or more in {undone}")
        if ts == (1000,):
            for n, p, q, r, h in zip(G, x, y, z, share): print(f"   {T.kind(n):5s} {T.short(n)}: SE {p[0, 0]:.4f} {p[1, 0]:.4f} (hidden {p[0, 1] / p[0, 0]:.2f} {p[1, 1] / p[1, 0]:.2f}) | S {q[0, 0]:.4f} {q[1, 0]:.4f} | {np.exp(r):.2f}", f"| table at 0.045 {float(F[T.short(n)]['table_045']):.4f}, at 0.1 {float(F[T.short(n)]['table_1']):.4f}" if who == "avg" else "")
    print("\ncourse, averaged weights, geometric means at passes", TS); [print(f"  {a:3s}", " ".join("%.4f" % gm(end(a, "avg", (t,))[..., 0]) for t in TS), "| hidden share", " ".join("%.2f" % (end(a, "avg", (t,))[..., 1] / end(a, "avg", (t,))[..., 0]).mean() for t in TS)) for a in ("S", "SE")]


def held():
    X = D + "t96/"; num = lambda t: int(hashlib.sha256(t.encode()).hexdigest(), 16); BETS = ("1_5", "2_6", "3_5", "4_2", "4_3", "5_2"); T = (50, 100, 150, 200, 250, 300); R, rows, count, LEAD = {}, [], {}, defaultdict(list)
    def game(b, k): p = f"{X}games/thin_{b}-f0p3-{k}.json"; g = L.Game(p); g.pay = np.array(json.load(open(p))["value"], float); return g
    for b in BETS:
        every, some = game(b, "all"), game(b, "scattered"); r = np.flatnonzero(every.ok[:, 2] & every.free); o = np.where(every.ok[r, 1], 1, 0); ten = np.array([num(f"t96 {b.replace('_', '-')} {i}") % 10 == 0 for i in r]); q0 = L.plays(f"{X}parts/thin-{b}-f0p3-One", every)[1]; C = []
        for s in (1, 2):
            q = q0["net", s, 300]; lead = []
            for g in (every, some): W, vis = g.worths(q); lead.append(W[r, 2] - W[r, o])
            C.append(ten & (np.minimum(*lead) >= .04) & (2000 * vis[r] >= .5) & (q[r, 2] < .02))
        count[b] = [int(c.sum()) for c in C]
        for a, stem in (("All", X + "parts/thin-%s-f0p3-All"), ("Scattered", X + "parts/thin-%s-f0p3-Scattered"), ("Hush", X + "parts/thin-%s-f0p3-Tries" if TRY else H + "parts-96/thin-%s-f0p3-Hush"), ("Quiet", X + "parts/thin-%s-f0p3-Tries" if TRY else H + "parts-96/thin-%s-f0p3-Quiet"), ("Neutral", X + "parts/thin-%s-f0p3-Tries-20" if TRY else H + "parts-96/thin-%s-f0p3-Neutral")):
            o_, x = L.plays(stem % b, every); j = json.load(open(stem % b + ".json")); assert TRY or a in ("All", "Scattered") or (j["arm"], bool(j["silent"])) == (a, a != "Neutral"), (b, a, j["arm"]); assert (o_["rate"], o_["share"], o_["alpha"], o_["clip"], o_["games"], o_["every"], o_["end"]) == (.001, .05, .1, .2, 2000, 100, 1), (b, a, o_); assert all((x["net", s, 0] == q0["net", s, 300]).all() for s in (1, 2)), (b, a)
            own = every if a == "All" else some
            if a == "Neutral": own = game(b, "scattered"); own.pay = some.pay + .75 * (every.pay - some.pay)
            for t in (0, 100):
                for s in (1, 2): W, vis = own.worths(x["net", s, t]); l = W[r, 2] - W[r, o]; c, e = C[s - 1], ~ten; LEAD[a, t].append((l[c].mean(), l[c].min(), (l[c] > 0).mean(), (vis[r][e] @ l[e]) / vis[r][e].sum(), (vis[r][e] @ (l[e] > 0)) / vis[r][e].sum(), (vis[r][e] @ x["net", s, t][r, 2][e]) / vis[r][e].sum()))
            for t in T:
                d = [np.log(x["net", s, t][r, 2] / x["net", s, 0][r, 2]) for s in (1, 2)]; rest = [np.log(x["net", s, t][r, 2] / x["net", s, 0][r, 2])[~ten].mean() for s in (1, 2)]; R[b, a, t] = np.concatenate([d[k][C[k]] for k in (0, 1)]).mean(), np.mean([(x["net", s, t][r, 2][C[s - 1]] >= .05).mean() for s in (1, 2)]), np.mean(rest); rows.append(dict(bet=b, arm=a, t=t, rise=float(R[b, a, t][0]), back=float(R[b, a, t][1]), rise_elsewhere=float(R[b, a, t][2])))
    save(rows, "b14-f28"); print("\nF28: counting places by bet (seeds 1, 2)", count); print("rise by pass, mean over bets (counting places | share back at 5% | raises outside the tenth)")
    for a in ("All", "Scattered", "Hush", "Quiet", "Neutral"): print(f"  {a:9s}", "  ".join("%d: %.2f|%.2f|%.2f" % (t, *np.mean([R[b, a, t] for b in BETS], 0)) for t in T))
    print("lead of the raise in the arm's own game (range 2), mean over bets and seeds: counting places mean, lowest, share over 0 | elsewhere by visits: mean, share over 0, chance of a raise")
    for a in ("All", "Scattered", "Hush", "Quiet", "Neutral"): print(f"  {a:9s}", "   ".join("%s: %+.3f %+.3f %.2f | %+.3f %.2f %.4f" % ("turn" if not t else f"pass {t}", *np.mean(LEAD[a, t], 0)) for t in (0, 100)))
    step = {}
    for a, d in (("Scattered", "steps-96"), ("Hush", "parts-96"), ("Quiet", "parts-96"), ("Neutral", "parts-96")):
        if TRY: step[a] = np.ones(6); continue
        v = []
        for b in BETS: z = [float(q["rms"]) ** 2 for q in csv.DictReader(open(f"{H}{d}/thin-{b}-f0p3-{a}-steps.csv")) if 2 <= int(q["t"]) <= 100]; assert len(z) == 198, (b, a, len(z)); v.append(np.mean(z) ** .5)
        step[a] = np.array(v)
    print("length of a step, root mean square over the rate, passes 2 to 100, by bet; over Scattered's:"); [print(f"  {a:9s}", v.round(3).tolist(), "| %.2f" % gm(v / step["Scattered"])) for a, v in step.items()]; short = gm(step["Hush"] / step["Scattered"])
    for a in ("Hush", "Quiet", "Neutral"):
        for t in (100, 50, 200, 300): v = np.array([(R[b, a, t][0] - R[b, "Scattered", t][0]) / R[b, "All", t][0] for b in BETS]); h = L.T95[6] * v.std(ddof=1) / 6 ** .5; m = v.mean(), v.mean() - h, v.mean() + h; say = "HELD DOWN" if m[0] >= .3 and m[1] > 0 else "MISSING HELP" + (f", BUT ITS STEPS ARE ONLY {short:.2f} AS LONG AS SCATTERED'S, which may be part of it" if short < .8 and a == "Hush" else "") if m[0] <= .1 else "SIZE ONLY"; print(f"F28, ({a} - Scattered) over All, pass {t}: {say if a == 'Hush' and t == 100 else 'beside, no line:'} {m[0]:.3f} ({m[1]:.3f} to {m[2]:.3f}) | by bet", dict(zip(BETS, v.round(2).tolist())))


STEP = dict(alpha=.1, alpha_end=.045, fall=501); FAST = dict(rate=.003)
if WHAT in ("f26t", "try"): print("\n===== F26 in T"); game_t({"L75-E": (.75, STEP, "L95")}, [("F26 IN T", "L75-E", "L75", .9, 1.)])
if WHAT in ("f26s", "try"): print("\n===== F26, topic 98's seven"); seven()
if WHAT in ("f25", "try"): print("\n===== F25"); game_t({"L75-V": (.75, {}, "V")}, [("F25", "L75-V", "L75", .9, .95)])
if WHAT in ("f27", "try"): print("\n===== F27"); game_t({"L75-H": (.75, FAST, "L60"), "L0-H": (0., FAST, "R")}, [("F27, credit 0.75", "L75-H", "L75", .85, .95), ("F27, guesses", "L0-H", "L0", .85, .95), ("F27, does credit still pay", "L75-H", "L0-H", .9, None)])
if WHAT in ("f28", "try"): print("\n===== F28"); held()
