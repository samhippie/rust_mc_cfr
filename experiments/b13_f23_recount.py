"""F23 of batch 13's follow-ups (A in game T with four times 16 extra steps a pass for the value alone, the moves held), the coordinator's reading by the plan, amendment 1 and its agreement, written before the look was run.
    python b13_f23_recount.py look     bet 2-2-3, guesses only: `guesses.all` (off at the places a choice's credit comes from) at pass 995, midway between two of ten's extra rounds (1,000 lies right after one and flatters it; amendment 2), over the stored A at 1,000, geometric mean of two seeds. The lower one goes on if it is at 0.9 or less; if neither is, F23 stops
    python b13_f23_recount.py          the eight bets, b13-f23/parts/T-BET-KIND. Gate: guesses at pass 995 at 0.9 of A's at 1,000 or less, geometric mean over bets. Line: over A, latest weights, passes 960 to 1,000: a remedy at 0.85 or less with the band under 1, not one at 0.90 or more, else size only
    python b13_f23_recount.py try      the same with topic 89's B in the place of the new runs (known: 0.818 (0.71 to 0.95), guesses 0.844, sight 0.54)"""
import json, os, sys
import numpy as np, pandas as pd
import b12_lib as L, b13_lib as M
MODE = (sys.argv[1:] or [""])[0]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1_1", "1_1_2", "1_2_2", "1_2_4", "1_3_3", "2_1_2", "2_2_2", "2_3_4"); KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "games", "noise", "every"); WANT = (.1, .05, .003, .1, 0, 4, .99, 200, 2000, 1, 100)
def gates(path): r = [json.loads(l) for l in open(path)]; return pd.DataFrame([dict(bets=j["part"].split("-", 2)[1], arm=j["part"].split("-", 2)[2], seed=j["seed"], t=j["t"], guess=j["guesses"]["all"], played=j["played"]["off"], under=j["under_0.5%"]["off"]) for j in r])
if MODE == "look":
    d = gates(H + "b13-f23/look/gates.jsonl"); assert set(d.arm) == {"A", "own", "ten"} and len(d) == 16 and set(d.bets) == {"2_2_3"}
    for t in (300, 1000, 995): z = np.log(d[(d.t == t) | (d.arm == "A") & (t == 995) & (d.t == 1000)].set_index(["arm", "seed"]).guess).unstack("seed"); r = np.exp(z.sub(z.loc["A"])); m = np.exp(z.mean(axis=1) - z.loc["A"].mean()); print(f"pass {t}: guesses off", np.exp(z.mean(axis=1)).round(4).to_dict(), "| over A", m.round(4).to_dict(), "| by seed", {k: r.loc[k].round(3).tolist() for k in ("own", "ten")})
    k = m[["own", "ten"]].idxmin(); print("GOES ON:", k) if m[k] <= .9 else print("NEITHER AT 0.9: F23 STOPS"); sys.exit()
TRY = MODE == "try"; ch = {k for k in ("own", "ten") if os.path.exists(f"{H}b13-f23/parts/T-1_1_1-{k}.json")}; assert TRY or len(ch) == 1; NEW = "B" if TRY else ch.pop(); rows, see = [], []
for b in BETS:
    path = f"{H}t89/part2/games/T_{b}.json"; g = L.Game(path)
    for a in dict.fromkeys(("A", "B", "D", NEW)):
        stem = f"{H}b13-f23/parts/T-{b}-{a}" if a in ("own", "ten") else f"{H}t89/parts2/T-{b}-{a}"; o, x = L.plays(stem, g); j = json.load(open(stem + ".json")); lam, aim = {"A": (0, 0), "B": (0, .95), "D": (.95, .95)}.get(a, (0, 0)); assert (float(j["lambda"]), float(j["lambda_value"])) == (lam, aim) and tuple(o[k] for k in KEYS) == WANT, (stem, o)
        for (who, s, t), q in x.items():
            if t: e, c, A, _ = g.loss(q); rows.append(dict(bets=b, arm=a, seed=s, who=who, t=t, error=e, A5=A[c < 5e-3].sum()))
        see += [dict(bets=b, arm=a, **r) for r in M.look(g, path, stem, lam, (300, 1000), x)]
d, v = pd.DataFrame(rows), pd.DataFrame(see); S = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/f23" + ("-try" if TRY else ""); d.to_csv(S + "-own.csv", index=False); v.to_csv(S + "-sight.csv", index=False)
G = gates(H + "t89/part2/gates.jsonl"); G = G if TRY else pd.concat([G, gates(H + "b13-f23/gates.jsonl")]).drop_duplicates(["bets", "arm", "seed", "t"]); G = G[G.bets.isin(BETS)]
for t in (995, 1000, 300):
    z = (G[(G.t == t) | (G.arm != NEW) & (t == 995) & (G.t == 1000)] if not TRY else G[G.t == (1000 if t == 995 else t)]).groupby(["arm", "bets"]).mean(numeric_only=True); assert len(z.loc[NEW]) == 8; q = L.band(np.log(z.loc[NEW].guess / z.loc["A"].guess)); print(f"GATE, pass {t}: guesses of {NEW} over A's {L.text(q)} = {q[0]:.4f}", ("IT ACTED" if q[0] <= .9 else "NO WORD ON MORE LESSONS") if t == 995 else "", "| by bet", (z.loc[NEW].guess / z.loc["A"].guess).round(2).to_dict(), "| credit over A's, played moves", L.text(L.band(np.log(z.loc[NEW].played / z.loc["A"].played))), "under 0.5%", L.text(L.band(np.log(z.loc[NEW].under / z.loc["A"].under))))
for who, when, n in (("net", (960, 980, 1000), "LATE, latest (the line)"), ("net", (280, 290, 300), "early, latest"), ("avg", (960, 980, 1000), "late, averaged")):
    z = d[(d.who == who) & d.t.isin(when)]; e = np.log(z.groupby(["bets", "arm", "seed"]).error.mean()).unstack("arm"); m = e.groupby("bets").mean(); q = L.band(m[NEW] - m.A); print(f"\n==== {n}: {NEW} over A {L.text(q)} = {q[0]:.5f}", ("A REMEDY" if q[0] <= .85 and q[2] < 1 else "NOT ONE" if q[0] >= .9 else "size only") if "the line" in n else "(beside)", "| by bet", np.exp(m[NEW] - m.A).round(2).to_dict(), "| by seed", [L.text(L.band((e[NEW] - e.A).xs(s, level="seed"))) for s in (1, 2)], "| lower in", int((e[NEW] < e.A).sum()), "of 16")
    print("beside: over B", L.text(L.band(m[NEW] - m.B)) if NEW != "B" else "-", "| over D", L.text(L.band(m[NEW] - m.D)), "| B over A", L.text(L.band(m.B - m.A)), "| geometric means", np.exp(m.mean()).round(4).to_dict(), "| under 0.5%, way A, plain", z.groupby("arm").A5.mean().round(4).to_dict())
print("\nsight by each arm's own credit (hole in brackets)")
for a in d.arm.unique():
    for t in (300, 1000): print(f"  {a}, pass {t:4d}: {M.show(v[(v.arm == a) & (v.t == t)])}")
