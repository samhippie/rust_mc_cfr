"""Topic 90, the coordinator's reading by the plan and amendment 1, written before any error or misjudgment was read.
    python experiments/t90_recount.py          t90/parts/thin-BETS-arm0, -arm1-s1, -arm1-s2, -arm2-.., -arm4-..
    python experiments/t90_recount.py try      F18's networks in the arms' place: S at 0.95 with empty moves as arm 0, S at 0 as arm 1 (known: mean harm about 0.014, which is the yardstick)
Harm = error over the payoff range less arm 0's, latest play, mean of the last five holds' ends (passes 1,600 to 2,000). Seeds of e by plain means. The line: mean harm of arm 1 over the fixed 0.014, band 90% t over the six bets on harm itself.
THE POWER, chosen before reading, as the wording left four ways open: misjudgment under the STORED player's play, each move weighted by the visits to its place (`moves_alike`), as gate 2 of topic 89 counts. The other three stand beside it as a range."""
import json, sys
import numpy as np
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); YARD = .014; END = (960, 980, 1000) if TRY else (1600, 1700, 1800, 1900, 2000); H, E0, PART, MIS, OV, IN = {}, {}, {}, {}, {}, {}
def run(stem, g): j = json.load(open(stem + ".json")); x = np.memmap(stem + ".f64", "<f8", "r").reshape(len(j["index"]), g.n, g.A); return j, {tuple(k): np.where(g.ok, x[i], 0) for i, k in enumerate(j["index"])}
def look(g, plays): z = [g.loss(q) for q in plays]; A, C = np.mean([x[2] for x in z], 0), np.mean([x[3] for x in z], 0); c = [(x[2][x[1] < 5e-3].sum(), x[3][x[1] < 5e-3].sum(), x[2][x[1] < 1e-3].sum()) for x in z]; return np.mean([x[0] for x in z]), np.mean(c, 0), A
for b in BETS:
    g = L.Game(f"{B}b12-f18/games/thin_{b}.json"); assert g.n == 12080; net, _ = {}, 0
    for lam, seeds in ((0, (1, 2)), (95, (1,))):
        j, x = run(f"{B}b12-f18/parts/thin-{b}-S-l{lam}", g)
        for s in seeds: net[lam, s] = look(g, [x["net", s, t] for t in (960, 980, 1000)])
    H[b, "net"] = net[0, 1][0] - net[95, 1][0]; PART[b, "net"] = np.array(net[0, 1][1]) - net[95, 1][1]
    if TRY: E0[b] = net[95, 1][0]; H[b, 1] = net[0, 1][0] - E0[b]; continue
    j, x = run(f"{B}t90/parts/thin-{b}-arm0", g); base = look(g, [x["exact", 0, t] for t in END]); E0[b] = base[0]; inside = lambda x, s: [np.mean([g.loss(x["exact", s, h + a])[0] for h in range(1500, 2000, 100)]) for a in (20, 40, 60, 80, 100)]; IN[b, 0] = inside(x, 0)
    for arm in (1, 2, 4):
        out = []
        for s in (1, 2):
            j, x = run(f"{B}t90/parts/thin-{b}-arm{arm}-s{s}", g); z = look(g, [x["exact", s, t] for t in END]); out.append((z[0] - base[0], *(z[1] - base[1]))); MIS[b, arm, s] = {(p, w): j["misjudgment"][p][w] for p in ("stored", "final") for w in ("by_play", "moves_alike")}
            OV[b, arm, s] = [np.minimum(z[2].clip(0) / z[2].clip(0).sum(), n[2].clip(0) / n[2].clip(0).sum()).sum() for n in (net[0, s], net[0, 3 - s])]; IN[b, arm, s] = inside(x, s); H[b, arm, s] = z[0] - base[0]
        H[b, arm] = np.mean([o[0] for o in out]); PART[b, arm] = np.mean([o[1:] for o in out], 0)
def plain(v): v = np.asarray(v, float); h = L.T95[len(v)] * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
def show(m, k=1.): return f"{m[0] / k:.3f} ({m[1] / k:.3f} to {m[2] / k:.3f})"
n = plain([H[b, "net"] for b in BETS]); print("the networks' own harm, S at 0 less S at 0.95, seed 1:", show(n), {b: round(H[b, "net"], 4) for b in BETS}, "| fixed yardstick", YARD); print("arm 0's error:", {b: round(E0[b], 5) for b in BETS})
m = plain([H[b, 1] for b in BETS]); r = [v / YARD for v in m]; print(f"\nTHE LINE, harm of arm 1 over {YARD}: {r[0]:.4f} ({r[1]:.3f} to {r[2]:.3f})", "ENOUGH: the wrong guess alone opens the hole" if r[0] >= .7 and r[1] > .5 else "NOT ENOUGH" if r[0] <= .4 and r[2] < .7 else "size only")
if TRY: sys.exit()
for arm in (1, 2, 4): print(f"arm {arm}: harm {show(plain([H[b, arm] for b in BETS]))} by bet {({b: round(H[b, arm], 4) for b in BETS})} by seed of e {[round(np.mean([H[b, arm, s] for b in BETS]), 4) for s in (1, 2)]} | part under 0.5% ways A, B, under 0.1% way A:", np.mean([PART[b, arm] for b in BETS], 0).round(4).tolist())
print("networks' harm, the same parts:", np.mean([PART[b, "net"] for b in BETS], 0).round(4).tolist()); print("arm 1 by bet over the networks' own harm there (one seed, no line):", {b: round(H[b, 1] / H[b, "net"], 2) for b in BETS})
for (p, w) in (("stored", "moves_alike"), ("stored", "by_play"), ("final", "moves_alike"), ("final", "by_play")):
    M = {(b, a): np.mean([MIS[b, a, s][p, w] for s in (1, 2)]) for b in BETS for a in (1, 2, 4)}; one = np.array([np.log(H[b, 1] / H[b, 2]) / np.log(M[b, 1] / M[b, 2]) if min(H[b, 1], H[b, 2]) > 0 else np.nan for b in BETS]); mean = lambda a: np.mean([M[b, a] for b in BETS]); whole = np.log(np.mean([H[b, 1] for b in BETS]) / np.mean([H[b, 2] for b in BETS])) / np.log(mean(1) / mean(2))
    print(f"{'THE POWER' if (p, w) == ('stored', 'moves_alike') else '  beside'}, misjudgment {p}, {w}: sizes arm 1 {mean(1):.4f}, 2 {mean(2):.4f}, 4 {mean(4):.4f} | power by bet {one.round(2).tolist()}, mean {np.round(plain(one), 2).tolist() if not np.isnan(one).any() else 'n/a'}, from the means {whole:.2f} | left at the bot's 0.48 for 0.71: {((.48 / .71) ** one).round(2).tolist()}, {(.48 / .71) ** whole:.2f}")
q = plain([H[b, 4] - H[b, 1] for b in BETS]); print("arm 4 less arm 1:", show(q), "| arm 4 over arm 1, means:", round(np.mean([H[b, 4] for b in BETS]) / np.mean([H[b, 1] for b in BETS]), 2))
for arm in (1, 2, 4): print(f"likeness of the holes by place, arm {arm}: with its own network {np.mean([OV[b, arm, s][0] for b in BETS for s in (1, 2)]):.2f}, with the other seed's {np.mean([OV[b, arm, s][1] for b in BETS for s in (1, 2)]):.2f}")
print("within a hold, error after 20, 40, 60, 80, 100 passes: arm 0", np.mean([IN[b, 0] for b in BETS], 0).round(4).tolist(), *(f"arm {a} {np.mean([IN[b, a, s] for b in BETS for s in (1, 2)], 0).round(4).tolist()}" for a in (1, 2, 4)))
