"""Topic 105, "Does sparring with a look-ahead make a player safe?": the coordinator's reading by the plan and amendments 1 and 2, written before any part was trained (own count: b12_lib, b13_lib, b16_lib).
    python t105_recount.py count 1/2 (and 2/2, side by side)     the slow part: half of the bets, kept in t105/read, nothing printed; `try` may stand behind both calls
    python t105_recount.py         ten thin bets (or as many of the list as have all five arms), U none, B perfect answer, L25 and L5 own look-ahead at one decision, O random move there; seeds 1 and 2
    python t105_recount.py try     the six older bets, guessed credit; stand-ins without any meaning: U = pull 0.045, B and L5 = pull 0.1, L25 and O = brake and rate
    python t105_recount.py seven   the plan's test 7: topic 103's stored player, geometric mean of the errors over bets and seeds: 0.0181 has to come out
DECIDES: exact error (what a perfect opponent wins, both seats, share of the payoff range), averaged weights, mean logarithm over passes 800, 900, 1,000 and seeds; arm over U, geometric mean over bets, 90% t-band. YES 0.75 or less and band under 1, NO 0.9 or more, else SIZE ONLY.
THE MOVE COUNTS, L25 over O: YES 0.85 or less and band under 1, NO 0.95 or more, else SIZE ONLY.
ATTACKS, averaged weights, pass 1,000, lead over 0.08, own learned values: own = the target goes on as itself, foreign = U's player of the other seed. Of a foreign attack the total decides; added = the total less what the attacker's plain play wins from the same target (topic 106). FLATTERS if (L25's sum over U's) / (the same of the errors) is at most 0.8 with its band (bets redrawn) under 1.
Beside them, no line: latest weights, passes 300 to 500, single passes and seeds, the loss at good moves under 0.5%, what the training foe L, O's foe and the best single leap truly win from the player at the saved passes.
Added 28 December, 12:00, before any part was read (amendment 3 and topic 106's standard): each arm's evenness (as in t108_recount.py), and THE BOT'S STANDARD TRIED OUT: an arm's player against U's, all four pairs of seeds, true gap 10% or more; own and crossed (both attack both) have to agree, else undecided; how often its word is the true one."""
import csv, json, os, pickle, sys
import numpy as np
import b12_lib as L, b16_lib as B
from b15_look import classes
TRY = sys.argv[-1] == "try"; COUNT = [int(k) for k in sys.argv[2].split("/")] if sys.argv[1:2] == ["count"] else None; assert COUNT or sys.argv[1:] in ([], ["try"], ["seven"]); H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
END, MID, SAVED, ARMS = (800, 900, 1000), (300, 400, 500), (300, 800, 900, 1000), ("U", "B", "L25", "L5", "O"); say = lambda z: L.text(L.band(z))
if sys.argv[1:] == ["seven"]:
    r = []
    for b in ("1_3", "2_3", "3_4", "2_5", "3_2", "2_1", "3_1", "4_1"): s = H + f"t103/parts/thin-{b}-S-l60"; g = L.Game(json.load(open(s + ".json"))["file"]); _, x = L.plays(s, g); r.append([[np.log(g.loss(x[w, z, t])[0]) for t in END] for w in ("net", "avg") for z in (1, 2)])
    r = np.array(r); print("topic 103's player, passes 800, 900, 1,000: latest weights", np.exp(r[:, :2].mean((0, 1))).round(4), "averaged", np.exp(r[:, 2:].mean((0, 1))).round(4)); sys.exit()
ORDER = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2") if TRY else tuple("1_5 4_5 5_2 5_3 3_6 4_3 6_2 4_2 2_6 4_4".split()); PART = dict(U="t88/parts/thin-%s-P-l0", B="b12-f18/parts/thin-%s-S-l0", L25="b12-f18/parts/thin-%s-KS-l0", L5="b12-f18/parts/thin-%s-S-l0", O="b12-f18/parts/thin-%s-KS-l0") if TRY else {a: f"t105/parts/thin-%s-{a}" for a in ARMS}
BETS = [b for b in ORDER if all(os.path.exists(H + w % b + ".json") for w in PART.values())]; SPAR = dict(U=(0., None), B=(.25, "best"), L25=(.25, "look"), L5=(.05, "look"), O=(.25, "odd"))
KEEP = H + "t105/read/%s-%%d.pkl" % ("try" if TRY else "ten")


def evenness(g, q):
    """mean entropy a decision (natural logarithm), places weighed by how often the player's own games come by; the empty moves left out"""
    v = g.worths(q)[1] * g.free; return -(v * np.where(q > 0, q * np.log(np.where(q > 0, q, 1.)), 0).sum(1)).sum() / v.sum()


def one_leap(g, q, moves):
    """what a foe wins that goes on as the player q, but at its k-th real decision, k drawn evenly from 1 to the most its seat can have, plays by `moves`; both seats added, share of the payoff range"""
    c, m, out = g.chances(q), g.chances(moves), 0.
    for p in (0, 1):
        w, foe = g.way[p], g.luck * c[1 - p].prod(1) * g.pay * (1 - 2 * p); real = (w < g.n * g.A) & np.append(g.free, False)[np.minimum(w // g.A, g.n)]; most = int(real.sum(1).max())
        for k in range(most): x = c[p].copy(); x[:, k] = np.where(real[:, k], m[p][:, k], x[:, k]); out += (foe * x.prod(1)).sum() / most
    return out / 2


D, T, J, W, V_, rows = {}, {}, {}, {}, {}, []
for b in BETS[COUNT[0] - 1::COUNT[1]] if COUNT else ():
    start = None; mind = {}; stems = {a: H + w % b for a, w in PART.items()}; f = json.load(open(stems["U"] + ".json"))["file"]; g, inp = L.Game(f), B.inputs(f)
    for a, stem in stems.items():
        j = json.load(open(stem + ".json")); o, x = L.plays(stem, g); assert j["file"] == f
        if not TRY:
            assert (o["alpha"], o["share"], o["games"], o["rate"], o["clip"], o["brake"], o["end"], o["every"], o["avg"], o["avg_from"], o["rounds"], j["lambda"], j["lambda_value"], j.get("coin") or 0, j.get("extra")) == (.045, .05, 2000, .001, .2, 0, .1, 100, .99, 200, 2, .6, .6, 0, None), (stem, o)
            assert o["spar"] == SPAR[a][0] and (a == "U" or (o["spar_by"], o["spar_every"]) == (SPAR[a][1], 10)), (stem, o); start = start or x; assert all((x["net", s, 0] == start["net", s, 0]).all() for s in (1, 2)) and (a == "U" or not (x["net", 1, 100] == start["net", 1, 100]).all()), stem
        for (who, s, t), q in x.items():
            if t in END + MID: D[a, b, who, s, t] = np.append(classes(g, q), g.loss(q)[0]); rows.append(dict(bet=b, arm=a, who=who, seed=s, t=t, error=D[a, b, who, s, t][4], lost_under_half_percent=D[a, b, who, s, t][0]))
        mind[a] = B.mind(g, inp, stem, 1000); assert all(abs(mind[a][r][0] - x["avg", r + 1, 1000]).max() < 2e-5 for r in (0, 1)), stem
        for t in SAVED:
            try: now = B.mind(g, inp, stem, t, "net")
            except KeyError: assert TRY; continue
            for r, (q, V) in enumerate(now): assert abs(q - x["net", r + 1, t]).max() < 2e-5; even = g.ok / g.ok.sum(1, keepdims=True); J[a, b, r + 1, t] = [g.loss(q)[0], one_leap(g, q, B.leaps(g, q, V, q, 0.)[0]), one_leap(g, q, B.leaps(g, q, None, q, 0.)[0]), one_leap(g, q, even)]
    for a in ARMS:
        for r in (0, 1): V_[a, b, r + 1] = evenness(g, mind[a][r][0])
        for r in (0, 1) if a != "U" else ():
            for z in (0, 1): (q, V), (u, uV) = mind[a][r], mind["U"][z]; oq, ou = B.attack(g, q, V, q), B.attack(g, u, uV, u); W[a, b, r + 1, z + 1] = [g.loss(q)[0], g.loss(u)[0], oq - ou, oq + B.attack(g, u, uV, q) - ou - B.attack(g, q, V, u)]
        for r in (0, 1): (q, V), (u, uV) = mind[a][r], mind["U"][1 - r]; T[a, b, r + 1] = [D[a, b, "avg", r + 1, 1000][4], B.attack(g, q, V, q), f1 := B.attack(g, u, uV, q), B.attack(g, q, None, q), f2 := B.attack(g, u, None, q), f1 - (f0 := B.wins(g, u, q)), f2 - f0]
if COUNT: os.makedirs(H + "t105/read", exist_ok=True); pickle.dump((D, T, J, rows, BETS, W, V_), open(KEEP % COUNT[0], "wb")); sys.exit()
for k in (1, 2): e = pickle.load(open(KEEP % k, "rb")); D |= e[0]; T |= e[1]; J |= e[2]; rows += e[3]; W |= e[5]; V_ |= e[6]; assert e[4] == BETS, "parts were added since: count again"
N = len(BETS); rows.sort(key=lambda r: (BETS.index(r["bet"]), ARMS.index(r["arm"]))); draw = np.random.default_rng(105).integers(0, N, (4000, N)); print(f"{N} bets: {BETS}")
if N < 8 and not TRY: print("UNDER EIGHT BETS: NO VERDICT")
E = lambda a, who="avg", ts=END, seeds=(1, 2): np.array([np.mean([np.log(D[a, b, who, s, t][4]) for s in seeds for t in ts]) for b in BETS])


def word(z, yes, no): m = L.band(z); return "YES" if m[0] <= yes and m[2] < 1 else "NO" if m[0] >= no else "SIZE ONLY"


print("\nerror, averaged weights, geometric mean over bets:", ", ".join(f"{a} {np.exp(E(a).mean()):.4f}" for a in ARMS)); said = {}
for a, r, yes, no in (("B", "U", .75, .9), ("L25", "U", .75, .9), ("L5", "U", .75, .9), ("L25", "O", .85, .95), ("O", "U", None, None)):
    z = E(a) - E(r); said[a, r] = word(z, yes, no) if yes else "no line"; print(f"{a} OVER {r}: {said[a, r]} {say(z)} = {L.band(z)[0]:.4f}, spread between bets {z.std(ddof=1):.2f}, median {np.exp(np.median(z)):.2f}, by bet", " ".join("%.2f" % v for v in np.exp(z)))
    print("   seeds alone", ", ".join(say(E(a, seeds=(s,)) - E(r, seeds=(s,))) for s in (1, 2)), "| passes alone", ", ".join(f"{t}: {say(E(a, ts=(t,)) - E(r, ts=(t,)))}" for t in END)); print("   latest weights", say(E(a, "net") - E(r, "net")), "| passes 300 to 500: averaged", say(E(a, ts=MID) - E(r, ts=MID)), ", latest", say(E(a, "net", MID) - E(r, "net", MID)))
b, l25, l5, lo = (said[k] for k in (("B", "U"), ("L25", "U"), ("L5", "U"), ("L25", "O"))); y = [v == "YES" for v in (b, l25, l5)]
print("\nTHE PLAN'S ROW:", "Plan a branch of the bot at 5%" if all(y) else "Works, but too dear: first a cheaper look-ahead" if y[0] and y[1] else "Probably luck, no branch" if y[2] and not y[1] else "Look for a fault" if y[1] and not y[0] else "The own values are the obstacle" if y[0] and l25 == "NO" else "Sparring is dropped, draft b2 too" if b == "NO" and l25 == "NO" else "no row: size only, no next step (amendment 1)", "| the move counts:", lo)


def over(a, i, r="U"):
    X, Y = (np.array([np.mean([T[k, c, s] for s in (1, 2)], 0) for c in BETS]) for k in (a, r)); f = lambda d: X[d][..., i].sum(-1) / Y[d][..., i].sum(-1) / (X[d][..., 0].sum(-1) / Y[d][..., 0].sum(-1)); return None if min(np.quantile(Z[draw][..., i].sum(-1), .05) for Z in (X, Y)) <= 0 else (f(np.arange(N)), *np.quantile(f(draw), (.05, .95)))


HOW = ("error", "own look-ahead", "foreign look-ahead", "own, exact worths", "foreign, exact worths", "foreign, added", "foreign, added, exact worths"); print("\nATTACKS on averaged weights, pass 1,000, share of the payoff range a game, mean over bets")
for a in ARMS: print(f"   {a:3s}", ", ".join(f"{h} {np.mean([T[a, c, s][i] for c in BETS for s in (1, 2)]):.4f}" for i, h in enumerate(HOW)))
for i, h in list(enumerate(HOW))[1:]: v = over("L25", i); print(f"   {h}: " + ("can't say (a sum isn't clearly over 0)" if v is None else f"{'FLATTERS' if v[0] <= .8 and v[2] < 1 else 'does not flatter'}: L25 over U, over the same of the errors, {v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})"), "| the other arms:", ", ".join(f"{a} " + ("can't say" if (u := over(a, i)) is None else "%.2f (%.2f to %.2f)" % u) for a in ("B", "L5", "O")))
print("\nloss at good moves under 0.5%, latest weights, mean over bets and seeds, passes 300 to 500 and 800 to 1,000 (over U, bets redrawn)")
hole = lambda a, ts: np.array([np.mean([D[a, c, "net", s, t][0] for s in (1, 2) for t in ts]) for c in BETS])
for a in ARMS: print(f"   {a:3s}", "; ".join(f"{hole(a, ts).mean():.5f} ({hole(a, ts).sum() / hole('U', ts).sum():.2f}, {np.quantile(hole(a, ts)[draw].sum(1) / hole('U', ts)[draw].sum(1), .05):.2f} to {np.quantile(hole(a, ts)[draw].sum(1) / hole('U', ts)[draw].sum(1), .95):.2f})" for ts in (MID, END)))
print("\nwhat a foe with one leap truly wins from the latest weights, share of the error (mean over bets and seeds): L's leap by own values | the best leap by exact worths | a random move")
for a in ARMS: print(f"   {a:3s}", "; ".join(f"pass {t}: " + " | ".join("%.3f" % (v[i] / v[0]) for i in (1, 2, 3)) for t in SAVED if (a, BETS[0], 1, t) in J for v in [np.mean([J[a, c, s, t] for c in BETS for s in (1, 2)], 0)]))
print("noise: seed 1 over seed 2, spread of the logarithm over bets:", ", ".join(f"{a} {(E(a, seeds=(1,)) - E(a, seeds=(2,))).std(ddof=1):.2f}" for a in ARMS), "| worst over its arm's typical error:", ", ".join(f"{a} {np.exp(max(E(a, seeds=(s,)).max() for s in (1, 2)) - np.median(E(a))):.1f}" for a in ARMS))
print("evenness, averaged weights, pass 1,000, mean over bets and seeds:", ", ".join(f"{a} {np.mean([V_[a, c, s] for c in BETS for s in (1, 2)]):.3f}" for a in ARMS)); print("the bot's standard attack against the truth, an arm's player and U's, pairs with a true gap of 10% or more:")
for a in ARMS[1:]:
    v = [W[a, c, r, z] for c in BETS for r in (1, 2) for z in (1, 2)]; v = [x for x in v if min(x[:2]) / max(x[:2]) <= .9]; name = lambda x, i: np.sign(x[i]); agree = [x for x in v if name(x, 2) == name(x, 3)]
    if v: print(f"   {a:3s} truly safer in {np.mean([x[0] < x[1] for x in v]):.2f} of {len(v)} pairs | own calls it safer in {np.mean([x[2] < 0 for x in v]):.2f}, crossed in {np.mean([x[3] < 0 for x in v]):.2f} | wrong: own {np.mean([name(x, 2) != np.sign(x[0] - x[1]) for x in v]):.2f}, crossed {np.mean([name(x, 3) != np.sign(x[0] - x[1]) for x in v]):.2f} | the standard: undecided {1 - len(agree) / len(v):.2f}, wrong {sum(name(x, 2) != np.sign(x[0] - x[1]) for x in agree) / len(v):.2f}")
if not TRY:
    with open("../results/t105.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    with open("../results/t105-looks.csv", "w", newline="\n") as f: w = csv.writer(f); w.writerow(["bet", "arm", "seed", *HOW]); w.writerows([c, a, s, *("%.9g" % v for v in T[a, c, s])] for c in BETS for a in ARMS for s in (1, 2))
