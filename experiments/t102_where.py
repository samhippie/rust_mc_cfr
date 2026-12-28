"""Topic 102, part 1: the solved turn (topic 81's stored solves) put into the network's play at some places only. No training. Plan: research_topics_15/102-... in claude-scratch.   python t102_where.py try|nine
try = the three games whose solves were opened before (held against critic S's numbers), nine = the nine others. Exact error over the network's own, averaged weights, pass 1,000. TAUGHT worths decide, exact ones stand beside.
Triggers, at places with a choice.  Surprised c: visits with my network as the foe over visits with an even foe, my own moves by my network in both, is under c. 0.3 DECIDES, 0.1 and 0.6 beside.  Rare: under 1% of my own games come there.
Lot: as many places as `surprised 0.3` has, drawn evenly from the places with a choice, 20 draws from sha256 of the game's name, geometric mean.  Others: everywhere but where surprised.
Fires on: share of my choices (visits) that trigger, against myself, a best answer to the network, a best answer to the mixed player itself, an even foe.
LINES (geometric mean of six runs a family; written before the nine were opened).  KEEPS THE GAIN: surprised 0.3 at the bot's pull at most 0.8 in two of three families.  DOES NO HARM: surprised 0.3 at the strong pull at most 1.05 IN EVERY FAMILY (amendment 1: over all runs together, solving everywhere would pass, too, as dice hides the harm of the others); over all runs as planned beside it.
THE TRIGGER DOES IT (beside, no line): surprised 0.3 over the lot, by family."""
import csv, glob, hashlib, json, math, sys
from collections import defaultdict
import numpy as np
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; FIRST = ("goofspiel_4_info_winners_noise_0.2_14297", "liars_dice_4_skew_0.5_13341_noise_0.02_13341", "signal_seed_15229_ranks_5_cap_3_suits_1_rounds_2_independent_0"); TRY = sys.argv[1] == "try"
STRONG = {"goofspiel": "S2", "dice": "S2", "signal": "S1"}; family = lambda n: "goofspiel" if n.startswith("goof") else "dice" if n.startswith("liars") else "signal"; gm = lambda x: float(np.exp(np.mean(np.log(x))))
names = sorted({p.replace("\\", "/").split("/")[-1].split("-P-")[0] for p in glob.glob(H + "t81/plays/*-P-*.json")}); assert len(names) == 12 and set(FIRST) <= set(names)


def visits(g, me, foe):
    """chance to come to a place: my moves by `me`, the foe's by `foe`"""
    a, b = ([x.prod(1) for x in g.chances(q)] for q in (me, foe)); out = np.zeros(g.n + 1)
    for p in (0, 1):
        w = g.luck * b[1 - p]; c = g.chances(me)[p]; before = np.cumprod(np.concatenate([np.ones((g.N, 1)), c[:, :-1]], 1), 1)
        for k in range(c.shape[1]):                                                                                  # an end counts for a place by the moves before it; the place's own moves and all later ones add up to 1
            s = g.way[p][:, k]; on = s < g.n * g.A; out[:-1] += np.bincount(s[on] // g.A, (w * a[p])[on], g.n)
    return out[:-1]


def answer(g, q):
    """a best answer to q in both seats"""
    c = g.chances(q); root = g.n * g.A; z = np.zeros((g.n, g.A))
    for p in (0, 1):
        w = g.way[p]; left = (w < root).sum(1); last = np.where(left > 0, w[np.arange(g.N), np.maximum(left - 1, 0)], root); top = np.bincount(last, g.luck * c[1 - p].prod(1) * g.pay * (1 - 2 * p), root + 1); mine = np.flatnonzero(g.seat == p)
        for k in range(g.step[mine].max(), -1, -1):
            at = mine[g.step[mine] == k]; t = np.where(g.ok[at], top[:-1].reshape(g.n, g.A)[at], -np.inf); z[at, t.argmax(1)] = 1; np.add.at(top, np.where(g.before[at] < 0, root, g.before[at]), t.max(1))
    return z


rows, R = [], defaultdict(list); KEYS = ("all", "surprised 0.3", "surprised 0.1", "surprised 0.6", "rare", "lot", "others")
for name in FIRST if TRY else [n for n in names if n not in FIRST]:
    fam = family(name); g = L.Game(H + ("t81" if fam == "goofspiel" else "t79") + f"/games/{name}.json"); even = g.ok / g.ok.sum(1, keepdims=True); rng = np.random.default_rng(int(hashlib.sha256(("t102 " + name).encode()).hexdigest()[:12], 16))
    for arm in ("P", STRONG[fam]):
        for worths in ("taught", "exact"):
            for s in (1, 2):
                stem = H + f"t81/plays/{name}-{arm}-{s}-{worths}"; j = json.load(open(stem + ".json")); x = np.fromfile(stem + ".f64").reshape(len(j["index"]), g.n, g.A); N, S = (np.where(g.ok, x[j["index"].index(k)], 0) for k in ("N", "S"))
                assert max(abs(y[g.free].sum(1) - 1).max() for y in (N, S)) < 1e-6; own, plain = visits(g, N, N), visits(g, N, even); assert abs(own - g.worths(N)[1]).max() < 1e-12
                r = own / np.maximum(plain, 1e-300); sure = {c: g.free & (r < c) for c in (.3, .1, .6)}; rare = g.free & (own < .01); base = g.loss(N)[0]; mixed = lambda m: np.where(m[:, None], S, N); over = lambda m: g.loss(mixed(m))[0] / base
                spots = np.flatnonzero(g.free); lots = []
                for _ in range(20): m = np.zeros(g.n, bool); m[rng.choice(spots, sure[.3].sum(), replace=False)] = True; lots.append(over(m))
                fires = lambda m, foe: (visits(g, N, foe) * m).sum() / (visits(g, N, foe) * g.free).sum(); hit = answer(g, N)
                val = dict(zip(KEYS, (over(g.free), over(sure[.3]), over(sure[.1]), over(sure[.6]), over(rare), gm(lots), over(g.free & ~sure[.3])))); fire = {}
                for k, m in (("surprised 0.3", sure[.3]), ("rare", rare)): fire[k] = (fires(m, N), fires(m, hit), (lambda q, f: (visits(g, q, f) * m).sum() / (visits(g, q, f) * g.free).sum())(mixed(m), answer(g, mixed(m))), fires(m, even))
                R[fam, "bot's" if arm == "P" else "strong", worths].append((val, fire, base)); rows.append([fam, name, arm, s, worths, "%.9g" % base] + ["%.9g" % val[k] for k in KEYS] + ["%.6g" % y for k in fire for y in fire[k]] + [int(sure[.3].sum()), int(rare.sum()), int(g.free.sum())])
                print(f"{name[:14]:14s} {arm:2s} {worths:6s} {s} | error {base:.4f} |", " ".join(f"{k} {val[k]:.2f}" for k in KEYS), "| fires, surprised: self %.3f, best answer to it %.2f, to the mixed player %.2f, even foe %.2f" % fire["surprised 0.3"], "| rare: %.3f %.2f %.2f %.2f" % fire["rare"], flush=True)
print("\ngeometric means of the family's runs (lowest to highest run)")
for (fam, pull, worths), v in R.items(): print(f"  {fam:9s} {pull:6s} pull, {worths:6s} |", " | ".join(f"{k} {gm([z[0][k] for z in v]):.2f} ({min(z[0][k] for z in v):.2f} to {max(z[0][k] for z in v):.2f})" for k in KEYS))
print("\nshare of my choices that trigger, plain means: against myself, a best answer to the network, a best answer to the mixed player, an even foe")
for (fam, pull, worths), v in R.items():
    if worths == "taught": print(f"  {fam:9s} {pull:6s} pull |", " | ".join(k + " " + " ".join("%.3f" % np.mean([z[1][k][i] for z in v]) for i in range(4)) for k in ("surprised 0.3", "rare")))
print()
for t in ("surprised 0.3", "rare", "all", "surprised 0.1", "surprised 0.6", "lot"):
    f = {fam: gm([z[0][t] for z in R[fam, "bot's", "taught"]]) for fam in ("dice", "signal", "goofspiel")}; strong = [z[0][t] for fam in f for z in R[fam, "strong", "taught"]]; by = {fam: gm([z[0][t] for z in R[fam, "strong", "taught"]]) for fam in f}; keeps, harmless = sum(y <= .8 for y in f.values()) >= 2, max(by.values()) <= 1.05
    print(f"{'THE LINES, ' if t == 'surprised 0.3' else 'beside, '}{t}: bot's pull {({k: round(y, 3) for k, y in f.items()})} -> {'KEEPS THE GAIN' if keeps else 'gain not kept'} | strong pull {({k: round(y, 3) for k, y in by.items()})}, together {gm(strong):.3f} ({'at most' if gm(strong) <= 1.05 else 'over'} 1.05), worst run {max(strong):.2f}, over 1.05 in {sum(y > 1.05 for y in strong)} of {len(strong)} -> {'NO HARM' if harmless else 'HARMS'}")
print('surprised 0.3 over the lot, taught:', {(fam, pull): round(gm([z[0]['surprised 0.3'] / z[0]['lot'] for z in v]), 2) for (fam, pull, worths), v in R.items() if worths == 'taught'})
if not TRY: w = csv.writer(open("../results/t102-where.csv", "w", newline="")); w.writerow(["family", "game", "arm", "seed", "worths", "error", *KEYS, *(f"{k}: {f}" for k in ("surprised", "rare") for f in ("self", "best answer", "best answer to the mix", "even")), "places surprised", "places rare", "places with a choice"]); w.writerows(rows)
