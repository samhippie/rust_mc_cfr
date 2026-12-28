"""Topic 102, part 1, beside the reading and written after it: a lot with as many CHOICES as the surprised places (visits in my own games), not as many places; it stops before it passes them. Part of the gain kept, in logs.   python t102_lot.py (in experiments)"""
"""Topic 102, part 1: the solved turn (topic 81's stored solves) put into the network's play at some places only. No training. Plan: research_topics_15/102-... in claude-scratch.   python t102_where.py try|nine
try = the three games whose solves were opened before (held against critic S's numbers), nine = the nine others. Exact error over the network's own, averaged weights, pass 1,000. TAUGHT worths decide, exact ones stand beside.
Triggers, at places with a choice.  Surprised c: visits with my network as the foe over visits with an even foe, my own moves by my network in both, is under c. 0.3 DECIDES, 0.1 and 0.6 beside.  Rare: under 1% of my own games come there.
Lot: as many places as `surprised 0.3` has, drawn evenly from the places with a choice, 20 draws from sha256 of the game's name, geometric mean.  Others: everywhere but where surprised.
Fires on: share of my choices (visits) that trigger, against myself, a best answer to the network, a best answer to the mixed player itself, an even foe.
LINES (geometric mean of six runs a family; written before the nine were opened).  KEEPS THE GAIN: surprised 0.3 at the bot's pull at most 0.8 in two of three families.  DOES NO HARM: surprised 0.3 at the strong pull at most 1.05 IN EVERY FAMILY (amendment 1: over all runs together, solving everywhere would pass, too, as dice hides the harm of the others); over all runs as planned beside it.
THE TRIGGER DOES IT (beside, no line): surprised 0.3 over the lot, by family."""
import sys; sys.argv = ['x', 'nine']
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


T = defaultdict(list)
for name in [n for n in names if n not in FIRST]:
    fam = family(name); g = L.Game(H + ("t81" if fam == "goofspiel" else "t79") + f"/games/{name}.json"); even = g.ok / g.ok.sum(1, keepdims=True); rng = np.random.default_rng(int(hashlib.sha256(("t102 visits " + name).encode()).hexdigest()[:12], 16)); spots = np.flatnonzero(g.free)
    for arm in ("P", STRONG[fam]):
        for s in (1, 2):
            stem = H + f"t81/plays/{name}-{arm}-{s}-taught"; j = json.load(open(stem + ".json")); x = np.fromfile(stem + ".f64").reshape(len(j["index"]), g.n, g.A); N, S = (np.where(g.ok, x[j["index"].index(k)], 0) for k in ("N", "S"))
            own, plain = visits(g, N, N), visits(g, N, even); m = g.free & (own / np.maximum(plain, 1e-300) < .3); base = g.loss(N)[0]; over = lambda m: g.loss(np.where(m[:, None], S, N))[0] / base; aim = own[m].sum(); share = lambda m: own[m].sum() / own[g.free].sum(); lots, sh, pl = [], [], []
            for _ in range(20):
                o = rng.permutation(spots); c = np.cumsum(own[o]); k = np.searchsorted(c, aim); z = np.zeros(g.n, bool); z[o[:k]] = True; lots.append(over(z)); sh.append(share(z)); pl.append(k)          # stops before the visits pass those of the surprised places
            hit = answer(g, N); reach = visits(g, hit, N); T[fam, "bot's" if arm == "P" else "strong"].append((over(m), gm(lots), m.sum() / len(spots), np.mean(pl) / len(spots), share(m), np.mean(sh), over(g.free)))
for k, v in T.items(): a = np.array(v); print(k, "| surprised %.2f, lot by visits %.2f, everywhere %.2f" % (gm(a[:, 0]), gm(a[:, 1]), gm(a[:, 6])), "| places: surprised %.2f, lot %.2f; share of my choices %.3f, %.3f" % tuple(a[:, 2:6].mean(0)), "| part of the gain kept (logs) %.2f" % (np.log(a[:, 0]).mean() / np.log(a[:, 6]).mean()), "| runs", np.round(a[:, 0], 2).tolist())
