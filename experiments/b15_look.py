"""Follow-ups F29 and F31 of batch 15: what stored runs say about their lines, before any new run (nothing of the new arms is looked at).
(1) The loss at good moves under 0.5% (t103_recount's count) with three times the rate over without, where credit is blind (F18, lambda 0, with the brake) and clear (F14, results as credit, both), sums over bets, passes 300, 400, 500; and the slow arm at later passes: is it only the clock?
(2) Pull 0.1 over 0.045 by game, topic 98's seven and F14's six, each by its own measure; how far two seeds lie apart."""
import glob, json, sys
import numpy as np
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; EDGE = (.005, .1, .5); T3 = (300, 400, 500); rng = np.random.default_rng(29)


def classes(g, q):
    w, v = g.worths(q); i = np.arange(g.n); top = np.where(g.ok, w, -9).argmax(1); lead = w[i, top] - (w * q).sum(1); m = g.free & (lead > .08); return np.bincount(np.digitize(q[i, top], EDGE)[m], (v * lead)[m] / 2, 4)


def find(b, a):
    for f in ("b11-f14", "t64"):
        z = f"{H}{f}/parts/thin-{b}-{a}"
        for y in (z, z.replace("thin-", "thin_")):
            if glob.glob(y + ".json"): return y
    return None


if __name__ == "__main__":
    BETS = ("1_1", "1_2", "1_4", "2_2", "2_4", "3_3")
    for name, slow, fast in (("lambda 0, brake + rate over pull 0.1", "b12-f18/parts/thin-%s-S-l0", "b12-f18/parts/thin-%s-KS-l0"), ("results, rate over pull 0.1", "S", "RS"), ("results, brake + rate over pull 0.1", "S", "KS"), ("results, rate over pull 0.045", "P", "R")):
        D = {}
        for k, a in (("slow", slow), ("fast", fast)):
            for b in BETS:
                stem = H + a % b if "%" in a else find(b, a)
                if stem is None: print("missing", b, a); continue
                j = json.load(open(stem + ".json")); path = j.get("file") or f"{H}b11-f14/games/thin_{b}.json"; path = path if glob.glob(path) else f"{H}t64/games/thin_{b}.json"; g = L.Game(path); _, x = L.plays(stem, g)
                for (who, s, t), q in x.items():
                    if who == "net" and t and t % 100 == 0: D[k, b, s, t] = np.append(classes(g, q), g.loss(q)[0])
        have = [b for b in BETS if ("slow", b, 1, 300) in D and ("fast", b, 1, 300) in D]; S = lambda k, ts, i, bs=have: np.array([np.mean([D[k, b, s, t][i] for s in (1, 2) if (k, b, s, ts[0]) in D for t in ts]) for b in bs])
        a, c = S("fast", T3, 0), S("slow", T3, 0); d = rng.integers(0, len(have), (4000, len(have))); r = a[d].sum(1) / c[d].sum(1)
        print(f"\n{name}, bets {have}: hole at 300 to 500: {a.sum() / c.sum():.2f} ({np.quantile(r, .05):.2f} to {np.quantile(r, .95):.2f}); 0.5 to 10%: {S('fast', T3, 1).sum() / S('slow', T3, 1).sum():.2f}, 10 to 50%: {S('fast', T3, 2).sum() / S('slow', T3, 2).sum():.2f}, error {np.exp(np.log(S('fast', T3, 4) / S('slow', T3, 4)).mean()):.2f}")
        for k in ("slow", "fast"): print(f"   {k}: hole by pass", " ".join(f"{t}: {S(k, (t,), 0).mean():.4f}" for t in range(100, 1001, 100)), "| error", " ".join(f"{np.exp(np.log(S(k, (t,), 4)).mean()):.4f}" for t in range(100, 1001, 100)))
