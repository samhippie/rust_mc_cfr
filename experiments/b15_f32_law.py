"""Follow-up F32 of batch 15, before any run: what topic 101's law (t101_law.py, nothing fitted) says of Loud taken apart. No new run is read.
At the winning places of `few random`: GAIN = the gain nine times, the pull as elsewhere (F32's arm); PULL = the pull nine times, the gain as elsewhere; LOUD = both (topic 101); FEW = neither.
DROWNED = the gain nine times as NOISY at the winners, but no stronger: only Adam's divisor grows. What the losers gain by that they'd gain without being carried."""
import csv, sys
import numpy as np
import json, t101_law as W, t101_recount as T
NAMES = ("Few", "Gain", "Pull", "Loud", "Drowned"); seen = {}
for r in csv.DictReader(open("../results/t101.csv")): seen[r["arm"], r["which"], int(r["t"]), r["bet"], int(r["seed"])] = float(r["rise"])
src = open("t101_law.py", encoding="utf-8").read()
a = "np.full(len(r), al)"; b = "(al[r] if isinstance(al, np.ndarray) else np.full(len(r), al))"; assert src.count(a) == 1; src = src.replace(a, b)
a = "noise = J2.T @ (on ** 2 * N"; b = "noise = J2.T @ (NOISY(on, r) ** 2 * N"; assert src.count(a) == 1; src = src.replace(a, b)
ns = {"__name__": "law"}; exec(compile(src, "law", "exec"), ns); D = {}
for b_ in T.BETS:
    for s in (1, 2):
        p0, out, both, gs, w, r = T.counting(b_, s); few = gs["FewRandom"]; x = np.array(json.load(open(T.path_of(b_, "FewRandom", s)))["inputs"], float); win = w["Loud"] & r; nine = np.where(win, 9., 1.)
        def noisy(on, rows): y = on.copy(); y[:, 4] = nine[rows]; return y
        ns["NOISY"] = noisy; arms = [(few, None, .1, .05), (few, nine, .1 / nine, .05), (few, None, .1 * nine, .05), (few, nine, .1, .05), (few, None, .1, .05)]
        start, now, lead, v, hi = ns["foretell"](arms, T.one(b_), x, s, 300)
        for t, p in now.items():
            for i, n in enumerate(NAMES):
                z = np.log(p[:, i] / start); D[n, "losers", t, b_, s], D[n, "winners", t, b_, s] = z[out["Loud"][0]].mean(), z[out["Loud"][1]].mean()
        print(b_, s, "losers", int(out["Loud"][0].sum()), "winners", int(out["Loud"][1].sum()), "| foretold at 100, losers|winners:", " ".join(f"{n} {D[n, 'losers', 100, b_, s]:+.2f}|{D[n, 'winners', 100, b_, s]:+.2f}" for n in NAMES), flush=True)
m = lambda n, k, t: np.array([[D[n, k, t, b, s] for s in (1, 2)] for b in T.BETS]).mean(1); S = lambda n, k, t: np.array([[seen[n, k, t, b, s] for s in (1, 2)] for b in T.BETS]).mean(1)
for t in (25, 50, 100): print(f"\npass {t}: foretold, losers|winners:", ", ".join(f"{n} {m(n, 'losers', t).mean():+.2f}|{m(n, 'winners', t).mean():+.2f}" for n in NAMES), f"\n   seen: FewRandom {S('FewRandom', 'losers', t).mean():+.2f}|{S('FewRandom', 'winners', t).mean():+.2f}, Loud {S('Loud', 'losers', t).mean():+.2f}|{S('Loud', 'winners', t).mean():+.2f}")
print("\nlosers' rise over Few at pass 100, foretold:", {n: round(float((m(n, "losers", 100) - m("Few", "losers", 100)).mean()), 2) for n in NAMES[1:]}, "| seen, Loud by bet:", np.round(S("Loud", "losers", 100) - S("FewRandom", "losers", 100), 2).tolist())
print("good less losing, over Few, foretold:", {n: round(float((m(n, "winners", 100) - m("Few", "winners", 100) - m(n, "losers", 100) + m("Few", "losers", 100)).mean()), 2) for n in NAMES[1:]})
