"""Topic 106, looked at after its lines were read, no line: is line 3's lean more than the attack being weak? An attack that always wins the same small share f of the loss leans by -(1 - f) times the loss's rise for free. So: how many times bigger does each attack's win get by softening, against how many times bigger the loss gets; sums over a game's runs, seeds and recipes, then over the family's games. Reads what t106_recount.py kept."""
import glob, pickle, sys
import numpy as np
F = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t106/"
for old in ("new", "old"):
    for kind in ("T", "thin"):
        rows = []
        for p in sorted(glob.glob(F + old + f"/{kind}-*.pkl")):
            m = pickle.load(open(p, "rb")); runs = sorted({r for r, _ in m}); r = {}
            for how in ("as is", "soft"):
                r["loss", how] = sum(m[i, how]["loss"] for i in runs); r["own", how] = sum(m[i, how]["own"] for i in runs); r["foreign", how] = sum(np.mean([m[i, how]["by"][k] for k in runs if k != i]) for i in runs)
                if m[runs[0], how].get("own_e") is not None: r["own, exact worths", how] = sum(m[i, how]["own_e"] for i in runs)
            rows.append(r)
        S = {k: sum(r[k] for r in rows if k in r) for k in rows[0]}; up = lambda w, R=S: R[w, "soft"] / R[w, "as is"]; T = S["loss", "as is"]
        print(f"{old} {kind}, {len(rows)} games: loss x{up('loss'):.2f} | " + " | ".join(f"{w}: wins {S[w, 'as is'] / T:.3f} of the loss, x{up(w):.2f}, sees {(S[w, 'soft'] - S[w, 'as is']) / T:+.3f} of {up('loss') - 1:+.3f}; a fixed share would see {S[w, 'as is'] / T * (up('loss') - 1):+.3f}" for w in ("own", "foreign", "own, exact worths") if (w, "soft") in S)); print("   by game, own's factor over the loss's: " + " ".join(f"{up('own', r) / up('loss', r):.2f}" for r in rows))
print("\nHow often does an attack call the softened run the safer one, though it is truly the weaker one? Share of runs, a mean inside each game first, 90% t-band over games")
import b12_lib as L
for old in ("new", "old"):
    for kind in ("T", "thin"):
        out = {"own": [], "foreign": [], "own, exact worths": []}; n = 0
        for p in sorted(glob.glob(F + old + f"/{kind}-*.pkl")):
            m = pickle.load(open(p, "rb")); runs = [i for i in sorted({r for r, _ in m}) if m[i, "soft"]["loss"] > m[i, "as is"]["loss"]]; n += len(runs)
            if not runs: continue
            out["own"].append(np.mean([m[i, "soft"]["own"] < m[i, "as is"]["own"] for i in runs])); out["foreign"].append(np.mean([m[i, "soft"]["by"][k] < m[i, "as is"]["by"][k] for i in runs for k in m[i, "soft"]["by"] if k != i]))
            if m[runs[0], "soft"].get("own_e") is not None: out["own, exact worths"].append(np.mean([m[i, "soft"]["own_e"] < m[i, "as is"]["own_e"] for i in runs]))
        print(f"{old} {kind}, {n} runs truly weaker when softened: " + ", ".join(f"{w} {np.mean(v):.2f} (by game {' '.join('%.2f' % x for x in v)})" for w, v in out.items() if v))
