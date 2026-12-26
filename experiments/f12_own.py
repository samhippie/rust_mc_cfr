"""Follow-up F12 of batch 10, the coordinator's own recount, written before any of its runs was scored: V without its floor and V with both seats at once, over PPO at its best rate, both weights. Only game files and kept play, through t72_own.py's Tree.
    python experiments/f12_own.py"""
import json, sys
import numpy as np
from t72_own import D, Tree, flat, policies
END = (800, 900, 1000); T5 = 2.0150                                            # t, 5 degrees of freedom, 90% two-sided
goof = [f"goofspiel:4:info=winners+noise:0.2:{s}" for s in json.loads((D / "t76/games.json").read_text())["seeds"]]; cards = (68386, 25566, 38385, 63022, 83384, 93803)
stem = {**{g: flat(g) for g in goof}, **{s: f"signal_seed_{s}_ranks_5_cap_3_suits_1_rounds_2_independent_0" for s in cards}}
for fam, games, folder, base in (("cards", cards, "t69", lambda s: D / "t69/parts" / f"{s}-exact"), ("goofspiel", goof, "t76", lambda g: D / "t76/parts" / f"{stem[g]}-P-0.01")):
    for arm in ("V", "V-nofloor", "V-once"):
        E = {}
        for g in games:
            f = D / ("t76" if arm == "V" else "b10-f12") / "parts" / f"{stem[g]}-{arm}-0.01"
            if not f.with_name(f.name + ".json").exists(): continue
            T = Tree(D / folder / "games" / f"{stem[g]}.json")
            for who, q in (("arm", policies(f, T.n, T.A)), ("P", policies(base(g), T.n, T.A))):
                for w in ("avg", "net"): E[g, who, w] = [np.mean([T.errors(q[(w, s, t)])[0] for t in END]) for s in (1, 2)]
        have = [g for g in games if (g, "arm", "avg") in E]
        if not have: print(fam, arm, "not there"); continue
        word = {}
        for w in ("avg", "net"):
            z = np.array([np.log(np.mean(E[g, "arm", w]) / np.mean(E[g, "P", w])) for g in have]); h = T5 * z.std(ddof=1) / len(z) ** .5; m = np.exp(z.mean()); word[w] = m
            print(f"{fam} {arm} {w}: {m:.4f} ({np.exp(z.mean() - h):.4f} to {np.exp(z.mean() + h):.4f}) over {len(have)} games, mean error {np.mean([E[g, 'arm', w] for g in have]):.4f} against {np.mean([E[g, 'P', w] for g in have]):.4f} | by game", np.exp(z).round(3), "| seeds", [np.round(E[g, "arm", w], 4).tolist() for g in have])
        a, n = word["avg"], word["net"]; print("   ->", "CURES" if max(a, n) <= .4 else "LOST" if min(a, n) >= .75 else "IT SWINGS, averaging does instead" if a <= .4 and n >= .75 else "sizes")
