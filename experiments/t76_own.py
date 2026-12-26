"""Topic 76, the coordinator's own recount: errors from the game files and the kept policies by t72_own.py's perfect answers, which share no code with t76_read.py.
    python experiments/t76_own.py gate       P on the six fresh Goofspiels, the gate, the seldom places and pure play"""
import json, sys
import numpy as np, pandas as pd
from t72_own import D, Tree, flat, policies
END = (800, 900, 1000); gm = lambda x: float(np.exp(np.mean(np.log(x))))
if sys.argv[1:] == ["gate"]:
    G = [f"goofspiel:4:info=winners+noise:0.2:{s}" for s in json.loads((D / "t76/games.json").read_text())["seeds"]]; s = pd.read_csv(D.parent.parent / "nothing") if False else pd.read_csv("results/t76-scores.csv"); W, worst = {}, 0
    for g in G:
        T = Tree(D / "t76/games" / f"{flat(g)}.json"); even = T.ok / T.ok.sum(1, keepdims=True); print(g[-5:], "even", round(T.errors(even)[0], 3), end=" ")
        for r in ("0.003", "0.001"):
            q = policies(D / "t76/parts" / f"{flat(g)}-P-{r}", T.n, T.A)
            for seed in (1, 2):
                x = [T.errors(q[("avg", seed, t)]) for t in END]; W[g, r, seed] = np.mean([a for a, b in x]); y = s[(s.game == g) & (s.rate == float(r)) & (s.seed == seed) & s.t.isin(END) & (s.who == "avg" if (s.who == "avg").any() else s.who == "net") & (s.arm == "P")]; worst = max(worst, abs(np.sort(y.err.values) - np.sort([a for a, b in x])).max())
                v = T.visits(q[("avg", seed, 1000)]); p = q[("avg", seed, 1000)]; m = (T.ok.sum(1) > 1) & (v >= 1); print(f"| {r}/{seed}: {W[g, r, seed]:.3f}, pure {int((p[m].max(1) > .99).sum())} of {int(m.sum())}", end=" ")
        print()
    for r in ("0.003", "0.001"): print(r, "mean", round(np.mean([W[k] for k in W if k[1] == r]), 3))
    ratio = np.array([np.log(np.mean([W[g, "0.003", s] for s in (1, 2)]) / np.mean([W[g, "0.001", s] for s in (1, 2)])) for g in G]); rng = np.random.default_rng(76); b = ratio[rng.integers(0, 6, (20000, 6))].mean(1)
    print("0.003 over 0.001:", round(np.exp(ratio.mean()), 3), "band", np.exp(np.quantile(b, [.05, .95])).round(2), "by game", np.exp(ratio).round(2)); print("largest difference from the stored scores", worst)
    d = np.array([abs(np.log(W[g, r, 1] / W[g, r, 2])) for g in G for r in ("0.003", "0.001")]); print("between seeds, factor, median", np.exp(np.median(d)).round(2), "largest", np.exp(d.max()).round(2))
if sys.argv[1:2] == ["arms"]:                                               # python experiments/t76_own.py arms goofspiel V-0.01 P25-0.003 ...      over P (goofspiel: 0.003; signal: the stored one of topic 69)
    fam, arms = sys.argv[2], sys.argv[3:]; G = [f"goofspiel:4:info=winners+noise:0.2:{s}" for s in json.loads((D / "t76/games.json").read_text())["seeds"]] if fam == "goofspiel" else []
    base = {"goofspiel": "P-0.003"}[fam]; W = {}
    for g in G:
        T = Tree(D / "t76/games" / f"{flat(g)}.json"); print(g[-5:], end=" ")
        for a in [base] + arms:
            q = policies(D / "t76/parts" / f"{flat(g)}-{a}", T.n, T.A); end = (1600, 1800, 2000) if a[:2] in ("PT", "PL") else END
            for seed in (1, 2):
                x = [T.errors(q[("avg", seed, t)]) for t in end]; W[g, a, seed] = np.mean([p for p, _ in x]); p = q[("avg", seed, end[-1])]; m = (T.ok.sum(1) > 1) & (T.visits(p) >= 1); print(f"| {a}/{seed}: {W[g, a, seed]:.4f} hidden {np.mean([p - o for p, o in x]):.4f} pure {int((p[m].max(1) > .99).sum())} of {int(m.sum())}", end=" ")
        print()
    rng = np.random.default_rng(76); draw = rng.integers(0, len(G), (20000, len(G)))
    for a in arms:
        for how, z in (("mean of seeds first", [np.log(np.mean([W[g, a, s] for s in (1, 2)]) / np.mean([W[g, base, s] for s in (1, 2)])) for g in G]), ("logs of runs", [np.mean([np.log(W[g, a, s]) - np.log(W[g, base, s]) for s in (1, 2)]) for g in G])):
            z = np.array(z); b = np.exp(np.quantile(z[draw].mean(1), [.05, .95])); m = np.exp(z.mean()); print(f"{a} over {base}, {how}: {m:.4f} ({b[0]:.4f} to {b[1]:.4f}) ->", "CURES" if m <= .4 else "DOESN'T" if m >= .75 else "between")
        print("   mean error", round(np.mean([W[g, a, s] for g in G for s in (1, 2)]), 4))
if sys.argv[1:2] == ["cards"]:                                              # V on topic 69's six signal games over the stored P without luck
    z, Ws = [], []
    for s in (68386, 25566, 38385, 63022, 83384, 93803):
        stem = f"signal_seed_{s}_ranks_5_cap_3_suits_1_rounds_2_independent_0"; T = Tree(D / "t69/games" / f"{stem}.json"); a, b = policies(D / "t69/parts" / f"{s}-exact", T.n, T.A), policies(D / "t76/parts" / f"{stem}-V-0.01", T.n, T.A)
        e = {k: [np.mean([T.errors(q[("avg", seed, t)])[0] for t in END]) for seed in (1, 2)] for k, q in (("P", a), ("V", b))}; z.append(np.log(np.mean(e["V"]) / np.mean(e["P"]))); Ws.append(e); print(s, {k: np.round(v, 4).tolist() for k, v in e.items()})
    z = np.array(z); b = np.exp(np.quantile(z[np.random.default_rng(76).integers(0, 6, (20000, 6))].mean(1), [.05, .95])); print("V over P on cards", round(np.exp(z.mean()), 3), b.round(3), "without 68386", round(np.exp(z[1:].mean()), 3))
if sys.argv[1:2] == ["turns"]:                                              # the two controls: PT over P long and over P at 0.01, and the other arms over P at 0.01
    G = [f"goofspiel:4:info=winners+noise:0.2:{s}" for s in json.loads((D / "t76/games.json").read_text())["seeds"]]; A = ["P-0.001", "P-0.003", "P-0.01", "PL-0.003", "PT-0.003", "P25-0.003", "V-0.01"]; W, pure = {}, {}
    for g in G:
        T = Tree(D / "t76/games" / f"{flat(g)}.json")
        for a in A:
            q = policies(D / "t76/parts" / f"{flat(g)}-{a}", T.n, T.A); end = (1600, 1800, 2000) if a[:2] in ("PT", "PL") else END
            for w in ("avg", "net"): W[g, a, w] = np.mean([T.errors(q[(w, s, t)])[0] for s in (1, 2) for t in end])
            pure[g, a] = np.mean([(lambda p, v: v[(p.max(1) > .99) & (T.ok.sum(1) > 1)].sum() / v[T.ok.sum(1) > 1].sum())(q[("avg", s, end[-1])], T.visits(q[("avg", s, end[-1])])) for s in (1, 2)])
    draw = np.random.default_rng(77).integers(0, 6, (20000, 6)); print(pd.DataFrame({a: {"averaged": np.mean([W[g, a, "avg"] for g in G]), "last": np.mean([W[g, a, "net"] for g in G]), "decisions nearly pure": np.mean([pure[g, a] for g in G])} for a in A}).T.round(4))
    for a, b in (("PT-0.003", "PL-0.003"), ("PT-0.003", "P-0.01"), ("PL-0.003", "P-0.003"), ("PL-0.003", "P-0.01"), ("P-0.01", "P-0.003"), ("P25-0.003", "P-0.01"), ("V-0.01", "P-0.01"), ("PT-0.003", "V-0.01"), ("P25-0.003", "PT-0.003")):
        z = np.array([np.log(W[g, a, "avg"] / W[g, b, "avg"]) for g in G]); print(f"{a} over {b}: {np.exp(z.mean()):.3f}", np.exp(np.quantile(z[draw].mean(1), [.05, .95])).round(3), "by game", np.exp(z).round(2))
