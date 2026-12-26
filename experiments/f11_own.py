"""Follow-up F11 of batch 10, the coordinator's own recount: the attackers' share of a perfect answer's winnings from the game files, the targets' and the attackers' kept play, through t72_own.py's Tree. Shares no code with f11_read.py or f3_score.py.
    python experiments/f11_own.py"""
import json
import numpy as np
from t72_own import D, Tree
T95 = 1.8331                                                                   # t, 9 degrees of freedom, 90% two-sided


def value(T, a, b):
    """What seat 1 wins, both plays given"""
    r0, r1 = (np.r_[np.where(T.ok, q, 0).ravel(), 1.0] for q in (a, b)); return float((T.c * r0[T.path[0]].prod(1) * r1[T.path[1]].prod(1) * T.v).sum())


def kept(stem, n, A):
    j = json.loads((stem.parent / f"{stem.name}.json").read_text()); x = np.fromfile(f"{stem}.f64").reshape(-1, n, A); return {(i[-2], i[-1]): p for i, p in zip(j["index"], x) if i[0] in ("foe", "net", "copy", "fresh")}


games = sorted({p.name.split("-")[0] for p in (D / "b10-f11/parts").glob("*-reset.json")}); S, flat, gap = {}, {}, {}
for g in games:
    T = Tree(next((D / "t61/games").glob(f"signal_seed_{g}_ranks_*.json"))); j = json.loads((D / f"t61/parts/{g}-a.json").read_text()); x = np.fromfile(D / f"t61/parts/{g}-a.f64").reshape(-1, T.n, T.A)
    still = {i[1]: p for i, p in zip(j["index"], x) if i[0] == "net" and i[2] == 1000}; best = {k: T.errors(q)[0] for k, q in still.items()}; even = T.ok / T.ok.sum(1, keepdims=True)
    for arm, stem in (("reset", D / f"b10-f11/parts/{g}-reset"), ("fresh", D / f"b10-f11/parts/{g}-fresh30"), ("fresh ", D / f"f3/parts/{g}-fresh"), ("copy", D / f"f3/parts/{g}-copy")):
        for (k, t), f in kept(stem, T.n, T.A).items():
            S.setdefault((arm.strip(), t), {})[g, k] = (value(T, f, still[k]) - value(T, still[k], f)) / best[k]
            if t == 0: flat[arm, g, k] = np.abs(f - even).max()
band = lambda x: "%.3f (%.3f to %.3f)" % (x.mean(), x.mean() - T95 * x.std(ddof=1) / len(x) ** .5, x.mean() + T95 * x.std(ddof=1) / len(x) ** .5); G = lambda a, t: np.array([np.mean([S[a, t][g, k] for k in (1, 2)]) for g in games])
print(len(games), "games,", len(S["reset", 200]), "targets"); [print(a, band(G(a, 200))) for a in ("reset", "fresh", "copy")]; print("reset less fresh", band(G("reset", 200) - G("fresh", 200)), "| reset less copy", band(G("reset", 200) - G("copy", 200)))
for a in ("reset", "fresh"):
    t = sorted(q for b, q in S if b == a); m = [G(a, q).mean() for q in t]; e = next(q for i, q in enumerate(t) if min(m[i:]) >= 0); print(a, "even after pass", e, "| by pass", {q: round(float(v), 2) for q, v in zip(t, m) if q in (0, 5, 8, 9, 10, 17, 18, 20, 30, 50, 100, 200)})
print("largest distance of the first play from even play", {a: round(float(max(v for k, v in flat.items() if k[0] == a)), 4) for a in ("reset", "fresh")}); z = np.array([S["reset", 200][k] - S["fresh", 200][k] for k in S["reset", 200]]); print("reset ahead of fresh on", int((z > 0).sum()), "of 20 targets; worst reset", round(min(S["reset", 200].values()), 3), "under 0.3 on", sum(v < .3 for v in S["reset", 200].values()))
print("each game's seeds apart at 200, reset", [(g, round(S["reset", 200][g, 1], 2), round(S["reset", 200][g, 2], 2)) for g in games])
