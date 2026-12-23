"""Topic 36, amendment 18, option (a): other sets of infosets whose fixing lowers the strongest coupling per visit.

    python experiments/t36_other_end.py          both Leduc games -> results/t36-other-end.csv (one process, about two minutes)

The coupling per visit is t36_traits' F2: the singular values of H = w_1 K w_2 with w = sqrt(own reach / (others' reach x range)) at an equilibrium.
Fixing an infoset at its `wide` shares (chance plays it, as in version (f) of t36_fix) can be judged at two equilibria:

    ratio_old   at the unchanged game's centre, which stays an equilibrium. There the fixing only takes the infoset's rows or columns out of H, so
                no tree is needed (checked on five changed trees: equal to four digits)
    ratio       at the changed game's own centre, measured on the changed tree with t36_fix.measure, as F2 of (f) was. Where the fixing gives the
                other player more equilibria, their centre moves and the two differ, by a lot for the smallest sets

Both are the largest value over the unchanged game's. Candidates: infosets with at least two played actions, of either player, without any action on a
switching list of any rule for that game (results/t36-fix-lists.csv). By ratio_old: all single ones, all pairs, then sizes 3 to 5 by a beam (the BEAM
best sets of one size, each with every candidate added). By ratio: all single ones, then a beam of NARROW. Neither beam is exhaustive.
The file has every measured set; `rank` 1 to 5 are the five lowest ratios of a game.
"""

import itertools
import sys
import time

import numpy as np
import pandas as pd

import t36_fix as F
import t36_games as games
import t36_traits as T

BEAM, NARROW, MOST, AIM = 40, 3, 5, 0.45


def matrix(game):
    """H, the infoset (its number in the lab's tree) of every row and column, and the table of `wide`"""
    G, plans, t = F.wide(game)
    raw = games.base(game)
    on = T.settle(G)[0]
    K, own, inf = T.coupling(G, on, plans)
    w = []
    for p in (0, 1):
        r = G.reach(p, plans[1 - p])[inf[p]] * raw.range
        w.append(np.sqrt(np.divide(own[p], r, out=np.zeros(len(r)), where=r > 0)))
    return w[0][:, None] * K * w[1], [raw.ids[np.asarray(G.side[p].ids)[inf[p]]] for p in (0, 1)], t


def top(H, ids, fix):
    return np.linalg.svd(H[~np.isin(ids[0], fix)][:, ~np.isin(ids[1], fix)], compute_uv=False)[0]


def search(game):
    H, ids, t = matrix(game)
    d = pd.read_csv(F.R.RESULTS / "t36-fix-lists.csv")
    listed = set(d[d.game == game].infoset)
    may = [int(i) for p in (0, 1) for i in sorted(set(ids[p])) if (ids[p] == i).sum() > 1 and i not in listed]
    U, h, V = np.linalg.svd(H, full_matrices=False)
    print(f"\n{game}: largest value {h[0]:.4f}, then {' '.join(f'{x:.3f}' for x in h[1:6])}; {len(may)} candidates, listed infosets {sorted(listed)}")
    for p, v in ((0, U[:, 0]), (1, V[0])):
        s = pd.Series(v ** 2).groupby(ids[p]).sum().sort_values(ascending=False).head(6)
        print(f"  weight of the top vector, player {p + 1}: " + ", ".join(f"{i}{'*' if i in listed else ''} {x:.2f}" for i, x in s.items()) + "   (* on a list)")
    f = F.stored(game, "UCF")["f"][0]
    bound = top(H, ids, may) / h[0]
    print(f"  UCF's (f) {f}: {top(H, ids, f) / h[0]:.3f} of the original; all candidates fixed: {bound:.3f}")
    tried = {(i,): top(H, ids, [i]) / h[0] for i in may}
    tried |= {c: top(H, ids, c) / h[0] for c in itertools.combinations(may, 2)}
    for size in range(3, MOST + 1):
        best = sorted((c for c in tried if len(c) == size - 1), key=tried.get)[:BEAM]
        for c in {tuple(sorted((*b, i), key=may.index)) for b in best for i in may if i not in b}:
            tried[c] = top(H, ids, c) / h[0]
    for size in range(1, MOST + 1):
        s = sorted((c for c in tried if len(c) == size), key=tried.get)
        print(f"  {size}: {sum(tried[c] <= AIM for c in s)} of {len(s)} sets at {AIM} or less; best {', '.join(f'{c} {tried[c]:.3f}' for c in s[:3])}")
    good = sorted((c for c in tried if tried[c] <= AIM), key=lambda c: (len(c), tried[c]))
    least = [c for c in good if not any(set(b) < set(c) for b in good if len(b) < len(c))]      # no infoset in them can be spared
    print(f"  {len(good)} sets reach {AIM}, {len(least)} of them without a smaller one inside")
    return dict(H=H, ids=ids, first=h[0], may=may, tried=tried, least=least, t=t)


def main():
    games.idle()
    begin, out = time.time(), []
    for game in (F.LOSING, F.PLAIN):
        s = search(game)
        may, tried, done = s["may"], s["tried"], {}
        where = s["t"].drop_duplicates("infoset").set_index("infoset")

        def measured(sets, kind):
            todo = [c for c in dict.fromkeys(sets) if c not in done]
            for c in todo:
                done[c] = F.measure((game, tuple(sorted(c)), (), kind))

        order = lambda c: tuple(sorted(c, key=may.index))  # noqa: E731
        f = tuple(F.stored(game, "UCF")["f"][0])
        measured([(), f], "beside")
        low = lambda c: done[c]["F2_max"] / done[()]["F2_max"]  # noqa: E731
        measured([(i,) for i in may], "beam")
        for size in range(2, MOST + 1):
            best = sorted((c for c in done if len(c) == size - 1 and done[c]["used"] == "beam"), key=low)[:NARROW]
            measured([order((*b, i)) for b in best for i in may if i not in b], "beam")
        measured(sorted(tried, key=tried.get)[:5] + s["least"][:5] + [min((c for c in tried if len(c) == n), key=tried.get) for n in range(1, MOST + 1)], "by ratio_old")
        rank = {c: k + 1 for k, c in enumerate(sorted((c for c in done if c and c != f), key=low)[:5])}
        rows = [dict(game=game, kind="nothing" if not c else "f" if c == f else m["used"], rank=rank.get(c), size=len(c), infosets=" ".join(map(str, c)), players=" ".join(str(where.player[i]) for i in c), where="; ".join(where["where"][i] for i in c),
                     ratio=low(c), ratio_old=top(s["H"], s["ids"], c) / s["first"], F2_max=m["F2_max"], F2_min=m["F2_min"], ratio_min=m["F2_min"] / done[()]["F2_min"],
                     **{k: m[k] for k in ("dim1", "dim2", "F2_kept", "F2_unclear", "F1_max", "F1_min", "played1", "played2", "infosets1", "infosets2", "gap", "share", "nc")}) for c, m in done.items()]
        d = pd.DataFrame(rows)
        out.append(d)
        for size in range(1, MOST + 1):
            x = d[(d["size"] == size) & (d.kind != "f")]
            print(f"  measured, {size}: {len(x)} sets, {(x.ratio <= AIM).sum()} at {AIM} or less, {((x.ratio <= AIM) & (x.ratio_old <= AIM)).sum()} in both readings")
        show = d[d["rank"].notna() | d.kind.isin(["nothing", "f"]) | (d["size"] == 1) & (d.ratio <= 0.6)].sort_values(["rank", "ratio"])
        small = [d[(d["size"] == n) & (d.kind != "f")].nsmallest(3, "ratio") for n in range(1, MOST + 1)] + [d[(d.ratio <= AIM) & (d.ratio_old <= AIM) & (d.kind != "f")].nsmallest(3, "size")]
        show = pd.concat([show, *small]).drop_duplicates("infosets")
        print(show[["kind", "rank", "size", "infosets", "players", "ratio", "ratio_old", "F2_max", "F2_min", "ratio_min", "dim1", "dim2", "F2_kept", "F2_unclear", "gap", "share", "nc"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    pd.concat(out).to_csv(F.R.RESULTS / "t36-other-end.csv", index=False)
    print(f"{sum(map(len, out))} sets measured, {time.time() - begin:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
