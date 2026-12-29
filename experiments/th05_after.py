"""Topic T5, looked at after the test half was read. No line hangs on it. Numbers in topics/theory/batch-01/T5.md, "What came out".

    python th05_after.py HALF       attacks on the main line's yes, losses against what the second run's own error allows, what is left, where the gain lies.
                                    From the stored tables and plans, a few seconds
    python th05_after.py both       the lines' numbers for look and test together, base games as one draw
    python th05_after.py more       LOOK trees only: a third and a fourth run, or one longer second run, where the second left a tenth of a point

SUMS: all that is won more, over all that can be won, both added up over the trees. No tree and no opponent with little to win can carry that.
ALLOWED: the second run's own error over what can be won, so the most the second answer can lose against that player (statement 1 of T5.md).
"""

import sys

import th_games as G
import th_pool as P
import th05_free as F
import th05_large as L
import th05_read as R
import numpy as np
import pandas as pd

PAIRS = [("CFR+ 1000 again", "CFR+ 1000"), ("half 10000 again", "half 10000")]
band = lambda x, base, level=.95: R.show([("", R.ends(x, base, level))]).strip()
part = lambda s: f"{100 * s[0]:.2f} ({100 * s[1]:.2f} to {100 * s[2]:.2f})"


def raw(half, arm, first):
    """tree x player: what `arm` wins more than `first`, and what can be won, in shares of the payoff range. No tree left out"""
    r = pd.read_csv(P.RESULTS / f"th05-play-{half}.csv.gz").set_index(["tree", "arm"]).unstack("arm").loc[R.table(half)["error"].index]
    can = pd.DataFrame({k: r[(f"win_{k}", "can be won")] for k in R.PLAYERS})
    return pd.DataFrame({k: r[(f"win_{k}", arm)] - r[(f"win_{k}", first)] for k in R.PLAYERS}) * can, can


def plans(half, trees, arms):
    out = {}
    for f in [*F.HOME.glob(f"plays-{half}-*.npz"), *F.HOME.glob(f"again-{half}-*.npz")]:
        with np.load(f) as z:
            out |= {k: z[k] for k in z.files if k.split("|")[1] in arms and k.split("|")[0] in trees}
    return out


def after(half):
    t = R.table(half)
    trees = t["error"].index
    d = R.fresh(half).loc[trees]
    base = d.base
    print("THE MAIN LINE MEASURED IN OTHER WAYS (98% bands, sums 95%)")
    for arm, first in PAIRS + [("CFR+ 1000 partner", "CFR+ 1000")]:
        g, can = raw(half, arm, first)
        print(f"  sums, {arm}: strangers {part(L.share(g[R.STRANGERS].sum(axis=1), can[R.STRANGERS].sum(axis=1), base))}; " + ", ".join(f"{k} {part(L.share(g[k], can[k], base))}" for k in R.PLAYERS))
    g, can = raw(half, *PAIRS[0])
    for cut in (1e-6, .01, .03, .1):
        x = (g / can).where(can >= cut)[R.STRANGERS].mean(axis=1)
        print(f"  opponents from whom at least {100 * cut:.4g}% of the range can be won: {band(x, base, .98)}, {x.notna().sum()} trees")
    x = L.gains(t)
    order = x.sort_values(ascending=False).index
    for n in (1, 4, 10, 20):
        print(f"  without the {n} largest: {band(x.drop(order[:n]), base, .98)}")
    if half != "look":
        new = ~base.isin(R.fresh("look").base)
        print(f"  {new.sum()} trees whose base game isn't in the look half: {band(x[new], base[new], .98)}")
    top = order[:5]
    print("  the five largest:\n" + pd.DataFrame({"base": base[top], "nodes": d.nodes[top], "gain": 100 * x[top], **{f"can {k}, %": 100 * can[k][top] for k in R.STRANGERS}}).round(1).to_string())
    print(f"  share of the linear program's gain: {part(L.share(x, L.gains(t, 'CFR+ 1000 program'), base))}")

    print("LOSSES")
    for arm, first in PAIRS:
        g, can = raw(half, arm, first)
        back, seen = t["back"][arm], (g / can).where(can >= R.AT_LEAST)
        allowed = back / can.where(can >= R.AT_LEAST).min(axis=1)
        keep = allowed < .01
        guard = seen[R.STRANGERS].mean(axis=1)
        print(f"  {arm}: trees where a player loses more than allowed {int((-g.min(axis=1) - back > 1e-9).sum())}. A loss of a point is ruled out in {keep.mean():.0%}, against anybody worth 1% of the range in "
              f"{(back < .01 * R.AT_LEAST).mean():.0%}. Trees losing a point {int((seen.min(axis=1) < -.01).sum())}, worst {100 * seen.min().min():.2f} ({seen.min(axis=1).idxmin()})")
        print(f"      first answer kept where it isn't ruled out: gain {100 * guard.where(keep, 0).where(guard.notna()).mean():.2f} in place of {100 * guard.mean():.2f}, worst {100 * seen[keep].min().min():.2f}")
    for name, n in (("trees", len(trees)), ("base games", base.nunique())):
        print(f"  none among {n} {name} leaves up to {1 - .05 ** (1 / n):.1%} open (95%, one-sided)")

    w = {a: 100 * t["waste"][a] for a in ("CFR+ 1000", "CFR+ 1000 again", "half 10000 again")}
    left = w["CFR+ 1000 again"][w["CFR+ 1000 again"] >= 1].sort_values(ascending=False).index
    print(f"LEFT AFTER THE SECOND RUN: {len(left)} of {w['CFR+ 1000'].notna().sum()} trees still waste a point\n" + pd.DataFrame({"nodes": d.nodes[left], **{k: v[left] for k, v in w.items()}}).round(2).to_string())
    print(f"The first answer's waste foretells the gain: rank correlation {w['CFR+ 1000'].corr(x, method='spearman'):.2f}")

    print("WHERE THE GAIN LIES: at decisions no exact solution of the other player lets one reach, or at others")
    arms = [a for a in PAIRS[0]]
    z, data = plans(half, set(trees), arms), [P.load(k) for k in trees]
    begin, rows, places = F.run([game for game, _ in data], [(i, G.RULES["cfr"], 0, 0, 0, [10]) for i in range(len(data))], f"after-{half}"), [], []
    for i, (tree, (game, s)) in enumerate(zip(trees, data)):
        foes = F.Erring(game, s, F.all_who_err(game, s, begin[i][10]))
        for p in (p for p in (0, 1) if s.free[p]):
            side = game.side[p]
            new, old = z[f"{tree}|{arms[0]}|{p}"], side.share(np.maximum(z[f"{tree}|{arms[1]}|{p}"], 0))
            met = game.reach(p, s.x) > 1e-12
            places.append((met.size - met.sum(), met.size))
            for k in R.PLAYERS:
                if t[f"can_{k}"][tree] >= R.AT_LEAST:
                    here = new[side.parent] * side.sums((side.share(np.maximum(new, 0)) - old) * side.values(foes.pay[k][p], old)[0])
                    rows.append((k, here[met].sum() / foes.can[k], here[~met].sum() / foes.can[k]))
    r = pd.DataFrame(rows, columns=["player", "met", "never"]).groupby("player").sum().loc[R.PLAYERS]
    never, count = np.sum(places, axis=0)
    print(f"  share of it that lies where the other never lets one go: " + ", ".join(f"{k} {v:.0%}" for k, v in (r.never / r.sum(axis=1)).items()) + f". Such decisions are {never / count:.0%} of all")


def both():
    t, d = {h: R.table(h) for h in ("look", "test")}, {h: R.fresh(h) for h in ("look", "test")}
    name = lambda h, s: s.rename(lambda i: f"{h}|{i}")
    base = pd.concat([name(h, d[h].base) for h in t])
    print(f"{base.nunique()} base games")
    for i, line in enumerate(R.lines(t["look"])):
        print(f"  {line.name}: " + R.show([(k, R.ends(pd.concat([name(h, R.lines(t[h])[i].values[k]) for h in t]), base, line.level)) for k in line.values]))


def more():
    left = R.table("look")["waste"]["CFR+ 1000 again"]
    trees = list(left.index[left >= .001])
    data, z = [P.load(k) for k in trees], plans("look", set(trees), ("CFR+ 1000", "CFR+ 1000 again"))
    begin = F.run([game for game, _ in data], [(i, G.RULES["cfr"], 0, 0, 0, [10]) for i in range(len(data))], "more")
    foes = [F.Erring(game, s, dict(beginner=F.average(game, begin[i][10]))) for i, (game, s) in enumerate(data)]

    def again(first, passes):
        who = [(i, p) for i, (_, s) in enumerate(data) for p in (0, 1) if s.free[p]]
        games, new = [F.over(data[i][0], p, first[i][p]) for i, p in who], [list(x) for x in first]
        jobs = [(j, F.RULES["CFR+"], F.SHARE, passes // F.PART, 0, [passes // 2, passes]) for j in range(len(who))]
        for (i, p), game, state in zip(who, games, F.run(games, jobs, "more")):
            new[i][p] = F.average(game, state[passes], state[passes // 2])[p]
        return new

    one = [[z[f"{k}|CFR+ 1000|{p}"] for p in (0, 1)] for k in trees]
    two = [[z.get(f"{k}|CFR+ 1000 again|{p}", one[i][p]) for p in (0, 1)] for i, k in enumerate(trees)]
    three = again(two, 1000)
    r = pd.DataFrame({k: [100 * foes[i].waste(x, "beginner") for i, x in enumerate(v)] for k, v in
                      {"first": one, "second": two, "third": three, "fourth": again(three, 1000), "second, 3,000 passes": again(one, 3000)}.items()}, index=trees)
    print(r.sort_values("second", ascending=False).round(3).to_string() + f"\nmean {r.mean().round(2).to_dict()}\na point or more {(r >= 1).sum().to_dict()} of {len(r)}")


if __name__ == "__main__":
    if sys.argv[1:] in (["look"], ["test"]):
        after(sys.argv[1])
    elif sys.argv[1:] in (["both"], ["more"]):
        dict(both=both, more=more)[sys.argv[1]]()
    else:
        sys.exit(__doc__)
