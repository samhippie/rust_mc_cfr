"""F3's last step (amendment 16): is it the start or the target that decides how much `fresh` finds, and do three starts find most of it? (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f3_starts.py test         the verdict code on made-up numbers. Has to pass before the runs
    python experiments/f3_starts.py verdict      once all 20 parts are there: results/f3-starts.csv (every attacker and pass), f3-starts.json

Three attackers a target: `fresh` of the main part (start 1) and two more (starts 2 and 3). Share: what the attacker's own policy wins over the target's NashConv. Judged at pass 200: for each target the best of its
three, then the mean of a game's two targets, then of the ten games; 90% band by redrawing the games. The lines in the amendment's order:
    at least 2/3 -> `three starts`;  otherwise less than 5 points over the mean of the three -> `target`;  otherwise `between`
"""

import csv
import json
import sys

sys.dont_write_bytecode = True
import f3_core as F
import f3_score as S
import numpy as np
from f3_tables import band

C = F.C
SAYS = {"three starts": "new weights, three starts, take the best", "target": "the spread belongs to the target and not to the start: one start will do, and none finds most of it", "between": "size and band"}


def verdict(x):
    """x: games x targets x attackers, shares at pass 200"""
    x = np.asarray(x, float)
    best, mean = x.max(2).mean(1), x.mean((1, 2))
    out = dict(best=band(best), mean=band(mean), lead=band(best - mean))
    out["says"] = "three starts" if out["best"][0] >= 2 / 3 else "target" if out["lead"][0] < 0.05 else "between"
    out["both"] = bool(out["best"][0] >= 2 / 3 and out["lead"][0] < 0.05)                               # the amendment doesn't say which goes first; its order does
    out["two"] = band(np.mean([x[:, :, k].max(2) for k in ([0, 1], [0, 2], [1, 2])], 0).mean(1))        # of the three pairs
    out["one"] = [band(x[:, :, k].mean(1)) for k in range(x.shape[2])]
    return out | split(x)


def split(x):
    """Variance of one attacker's share: between games, between the two targets of a game, between the starts on one target. The usual estimates from mean squares; one below 0 counts as 0"""
    g, t, a = x.shape
    start = x.var(2, ddof=1).mean()
    in_game = x.mean(2).var(1, ddof=1).mean() - start / a
    game = x.mean((1, 2)).var(ddof=1) - x.mean(2).var(1, ddof=1).mean() / t
    parts = np.array([game, in_game, start]).clip(0)
    plain = x.mean(2).reshape(-1).var(ddof=1) - start / a                   # target against start, without the games
    return dict(variance=dict(zip(("game", "target_in_game", "start"), map(float, (game, in_game, start)))), split=[float(v) for v in parts / parts.sum()], of_target=float(max(plain, 0) / (max(plain, 0) + start)))


def test():
    ok, draw = [], np.random.default_rng(3)

    def case(name, x, want):
        v = verdict(x)
        ok.append(all(abs(v[k] - w) < 1e-9 if isinstance(w, float) else abs(v[k[:-1]][0] - w[0]) < 1e-9 if isinstance(w, tuple) else v[k] == w for k, w in want.items()))
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {name}: best {v['best'][0]:.4f}, mean {v['mean'][0]:.4f}, two {v['two'][0]:.4f} -> {v['says']}")

    def made(low, mid, high):
        """Every target has these three in a different order"""
        return np.array([[draw.permutation([low, mid, high]) for _ in range(2)] for _ in range(10)])

    case("best at 0.67", made(0.1, 0.4, 0.67), {"says": "three starts", "both": False, "best0": (0.67,), "two0": ((0.67 * 2 + 0.4) / 3,)})
    case("best at 0.66", made(0.1, 0.4, 0.66), {"says": "between"})
    case("4.9 points ahead", made(0.451, 0.451, 0.5245), {"says": "target", "lead0": (0.049,)})
    case("5.1 points ahead", made(0.449, 0.449, 0.5255), {"says": "between", "lead0": (0.051,)})
    case("all three alike, all low", made(0.2, 0.2, 0.2), {"says": "target"})
    case("all three alike and high: the amendment's first line counts", made(0.8, 0.8, 0.8), {"says": "three starts", "both": True})
    case("one of three finds all, two lose", made(-0.5, -0.5, 1.0), {"says": "three starts"})
    case("the best mean start isn't the best of each target", np.array([[[0.6, 0.1, 0.1], [0.1, 0.1, 0.6]]] * 10), {"says": "between", "best0": (0.6,), "two0": ((0.6 * 2 + 0.1) / 3,)})
    luck = split(draw.normal(0.5, 0.3, (4000, 2, 3)))
    own = split(np.repeat(draw.normal(0.5, 0.3, (4000, 2, 1)), 3, 2))
    mixed = split(draw.normal(0, 0.1, (40000, 1, 1)) + draw.normal(0, 0.2, (40000, 2, 1)) + draw.normal(0.5, 0.3, (40000, 2, 3)))
    ok += [luck["split"][2] > 0.97 and luck["of_target"] < 0.03, own["split"][2] < 1e-12 and own["of_target"] == 1, np.abs(np.array(mixed["split"]) - np.array([1, 4, 9]) / 14).max() < 0.02 and abs(mixed["of_target"] - 5 / 14) < 0.02]
    print(f"{'ok  ' if all(ok[-3:]) else 'FAIL'} the variance split: all luck of the start {luck['split'][2]:.2f}; all the target's {own['of_target']:.2f}; 1 to 4 to 9 comes back as " + ", ".join(f"{14 * v:.1f}" for v in mixed["split"]))
    print(f"{sum(ok)} of {len(ok)}")
    (F.HOME / "starts-tested.json").write_text(json.dumps(dict(go=all(ok))))
    sys.exit(not all(ok))


def judge():
    if not json.loads((F.HOME / "starts-tested.json").read_text())["go"]:
        sys.exit("the test comes first")
    games = C.draws()
    if missing := [f"{s}-{p}" for s in games for p in F.PAIRS if not (F.STARTS / f"{s}-{p}.json").exists()]:
        sys.exit(f"not all parts are there: {missing}")
    meter, share, rows = C.Meter("starts"), np.zeros((10, 2, 3, len(F.KEPT))), []

    def one(seed):
        g = S.Game(str(C.json_of(seed, home=F.T61)))
        targets = S.policies(F.TARGETS / f"{seed}", g)
        for k, (stem, starts) in enumerate([(F.PARTS / f"{seed}-fresh", (4001, 4002))] + [(F.STARTS / f"{seed}-{p}", [4000 + int(x) for x in p.split(",")]) for p in F.PAIRS]):
            d = S.policies(stem, g)
            for i, s in enumerate(F.SEEDS):
                q = targets["net", s, 1000]
                best = g.error(q)
                for j, t in enumerate(F.KEPT):
                    w = S.wins(g, d["foe", s, t], q)
                    share[games.index(seed), i, k, j] = w / best
                    rows.append([seed, s, k + 1, starts[i], t, f"{best:.12g}", f"{w:.12g}"])

    C.in_turns(games, one, 3)
    with open(C.RESULTS / "f3-starts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "target", "attacker", "start", "pass", "best", "wins"])
        w.writerows(rows)
    x = share[..., -1]
    v = verdict(x)
    low = [[g, s, *(round(float(y), 4) for y in x[i, k])] for i, g in enumerate(games) for k, s in enumerate(F.SEEDS) if x[i, k].max() < 1 / 3]
    early = {t: band(np.take_along_axis(x, share[..., j].argmax(2)[..., None], 2)[..., 0].mean(1)) for j, t in enumerate(F.KEPT)}
    tell = lambda b: f"{100 * b[0]:.1f}% ({100 * b[1]:.1f} to {100 * b[2]:.1f})"                                                   # noqa: E731
    v |= dict(told=SAYS[v["says"]], under_a_third=low, picked_at_pass=early, by_start={str(4001 + 2 * k + i): float(x[:, i, k].mean()) for k in range(3) for i in range(2)}, games=games, share=x.tolist())
    (C.RESULTS / "f3-starts.json").write_text(json.dumps(v, indent=1))
    print(f"best of three {tell(v['best'])}, best of two {tell(v['two'])}, mean of the three {tell(v['mean'])}, best over mean {tell(v['lead'])}\n-> {v['says']}: {v['told']}" + ("   BOTH lines hold" if v["both"] else ""))
    print("each attacker alone: " + ", ".join(tell(b) for b in v["one"]) + "; by start: " + ", ".join(f"{k} {100 * y:.0f}%" for k, y in v["by_start"].items()))
    print("variance: " + ", ".join(f"{k} {y:.4f}" for k, y in v["variance"].items()) + "; shares of game, target in its game, start: " + ", ".join(f"{100 * y:.0f}%" for y in v["split"]) + f"; target against start alone: {100 * v['of_target']:.0f}%")
    print(f"targets with all three under a third: {low}; targets whose best reaches 2/3: {int((x.max(2) >= 2 / 3).sum())} of 20 (one start: {[int((x[..., k] >= 2 / 3).sum()) for k in range(3)]})")
    print("one picked at an earlier pass, what it has at pass 200: " + ", ".join(f"pass {t} {tell(b)}" for t, b in early.items()))
    print("| Game | target | 1 | 2 | 3 | best |\n|---|---|---|---|---|---|")
    for i, g in enumerate(games):
        for k, s in enumerate(F.SEEDS):
            print(f"| {g} | {s} | " + " | ".join(f"{100 * y:.0f}%" for y in x[i, k]) + f" | {100 * x[i, k].max():.0f}% |")
    meter.write()


if __name__ == "__main__":
    C.settle()
    {"test": test, "verdict": judge}[sys.argv[1]]()
