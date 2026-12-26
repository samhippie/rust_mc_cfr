"""F3: the scores, from the stored policies alone (C:/Users/Sam/.venvs/cfr-lab), with dropped_moves.py's reading of the games. Prints no result

    python experiments/f3_score.py           every game whose attackers are there -> HOME/scores/SEED.json

For each target (seed 1, 2) and each attacker and kept pass, over the payoff range, both seats together:
    wins        what the attacker's own policy (never the mixture) wins against the target. `best` is what a perfect answer wins: the target's NashConv
    no_folds    the same against the target as it would be if it never folded a hand that can't lose (call ends the game, and no hand that the other may hold wins against it)
    put_back    the same with the attacker's own play at the target's dropped-move places put back to the target's
    move        at those places: the attacker's chance of the better move, one number a place
and `perfect` holds the same for a perfect answer. Dropped moves of the targets as dropped_moves.py counts them: 10 visits a pass of 49,880 games, a lead of 0.1, a chance under 0.1%
"""

import json
import sys

sys.dont_write_bytecode = True
import f3_core as F
import numpy as np
from dropped_moves import Game, dropped

C = F.C


def policies(stem, g):
    index = json.loads(open(f"{stem}.json").read())["index"]
    return {(who, s, t): p for (who, s, t), p in zip(index, np.fromfile(f"{stem}.f64").reshape(len(index), g.n, g.A), strict=True)}


def wins(g, one, two):
    (_, x), (_, y) = g.plans(one), g.plans(two)
    return float((g.chance * g.value * (x[0] * y[1] - y[0] * x[1])).sum() / g.range)


def answer(g, q):
    """A perfect answer to q on both seats"""
    _, r = g.plans(q)
    out = np.zeros((g.n, g.A))
    for p in (0, 1):
        v = np.zeros(g.none + 1)
        np.add.at(v, g.last[p], (1 - 2 * p) * g.value * g.chance * r[1 - p])                         # -1, no own move, is the last entry
        for i in g.order:
            if g.player[i] == p:
                a = max(g.legal[i], key=lambda a: v[i * g.A + a])
                out[i, a] = 1
                v[g.before[i] if g.before[i] >= 0 else g.none] += v[i * g.A + a]
    return out


def cant_lose(g):
    """Places with a fold where a call ends the game and never loses"""
    ok = np.zeros(g.n, bool)
    for p in (0, 1):
        call, goes_on, worst = {}, set(), {}
        for e, x in enumerate(g.last[p]):
            if x >= 0 and x % g.A == 1:
                worst[x // g.A] = min(worst.get(x // g.A, 9.0), (1 - 2 * p) * g.value[e])
        for b in g.before:
            if b >= 0 and b % g.A == 1:
                goes_on.add(b // g.A)
        for i, w in worst.items():
            ok[i] = g.mask[i, 0] and i not in goes_on and w >= 0
    return ok


def without_folds(q, places):
    x = q.copy()
    x[places, 0] = 0
    x[places] /= x[places].sum(1, keepdims=True)
    return x


def one(seed):
    g = Game(str(C.json_of(seed, home=F.T61)))
    targets, safe, out = policies(F.TARGETS / f"{seed}", g), cant_lose(g), dict(targets=[], attackers=[])
    foes = {arm: policies(F.PARTS / f"{seed}-{arm}", g) for arm in F.ARMS}
    for s in F.SEEDS:
        q = targets["net", s, 1000]
        gone, lead, best, ahead, n = dropped(g, q, 49_880)
        kind = without_folds(q, safe)

        def score(p):
            back = p.copy()
            back[gone] = q[gone]
            return dict(wins=wins(g, p, q), no_folds=wins(g, p, kind), put_back=wins(g, back, q), move=[float(p[i, best[i]]) for i in np.nonzero(gone)[0]])

        out["targets"].append(dict(seed=s, best=g.error(q), kind_best=g.error(kind), safe=int(safe.sum()), dropped=int(gone.sum()), lead=int(lead.sum()), perfect=score(answer(g, q)), chance=[float(q[i, best[i]]) for i in np.nonzero(gone)[0]],
                                   folds=int((q[safe, 0] > 0.5).sum())))
        for arm, d in foes.items():
            for t in F.KEPT:
                out["attackers"].append(dict(arm=arm, seed=s, t=t, **score(d["foe", s, t])))
    return out


if __name__ == "__main__":
    C.settle()
    meter = C.Meter("score")
    F.SCORES.mkdir(exist_ok=True)

    def work(s):
        (F.SCORES / f"{s}.json").write_text(json.dumps(one(s)))

    ready = [s for s in C.draws() if all((F.PARTS / f"{s}-{a}.json").exists() for a in F.ARMS) and not (F.SCORES / f"{s}.json").exists()]
    C.in_turns(ready, work, 8)
    print(f"{len(ready)} games scored, {meter.seconds():.0f} core-seconds")
