"""Topic 61, seen after the verdicts, no lines: how firm the verdicts are, and what the two attackers do (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t61_look.py firm      P1 to P3 without any one game, by seed, by pass; x20 against b and against the table
    python experiments/t61_look.py foes      for x and x20 at passes 300, 600, 1,000, means over ten games and two seeds:
        rare moves    how much probability the attacker's policy, and what it really plays, put on moves which the learner plays under 1%, at the attacker's decisions in its games against the learner
        of the best   what it wins over a perfect answer: as policy, as played, and a copy of the learner with 20% even play
        reached       of the learner's rare places (under 1 visit a pass in its own self-play), how many its games against the attacker reach once a pass, and once in ten passes; the same if all its
                      49,880 games were self-play
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t61_core as C
import t61_recount as R
import t61_tables as T

import numpy as np


def firm():
    d = T.read(("a", "b", "s", "x", "x20", "ta", "tb"))
    seeds = C.draws()

    def three(d):
        v = T.verdicts(d)
        return {k: v[k]["value"] for k in ("P1", "P2", "P3")} | {"x over a": v["x"]["over_a"], "a": v["a"]["value"]}

    out = {f"without {g}": three(d[d.game != g]) for g in seeds} | {f"seed {s}": three(d[d.seed == s]) for s in (1, 2)}
    for k, x in out.items():
        print(f"  {k}: " + ", ".join(f"{n} {v:.2f}" for n, v in x.items()))
    a = {t: T.by_game(T.hole(d, "a", t)) for t in C.KEPT}
    print("  share of a's hole gone in s by pass: " + ", ".join(f"{t} {T.gone(T.hole(d, 's', t), T.hole(d, 'a', t))[0]:.2f}" for t in C.KEPT if t >= 300))
    print("  hole factor of x20 over x by pass: " + ", ".join(f"{t} {math.exp(T.minus(T.hole(d, 'x20', t), T.hole(d, 'x', t)).mean()):.2f}" for t in C.KEPT if t >= 300))
    for one, two in (("x20", "b"), ("x20", "ta"), ("s", "b")):
        x = T.minus(T.stage(d, one), T.stage(d, two))
        print(f"  stage error of {one} over {two}: {T.text(T.spread(x)[0], T.spread(x)[1:])}, lower in {int((x < 0).sum())} of 10")


def foes():
    rows = {}

    def one(seed):
        game = R.Game(C.json_of(seed))
        at = np.zeros((2, len(game.value), 12), int) - 1                    # the places on each player's way to each end
        for e, own in enumerate(game.path):
            for p in (0, 1):
                at[p, e, :len(own[p])] = [z // game.A for z in own[p]]
        assert at.shape[2] > max(len(o) for own in game.path for o in own)

        def meets(one, two, games):
            """How often a pass each place of the player with policy `one` is reached against `two`, `games` games on each seat"""
            x, y, out = game.plan(one), game.plan(two), np.zeros(game.n)
            for p in (0, 1):
                chance = game.chance * x[game.last[:, p]] * y[game.last[:, 1 - p]]
                for k in range(at.shape[2]):
                    there = at[p, :, k] >= 0
                    np.add.at(out, at[p, there, k], chance[there])
            return games * out

        for arm, even in (("x", 0.0), ("x20", 0.2)):
            d, f = R.policies(C.HOME / f"parts/{seed}-{arm}", game), R.policies(C.HOME / f"parts/{seed}-{arm}-foe", game, "foe")
            rare = np.median([game.visits(d[s, t]) for s in (1, 2) for t in (800, 900, 1000)], axis=0) < 1
            check = meets(d[1, 1000], d[1, 1000], C.GAMES)
            assert np.allclose(check, game.visits(d[1, 1000]))
            for t in (300, 600, 1000):
                for s in (1, 2):
                    learner, foe = d[s, t], f[s, t]
                    plays, odd = (1 - even) * foe + even * game.even, 0.8 * learner + 0.2 * game.even
                    seldom, n = (learner < 0.01) & game.legal, meets(plays, learner, 6235)
                    mass = lambda x: float((n * (x * seldom).sum(1)).sum() / n.sum())                               # noqa: E731
                    best, met, own = game.error(learner), meets(learner, plays, 6235)[rare], game.visits(learner)[rare]
                    rows.setdefault((arm, t), []).append((mass(foe), mass(plays), mass(learner), game.wins(foe, learner), game.wins(plays, learner), game.wins(odd, learner), best, (met >= 1).mean(), (met >= 0.1).mean(), (own >= 1).mean(), (own >= 0.1).mean()))

    C.in_turns(C.draws(), one, 25)
    for (arm, t), x in sorted(rows.items()):
        m = np.mean(x, axis=0)
        print(f"  {arm}, pass {t}: on moves the learner plays under 1%: policy {100 * m[0]:.1f}%, as played {100 * m[1]:.1f}%, the learner {100 * m[2]:.2f}%; of the best: policy {100 * m[3] / m[6]:.0f}%, as played {100 * m[4] / m[6]:.0f}%, learner with 20% even play {100 * m[5] / m[6]:.0f}%; "
              f"in payoffs over the range {m[3]:.4f}, {m[4]:.4f}, {m[5]:.4f}, best {m[6]:.4f}; rare places reached against it once a pass {100 * m[7]:.0f}%, once in ten {100 * m[8]:.0f}%; in 49,880 games of self-play {100 * m[9]:.0f}%, {100 * m[10]:.0f}%")


if __name__ == "__main__":
    if sys.argv[1:] not in (["firm"], ["foes"]):
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter(f"look {sys.argv[1]}")
    if sys.argv[1] == "firm":
        with C.turn(20):
            firm()
    else:
        foes()
    meter.write()
