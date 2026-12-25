"""Topic 61: scores of the kept policies (C:/Users/Sam/.venvs/t29-torch). Started by t61_runs.py; none of it prints a result

    python t61_score.py runs OUT.csv GAME.json EXACT.pt STEM                every kept policy of one arm on one game: f1_learn.score, topic 55's scoring with visits beside it, unchanged. The rare places
                                                                            are those under 1 visit a pass in the arm's own self-play, median over passes 800, 900, 1,000 and both seeds
    python t61_score.py foe OUT.csv GAME.json STEM EVEN                     how good the attacker is: who, seed, t, best (what a perfect answer wins against the learner: NashConv over the range), policy
                                                                            (what the attacker's policy wins, both seats together, over the range), played (the same with its share EVEN of even play)
    python t61_score.py price OUT.csv GAME.json EXACT.pt ARM=STEM ...       errors with exact play at the places that are rare in either of two arms: the first arm against each of the others, passes 960, 980, 1,000

Both seats together: the attacker as player 1 against the learner's player 2, plus the other way round. A copy of the learner wins 0 there, and the best answer wins NashConv.
The trainer's files here are topic 55's (t55/bin): only the game, its values and topic 55's scorer are used.
"""

import os
import sys
import time

sys.dont_write_bytecode = True
import f1_learn as F                                                        # first: idle priority, one thread, logical processor 20, topic 55's modules
import torch
import t61_core as C

C.settle()                                                                  # f1_learn.py goes to processor 20; the second driver's work belongs on 22
V, H, L, X = F.V, F.H, F.L, F.X
STAGE = (960, 980, 1000)


def wins(game, one, two):
    """What policy `one` wins against `two`, both seats together, over the range"""
    a, b, (p, q) = game.plan(one), game.plan(two), game.last
    return ((game.chance * game.value * a[p] * b[q]).sum() - (game.chance * game.value * b[p] * a[q]).sum()).item() / 2


def foe(out, path, stem, even):
    game, even = L.Game(path), float(even)
    learner, foes = V.policies(stem), V.policies(stem + "-foe")
    uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
    with open(out + ".tmp", "w") as f:
        f.write("who,seed,t,best,policy,played\n")
        for (_, s, t), x in foes.items():
            y = learner["net", s, t]
            f.write(f"foe,{s},{t},{game.nash_conv(y):.17g},{wins(game, x, y):.17g},{wins(game, (1 - even) * x + even * uniform, y):.17g}\n")
    os.replace(out + ".tmp", out)


def rare(game, d):
    seeds = sorted({s for w, s, _ in d if w == "net"})
    return H.rare_places([{t: (None, V.visits(game, d["net", s, t], X.GAMES)) for t in X.JUDGED} for s in seeds]), seeds


def price(out, path, exact_path, *arms):
    game = L.Game(path)
    exact = V.read_exact(exact_path, H.name_of(path))[0][1000]
    d = {a: V.policies(stem) for a, stem in (x.split("=", 1) for x in arms)}
    first, *others = d
    places = {a: rare(game, x) for a, x in d.items()}
    with open(out + ".tmp", "w") as f:
        f.write("arm,over,which,seed,t,as_is,exact,places\n")
        for a in others:
            either = places[a][0] | places[first][0]
            for which in (a, first):
                for s in places[which][1]:
                    for t in STAGE:
                        p = d[which]["net", s, t]
                        f.write(f"{a},{first},{which},{s},{t},{game.nash_conv(p):.17g},{game.nash_conv(torch.where(either[:, None], exact, p)):.17g},{int(either.sum())}\n")
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(runs=F.score, foe=foe, price=price)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
