"""F3: the parts that train (C:/Users/Sam/.venvs/t29-torch), started by f3_runs.py. None of them prints a result

    python f3_learn.py target STEM GAME.json EXACT.pt       topic 61's arm a again, with its own trainer and command (t61_learn.train) -> STEM.csv, .f64, .json as there, and STEM.pt (written last): the weights
                                                            after passes 100 (`early`) and 1,000 (`target`), both seeds
    python f3_learn.py attack FOLDER SEED GAME.json TARGET.pt ARM ...     arms against both targets of one game -> FOLDER/SEED-ARM.f64 and, written last, .json: the attackers' policies after the kept passes
    python f3_learn.py starts FOLDER SEED GAME.json TARGET.pt SEEDS ...   amendment 16: `fresh` against both targets of one game from other new weights and with other games. SEEDS, like 3,4: the first for target 1,
                                                            the second for target 2; 4000 + it starts the weights, 5000 + it draws the games, 3000 + it shuffles -> FOLDER/SEED-3,4.f64, .json (written last) and
                                                            .pt: weights, the optimizer's two averages and its steps after pass 200, all that going on needs beside the generators
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import f3_core as F
import f3_attack as K                                                       # brings topic 61's trainer from t61/bin
import torch

E, N, L, V = K.E, K.N, K.L, K.E.V


def target(stem, path, exact):
    made, early, network, eased = [], [], L.Network, N.eased

    def watched(o, t):                                                      # the trainer calls it at the beginning of every pass
        if t == 101:
            early.extend(p.detach().clone() for p in made[0].parameters())
        return eased(o, t)

    L.Network, N.eased = lambda *a: made.append(network(*a)) or made[-1], watched
    try:
        E.train(stem, path, exact, "1,2", 1000, F.A)
    finally:
        L.Network, N.eased = network, eased
    assert len(made) == 1
    d = dict(early=early, target=[p.detach().clone() for p in made[0].parameters()])
    torch.save(d, stem + ".pt.tmp")
    game, kept = L.Game(path), V.policies(stem)
    for name, t in (("early", 100), ("target", 1000)):                      # the weights are those of the kept policies
        x = K.policy_of(game, d[name])
        assert all(torch.equal(x[r], kept["net", s, t]) for r, s in enumerate(F.SEEDS)), (stem, t)
    os.replace(stem + ".pt.tmp", stem + ".pt")


def breathe():
    """Between two passes: the lock goes back for a moment after about every 50 seconds"""
    if E.TURN and time.time() - E.HAD > E.HOLD:
        E.TURN.__exit__(None, None, None)
        E.TURN = F.C.turn(0)
        E.TURN.__enter__()
        E.HAD = time.time()


def attack(folder, seed, path, targets, *arms):
    game, weights = L.Game(path), torch.load(targets)
    still = K.policy_of(game, weights["target"])
    for arm in arms:
        stem = os.path.join(folder, f"{seed}-{arm}")
        if os.path.exists(stem + ".json"):
            continue
        begun, (first, even) = time.process_time(), F.ARMS[arm]
        start = K.new_weights(game, F.SEEDS) if first == "new" else weights[first]
        kept, _ = K.attack(game, F.SEEDS, start, still, even, F.PASSES, F.settings, F.KEPT, F.GAMES, between=breathe)
        V.write(stem + ".f64", torch.stack([p[r] for p in kept.values() for r in range(len(F.SEEDS))]))
        with open(stem + ".tmp", "w") as f:
            json.dump(dict(game=E.H.name_of(path), arm=arm, settings=F.settings(even), infosets=game.NI, actions=game.A, index=[["foe", s, t] for t in kept for s in F.SEEDS], cpu=time.process_time() - begun), f)
        os.replace(stem + ".tmp", stem + ".json")
        print(f"{arm} {time.process_time() - begun:.1f}")


def starts(folder, seed, path, targets, *pairs):
    game, weights = L.Game(path), torch.load(targets)
    still, (first, even) = K.policy_of(game, weights["target"]), F.ARMS["fresh"]
    assert first == "new" and not even
    for pair in pairs:
        stem, seeds = os.path.join(folder, f"{seed}-{pair}"), [int(s) for s in pair.split(",")]
        if os.path.exists(stem + ".json"):
            continue
        assert len(seeds) == len(F.SEEDS)
        begun = time.process_time()
        kept, foe = K.attack(game, seeds, K.new_weights(game, seeds), still, even, F.PASSES, F.settings, F.KEPT, F.GAMES, between=breathe)
        V.write(stem + ".f64", torch.stack([p[r] for p in kept.values() for r in range(len(seeds))]))
        d = [p.detach().clone() for p in foe.params]
        x = K.policy_of(game, d)
        assert torch.equal(x, kept[F.PASSES]), stem                         # the weights are those of the kept policies
        torch.save(dict(weights=d, moments=[tuple(m.clone() for m in y) for y in foe.moments], steps=foe.steps, seeds=seeds), stem + ".pt")
        with open(stem + ".tmp", "w") as f:
            json.dump(dict(game=E.H.name_of(path), arm="fresh", settings=F.settings(even), starts=[4000 + s for s in seeds], games=[5000 + s for s in seeds], infosets=game.NI, actions=game.A,
                           index=[["foe", s, t] for t in kept for s in F.SEEDS], cpu=time.process_time() - begun), f)
        os.replace(stem + ".tmp", stem + ".json")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(target=target, attack=attack, starts=starts)[what](*rest)
    if E.TURN:
        E.TURN.__exit__(None, None, None)
    print(f"cpu {time.process_time():.2f}")
