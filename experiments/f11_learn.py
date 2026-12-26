"""Follow-up F11 of batch 10, "An attacker that starts as a copy with its move outputs reset": the parts that train            (C:/Users/Sam/.venvs/t29-torch)

    python f11_learn.py test       the reset changes the move outputs' last layer and nothing else; with the target's own layer put back it is F3's stored copy, bit for bit, over all 200 passes
    python f11_learn.py all        game by game: `reset`, 200 passes, and F3's `fresh` once more to pass 30, which must be F3's stored one bit for bit after passes 10 and 25. Prints no result

Plan and amendments: research_topics_10/follow-ups.md in claude-scratch. F3's attacker, targets, games and seeds (f3_attack.py, f3_learn.py), only called; of F3's data nothing is written.
RESET: F3's copy of the target, but the weights and the bias that make the MOVES' outputs in the last layer are those that F3's new weights (4000 + seed) have for the same target. The value's output and both layers below stay the target's.
Policies after passes 0 to 30, 50, 100 and 200 -> F:/claude-hdd-scratch/rust_mc_cfr-lab/b10-f11/parts/SEED-ARM.f64 and .json (written last), in F3's form. (The folder f11 beside it belongs to an older F11, as do f11_gate.py and f11_mech.py here.)
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
os.environ["T61_LOCK"] = "1"
import f3_core as F

C = F.C
C.HOME, C.MOST = C.DATA / "b10-f11", 0.33 * 3600                            # the meter and the count of what is spent look here; F.HOME stays F3's
PARTS, KEEP = C.HOME / "parts", (*range(31), 50, 100, 200)

if __name__ == "__main__":
    C.settle()
    METER = C.Meter(" ".join(sys.argv[1:]))
import torch

import f3_learn as X                                                        # brings F3's attacker and topic 61's trainer from t61/bin

K, L, V = X.K, X.L, X.V


def reset(target, new):
    """Both: the first weights of the runs, as Network.parameters() lists them: three weights, three biases"""
    out = [p.clone() for p in target]
    for k in (2, 5):                                                        # runs x inputs of the layer (or 1) x outputs; the last output is the value
        out[k][..., :-1] = new[k][..., :-1]
    return out


def load(seed):
    path = str(C.json_of(seed, home=F.T61))
    game, weights = L.Game(path), torch.load(F.TARGETS / f"{seed}.pt")["target"]
    return path, game, weights, K.policy_of(game, weights)


def stored(seed, arm):
    index = json.loads((F.PARTS / f"{seed}-{arm}.json").read_text())["index"]
    x = torch.frombuffer(bytearray((F.PARTS / f"{seed}-{arm}.f64").read_bytes()), dtype=torch.float64).view(len(index), C.INFOSETS, -1)
    return {(s, t): p for (_, s, t), p in zip(index, x)}


def run(seed, arm, passes, start, game, still, path):
    if (PARTS / f"{seed}-{arm}.json").exists():
        return
    begun, keep = time.process_time(), [t for t in KEEP if t <= passes]
    kept = {0: K.policy_of(game, start)}
    kept |= K.attack(game, F.SEEDS, start, still, 0.0, passes, F.settings, keep, F.GAMES, between=X.breathe)[0]
    assert list(kept) == keep
    if arm == "fresh30":
        old = stored(seed, "fresh")
        if not all(torch.equal(kept[t][r], old[s, t]) for t in (10, 25) for r, s in enumerate(F.SEEDS)):
            raise SystemExit(f"STOP: new weights on {seed} aren't F3's")
    PARTS.mkdir(parents=True, exist_ok=True)
    V.write(str(PARTS / f"{seed}-{arm}.f64"), torch.stack([p[r] for p in kept.values() for r in range(len(F.SEEDS))]))
    tmp = PARTS / f"{seed}-{arm}.tmp"
    tmp.write_text(json.dumps(dict(game=X.E.H.name_of(path), arm=arm, settings=F.settings(0.0), infosets=game.NI, actions=game.A, index=[["foe", s, t] for t in kept for s in F.SEEDS], cpu=time.process_time() - begun)))
    os.replace(tmp, PARTS / f"{seed}-{arm}.json")
    METER.write()
    print(f"  {time.strftime('%H:%M:%S')} {seed} {arm}: {time.process_time() - begun:.0f} core-seconds" + (", passes 10 and 25 are F3's bit for bit" if arm == "fresh30" else ""), flush=True)


def test():
    ok = []

    def say(name, good):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}", flush=True)
    seed = C.draws()[0]
    path, game, weights, still = load(seed)
    new = K.new_weights(game, F.SEEDS)
    x = reset(weights, new)
    say("the layers below are the target's", all(torch.equal(x[k], weights[k]) for k in (0, 1, 3, 4)))
    say("the last layer's move outputs are those of the new weights, 65 numbers a move", all(torch.equal(x[k][..., :-1], new[k][..., :-1]) and not torch.equal(x[k][..., :-1], weights[k][..., :-1]) for k in (2, 5)) and x[2].shape[1:] == (64, game.A + 1) and x[5].shape[1:] == (1, game.A + 1))
    say("the value's output is the target's", all(torch.equal(x[k][..., -1], weights[k][..., -1]) for k in (2, 5)))

    def values(w):
        net = L.Network(game, [1] * len(F.SEEDS))
        with torch.no_grad():
            for p, y in zip(net.parameters(), w, strict=True):
                p.copy_(y)
            return net()[1]
    say("so are the values that it gives", (values(x) - values(weights)).abs().max() < 1e-6 and (values(x) - values(new)).abs().max() > 1e-3)
    say("the target itself isn't changed", torch.equal(K.policy_of(game, weights), still) and not torch.equal(K.policy_of(game, x), still))
    back = reset(x, weights)
    say("the target's own layer put back: the target's weights bit for bit", all(torch.equal(a, b) for a, b in zip(back, weights, strict=True)))
    kept, _ = K.attack(game, F.SEEDS, back, still, 0.0, 200, F.settings, F.KEPT, F.GAMES, between=X.breathe)
    old = stored(seed, "copy")
    say(f"and as an attacker F3's stored copy on {seed} bit for bit after passes {F.KEPT}", all(torch.equal(kept[t][r], old[s, t]) for t in F.KEPT for r, s in enumerate(F.SEEDS)))
    say("its policy is the target's, as F3 stored it", torch.equal(still, torch.stack([V.policies(str(F.TARGETS / f"{seed}"))["net", s, 1000] for s in F.SEEDS])))
    print(f"{sum(ok)} of {len(ok)}")
    C.HOME.joinpath("learn-tested.json").write_text(json.dumps(dict(go=all(ok))))
    return all(ok)


def all_():
    for name in ("learn-tested.json", "read-tested.json"):
        assert json.loads((C.HOME / name).read_text())["go"], f"{name}: the tests come first"
    for seed in C.draws():
        if C.spent() + 45 > C.MOST:
            raise SystemExit(f"STOP: the next game would probably cross {C.MOST:.0f} core-seconds")
        path, game, weights, still = load(seed)
        new = K.new_weights(game, F.SEEDS)
        run(seed, "fresh30", 30, new, game, still, path)
        run(seed, "reset", 200, reset(weights, new), game, still, path)
    print(f"{len(list(PARTS.glob('*.json')))} of 20 parts are there")


if __name__ == "__main__":
    good = dict(test=test, all=all_)[sys.argv[1]]()
    if X.E.TURN:
        X.E.TURN.__exit__(None, None, None)
    METER.write()
    print(f"{METER.seconds():.0f} core-seconds now, {C.spent():.0f} of {C.MOST:.0f} in all")
    sys.exit(good is False)
