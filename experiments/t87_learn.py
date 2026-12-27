"""Topic 87: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t87/bin, by t87_runs.py

    python t87_learn.py exact EXACT GAME.json                                            t64_learn.py's: exact play as the trainer reads it
    python t87_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS         one part, both seeds side by side (b11_f14_learn.train as it is)
    python t87_learn.py again STEM GAME.json EXACT.pt NAME=SETTINGS PASS OLDER           the same way in, left by force after PASS of 1,000 passes, against the stored part OLDER at that pass: policies and visits. Writes nothing
    python t87_learn.py touch GAME.json EXACT.pt PASSES NAME=SETTINGS                    the first PASSES of 1,000 passes with touch:1 and touch:0, in single precision as the runs have it and in double
    python t87_learn.py check STEM ...                                                   numbers all finite; the stored last weights, latest and averaged, give the policies kept after the last pass

None of them prints an error of a player. The trainer is t87/bin's, topic 64's with F14's additions switched off.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t87_core as K
import t64_learn as T                                                       # takes its trainer from C.BIN, which t87_core has moved, and makes sure of it
import b11_f14_learn as R                                                   # finds that t64_learn; its core moves C.HOME and C.BIN away
K.here()

torch, V, N, L = T.torch, T.V, T.N, T.L
assert R.T is T and all(os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(str(K.HOME / "bin")) for m in (K, K.C, T, R, V, N, L, T.H))
FAILED = []


class Stop(Exception):
    pass


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def left_after(last, run):
    """run(), which trains, left by force after pass `last` -> the kept policies and visits of that pass, both runs x places (x moves)"""
    learn, got = N.learn, {}

    class Until(dict):
        def __setitem__(self, t, x):                                        # the trainer keeps a pass's policies first, then its visits
            super().__setitem__(t, x)
            if t == last:
                raise Stop

    def mine(*a, **k):
        got.update(policies=a[6], visits=Until())
        return learn(*a, **k | dict(kept_seen=got["visits"]))
    N.learn = mine
    try:
        run()
        raise SystemExit("it was to be left before its end")
    except Stop:
        pass
    finally:
        N.learn = learn
    return got["policies"][last], got["visits"][last]


def again(stem, path, exact_path, variant, last, older):
    last, m = int(last), json.load(open(older + ".json"))
    assert m["variant"] == variant and m["passes"] == 1000 and m["game"] == T.H.name_of(path)
    policies, visits = left_after(last, lambda: R.train(stem, path, exact_path, "1,2", 1000, variant))
    stored, seen = V.policies(older), T.visits(older)[0]
    for r, s in enumerate((1, 2)):
        a, b = policies[r], stored["net", s, last]
        same, counts = torch.equal(a, b), torch.equal(visits[r], seen[s, last])
        say(f"{os.path.basename(older)} again, seed {s}", same and counts, f"policy after pass {last} of 1,000 {'bit for bit' if same else f'NOT the same, largest gap {(a - b).abs().max().item():.1e}'}, {a.numel()} numbers; visits {'the same' if counts else 'NOT the same'}")
    say("two seeds are two runs", not torch.equal(policies[0], policies[1]), "their policies differ")
    assert not any(os.path.exists(stem + e) for e in (".csv", ".f64", ".json", ".pt"))


def touch(path, exact_path, passes, variant):
    """Same draws, so the visits have to be equal. The weights are compared by their change since the start, as in t64_tests.py. In double precision everything has to agree to 1e-9; in single precision the gap is only told"""
    policies, mixed = V.read_exact(exact_path, T.H.name_of(path))
    passes = int(passes)
    assert variant.endswith(",touch:1")
    for double in (1, 0):
        x = [left_after(passes, lambda: N.learn(L.Game(path), [1, 2], 1000, N.options(f"{variant[:-1]}{how},double:{double}")[1], policies, mixed, {}, {}, keep_at=[passes], kept_seen={})) for how in (1, 0)]      # noqa: B023
        game = L.Game(path)
        even = game.legal.double() / game.legal.sum(1, keepdim=True)
        off, moved, counts = (x[0][0] - x[1][0]).abs().max().item(), (x[1][0] - even).abs().max().item(), torch.equal(x[0][1], x[1][1])
        say(f"only what was drawn, {'double' if double else 'single'} precision", counts and moved > 0.01 and (off < 1e-9 if double else True),
            f"largest gap of a probability after {passes} of 1,000 passes {off:.1e}, both seeds, {x[0][0].numel()} numbers; since the start they moved by up to {moved:.2f}; visits by place {'the same' if counts else 'NOT the same'}")


def check(*stems):
    bad, gap = [], {"net": 0.0, "avg": 0.0}
    for stem in stems:
        m, kept, w = json.load(open(stem + ".json")), V.policies(stem), torch.load(stem + ".pt")
        bet = m["game"].removeprefix("thick_").replace("_", "-")
        game, seeds = L.Game(str(K.game(bet))), sorted({s for _, s, _ in m["index"]})
        for who, key in (("net", "weights"), ("avg", "avg")):
            model = L.Network(game, seeds)
            with torch.no_grad():
                for p, x in zip(model.parameters(), w[key], strict=True):
                    assert p.shape == x.shape
                    p.copy_(x)
                y = torch.log_softmax(torch.where(game.legal, model()[0], L.MASKED), 2).double().exp()
            gap[who] = max(gap[who], (y - torch.stack([kept[who, s, m["passes"]] for s in seeds])).abs().max().item())
    R.finite(*stems)
    say("the last weights", max(gap.values()) == 0, f"{len(stems)} parts: the policies made from .pt anew and those kept after the last pass differ by at most {gap['net']:.1e} (latest), {gap['avg']:.1e} (averaged)")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=T.exact, train=R.train, again=again, touch=touch, check=check)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
    sys.exit(bool(FAILED))
