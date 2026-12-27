"""Follow-up F19 of batch 12: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b12-f19/bin, by b12_f19_runs.py. t85_learn.py and t87_learn.py do most of it

    python b12_f19_learn.py exact, train, again, check ...            as t85_learn.py has them
    python b12_f19_learn.py settings                                  what the trainer understands from the four arms' words, against the list written by hand, and against topic 85's stored parts
    python b12_f19_learn.py both GAME.json EXACT.pt PASSES NAME=SETTINGS   RSB or RS on a used game, looked at in some passes (5,20,100) of 1,000: what the loss and its gradient are without the clip and without the brake

None of them prints an error of a player.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import b12_f19_core as K                                                    # moves t85_core's and t87_core's HOME, so it comes first
import t85_learn as D

P, torch, T, V, N, L = D.P, D.torch, D.T, D.V, D.N, D.L
assert os.path.normcase(os.path.dirname(os.path.abspath(K.__file__))) == os.path.normcase(str(K.HOME / "bin")) and D.K.HOME == P.K.HOME == K.HOME


def settings():
    get = lambda arm, games: N.options(K.text(arm, games))[1]               # noqa: E731
    for games in K.T.THIN.values():
        o = {a: get(a, games) for a in K.ARMS}
        P.say(f"settings, {games:,} games", all(o[a] == K.plan(a, games) for a in o), f"all {len(o['S'])} settings of {', '.join(o)} as in the hand-written list")
        apart = lambda a, b: {k: (o[a][k], o[b][k]) for k in o[a] if o[a][k] != o[b][k]}      # noqa: B023, E731
        P.say(f"what parts them, {games:,} games", apart("S", "RS") == dict(rate=(0.001, 0.003)) and apart("RS", "RSB") == dict(brake=(0.0, 4.0)) and apart("KS", "RSB") == dict(clip=(0.0, 0.2)),
              f"S, RS {apart('S', 'RS')}; RS, RSB {apart('RS', 'RSB')}; KS, RSB {apart('KS', 'RSB')}")
    stored = [(p, json.load(open(p))) for p in sorted((K.T85 / "parts").glob("*-thin-*.json"))]
    same = [m["settings"] == get(p.stem.rsplit("-", 1)[1], m["settings"]["games"]) and m["variant"] == K.text(p.stem.rsplit("-", 1)[1], m["settings"]["games"]) and m["settings"]["games"] == K.T.THIN[K.T.family_of(m["game"])] for p, m in stored]
    P.say("topic 85's thin parts", len(same) == 16 and all(same), f"{sum(same)} of {len(same)} stored thin-S and thin-KS have our S's and KS's words and settings, letter by letter")


def both(path, exact_path, passes, variant):
    """The loss and its gradient as training has them, without the clip and without the brake, in every minibatch of the second round of some passes. A clip that has nothing to cut changes the loss by exactly 0. For RS, beside RSB, only the clip.
    The first version looked at pass 100 alone and asked that the clip change the loss in at least half of its minibatches. It didn't (tests-first.log): the brake leaves it little to cut. Now both have to change it at all, in both runs"""
    policies, mixed = V.read_exact(exact_path, T.H.name_of(path))
    passes, o, usual, network = [int(t) for t in passes.split(",")], N.options(variant)[1], N.loss_of, L.Network
    assert o["clip"] == 0.2 and o["brake"] in (0.0, 4.0) and o["rate"] == 0.003 and o["touch"] == 1 and max(passes) in K.T.C.KEPT
    seen, rows, calls = {}, [], [0]

    class Mine(network):
        def __init__(self, *a):
            super().__init__(*a)
            seen["model"] = self

    def spy(game, model, old, toward, spread, alpha, batch, turned, brake):
        n, calls[0] = calls[0], calls[0] + 1
        t, step = n // 32 + 1, n % 32
        if t in passes and (step >= 16 or step == 0):
            assert L.CLIP == 0.2 and turned is None and (brake is None if not o["brake"] else brake.tolist() == [4.0, 4.0])      # what training itself uses here
            every = list(seen["model"].parameters())

            def look(clip, held):
                kept, L.CLIP = L.CLIP, clip
                try:
                    x = usual(game, model, old, toward, spread, alpha, batch, turned, held)
                finally:
                    L.CLIP = kept
                return x.detach().double(), torch.cat([y.flatten(1) for y in torch.autograd.grad(x.sum(), every)], 1).double()
            (x, g), (x1, g1), (x2, g2) = look(0.2, brake), look(1e9, brake), look(0.2, None)
            for r in (0, 1):
                rows.append((t, step, r, abs(x[r].item()), (x1 - x)[r].abs().item(), (x2 - x)[r].abs().item(), ((g1 - g)[r].norm() / g[r].norm()).item(), ((g2 - g)[r].norm() / g[r].norm()).item()))
        return usual(game, model, old, toward, spread, alpha, batch, turned, brake)
    L.Network, N.loss_of = Mine, spy
    try:
        P.left_after(max(passes), lambda: N.learn(L.Game(path), [1, 2], 1000, o, policies, mixed, {}, {}, keep_at=[max(passes)], kept_seen={}))
    finally:
        L.Network, N.loss_of = network, usual
    assert len(rows) == len(passes) * 17 * 2
    first, late = [x for x in rows if x[1] == 0], [x for x in rows if x[1] >= 16]
    mean = lambda k, z: sum(x[k] for x in z) / len(z)                       # noqa: E731
    ok = all(x[4] == x[5] == 0 for x in first) and all(any(x[4] > 0 for x in late if x[2] == r) for r in (0, 1)) and (all(x[5] > 0 for x in late) if o["brake"] else True)
    P.say(f"{'clip and brake in RSB' if o['brake'] else 'the clip in RS'}, {T.H.name_of(path)}", ok, "second round of a pass, 16 minibatches of both seeds; in a pass's first minibatch, before any step, nothing changes, as it should")
    for t in passes:
        z = [x for x in late if x[0] == t]
        print(f"     pass {t}: loss {mean(3, z):.2g} in size. Without the clip it changes in {sum(x[4] > 0 for x in z)} of {len(z)}, by {mean(4, z):.2g} on average, the gradient by {mean(6, z):.0%} of its length"
              + (f"; without the brake in {sum(x[5] > 0 for x in z)}, by {mean(5, z):.2g}, the gradient by {mean(7, z):.0%}" if o["brake"] else ""), flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=T.exact, train=P.R.train, again=P.again, settings=settings, both=both, check=D.check)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
    sys.exit(bool(P.FAILED))
