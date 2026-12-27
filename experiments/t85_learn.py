"""Topic 85: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t85/bin, by t85_runs.py. Topic 87's t87_learn.py does most of it

    python t85_learn.py exact EXACT GAME.json                                       exact play as the trainer reads it, for its readings only
    python t85_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS    one part, both seeds side by side
    python t85_learn.py again STEM GAME.json EXACT.pt NAME=SETTINGS PASS OLDER      the stored part OLDER once more, left after PASS of 1,000 passes: policies and visits bit for bit. Writes nothing
    python t85_learn.py touch GAME.json EXACT.pt PASSES NAME=SETTINGS               the first PASSES of 1,000 passes with touch:1 and touch:0, in double precision, which decides at 1e-9; single is told
    python t85_learn.py check STEM GAME.json [STEM GAME.json ...]                   all numbers finite; the stored last weights, latest and averaged, give the policies kept after the last pass

None of them prints an error of a player.
"""

import contextlib
import io
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t85_core as K                                                        # moves t87_core's HOME, so it comes first
import t87_learn as P

assert os.path.normcase(os.path.dirname(os.path.abspath(K.__file__))) == os.path.normcase(str(K.HOME / "bin")) and P.K.HOME == K.HOME == K.C.HOME
torch, T, V, N, L = P.torch, P.T, P.V, P.N, P.L


class Nudged(L.Network):
    """The same network with every start weight moved by up to 1e-7 of itself, about one rounding of single precision"""

    def __init__(self, *a):
        super().__init__(*a)
        draw = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for p in self.parameters():
                p.mul_(1 + 1e-7 * (2 * torch.rand(p.shape, generator=draw) - 1))


def touch(path, exact_path, passes, variant):
    """Double precision decides, by the coordinator's word: gap under 1e-9, and the same visits. Single is told, beside what a nudge of the start weights by one rounding does to touch:0 alone.
    The first version also asked for the same visits in single precision and failed on that (tests-first.log); t85_rounding.py showed why: in single precision a run parts from itself as fast after such a nudge, in double it doesn't"""
    policies, mixed = V.read_exact(exact_path, T.H.name_of(path))
    passes, o, usual = int(passes), N.options(variant)[1], L.Network

    def way(how, double, net=usual):
        L.Network = net
        try:
            return P.left_after(passes, lambda: N.learn(L.Game(path), [1, 2], 1000, o | dict(touch=how, double=double), policies, mixed, {}, {}, keep_at=[passes], kept_seen={}))
        finally:
            L.Network = usual
    name, gap = f"touch, {T.H.name_of(path)}, {'KS' if o['brake'] else 'S'}", lambda a, b: (a[0] - b[0]).abs().max().item()      # noqa: E731
    a, b = way(1, 1), way(0, 1)
    same = torch.equal(a[1], b[1])
    P.say(name, gap(a, b) < 1e-9 and same and not torch.equal(a[0][0], a[0][1]), f"{o['games']:,} games, after {passes} of 1,000 passes in double precision: largest gap of a probability {gap(a, b):.1e}, visits by place {'the same' if same else 'NOT the same'}")
    a, b, c = way(1, 0), way(0, 0), way(0, 0, Nudged)
    print(f"     in single precision, only told: touch:1 against touch:0 {gap(a, b):.1e}, visits {'the same' if torch.equal(a[1], b[1]) else 'not the same'}; touch:0 against itself with its start weights nudged by 1e-7: {gap(b, c):.1e}", flush=True)


def check(*pairs):
    broken, other = [], []
    for stem, path in zip(pairs[::2], pairs[1::2], strict=True):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            P.R.finite(stem)
        if not said.getvalue().startswith("not finite: 0 of 1"):
            broken.append(os.path.basename(stem))
        m, kept, w, game = json.load(open(stem + ".json")), V.policies(stem), torch.load(stem + ".pt"), L.Game(path)
        for who, key in (("net", "weights"), ("avg", "avg")):
            model = L.Network(game, [1, 2])
            with torch.no_grad():
                for p, x in zip(model.parameters(), w[key], strict=True):
                    assert p.shape == x.shape
                    p.copy_(x)
                y = torch.log_softmax(torch.where(game.legal, model()[0], L.MASKED), 2).double().exp()
            if not torch.equal(y, torch.stack([kept[who, s, m["passes"]] for s in (1, 2)])):
                other.append(f"{os.path.basename(stem)} {who}")
    n = len(pairs) // 2
    P.say("finite", not broken, f"{n - len(broken)} of {n} parts have only finite numbers in policies, weights and readings {broken or ''}")
    P.say("the last weights", not other, f"{2 * n - len(other)} of {2 * n} (latest and averaged) give the policies kept after the last pass bit for bit {other or ''}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=T.exact, train=P.R.train, again=P.again, touch=touch, check=check)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
    sys.exit(bool(P.FAILED))
