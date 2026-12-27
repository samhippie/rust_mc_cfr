"""Topic 93: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t93/bin, by t93_runs.py. t85_learn.py and t87_learn.py do most of it

    python t93_learn.py exact EXACT GAME.json                                       exact play as the trainer reads it, for its readings only
    python t93_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS    one part as F19's, and in its .pt also `at`: {300: ..., 1000: ...} with `weights`, `avg`, Adam's memories `m` and `v`, and `steps`, as topic 84's trainer keeps them
    python t93_learn.py again STEM GAME.json EXACT.pt NAME=SETTINGS PASS OLDER      a stored part once more, trained the way `train` does it and left after PASS of 1,000 passes: every kept policy and all visits until then bit for bit. Writes nothing
    python t93_learn.py settings                                                    what the trainer understands from the three arms' words, against the list written by hand, and against F19's stored signal parts
    python t93_learn.py even GAME.json ...                                          even play's error on the scale of the trainer's readings, one line a game
    python t93_learn.py check STEM GAME.json [STEM GAME.json ...]                   t85_learn.py's, and the weights after pass 300

None of them prints an error of a trained player. The trainer has no word for weights in the middle of a run. So `train` looks at its variables from outside, in the moment it hands over a kept pass's visits; nothing in it is changed.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t93_core as K                                                        # moves everybody's HOME, so it comes first
import t85_learn as D

P, torch, T, V, N, L = D.P, D.torch, D.T, D.V, D.N, D.L
assert D.K.HOME == P.K.HOME == K.HOME == K.T.C.HOME and all(os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(str(K.HOME / "bin")) for m in (K, K.F, D, P, N, L))
FORMER = {}                                                                 # what the last call of the trainer was given to fill: kept policies, latest and averaged, and visits


class Look(dict):
    """Stands for the trainer's `kept_seen`. After a pass in K.SAVED it copies the weights and what belongs to them out of the trainer's own variables"""

    def __init__(self, seen, saved):
        super().__init__()
        self.seen, self.saved = seen, saved

    def __setitem__(self, t, visits):
        super().__setitem__(t, visits)
        if t in K.SAVED:
            f = sys._getframe(1).f_locals
            assert f["t"] == t and f["kept_seen"] is self
            copy = lambda tensors: [p.detach().clone() for p in tensors]    # noqa: E731
            self.saved[t] = dict(weights=copy(f["everything"]), avg=copy(f["beside"]), m=copy(m for m, _ in f["moments"]), v=copy(v for _, v in f["moments"]), steps=f["steps"])
        self.seen[t] = visits


def watched(run, stem):
    """run(), which trains by b11_f14_learn.train, with a Look inside -> what it saved"""
    learn, write, saved, ends = N.learn, V.write, {}, []

    def mine(*a, **k):
        assert L.LAMBDA == 0.95
        FORMER.update(net=a[6], avg=a[7], seen=k["kept_seen"])
        ends.append(k["end"])
        return learn(*a, **k | dict(kept_seen=Look(k["kept_seen"], saved)))

    def both(where, x):                                                     # the visits are written after the .pt and before the .csv, which marks a finished part
        write(where, x)
        if where.endswith("-seen.i64"):
            assert sorted(saved) == [*K.SAVED]
            torch.save(dict(weights=ends[0]["weights"], avg=ends[0]["avg"], at=saved), stem + ".pt")
    N.learn, V.write = mine, both
    try:
        run()
    finally:
        N.learn, V.write = learn, write
    return saved


def train(stem, path, exact_path, seeds, passes, variant):
    watched(lambda: P.R.train(stem, path, exact_path, seeds, passes, variant), stem)


def plays(game, weights):
    """The policies of both seeds' weights"""
    model = L.Network(game, [1, 2])
    with torch.no_grad():
        for p, x in zip(model.parameters(), weights, strict=True):
            assert p.shape == x.shape
            p.copy_(x)
        return torch.log_softmax(torch.where(game.legal, model()[0], L.MASKED), 2).double().exp()


def again(stem, path, exact_path, variant, last, older):
    last, m, saved = int(last), json.load(open(older + ".json")), {}
    assert m["variant"] == variant and m["passes"] == 1000 and m["game"] == T.H.name_of(path)
    # left_after wraps the trainer that `watched` has wrapped, as train itself would find it
    saved = watched(lambda: P.left_after(last, lambda: P.R.train(stem, path, exact_path, "1,2", 1000, variant)), stem)
    stored, seen, name = V.policies(older), T.visits(older)[0], os.path.basename(older)
    keys = [k for k in stored if k[2] <= last and k[::2] != ("avg", last)]      # the trainer keeps a pass's averaged policy after its visits, so a run left there never has the last one; the saved weights give it below
    same = [torch.equal(FORMER[who][t][s - 1], stored[who, s, t]) for who, s, t in keys]
    counts = [torch.equal(FORMER["seen"][t][s - 1], seen[s, t]) for s, t in seen if t <= last]
    apart = not any(torch.equal(FORMER["net"][t][0], FORMER["net"][t][1]) for t in FORMER["net"])
    P.say(f"{name} again", all(same) and all(counts) and apart and max(t for _, _, t in keys) == last,
          f"to pass {last} of 1,000: {sum(same)} of {len(same)} kept policies (seeds 1 and 2, passes {sorted({t for _, _, t in keys})}, {'latest and averaged' if any(w == 'avg' for w, _, _ in keys) else 'latest'}) bit for bit"
          f"{f', the averaged one of pass {last} by its weights below' if last >= 200 else ''}, {stored[keys[0]].numel()} numbers each; visits {'the same' if all(counts) else 'NOT the same'}; the seeds differ")
    if last in K.SAVED:
        x, game = saved[last], L.Game(path)
        good = all(torch.equal(plays(game, x[key])[s - 1], stored[who, s, last]) for who, key in (("net", "weights"), ("avg", "avg")) for s in (1, 2))
        P.say("weights saved in the middle", good and x["steps"] == 32 * last, f"after pass {last}, {x['steps']:,} steps: latest and averaged weights give the stored part's policies of that pass bit for bit")
    assert not any(os.path.exists(stem + e) for e in (".csv", ".f64", ".json", ".pt"))


def settings():
    get = lambda arm: N.options(K.text(arm))[1]                             # noqa: E731
    o = {a: get(a) for a in K.ARMS}
    wrong = {a: {k: (o[a].get(k), K.plan(a).get(k)) for k in {*o[a], *K.plan(a)} if o[a].get(k) != K.plan(a).get(k)} for a in o}
    P.say("settings", all(o[a] == K.plan(a) for a in o), f"all {len(o['S'])} settings of {', '.join(o)} as in the hand-written list" if not any(wrong.values()) else str(wrong))
    apart = lambda a, b: {k: (o[a][k], o[b][k]) for k in o[a] if o[a][k] != o[b][k]}      # noqa: E731
    P.say("what parts them", apart("S", "RS") == dict(rate=(0.001, 0.003)) and apart("RS", "KS") == dict(clip=(0.2, 0.0), brake=(0.0, 4.0)), f"S, RS {apart('S', 'RS')}; RS, KS {apart('RS', 'KS')}")
    P.say("credit", L.LAMBDA == 0.95, f"lambda {L.LAMBDA} in the trainer")
    stored = [(p, json.load(open(p))) for a in K.ARMS for p in sorted((K.F19 / "parts").glob(f"signal*-{a}.json"))]
    same = [m["settings"] == get(p.stem.rsplit("-", 1)[1]) and m["variant"] == K.text(p.stem.rsplit("-", 1)[1]) for p, m in stored]
    P.say("F19's signal parts", len(same) == 12 and all(same), f"{sum(same)} of {len(same)} stored S, RS and KS have our words and settings, letter by letter")


def even(*paths):
    for path in paths:
        game = L.Game(path)
        print(f"even {T.H.name_of(path)} {game.nash_conv(game.legal.double() / game.legal.sum(1, keepdim=True)):.17g}")


def check(*pairs):
    D.check(*pairs)
    bad = []
    for stem, path in zip(pairs[::2], pairs[1::2], strict=True):
        w, kept, game = torch.load(stem + ".pt"), V.policies(stem), L.Game(path)
        at, ok = w["at"], sorted(w["at"]) == [*K.SAVED]
        for t in at:
            ok &= at[t]["steps"] == 32 * t and all(torch.isfinite(x).all() for k in ("weights", "avg", "m", "v") for x in at[t][k])
            ok &= all(torch.equal(plays(game, at[t][key]), torch.stack([kept[who, s, t] for s in (1, 2)])) for who, key in (("net", "weights"), ("avg", "avg")))
        ok &= all(torch.equal(a, b) for k in ("weights", "avg") for a, b in zip(w[k], at[1000][k], strict=True)) and not all(torch.equal(a, b) for a, b in zip(at[300]["weights"], at[1000]["weights"]))
        if not ok:
            bad.append(os.path.basename(stem))
    n = len(pairs) // 2
    P.say("weights after passes 300 and 1,000", not bad, f"in {n - len(bad)} of {n} parts finite, and both, latest and averaged, give the kept policies of their pass bit for bit {bad or ''}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=T.exact, train=train, again=again, settings=settings, even=even, check=check)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
    sys.exit(bool(P.FAILED))
