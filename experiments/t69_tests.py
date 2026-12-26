"""Topic 69: tests of the trainer, on the frozen files in HOME/bin (C:/Users/Sam/.venvs/t29-torch). Started by t69_runs.py tests

    python t69_tests.py separate | product | weight | stored

  separate   amendment 3. `own` as the parts run it really has one input a place: changing one place's first-layer weights changes this place's answers and nobody else's, bit for bit, and a place's answers pull at its own
             first-layer weights only. In arm a the same change of one input's weights reaches many places. And the trap itself: the trainer called with kind:own but without the inputs is arm a, bit for bit
  product    `own` with the first layer's weights taken directly against the product with 1,160 one-hot inputs: policies, readings and weights of a short run, bit for bit
  weight     amendment 5. `exact` weighed as 50,000 and as 49,880 games: policies after 20 passes, in single and in double precision. And no luck is left: other draws, same start, same run bit for bit; arm a's differ
  stored     arm a and the table on 68386, the first 100 of 1,000 passes, against topic 61's stored policies, bit for bit, through the files that a part writes
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t69_core as K

sys.path.insert(0, str(K.BIN))
import t69_learn as T
import torch

N, L = T.N, T.L
assert os.path.normcase(os.path.dirname(os.path.abspath(T.__file__))) == os.path.normcase(os.path.abspath(K.BIN)), T.__file__
PATH, OK = str(K.json_of(K.OLD)), []


def say(name, good, text=""):
    OK.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)


def fill(model, weights):
    with torch.no_grad():
        for p, w in zip(model.parameters(), weights, strict=True):
            p.copy_(w)
    return model


def separate():
    game, o, _, _, _, end = T.run(PATH, [1, 2], 3, K.variant("own"))
    say("own: the network that trained has 1,160 inputs, arm a's 33", end["weights"][0].shape == (2, 1160, 64) and T.run(PATH, [1, 2], 1, K.variant("a"))[5]["weights"][0].shape == (2, 33, 64))
    model = fill(T.Own(game, [1, 2]), end["weights"])
    look = lambda: [x.detach().clone() for x in model()]                    # noqa: E731
    before, good, moved = look(), [], []
    for i in (0, 7, 500, 1159):
        with torch.no_grad():
            kept = model.weights[0][0, i].clone()
            model.weights[0][0, i] += torch.randn(64, generator=torch.Generator().manual_seed(i))
        after = look()
        with torch.no_grad():
            model.weights[0][0, i] = kept
        changed = [(a != b).flatten(2).any(2) if a.dim() == 3 else a != b for a, b in zip(before, after)]
        good += [x[0].nonzero()[:, 0].tolist() == [i] and not x[1].any() for x in changed]
        moved.append((after[0][0, i] - before[0][0, i]).abs().max().item())
    say("own: another first layer for one place changes this place's move numbers and value, and no other place's", all(good), f"places 0, 7, 500, 1159; changed by {min(moved):.2g} to {max(moved):.2g}")
    logits, value = model()
    g, = torch.autograd.grad(logits[0, 500].sum() + value[0, 500], [model.weights[0]])
    say("own: a place's answers pull at its own first-layer weights only", g[0].abs().sum(1).nonzero()[:, 0].tolist() == [500] and not g[1].any())
    base = L.Game(PATH)
    net = L.Network(base, [1, 2])
    x = net()[0].detach().clone()
    with torch.no_grad():
        net.weights[0][0, 4] += 1
    n = int((net()[0][0] != x[0]).any(1).sum())
    say("arm a: another first layer for one input changes many places", n > 100, f"{n} of 1,160")
    marks = {t: base.legal.double() for t in range(1, 8)}
    runs = [N.learn(L.Game(PATH), [1, 2], 2, N.options(K.variant(a))[1], marks, torch.zeros(1160, dtype=torch.bool))[1] for a in ("own", "a")]
    say("the trap: the trainer called with kind:own and without the inputs is arm a", torch.equal(*runs))
    ours = [T.run(PATH, [1, 2], 2, K.variant(a), keep_at=[2])[3][2] for a in ("own", "a")]
    say("called as the parts call it, arm a is the same as before and own isn't arm a", torch.equal(ours[1], runs[1]) and not torch.equal(*ours), f"farthest apart after two passes {(ours[0] - ours[1]).abs().max():.3f}")


def product():
    for arm in ("own", "exact"):
        text = K.variant("own") if arm == "own" else f"x=noise:0,{K.ARMS['own']}"                       # the second one draws nothing: another way through the trainer
        both, took = [], []
        for direct in (True, False):
            begun = time.process_time()
            both.append(T.run(PATH, [1, 2], 4, text, direct=direct, keep_at=[1, 2, 3, 4]))
            took.append((time.process_time() - begun) / 4)
        (_, _, _, p, _, e), (_, _, _, q, _, f) = both
        same = [torch.equal(p[t], q[t]) for t in (1, 2, 3, 4)] + [torch.equal(a, b) for a, b in zip(e["weights"], f["weights"], strict=True)]
        say(f"{'sampled games' if arm == 'own' else 'expected batch'}: weights taken directly = product with one-hot inputs, four passes", all(same) and len(same) == 10, f"{sum(same)} of 10 the same bit for bit; {took[0]:.2f} and {took[1]:.2f} s a pass")


def weight():
    def go(games, double, arm="exact", **more):
        usual, N.BATCH = N.BATCH, games
        try:
            return T.run(PATH, [1, 2], 20, K.variant(arm) + f",double:{double}", keep_at=[1, 20], **more)[3]
        finally:
            N.BATCH = usual
    far = {}
    for double in (0, 1):
        a, b = go(50_000, double), go(49_880, double)
        far[double] = [(a[t] - b[t]).abs().max().item() for t in (1, 20)]
        moved = (a[20] - a[1]).abs().max().item()
    say("exact, 50,000 against 49,880 games as the weight, 20 passes", far[0][1] < 1e-3 and far[1][1] < 1e-10, f"chances differ by at most {far[0][0]:.0e} after 1 pass and {far[0][1]:.0e} after 20 in single precision, {far[1][0]:.0e} and {far[1][1]:.0e} in double; the policy itself moves by {moved:.2f}")
    begin = T.run(PATH, [1], 1, K.variant("a"))[5]["weights"]
    same = {}
    for arm in ("exact", "a"):
        q = go(50_000, 0, arm, start=[torch.cat([w, w]) for w in begin])[20]                                # seeds 1 and 2 from the same weights: only the draws differ
        same[arm] = torch.equal(q[0], q[1])
    say("the same start and other draws: the same run for exact, another one for arm a", same == dict(exact=True, a=False), str(same))


def stored():
    K.TESTS.mkdir(parents=True, exist_ok=True)
    for arm in ("a", "ta"):
        stem, old = str(K.TESTS / f"{K.OLD}-{arm}"), str(K.stem(K.OLD, arm, K.T61 / "parts"))
        T.train(stem, PATH, K.SEEDS, K.PASSES, K.variant(arm), 100)
        read = []
        for f in (stem, old):
            m, x = json.load(open(f + ".json")), open(f + ".f64", "rb").read()
            size = 8 * m["infosets"] * m["actions"]
            read.append({tuple(k): x[j * size:(j + 1) * size] for j, k in enumerate(m["index"])})
        good = sorted(read[0]) == [("net", 1, 100), ("net", 2, 100)] and all(len(p) == 8 * 3480 and p == read[1][k] for k, p in read[0].items())
        say(f"{arm} on {K.OLD}, 100 of 1,000 passes, against topic 61's stored policies", good, f"{len(read[0])} policies of 3,480 numbers {'the same bit for bit' if good else 'NOT the same'}")


if __name__ == "__main__":
    dict(separate=separate, product=product, weight=weight, stored=stored)[sys.argv[1]]()
    print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(OK))
