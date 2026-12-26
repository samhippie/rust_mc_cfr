"""Follow-up F6: does the trainer do what the plan says?            (C:/Users/Sam/.venvs/t29-torch; started by f6_runs.py tests)

  one scale   the first pass (32 steps) on 68386 with scale:common and scale:each: gradients and tables are written down before every step, and every step is worked out again from the gradients alone, in doubles and as plain sums
  the call    the control's settings at the plain rate, the values in a table of their own (point 11, f6_learn.py), against topic 69's stored table on 38385 after pass 100, bit for bit
  the values  how far they move in a pass at the plain rate and at 0.1, along with the moves and at their own rate. No error is looked at anywhere
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import f6_core as F
import f6_learn as M
import torch

T, K = M.T, F.K
N, L = T.N, T.L
ok = []


def say(name, good, text=""):
    ok.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)


def settings(kind, rate, values=F.VALUES):
    return f"x=kind:table,scale:{kind},rate:{rate}{values},{K.BOT}"


def first_steps(kind, rate):
    """Tables before every step of pass 1 and after the last, gradients of every step"""
    before, grads, usual, stop = [], [], torch.autograd.grad, []

    def grad(loss, params, **more):
        g = usual(loss, params, **more)
        before.append([p.detach().clone() for p in params])
        grads.append([x.clone() for x in g])
        stop[:] = params
        return g
    torch.autograd.grad = grad
    M.switch(settings(kind, rate))
    try:
        game, o, *_ = T.run(K.json_of(K.OLD), [1, 2], 1000, settings(kind, rate), 1)
    finally:
        torch.autograd.grad = usual
    return game, o, before + [[p.detach().clone() for p in stop]], grads


def by_hand(game, o, grads, common):
    """Every step from the gradients alone: sums over all steps so far, no running means"""
    d = []
    for g in grads:
        g = [x.double() for x in g]
        norm = sum((x ** 2).flatten(1).sum(1) for x in g).sqrt()
        d.append([x * (1 / (norm + 1e-6)).clamp(max=1).view(-1, *[1] * (x.dim() - 1)) for x in g])
    out = []
    for k in range(1, len(d) + 1):
        step = []
        for i in (0, 1):
            m = sum(0.1 * 0.9 ** (k - j) * d[j - 1][i] for j in range(1, k + 1)) / (1 - 0.9 ** k)
            v = sum(0.001 * 0.999 ** (k - j) * d[j - 1][i] ** 2 for j in range(1, k + 1)) / (1 - 0.999 ** k)
            if common and i == 0:
                v = torch.stack([v[r][game.legal].mean() for r in range(2)]).view(2, 1, 1)
            step.append((o["rate"] if i == 0 else 0.003333) * m / (v.sqrt() + 1e-8))       # pass 1 has the full rate; the values keep the plain table's
        out.append((step, m, v))
    return out


def scales():
    for kind, rate in (("common", "0.0333333"), ("each", "0.003333")):
        game, o, tables, grads = first_steps(kind, rate)
        assert len(grads) == 32 and [tuple(x.shape) for x in grads[0]] == [(2, game.NI, game.A), (2, game.NI)]
        right, wrong = by_hand(game, o, grads, kind == "common"), by_hand(game, o, grads, kind != "common")
        off = [max((tables[k][i] - tables[k + 1][i] - s[i]).abs().max().item() / s[i].abs().max().item() for k, (s, *_) in enumerate(x)) for x in (right, wrong) for i in (0, 1)]
        illegal = max(g[0][:, ~game.legal].abs().max().item() for g in grads)
        # what each entry's step was divided by, read off the trainer's own tables after two steps
        two = tables[1][0].double() - tables[2][0].double()
        m = (0.9 * 0.1 * right_first(grads, 0) + 0.1 * right_first(grads, 1)) / (1 - 0.9 ** 2)
        far = m.abs() > 0.05 * m.abs().amax((1, 2), keepdim=True)
        scale = [(m[r][far[r]] * o["rate"] / two[r][far[r]]) for r in (0, 1)]
        spread = [(x.max() / x.min()).item() for x in scale]
        moved = (tables[32][0] != 0).flatten(1).sum(1).tolist()
        say(f"scale:{kind}, 32 steps by hand", max(off[:2]) < 1e-4 and off[2] > 0.1 and illegal == 0, f"chances off by at most {off[0]:.0e} of the largest step and values by {off[1]:.0e}; by the other scale's arithmetic the chances would be off by {off[2]:.2g}. Illegal moves get no push")
        say(f"scale:{kind}, one scale for all", (max(spread) < 1.001) == (kind == "common"), f"largest over smallest scale of the {[len(x) for x in scale]} chances with the clearest push at step 2: {[round(x, 4) for x in spread]}, by seed {[f'{x.mean().item():.2e}' for x in scale]}; "
            f"{moved} of {int(game.legal.sum())} legal chances have moved after pass 1")


def right_first(grads, k):
    g = [x.double() for x in grads[k]]
    norm = sum((x ** 2).flatten(1).sum(1) for x in g).sqrt()
    return g[0] * (1 / (norm + 1e-6)).clamp(max=1).view(-1, 1, 1)


def stored(seed, arm, t):
    m = json.load(open(f"{K.stem(seed, arm)}.json"))
    size = 8 * m["infosets"] * m["actions"]
    x = open(f"{K.stem(seed, arm)}.f64", "rb").read()
    return b"".join(x[(j := m["index"].index(["net", s, t])) * size:(j + 1) * size] for s in (1, 2))


def call():
    import ctypes
    s, passes = K.fresh()[0], 100
    raw = lambda x: ctypes.string_at((x := x.contiguous()).data_ptr(), 8 * x.numel())      # noqa: E731
    old, price = stored(s, "ta", passes), {}
    for name, variant in (("topic 69's own settings", K.variant("ta")), ("the follow-up's control at the plain rate", settings("each", "0.003333"))):
        M.switch(variant)
        begun = time.process_time()
        keep = T.run(K.json_of(s), [1, 2], 1000, variant, passes)[3]
        price[name] = (time.process_time() - begun) / passes
        say(f"the call, {name}", list(keep) == [passes] and raw(keep[passes]) == old, f"{s}, both seeds, after pass {passes}: {'the stored table bit for bit' if raw(keep[passes]) == old else 'NOT the stored table'}")
    M.switch(settings("common", "0.0333333"))
    begun = time.process_time()
    x = T.run(K.json_of(K.OLD), [1, 2], 1000, settings("common", "0.0333333"), passes)[3][passes]
    price["common"] = (time.process_time() - begun) / passes
    say("scale:common is another table", torch.isfinite(x).all() and raw(x) != stored(K.OLD, "ta", passes) and (x.sum(2) - 1).abs().max() < 1e-6, "68386 after pass 100, chances add up to 1")
    print("     ms a pass, both seeds: " + ", ".join(f"{k} {1000 * v:.0f}" for k, v in price.items()))


def values():
    seen, usual = {}, L.advantages
    for name, rate, own in (("plain", "0.003333", F.VALUES), ("with", "0.1", ""), ("own", "0.1", F.VALUES)):
        got = []
        M.switch(settings("common", rate, own))
        L.advantages = lambda game, v, got=got: (got.append(v.clone()), usual(game, v))[1]
        try:
            T.run(K.json_of(K.OLD), [1, 2], 1000, settings("common", rate, own), 40)
        finally:
            L.advantages = usual
        v = torch.stack(got).view(-1, 2, got[0].numel())                    # pass, seed, place
        there = (v[-1] != 0).all(0)
        seen[name] = (v[21:, :, there] - v[20:-1, :, there]).abs().mean().item()
    say("the values' rate", seen["with"] > 2 * seen["plain"] and seen["own"] < 1.5 * seen["plain"], f"from pass to pass (20 to 40) a value changes by {seen['plain']:.4f} on average at the plain rate, by {seen['with']:.4f} if it goes along to 0.1, and by {seen['own']:.4f} if only the moves do (payoffs of range 2)")


if __name__ == "__main__":
    assert os.path.normcase(os.path.dirname(os.path.abspath(T.__file__))) == os.path.normcase(str(K.BIN))
    scales()
    call()
    values()
    print(f"{sum(ok)} of {len(ok)} hold")
    print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(ok))
