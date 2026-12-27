"""Topic 92: the parts of the tests that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Started by t92_tests.py, which holds the lock. Prints one JSON line; no loss and nothing about the hole

    python t92_probe.py start           `on` with 0 updates against the stored player; `held` with size 0 against `on`
    python t92_probe.py steps           t92_learn's teaching against the pinned trainer's own pieces
    python t92_probe.py draws STEM      800,000 games as a teaching draws them: how often each end -> STEM; the builds' lessons are the same games
    python t92_probe.py odd STEM        `odd`'s lessons of 800,000 games by place: weight, weight x result, squares -> STEM
    python t92_probe.py both STEM       a random value told both cards: its table and its mean -> STEM
    python t92_probe.py settings        what t92_learn makes of every value: settings, inputs, shapes
    python t92_probe.py loss            the ordinary loss from counts against a mean over single decisions
"""

import json
import sys

sys.dont_write_bytecode = True
import t92_core as K

K.M.settle()
import torch
import t92_learn as R
import t45_learn as N

L, F = R.L, torch.nn.functional
torch.set_num_threads(1)
FIRST = K.PLAYERS[0]
same = lambda a, b: all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b, strict=True))      # noqa: E731
apart = lambda a, b: max((x - y).abs().max().item() for x, y in zip(a, b, strict=True))      # noqa: E731


def start():
    out = {}
    for p in (K.PLAYERS[0], K.PLAYERS[1], K.PLAYERS[-1]):
        s = R.Player(p)
        w, m, did = R.teach(s, K.settings(p, "on", 0.003, passes=0))
        g = R.guess(s, "on", w, s.plain)[0]
        net = L.Network(type("G", (), dict(inputs=s.plain, A=K.MOVES)), [1, 2])      # the trainer's module with both seeds side by side, as it was trained
        with torch.no_grad():
            for a, b in zip(net.parameters(), s.pt["weights"], strict=True):
                a.copy_(b)
            logits, v = net()
        r = p["seed"] - 1
        play = torch.log_softmax(torch.where(s.legal, logits[r], L.MASKED), 1).double().exp()
        out[p["name"]] = dict(weights=same(w, s.weights()) and same(m, s.weights()), trainer=torch.equal(v[r].double(), g), trainer_off=(v[r].double() - g).abs().max().item(), updates=did["updates"],
                              play_off=(play / play.sum(1, keepdim=True) - s.play).abs().max().item())
    s = R.Player(FIRST)
    on, zero, held = (R.teach(s, K.settings(FIRST, b, 0.003, passes=6, avg_from=2, **more), hold=h) for b, more, h in (("on", {}, None), ("held", dict(kl=0.0), True), ("held", {}, None)))
    a = s.weights()
    moves = [on[0][2][:, :K.MOVES], on[0][5][:, :K.MOVES]]
    print(json.dumps(dict(players=out, zero=same(on[0], zero[0]) and same(on[1], zero[1]), updates=on[2]["updates"], held_differs=not same(on[0], held[0]), moves_still=same(moves, [a[2][:, :K.MOVES], a[5][:, :K.MOVES]]), on_moved=apart(on[0], a))))


def steps():
    """The trainer's pieces: L.Network, N.Drawn, L.advantages at lambda 1 (the return is then the game's result), N.touched, L.loss_of with no gain, its rate, limit and Adam written as in N.learn"""
    out, passes = {}, 4
    for p, build in ((FIRST, "apart"), (FIRST, "on"), (K.PLAYERS[1], "held"), (FIRST, "wide")):
        s, o = R.Player(p), K.settings(p, build, 0.01, passes=passes, avg_from=2)
        mine = R.teach(s, o)
        game = L.Game(K.game(p["bet"]))
        usual, L.WIDTH, lam, L.LAMBDA = L.WIDTH, o["width"], L.LAMBDA, 1.0
        net = L.Network(game, [p["start"]])
        L.WIDTH = usual
        params = list(net.parameters())
        if build in ("on", "held"):
            with torch.no_grad():
                for a, b in zip(params, s.weights()):
                    a.copy_(b[None])
        with torch.no_grad():
            still = torch.log_softmax(torch.where(game.legal, net()[0], L.MASKED), 2)
        # the still play's games: the player's own policy in the trainer's words
        ends, die = game.reach(game.plan(s.play)).cumsum(0), torch.Generator().manual_seed(o["draws"])
        part, full, adam, mean, k = torch.arange(o["games"]) * 16 // o["games"], net.x, [(torch.zeros_like(a), torch.zeros_like(a)) for a in params], None, 0
        spread, alpha = torch.tensor([0.1 / o["kl"] if o["kl"] else 1.0]), torch.tensor([0.1 if o["kl"] else 0.0])
        for t in range(1, passes + 1):
            lr = 0.01 * (1 - 0.9 * (t - 1) / (passes - 1))
            leaves = torch.searchsorted(ends, torch.rand(2000, dtype=torch.float64, generator=die) * ends[-1], right=True).clamp_max(game.L - 1)
            drawn = N.Drawn(game, leaves)
            with torch.no_grad():
                adv, ret = L.advantages(drawn, net()[1][0])
            for _ in range(2):
                for at, up, down, visits, returns in N.touched(game, [(drawn, adv, ret, None, None)], [torch.randperm(2000, generator=die)], part, torch.float32):
                    net.x = full[at]
                    loss = L.loss_of(type("G", (), dict(legal=game.legal[at])), net, still[:, at[0]], still[:, at[0]], spread, alpha, 0 * up, 0 * down, visits, returns)
                    net.x = full
                    grads = torch.autograd.grad(loss.sum(), params)
                    shrink = (1 / (sum((g ** 2).sum() for g in grads).sqrt() + 1e-6)).clamp_max(1.0)
                    k += 1
                    with torch.no_grad():
                        for a, g, (m, v) in zip(params, grads, adam):
                            g = g * shrink
                            m.mul_(0.9).add_(g, alpha=0.1); v.mul_(0.999).addcmul_(g, g, value=0.001)
                            a.sub_(lr * (m / (1 - 0.9 ** k)) / ((v / (1 - 0.999 ** k)).sqrt() + 1e-8))
            if t >= 2:
                with torch.no_grad():
                    mean = [a.clone() for a in params] if mean is None else [0.99 * m + 0.01 * a for m, a in zip(mean, params)]
        L.LAMBDA = lam
        with torch.no_grad():
            theirs = L.Network.forward(net)[1][0].double()
        v = R.guess(s, build, mine[0], s.inputs(build))[0]
        fresh = R.guess(s, build, R.begin(s.inputs(build), o, s.weights()), s.inputs(build))[0]
        out[f"{p['name']} {build}"] = dict(updates=(k, mine[2]["updates"]), weights_off=apart(mine[0], [a[0] for a in params]), average_off=apart(mine[1], [a[0] for a in mean]), guess_off=(theirs - v).abs().max().item(), guess_moved=(v - fresh).abs().max().item())
    print(json.dumps(out))


def draws(stem):
    s, o = R.Player(FIRST), K.settings(FIRST, "apart", 0.003)
    die, count = torch.Generator().manual_seed(o["draws"]), torch.zeros(s.L, dtype=torch.int64)
    for _ in range(o["passes"]):                                            # as `teach` takes them, with the shuffles in between
        count += torch.bincount(R.draw(s.ends, o["games"], die), minlength=s.L)
        for _ in range(2):
            torch.randperm(o["games"], generator=die)
    R.write(stem, dict(rows=["count"]), count)
    got = {}
    for b in K.BUILDS:
        o, seen = K.settings(FIRST, b, 0.003), []
        die = torch.Generator().manual_seed(o["draws"])
        for _ in range(3):
            game, about, aim, weight = R.lessons(s, o, die)
            seen += [game, about // K.CARDS if b == "both" else about, aim]
            for _ in range(2):
                torch.randperm(o["games"], generator=die)
        got[b] = seen
    print(json.dumps(dict(alike={b: len(x) == len(got["apart"]) and all(torch.equal(a, c) for a, c in zip(x, got["apart"])) for b, x in got.items()})))


def odd(stem):
    s, o = R.Player(FIRST), K.settings(FIRST, "odd", 0.003)
    die = torch.Generator().manual_seed(77)
    w, r, w2, wr, r2 = (torch.zeros(K.PLACES, dtype=torch.float64) for _ in range(5))
    for _ in range(400):
        _, at, aim, n = R.lessons(s, o, die)
        for x, y in ((w, n), (r, n * aim), (w2, n * n), (wr, n * n * aim), (r2, (n * aim) ** 2)):
            x.index_add_(0, at, y)
    R.write(stem, dict(rows=["weight", "sum", "weight squared", "weight squared x result", "sum squared"], games=800_000), w, r, w2, wr, r2)
    print(json.dumps(dict(mean_weight=(w.sum() / 800_000).item())))


def both(stem):
    s, o = R.Player(FIRST), K.settings(FIRST, "both", 0.003)
    x = s.inputs("both")
    v, c = R.guess(s, "both", R.begin(x, o, None), x)
    R.write(stem, dict(rows=["mean"]), v)
    R.write(stem + "-cards", dict(rows=["cards"]), c)
    i = 5003 * K.CARDS + 7                                                  # one row's picture of the foe's card
    print(json.dumps(dict(shape=list(x.shape), place=torch.equal(x[i, :K.INPUTS], s.plain[5003]), card=x[i, K.INPUTS:].tolist())))


def settings():
    out = {}
    for p in K.PLAYERS:
        for b in K.BUILDS:
            out[f"{p['name']}-{b}"] = K.settings(p, b, 0.123)
    s, shapes = R.Player(FIRST), {}
    for b in K.BUILDS:
        w = R.begin(s.inputs(b), K.settings(FIRST, b, 0.123), s.weights())
        shapes[b] = dict(shapes=[list(a.shape) for a in w], numbers=sum(a.numel() for a in w), inputs=s.inputs(b).shape[1])
    a, c = (R.begin(s.inputs(b), K.settings(FIRST, b, 0.123), s.weights()) for b in ("apart", "odd"))
    print(json.dumps(dict(values=out, shapes=shapes, apart_as_odd=same(a, c))))


def loss():
    s = R.Player(FIRST)
    n, seed = 5000, 4242
    counts = R.fresh(s, seed, n)
    v, c = R.guess(s, "both", R.begin(s.inputs("both"), K.settings(FIRST, "both", 0.003), None), s.inputs("both"))
    ends = R.draw(s.ends, n, torch.Generator().manual_seed(seed)).tolist()
    plain, told, real, many, some = 0.0, 0.0, 0.0, 0, 0
    places, final, foe = s.places.tolist(), s.final.tolist(), s.foe.tolist()
    for e in ends:
        for row in (e, e + s.L):
            for at in places[row]:
                if at < K.PLACES:
                    d = (v[at].item() - final[row]) ** 2
                    plain, told, many = plain + d, told + (c[at, foe[row]].item() - final[row]) ** 2, many + 1
                    if at < K.REAL:
                        real, some = real + d, some + 1
    off = [abs(R.ordinary(counts, v) - plain / many), abs(R.ordinary(counts, c) - told / many), abs(R.ordinary(counts, v, 0, K.REAL) - real / some)]
    print(json.dumps(dict(off=max(off), decisions=many, real=some)))


if __name__ == "__main__":
    dict(start=start, steps=steps, draws=draws, odd=odd, both=both, settings=settings, loss=loss)[sys.argv[1]](*sys.argv[2:])
