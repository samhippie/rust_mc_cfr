"""Follow-up F14 of batch 11: tests of the trainer with the turned pull and the brake (C:/Users/Sam/.venvs/t29-torch). Started by b11_f14_runs.py tests, one section at a time. Prints no error of a player

    python b11_f14_tests.py settings       every arm's settings against the plan's, one by one
    python b11_f14_tests.py cards ARM      F or K without `touch` on a used card game of topic 79 with its settings, seed 1 to pass 100, against t79/parts (F) and t79/split (K): policies and weights bit for bit
    python b11_f14_tests.py touch ARM      only what was drawn against the old way, both in double precision, on the thin game 1-2 after 6 passes with a copy every 5 (as t64_tests.py)
    python b11_f14_tests.py loss ARM       one minibatch of the thin game: the trainer's loss against the same written out decision by decision, in plain Python from the game file and the weights; and the slope of both along a random direction

The first test of the plan, a stored thin run given again to the last bit, is in b11_f14_runs.py, because it goes the way of the runs that count.
"""

import json
import math
import random
import struct
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/b11-f14/bin"
sys.path.insert(0, BIN)
import b11_f14_core as K                                                    # the pinned copies, from here on
import b11_f14_learn as R

T, N, L, V, torch = R.T, R.N, R.T.L, R.V, R.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (K, R, T, N, L, V, K.C))
FAILED = []
CARDS = "signal_seed_61431_ranks_5_cap_3_suits_1_rounds_2_independent_0"


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


class Stop(Exception):
    pass


def settings():
    for arm in K.PULL:
        o = N.options(K.text(arm))[1]
        pull = 0.1 if arm in ("S", "RS", "KS") else 0.045
        want = dict(kind="net", rate=0.001 if arm in ("P", "S", "F") else 0.003, end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=2_000, scale="each", norm=1.0, clip=0.0 if arm in ("K", "KS") else 0.2, ref="own",
                    decay=0.99, window=50, double=0, alpha=pull, every=100, share=0.05, alpha_end=pull, share_end=0.05, fall=0, avg=0.99, avg_from=200, last_copy=0, width=64, odd=0.0, touch=1,
                    turned=0.045 if arm == "F" else 0.0, brake=4.0 if arm in ("K", "KS") else 0.0)
        say(f"settings {arm}", o == want, f"rate {o['rate']}, pull {o['alpha']}, clip {o['clip']}, turned {o['turned']}, brake {o['brake']}")
    for arm in ("P", "S"):
        for bet in K.OLD:
            stored = json.loads((K.OLDER / "parts" / f"{K.older(bet, arm)}.json").read_text())
            o = N.options(K.text(arm))[1]
            say(f"{arm} as stored, {bet}", stored["settings"] == {k: v for k, v in o.items() if k not in ("turned", "brake")} and stored["variant"] == K.text(arm) and stored["game"] == f"thin_{bet.replace('-', '_')}", "all settings of the stored part are ours")
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "lambda 0.95, value weight 0.5, 16 minibatches")


def cards(arm):
    """The trainer has no `stop`, so the run of 1,000 passes is left by force after pass 100: the rate falls as in the stored run"""
    folder, stem = (("parts", "F-0.045") if arm == "F" else ("split", "K"))
    stem = f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t79/{folder}/{CARDS}-{stem}"
    game = L.Game(f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t79/games/{CARDS}.json")
    text = "x=alpha:0.045,share:0.05,games:49880,avg:0.99,avg_from:200" + K.MORE[arm]
    o, seen = N.options(text)[1], {}
    even = game.legal.double() / game.legal.sum(1, keepdim=True)

    class Mine(L.Network):
        def __init__(self, *a):
            super().__init__(*a)
            seen["model"] = self

    class Keep(dict):
        def __setitem__(self, t, x):
            super().__setitem__(t, x)
            raise Stop
    keep, usual = Keep(), L.Network
    L.Network = Mine
    try:
        N.learn(game, [1], 1000, o, {t: even for t in V.MARKS}, torch.zeros(game.NI, dtype=torch.bool), keep=keep, keep_at=[100])
    except Stop:
        pass
    finally:
        L.Network = usual
    m = json.load(open(stem + ".json"))
    assert m["index"][0] == ["net", 1, 100] and m["infosets"] == game.NI and m["settings"]["games"] == 49880 and m["settings"]["share"] == 0.05 and m["settings"]["alpha"] == 0.045
    with open(stem + ".f64", "rb") as f:
        old = torch.frombuffer(bytearray(f.read(8 * game.NI * game.A)), dtype=torch.float64).view(game.NI, game.A)
    new, mine = keep[100][0], [p.detach()[0] for p in seen["model"].parameters()]
    theirs = [p[0] for p in torch.load(stem + ".pt")["at"][100]["weights"]]
    flat = lambda w: torch.cat([x.flatten().double() for x in w])           # noqa: E731
    first = flat([p.detach()[0] for p in usual(game, [1]).parameters()])
    a, b = flat(mine), flat(theirs)
    policy, weights = torch.equal(new, old), len(mine) == len(theirs) and all(torch.equal(x, y) for x, y in zip(mine, theirs))
    text = f"seed 1 at pass 100 of 1,000, against {stem.split('rust_mc_cfr-lab/')[1]}: policy {'bit for bit' if policy else 'NOT the same'}, weights {'bit for bit' if weights else 'NOT the same'}"
    if not (policy and weights):
        text += f"; largest gap of a probability {(new - old).abs().max().item():.1e}, weights differ by {((a - b).norm() / (a - first).norm()).item():.1e} of their change since the start"
    say(f"{arm} on cards", policy and weights, text)


def touch(arm):
    policies, mixed = V.read_exact(str(K.exact(K.LOOK)), T.H.name_of(str(K.game(K.LOOK))))
    end, seen, passes = {}, {}, 6
    for how in (0, 1):
        o = N.options(K.text(arm, False) + f",double:1,every:5,touch:{how}")[1]
        end[how], seen[how] = {}, {}
        N.learn(L.Game(str(K.game(K.LOOK))), [1, 2], passes, o, policies, mixed, end=end[how], keep_at=[passes], kept_seen=seen[how])
    first = [p.detach() for p in L.Network(L.Game(str(K.game(K.LOOK))), [1, 2]).double().parameters()]
    flat = lambda w: torch.cat([x.flatten() for x in w])                    # noqa: E731
    a, b, s = flat(end[0]["weights"]), flat(end[1]["weights"]), flat(first)
    off, worst = ((a - b).norm() / (a - s).norm()).item(), ((a - b).abs().max() / (a - s).abs().max()).item()
    counts = torch.equal(seen[0][passes], seen[1][passes])
    say(f"{arm}, only what was drawn", a.dtype == torch.float64 and off < 1e-9 and worst < 1e-9 and counts,
        f"after {passes} passes the weights differ by {off:.1e} of their change (largest single one {worst:.1e} of the largest change); visits by place {'the same' if counts else 'NOT the same'}")


# ---------------------------------------------------------------- one minibatch, decision by decision


PASS, ROUND, NUMBER = 4, 1, 6                                               # pass 4, second round, seventh minibatch; with a copy every 2 passes the reference, the play at the pass's start and the play now are three different ones


def caught(arm):
    """Trains until that minibatch and hands out what the plain version needs: weights at three moments, the drawn games, their order, and the trainer's loss and gradient"""
    policies, mixed = V.read_exact(str(K.exact(K.LOOK)), T.H.name_of(str(K.game(K.LOOK))))
    o = N.options(K.text(arm) + ",double:1,every:2")[1]
    x, runs = dict(starts=[], leaves=[], orders=[], calls=0), 2
    network, drawn, touched, loss_of = L.Network, N.Drawn, N.touched, N.loss_of

    class Mine(network):
        def __init__(self, *a):
            super().__init__(*a)
            x["model"] = self

    class Mark(drawn):
        def __init__(self, game, leaves):
            if len(x["leaves"]) % runs == 0:                                # the first run of a pass: nothing has been stepped in it yet
                x["starts"].append([p.detach().clone() for p in x["model"].parameters()])
            x["leaves"].append(leaves.tolist())
            super().__init__(game, leaves)

    def mark(game, played, orders, part, real):
        x["orders"].append([k.tolist() for k in orders])
        return touched(game, played, orders, part, real)

    def spy(*a):
        loss = loss_of(*a)
        x["calls"] += 1
        if x["calls"] == ((PASS - 1) * 2 + ROUND) * 16 + NUMBER + 1:
            every = list(x["model"].parameters())
            x.update(loss=loss.detach().tolist(), now=[p.detach().clone() for p in every], grads=torch.autograd.grad(loss.sum(), every), spread=a[4].tolist())
            raise Stop
        return loss
    L.Network, N.Drawn, N.touched, N.loss_of = Mine, Mark, mark, spy
    try:
        N.learn(L.Game(str(K.game(K.LOOK))), [1, 2], 20, o, policies, mixed)
    except Stop:
        pass
    finally:
        L.Network, N.Drawn, N.touched, N.loss_of = network, drawn, touched, loss_of
    assert len(x["starts"]) == PASS and len(x["orders"]) == 2 * (PASS - 1) + ROUND + 1
    return x


class Plain:
    """The network of one run in plain Python. single: inputs rounded to single precision, as the trainer reads them (t29_learn.Game) even where it computes in double; only the card's number, rank / 19, is changed by that"""

    def __init__(self, g, weights, r, single=True):
        self.g, self.w, self.single = g, [w[r].tolist() for w in weights[:3]], single
        self.b, self.kept = [b[r][0].tolist() for b in weights[3:]], {}

    def __call__(self, i):
        """(log of the chances of place i's legal moves, its value)"""
        if i not in self.kept:
            h = [struct.unpack("f", struct.pack("f", v))[0] for v in self.g["inputs"][i]] if self.single else self.g["inputs"][i]
            for k in range(3):
                some = [(v, row) for v, row in zip(h, self.w[k]) if v]
                h = [b + math.fsum(v * row[j] for v, row in some) for j, b in enumerate(self.b[k])]
                if k < 2:
                    h = [v * (1 + math.erf(v / math.sqrt(2))) / 2 for v in h]
            legal, value = self.g["legal"][i], h[-1]
            top = max(h[a] for a in legal)
            whole = top + math.log(math.fsum(math.exp(h[a] - top) for a in legal))
            self.kept[i] = {a: h[a] - whole for a in legal}, value
        return self.kept[i]


def by_hand(g, arm, leaves, order, now, start, copy):
    """The loss of one run's minibatch, a decision at a time -> loss, spread, and what the parts of it are"""
    A, pull, turned, brake, clip = g["actions"], K.PULL[arm], 0.045 if arm == "F" else 0, 4 if arm == "K" else 0, 0.2 if arm == "F" else None

    def decisions(leaf):
        for p in (0, 1):
            own, after, later = g["own"][leaf][p], 0.0, g["value"][leaf] * (1 - 2 * p)
            for s in reversed(own):                                         # generalised advantages with lambda 0.95, from the last decision backwards
                v = start(s // A)[1]
                after = later - v + 0.95 * after
                later = v
                yield s // A, s % A, after, after + v
    every = [d[2] for leaf in leaves for d in decisions(leaf)]
    mean = math.fsum(every) / len(every)
    spread = math.sqrt(math.fsum((a - mean) ** 2 for a in every) / len(every)) + 1e-8
    total, parts, far, count = [], dict(gain=0.0, pull=0.0, turned=0.0, brake=0.0), 0, 0
    for k, game in enumerate(order):
        if k * 16 // len(order) != NUMBER:
            continue
        for i, a, adv, ret in decisions(leaves[game]):
            (new, v), old, legal = now(i), start(i)[0], g["legal"][i]
            toward = {b: math.log(0.95 * math.exp(copy(i)[0][b]) + 0.05 / len(legal)) for b in legal}
            ratio = math.exp(new[a] - old[a])
            gain = ratio * adv if clip is None else min(ratio * adv, min(max(ratio, 1 - clip), 1 + clip) * adv)
            usual = math.fsum(math.exp(new[b]) * (new[b] - toward[b]) for b in legal)
            back = math.fsum(math.exp(toward[b]) * (toward[b] - new[b]) for b in legal)
            stay = math.fsum(math.exp(new[b]) * (new[b] - old[b]) for b in legal)
            total.append((pull * usual + turned * back + brake * stay - gain) / spread + 0.5 * ((v - ret) ** 2 - ret ** 2))      # the trainer leaves out the square of the return, which no weight changes
            for n, y in (("gain", gain), ("pull", pull * usual), ("turned", turned * back), ("brake", brake * stay)):
                parts[n] += y / spread
            far, count = far + (abs(ratio - 1) > 0.2), count + 1
    return math.fsum(total) / count, spread, {n: y / count for n, y in parts.items()}, far, count


def loss(arm):
    x, g = caught(arm), json.load(open(K.game(K.LOOK)))
    draw, step = random.Random(14), 1e-5
    for r in (0, 1):
        leaves, order = x["leaves"][2 * (PASS - 1) + r], x["orders"][-1][r]
        start, copy = Plain(g, x["starts"][PASS - 1], r), Plain(g, x["starts"][PASS - 2], r)      # the copy of pass 2's end is the play at the start of pass 3
        mine, spread, parts, far, count = by_hand(g, arm, leaves, order, Plain(g, x["now"], r), start, copy)
        way = [torch.tensor([[draw.gauss(0, 1) for _ in range(p.shape[2])] for _ in range(p.shape[1])], dtype=torch.float64) for p in x["now"]]

        def along(e):
            return by_hand(g, arm, leaves, order, Plain(g, [p[r:r + 1] + e * d for p, d in zip(x["now"], way)], 0), start, copy)[0]      # noqa: B023
        slope, theirs = (along(step) - along(-step)) / (2 * step), sum((q[r] * d).sum() for q, d in zip(x["grads"], way)).item()
        off, apart, tilt = abs(mine - x["loss"][r]), abs(spread / x["spread"][r] - 1), abs(slope / theirs - 1)
        extra = parts["turned" if arm == "F" else "brake"]
        full = by_hand(g, arm, leaves, order, *(Plain(g, w, r, False) for w in (x["now"], x["starts"][PASS - 1], x["starts"][PASS - 2])))[0]
        say(f"{arm}'s loss, seed {r + 1}", off < 1e-12 and apart < 1e-12 and tilt < 1e-5 and abs(extra) > 1e-7,
            f"{count} decisions one by one: loss {mine:.6f}, off by {off:.0e}; spread off by {apart:.0e}; slope along a random direction off by {tilt:.0e} of it. In it: gain {parts['gain']:.2e}, pull {parts['pull']:.2e}, "
            f"turned pull {parts['turned']:.2e}, brake {parts['brake']:.2e}; {far} ratios beyond the clip. With the file's inputs in full digits, which the trainer never sees, off by {abs(full - x['loss'][r]):.0e}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, cards=cards, touch=touch, loss=loss)[what](*rest)
    sys.exit(bool(FAILED))
