"""Topic 94: tests (C:/Users/Sam/.venvs/t29-torch). Started by t94_runs.py under its lock, one section at a time. Prints no error of a player

    python t94_tests.py settings     every arm with both pulls: what arrives in the trainer in a short run, against a list written by hand; the new trainer against F23's, line by line
    python t94_tests.py repeat       a coin of 0 and two rounds against stored runs, bit for bit: topic 95's base (pull 0.1) and topic 89's P-short and P-long (0.045) up to pass 100, F23's `ten` over its 40 passes, files and all
    python t94_tests.py rounds       six rounds against two on 2-2-3, three passes: weights after the second round, the generators, what the later rounds are given
    python t94_tests.py coin         credit and aims of drawn games against a plain Python loop, game by game, at five lambdas; what the coin changes and what it doesn't; what a training pass and V's extra rounds are given; mean and scatter of the tosses
    python t94_tests.py after STEM ...      what finished parts hold; the parts of a bet stand side by side
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t94/bin"
sys.path.insert(0, BIN)
import t94_learn as A                                                       # the pinned copies, from here on

C, B, T, R, G, N, L, V, torch = A.C, A.B, A.T, A.R, A.G, A.N, A.L, A.V, A.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (A, C, B, T, R, G, N, L, V))
FAILED, ROOT, PLACES, REAL, SEEDS = [], "F:/claude-hdd-scratch/rust_mc_cfr-lab/", 5_300, 4_820, [1, 2]
KEPT, SAVED = [0, 100, 200, 280, 290, 300, 400, 500, 600, 700, 800, 900, 960, 980, 995, 1000], [300, 995, 1000]
#          lambda of credit and aim, coin, rounds, extra steps over ten passes. Written by hand from the plan
PLAN = {"L0": (0.0, 0.6, 2, 0), "L60": (0.6, 0.6, 2, 0), "L75": (0.75, 0.6, 2, 0), "L95": (0.95, 0.6, 2, 0), "V": (0.0, 0.6, 2, 640), "R": (0.0, 0.6, 6, 0), "L0-n": (0.0, 0.0, 2, 0), "L95-n": (0.95, 0.0, 2, 0)}
FIXED = dict(kind="net", rate=0.001, end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=2000, scale="each", norm=1.0, clip=0.2, ref="own", decay=0.99, window=50, double=0, every=100, share=0.05, share_end=0.05, fall=0,
             avg=0.99, avg_from=200, last_copy=0, width=64, odd=0.0, touch=1, turned=0.0, brake=0.0)


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == 1]
    return kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])


def of_plan(arm, pull):
    lam, coin, rounds, _ = PLAN[arm]
    return FIXED | dict(alpha=pull, alpha_end=pull, coin=coin, rounds=rounds)


class Stop(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies and the saved state: ends the training there"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Stop


def upto(job, last, **more):
    keep, seen, saved = {}, Until(last), {}
    try:
        A.learn(job | dict(keep=sorted({0, last}), save=[last]) | more, keep, {}, seen, {}, saved)
    except Stop:
        return keep, seen, saved
    raise AssertionError("it didn't stop")


class Heard:
    """Listens to a training: settings, the lambda of every call for credit or aim with its games, tosses and guesses, every round's orders, the uniform numbers, the weights as each round begins, and what each step is given besides"""

    def __enter__(self):
        self.asked, self.rounds, self.uniform, self.steps, self.settings, self.models, self.rates, self.places, self.olds = [], [], [], [], [], [], [], [], []
        self.old = torch.rand, G.touched, T.once, G.learn, L.Network, G.loss_of, A.Watch.__call__
        rand, touched, once, learn, network, loss_of, call = self.old

        def rand_(*a, **k):
            x = rand(*a, **k)
            self.uniform += [x.clone()] if k.get("generator") is not None else []
            return x

        def touched_(game, played, orders, *rest):
            self.rounds.append(dict(played=played, orders=[x.clone() for x in orders], weights=[p.detach().clone() for p in self.models[-1].parameters()]))
            return listed(touched(game, played, orders, *rest))

        def listed(minibatches):
            for x in minibatches:
                self.places.append(x[0])
                yield x

        def once_(game, values):
            self.asked.append(dict(lam=L.LAMBDA, game=game, coins=game.coins, values=values.clone()))
            return once(game, values)

        def learn_(game, seeds, passes, o, *rest, **more):
            self.settings.append(dict(o))
            return learn(game, seeds, passes, o, *rest, **more)

        def loss_(game, model, old, toward, spread, alpha, batch, turned, brake):
            self.steps.append((old, spread, alpha.tolist()))
            return loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        def call_(watch, t, played, **rest):
            self.rates.append(rest["rate"])
            self.olds.append(rest["old"])
            return call(watch, t, played, **rest)
        heard = self

        class Network(network):
            def __init__(self, *a):
                super().__init__(*a)
                heard.models.append(self)
        torch.rand, G.touched, T.once, G.learn, L.Network, G.loss_of, A.Watch.__call__ = rand_, touched_, once_, learn_, Network, loss_, call_
        return self

    def __exit__(self, *_):
        torch.rand, G.touched, T.once, G.learn, L.Network, G.loss_of, A.Watch.__call__ = self.old


# ---------------------------------------------------------------- settings


def settings():
    for pull in (0.1, 0.045):
        for arm, (lam, coin, rounds, extra) in PLAN.items():
            bad = []
            for bet in ("2-2-3", "1-1-1", *C.FRESH, *C.SPARE):
                j, where = C.job(bet, arm, pull), "t89/part2" if bet in ("2-2-3", "1-1-1") else "t94"
                want = dict(arm=arm, variant=j["variant"], seeds=SEEDS, passes=1000, keep=KEPT, save=SAVED, extra={"kind": "ten", "rounds": 4} if arm == "V" else None, exact=f"{ROOT}{where}/exact/T_{bet.replace('-', '_')}.pt", game=f"{ROOT}{where}/games/T_{bet.replace('-', '_')}.json")
                bad += [bet] if j != want | {"lambda": lam, "lambda_value": lam} or C.text(C.stem(bet, arm)) != f"{ROOT}t94/{'look' if bet == '2-2-3' else 'parts'}/T-{bet.replace('-', '_')}-{arm}" else []
            last = 10 if arm == "V" else 1
            with Heard() as h:
                upto(C.job("2-2-3", arm, pull), last)
            o, more = h.settings[0], A.LAST["watch"].more
            sizes = {x.abs().max().item() for a in h.asked for x in [a["coins"]]} | {x.abs().min().item() for a in h.asked for x in [a["coins"]]}
            got = dict(lam={a["lam"] for a in h.asked}, calls=len(h.asked), rounds=len(h.rounds) // last, steps=len(h.steps) // last, pull={a for s in h.steps for a in s[2]}, extra=more.steps if more else 0, games=len(h.asked[0]["game"].final) // 2)
            near = lambda xs, y: len(xs) == 1 and abs(next(iter(xs)) - y) < 1e-7      # noqa: E731
            ok = not bad and o == of_plan(arm, pull) and got["lam"] == {lam} and got["calls"] == 4 * last and got["rounds"] == rounds and got["steps"] == 16 * rounds and near(got["pull"], pull) and got["extra"] == extra and got["games"] == 2000 and near(sizes, coin) \
                and all(abs(r - 0.001 * (1 - 0.9 * t / 999)) < 1e-15 for t, r in enumerate(h.rates)) and len(h.rates) == last and L.CLIP == 0.2
            say(f"{arm}, pull {pull:g}", ok, f"in the trainer: pull {next(iter(got['pull'])):.3f}, lambda {' '.join(f'{x:g}' for x in sorted(got['lam']))} for credit and aim, coin {max(sizes):.1f}, {got['rounds']} rounds = {got['steps']} steps a pass, {got['extra']} extra steps in {last} pass{'es' * (last > 1)}, "
                f"{got['games']} games, clip {L.CLIP}, rate {h.rates[0]:g}, share {o['share']}, a copy every {o['every']}, avg {o['avg']} from {o['avg_from']}, touch {o['touch']}, brake {o['brake']:g}" + "".join(f"; NOT {x}" for x in bad))
    old, new = (open(f"{BIN}/{x}.py", encoding="utf-8").read().splitlines() for x in ("b13_f23_trainer", "t94_trainer"))
    import difflib
    out = [x for x in difflib.ndiff(old, new) if x[0] in "+-"]
    less, more = [x[2:].strip() for x in out if x[0] == "-"], [x[2:].strip() for x in out if x[0] == "+"]
    gone = ("share=0.0, alpha_end", "drawn = Drawn(game, leaves); adv", "for _ in range(2):", 'if o["touch"]: minibatches', "saved[t] = dict(weights")
    come = ("Topic 94 (b13_f23", "rounds  ordinary", "coin    for touch", "the business", "share=0.0, alpha_end", "later, tosses =", "drawn = Drawn(game, leaves); drawn.coins", "adv, ret = L.advantages(drawn", 'for number in range(o["rounds"])', 'if o["touch"]: minibatches', "saved[t] = dict(weights", "**{k: [d.get_state()", 'if o["rounds"] < 2')
    say("trainer", len(less) == len(gone) and len(more) == len(come) and all(x.startswith(y) for x, y in zip(less, gone)) and all(x.startswith(y) for x, y in zip(more, come)), f"t94_trainer.py is F23's but for {len(less)} lines changed and {len(more) - len(less)} more, 4 of them description: the two settings, two generators, the tosses beside the games drawn, the number of rounds and whose shuffles they take, "
        "the generators' states among what is saved, a check of the settings")
    say("fixed settings", (L.VALUE, L.MINIBATCHES, G.M, B.C.HOLD, B.C.EACH, B.C.DICE, B.C.KINDS["ten"], C.SIZE, C.USED[1:]) == (0.5, 16, 16, 0.1, 125, 23_000, 10, 0.6, C.K.ORDER), "value weight 0.5, 16 minibatches; V's extra rounds: every ten passes, 125 games a minibatch, KL 0.1 over the spread, shuffles 23,000 + seed")


# ---------------------------------------------------------------- old runs


def repeat():
    for what, stem, bet, arm, pull in (("topic 95's base", f"{ROOT}t95/look/players/T-2_2_3-base", "2-2-3", "L0-n", 0.1), ("topic 89's P-short", f"{ROOT}t89/parts2/T-1_1_1-P-short", "1-1-1", "L0-n", 0.045), ("topic 89's P-long", f"{ROOT}t89/parts2/T-1_1_1-P-long", "1-1-1", "L95-n", 0.045)):
        m, old = meta(stem), V.policies(stem)
        alike = {k: v for k, v in m["settings"].items() if k != "batches"} == {k: v for k, v in of_plan(arm, pull).items() if k not in ("coin", "rounds")} and m["settings"].get("batches", 16) == 16 and (m["lambda"], m.get("lambda_value", m["lambda"])) == (PLAN[arm][0],) * 2 and m.get("schedule", m["passes"]) == 1000
        keep, seen, _ = upto(C.job(bet, arm, pull), 100)
        same = [torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate(SEEDS)]
        counts = None
        if "base" not in what:
            kept, x = visits(stem, m)
            counts = torch.equal(seen[100], x[kept.index(100)])
        say(what, alike and all(same) and counts is not False and not torch.equal(keep[0], keep[100]), f"on {bet}, pull {pull:g}, lambda {PLAN[arm][0]:g}, through all of the new code with a coin of 0: play at passes 0 and 100 of 1,000, seeds 1 and 2, {'bit for bit the stored one' if all(same) else 'NOT the stored one'}"
            + ("" if counts is None else f", visits {'the same' if counts else 'NOT the same'}") + f"; its settings {'are' if alike else 'are NOT'} this arm's")
    old, new = f"{ROOT}b13-f23/timing-40/T-2_2_3-ten", f"{ROOT}t94/tests/T-2_2_3-ten"
    a = meta(old)
    os.makedirs(os.path.dirname(new), exist_ok=True)
    A.train(new, json.dumps(B.C.job("ten") | dict(passes=40, keep=[0, 40], save=[40], arm="ten")))
    b, x, y = meta(new), torch.load(f"{old}.pt"), torch.load(f"{new}.pt")
    read = lambda f: open(f, "rb").read()                                   # noqa: E731
    seconds = lambda f: [r.rsplit(",", 1)[0] for r in open(f).read().splitlines()]      # noqa: E731  without the column with the time
    good = {".f64": read(f"{old}.f64") == read(f"{new}.f64"), "visits": read(f"{old}-seen.i64") == read(f"{new}-seen.i64"), "extra.csv": read(f"{old}-extra.csv") == read(f"{new}-extra.csv"), "readings": seconds(f"{old}.csv") == seconds(f"{new}.csv") and len(seconds(f"{old}.csv")) > 5,
            "weights and memories": alike_(x["weights"], y["weights"]) and alike_(x["at"], y["at"]) and x["avg"] is y["avg"] is None and set(x["at"]) == {40} and set(x["at"][40]) == {"weights", "avg", "m", "v", "steps", "extra"}, "pass 1's games": all(torch.equal(p, q["places"]) for p, q in zip(x["first"], y["first"])),
            "description": all(b[k] == v for k, v in a.items() if k not in ("seconds", "settings")) and b["settings"] == a["settings"] | dict(coin=0.0, rounds=2)}
    say("F23's `ten`", all(good.values()) and a["extra"]["steps"] == 2_560, "40 passes on 2-2-3 with its own settings (pull 0.1, rate 0.003, no clip, brake 4) through the new `train`: " + ", ".join(f"{k} {'the same' if v else 'NOT the same'}" for k, v in good.items()) + ", bit for bit; 1,280 ordinary and 2,560 extra steps")


def alike_(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(alike_(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(alike_(x, y) for x, y in zip(a, b)) if isinstance(a, (list, tuple)) else a == b


# ---------------------------------------------------------------- rounds


def rounds():
    heard, saved = {}, {}
    for arm in ("L0", "R"):
        with Heard() as h:
            keep, _, x = upto(C.job("2-2-3", arm, 0.1), 3, keep=[0, 1, 2, 3])      # R comes last, and its play stays in `keep`
        heard[arm], saved[arm] = h, x[3]
    two, six = heard["L0"], heard["R"]
    first = all(torch.equal(a, b) for a, b in zip(two.rounds[2]["weights"], six.rounds[2]["weights"])) and not torch.equal(two.rounds[0]["weights"][0], two.rounds[2]["weights"][0])
    say("two rounds in", len(two.rounds) == 6 and len(six.rounds) == 18 and first, f"pass 1 on 2-2-3, both seeds: with six rounds the weights after the second are {'bit for bit' if first else 'NOT'} those of the two-round run after its pass 1")
    dice = [torch.Generator().manual_seed(24_000 + s) for s in SEEDS]
    late = all(torch.equal(x, torch.randperm(2000, generator=dice[r])) for t in range(3) for n in range(2, 6) for r, x in enumerate(six.rounds[6 * t + n]["orders"]))
    early = all(torch.equal(x, y) for t in range(3) for n in (0, 1) for x, y in zip(six.rounds[6 * t + n]["orders"], two.rounds[2 * t + n]["orders"]))
    numbers = len(two.uniform) == len(six.uniform) == 6 and all(torch.equal(x, y) for x, y in zip(two.uniform, six.uniform))
    ends = [all(torch.equal(x, y) for x, y in zip(saved["L0"][k], saved["R"][k])) for k in A.GENERATORS]
    say("the generators", late and early and numbers and ends == [True, False, True], "three passes: the uniform numbers that draw the games and the shuffles of rounds 1 and 2 are the same with six rounds as with two, and so are the states of that generator and of the coin's after pass 3; rounds 3 to 6 take theirs from 24,000 + seed, one after the other")
    games = all(torch.equal(a[0].place, b[0].place) and torch.equal(a[0].coins, b[0].coins) for a, b in zip(two.rounds[0]["played"], six.rounds[0]["played"])), all(torch.equal(a[0].place, b[0].place) for a, b in zip(two.rounds[2]["played"], six.rounds[6]["played"]))
    own = all(six.rounds[6 * t + n]["played"] is six.rounds[6 * t]["played"] for t in range(3) for n in range(6)) and all(torch.equal(six.steps[n][0], six.olds[n // 96][torch.arange(2)[:, None], six.places[n]]) and six.steps[n][1] is six.steps[n - n % 96][1] for n in range(288)) and torch.equal(six.olds[0].double().exp(), keep[0]) and torch.equal(six.olds[2].double().exp(), keep[2])
    rate = [abs(r - 0.001 * (1 - 0.9 * t / 999)) < 1e-15 for t, r in enumerate(six.rates)]
    say("what the six are given", own and games == (True, False) and len(six.steps) == 288 and len(two.steps) == 96 and (saved["L0"]["steps"], saved["R"]["steps"]) == (96, 288) and rate == [True] * 3, "games, credit, aims, old play and spread are one and the same through all 96 steps of a pass; 288 steps in three passes against 96, on one "
        "memory; the rate falls by passes; pass 1 has the same games and tosses in both, pass 2 no longer the same games")


# ---------------------------------------------------------------- the coin


def slowly(ways, finals, coins, values, lam):
    """Game after game, seat after seat: ways[row] a seat's own places in order. The payments on the way (a toss at each empty place, the result after the last one) less the guess at the place, plus the next guess, are that step's surprise; the credit is the sum of all surprises from there on, each step further times lambda"""
    places, credit, aims, games = [], [], [], len(coins)
    for row, way in enumerate(ways):
        side, number, pay = 1 if row < games else -1, 0, []
        for p in way:
            pay.append(side * coins[row % games][number] if p >= REAL else 0.0)
            number += p >= REAL
        pay[-1] += finals[row]
        surprise = [pay[k] + (values[way[k + 1]] if k + 1 < len(way) else 0.0) - values[way[k]] for k in range(len(way))]
        for k, p in enumerate(way):
            a = math.fsum(lam ** (n - k) * surprise[n] for n in range(k, len(way)))
            places.append(p); credit.append(a); aims.append(a + values[p])
    return places, torch.tensor(credit, dtype=torch.float64), torch.tensor(aims, dtype=torch.float64)


def ways_of(drawn):
    return [[p for p in w if p >= 0] for w in torch.where(drawn.valid, drawn.infosets, -1).tolist()]


def coin():
    job = C.job("2-2-3", "L0", 0.1)
    game, raw = L.Game(job["game"]), json.load(open(job["game"]))
    draw = torch.Generator().manual_seed(9494)
    values = 0.4 * torch.randn(PLACES, generator=draw)
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    leaves = torch.multinomial(game.reach(game.plan(even)), 400, replacement=True, generator=draw)
    drawn, bare = G.Drawn(game, leaves), G.Drawn(game, leaves)
    drawn.coins, bare.coins = 0.6 * (2.0 * torch.randint(0, 2, (400, 2), generator=draw) - 1), torch.zeros(400, 2)
    A_ = raw["actions"]
    ways = [[s // A_ for s in raw["own"][z][seat]] for seat in (0, 1) for z in leaves.tolist()]      # straight from the game file
    finals = [raw["value"][z] * (1 - 2 * seat) for seat in (0, 1) for z in leaves.tolist()]
    tosses, v, off, none = drawn.coins.double().tolist(), values.double().tolist(), {}, {}
    row = torch.arange(800)[:, None].expand_as(drawn.valid)[drawn.valid]
    empty = drawn.place >= REAL
    per_hand = torch.zeros(800, dtype=torch.int64).index_add_(0, row, empty.long())
    left = torch.stack([(empty & (row == r)).flip(0).cumsum(0).flip(0) * (row == r) for r in range(800)]).sum(0)      # empty places from here on, this one included
    credits, aims = {}, {}
    for lam in (0.0, 0.6, 0.75, 0.95, 1.0):
        (a, x), (b, y) = T.twice(lam, lam)(drawn, values), T.twice(lam, lam)(bare, values)
        places, slow_a, slow_x = slowly(ways, finals, tosses, v, lam)
        _, slow_b, slow_y = slowly(ways, finals, [[0.0, 0.0]] * 400, v, lam)
        assert drawn.place.tolist() == places
        off[lam], none[lam] = max((a - slow_a).abs().max().item(), (x - slow_x).abs().max().item()), max((b - slow_b).abs().max().item(), (y - slow_y).abs().max().item())
        credits[lam], aims[lam] = (a, b), (x, y)
    kinds = [int((per_hand[:400] == n).sum()) for n in (0, 1, 2)]
    say("game by game", max(*off.values(), *none.values()) < 1e-6 and min(kinds) > 20 and torch.equal(per_hand[:400], per_hand[400:]), f"400 drawn games of 2-2-3 ({kinds[0]}, {kinds[1]} and {kinds[2]} with 0, 1 and 2 tosses, the same number for both seats), {len(drawn.place):,} places, single precision: credit and aim off a plain Python loop by at most "
        + ", ".join(f"{x:.0e} at lambda {k:g}" for k, x in off.items()) + f"; with a coin of 0 by at most {max(none.values()):.0e}")
    a, b = credits[0.0]
    x, y = aims[0.0]
    still = torch.equal(a[~empty], b[~empty]) and torch.equal(x[~empty], y[~empty])
    moved = (x - y)[empty]
    moves = {lam: ((p - q).abs() > 1e-3)[~empty & (left > 0)].float().mean().item() for lam, (p, q) in credits.items()}
    behind = {lam: (p - q)[~empty & (left == 0)].abs().max().item() for lam, (p, q) in credits.items()}
    say("lambda 0", still and (moved.abs() - 0.6).abs().max() < 1e-6 and moves[0.0] == 0 and min(z for lam, z in moves.items() if lam) > 0.4 and max(behind.values()) == 0, f"the coin changes no credit and no aim of any of the {int((~empty).sum()):,} choices, bit for bit, and each of the {int(empty.sum())} empty places' aims by 0.6. At the other lambdas "
        "it reaches the choices before it (" + ", ".join(f"{100 * z:.0f}% of them at {lam:g}" for lam, z in moves.items() if lam) + "; the rest are places before two tosses that cancel or nearly do) and at no lambda one after the last toss")
    here, there = (moved[(row[empty] >= 400) == side] for side in (False, True))
    say("the two seats", len(here) == len(there) and (here + there).abs().max() < 1e-6 and here.abs().min() > 0.59, f"what seat 0 is paid at its j-th empty place seat 1 pays at its j-th, in all {len(here)} pairs, off by at most {(here + there).abs().max():.0e}")
    ends = torch.tensor(finals, dtype=torch.float64)[row] + torch.tensor([(1 - 2 * (r >= 400)) * sum(tosses[r % 400][int(per_hand[r]) - n:int(per_hand[r])]) for r, n in zip(row.tolist(), left.tolist())], dtype=torch.float64)
    say("lambda 1", (aims[1.0][0] - ends).abs().max() < 1e-6, f"every aim is the hand's payoff plus the tosses still to come, off by at most {(aims[1.0][0] - ends).abs().max():.0e}")
    # in training
    with Heard() as h:
        upto(C.job("2-2-3", "L60", 0.1), 3)
    worst, one = 0.0, True
    for t in (1, 2):                                                        # passes 2 and 3, when the network has moved
        for r in range(2):
            d, adv, ret, spread, _ = h.rounds[2 * t]["played"][r]
            calls = h.asked[4 * t + 2 * r:4 * t + 2 * r + 2]
            one = one and all(c["game"] is d and c["coins"] is d.coins and torch.equal(c["values"], calls[0]["values"]) for c in calls) and d.coins.abs().min() > 0.59
            places, p, q = slowly(ways_of(d), d.final.double().tolist(), d.coins.double().tolist(), calls[0]["values"].double().tolist(), 0.6)
            worst = max(worst, (adv - p).abs().max().item(), (ret - q).abs().max().item(), abs(((p - p.mean()) ** 2).mean().sqrt().item() - spread.item()))
            one = one and places == d.place.tolist()
    say("in training", one and worst < 1e-5, f"L60's passes 2 and 3, both seeds: the moves' credit and the value's aim see the same games, guesses and tosses, and what the steps are given (credit, aim, spread over all own places) is off the plain loop's by at most {worst:.0e}")
    dice, equal, many = [torch.Generator().manual_seed(94_000 + s) for s in SEEDS], [], []
    given, over = [], B.More.rounds_over
    B.More.rounds_over = lambda self, t, *rest: (given.append((t, self.past)), over(self, t, *rest))[1]
    try:
        with Heard() as h:
            upto(C.job("2-2-3", "V", 0.1), 20)
    finally:
        B.More.rounds_over = over
    for t in range(20):
        for r in range(2):
            c = h.asked[4 * t + 2 * r]["coins"]
            equal.append(torch.equal(c, (2 * torch.randint(0, 2, (2000, 2), generator=dice[r]) - 1) * 0.6))
            many.append(c.double())
    lessons, far = 0, 0.0
    for t, past in given[1:]:                                               # passes 11 to 20
        for j, one_pass in enumerate(past):
            for r, (place, number, aim) in enumerate(one_pass):
                call = h.asked[4 * (t - 10 + j) + 2 * r]
                p, _, q = slowly(ways_of(call["game"]), call["game"].final.double().tolist(), call["coins"].double().tolist(), call["values"].double().tolist(), 0.0)
                far, lessons = max(far, (aim - q).abs().max().item() if p == place.tolist() else 9.0), lessons + int((place >= REAL).sum())
    say("V's lessons", [t for t, _ in given] == [10, 20] and len(given[1][1]) == 10 and far < 1e-6, f"its extra rounds after pass 20 are given the aims of passes 11 to 20 with each game's own tosses and own guesses, {lessons:,} of them at empty places with the coin in them; off the plain loop by at most {far:.0e}")
    c = torch.stack(many)
    n, mean, scatter = c.numel(), c.mean().item(), c.std().item()
    both, between = (c[..., 0] * c[..., 1]).mean().item() / 0.36, (c[::2] * c[1::2]).mean().item() / 0.36
    say("the tosses", all(equal) and abs(mean) < 3 * 0.6 / n ** 0.5 and abs(scatter - 0.6) < 1e-4 and abs(both) < 3 / (n / 2) ** 0.5 and abs(between) < 3 / (n / 2) ** 0.5, f"{n:,} of 20 passes and two seeds are those of the generators 94,000 + seed, 2 a game; mean {mean:+.4f} (3 standard errors are {3 * 0.6 / n ** 0.5:.4f}), scatter {scatter:.4f}; "
        f"a game's two go together by {both:+.4f}, the two seeds' by {between:+.4f}")


# ---------------------------------------------------------------- finished parts


def network(weights, x):
    for k in range(3):
        x = torch.matmul(x, weights[k]) + weights[3 + k]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return x[..., :-1]


def numbers(x):
    """Every tensor in it"""
    return [x] if isinstance(x, torch.Tensor) else [z for y in (x.values() if isinstance(x, dict) else x) for z in numbers(y)] if isinstance(x, (dict, list, tuple)) else []


def after(*stems):
    index = [["net", s, t] for t in KEPT for s in SEEDS] + [["avg", s, t] for t in KEPT if t >= 200 for s in SEEDS]
    bad, off, total, bets, pulls, extra = {}, 0.0, 0.0, {}, set(), set()
    coins = [torch.Generator().manual_seed(94_000 + s) for s in SEEDS]
    states = {}
    for t in range(1, 1001):
        for d in coins:
            torch.randint(0, 2, (2000, 2), generator=d)
        if t in SAVED:
            states[t] = [A.hashlib.sha256(bytes(d.get_state().tolist())).hexdigest() for d in coins]
    for stem in stems:
        name, no = stem.split("/")[-1], []
        _, b, arm = name.split("-", 2)
        lam, coin_, rounds_, extra_ = PLAN[arm]
        m, w, plays, file = meta(stem), torch.load(f"{stem}.pt"), V.policies(stem), C.text(C.game(b.replace("_", "-")))
        pulls.add(m["pull"])
        if (m["settings"], m["lambda"], m["lambda_value"], m["coin"], m["arm"], m["passes"], m["index"], m["game"], m["file"], m["infosets"], m["actions"]) != (of_plan(arm, m["pull"]), lam, lam, coin_, arm, 1000, index, f"T_{b}", file, PLACES, 3) or m["pull"] not in (0.1, 0.045) \
                or m.get("extra") != ({"kind": "ten", "rounds": 4, "steps": 64_000} if arm == "V" else None):
            no.append("settings or index")
        if os.path.getsize(f"{stem}.f64") != 8 * len(index) * PLACES * 3 or os.path.getsize(f"{stem}-seen.i64") != 8 * len(KEPT) * 2 * PLACES:
            no.append("size")
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        cells = [(x, c, int(r[4])) for r in rows[1:] for x, c in zip(r[3:], rows[0][3:])]
        if not all(torch.isfinite(x).all() for x in [*numbers(w), *plays.values()]) or not all(math.isfinite(float(x)) if x else c == "average" and t < 200 for x, c, t in cells) or len(rows) != 1 + 2 * 151:
            no.append("not finite")
        if {t: (a["steps"], a["extra"]["steps"] if arm == "V" else 0) for t, a in w["at"].items()} != {t: (16 * rounds_ * t, 64 * (t - t % 10) if arm == "V" else 0) for t in SAVED} or not all(torch.equal(a, c) for k in ("weights", "avg") for a, c in zip(w[k], w["at"][1000][k])):
            no.append("steps or saved weights")
        if arm == "V":
            far = [[float(z) for z in x.split(",")] for x in open(f"{stem}-extra.csv").read().splitlines()[1:]]
            extra.add(m["extra"]["steps"])
            if [tuple(x[:3]) for x in far] != [(t, s, 64 * t) for t in range(10, 1001, 10) for s in SEEDS] or not all(math.isfinite(z) for x in far for z in x):
                no.append("extra rounds")
        kept, seen = visits(stem, m)
        here = bets.setdefault(b, dict(game=L.Game(file), start={}, first=[], states=[]))
        game = here["game"]
        first = game.before == game.A * game.NI
        if kept != KEPT or not all(torch.equal(x := seen[:, :, first & (game.player == seat)].sum(2), 2000 * torch.tensor(KEPT)[:, None].expand_as(x)) for seat in (0, 1)) or not torch.equal(*(seen[:, :, REAL:][:, :, game.player[REAL:] == seat].sum(2) for seat in (0, 1))):
            no.append("games a pass")
        for t, a in w["at"].items():
            for who, key in (("net", "weights"), ("avg", "avg")):
                x = torch.log_softmax(torch.where(game.legal, network(a[key], game.inputs), L.MASKED), 2).double().exp()
                off = max(off, *((x[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate(SEEDS)))
        total = max(total, *((p.sum(1) - 1).abs().max().item() for p in plays.values()))
        if any((p[~game.legal] != 0).any() or (p < 0).any() or not (p[REAL:, 1] == 1).all() for p in plays.values()):
            no.append("policies or empty moves")
        here["start"][arm] = [plays["net", s, 0] for s in SEEDS]
        here["first"].append([(x["places"], x["coins"].sign()) for x in w["first"]] if coin_ else [(x["places"], None) for x in w["first"]])
        here["states"].append(m["states"])
        if any(m["states"][str(t)]["tosses"] != states[t] for t in SAVED) or not all((x["coins"].abs() - coin_).abs().max() < 1e-6 for x in w["first"]):
            no.append("the coin")
        if no:
            bad[name] = no
    say("parts", not bad, f"{len(stems) - len(bad)} of {len(stems)} have the plan's settings, lambdas, coin, rounds and extra rounds, game file, kept passes and sizes, finite numbers everywhere, 2,000 games a pass for both seats, as many empty moves for one seat as for the other, 32 steps a pass (R 96"
        + (f", V {'/'.join(f'{x:,}' for x in sorted(extra))} extra ones" if extra else "") + "), and the coin's generators where 2 tosses a game and pass bring them" + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("one pull", len(pulls) == 1, f"{', '.join(f'{x:g}' for x in sorted(pulls))} in all of them")
    say("play", total < 1e-5, f"every kept policy adds up to 1 at every place, off by at most {total:.0e}")
    say("saved weights", off < 1e-6, f"those of passes 300, 995 and 1,000, latest and averaged, give the policies kept then, off by at most {off:.0e}")
    alike, draws, later = True, True, True
    for b, x in bets.items():
        starts = list(x["start"].values())
        alike = alike and all(torch.equal(p, q) for s in starts for p, q in zip(s, starts[0])) and all(torch.equal(p[0], q[0]) for f in x["first"] for p, q in zip(f, x["first"][0]))
        signs = [[p[1] for p in f] for f in x["first"] if f[0][1] is not None]
        alike = alike and all(torch.equal(p, q) for f in signs for p, q in zip(f, signs[0]))
        draws = draws and all(s[str(t)]["draws"] == x["states"][0][str(t)]["draws"] for s in x["states"] for t in SAVED)
        same = {arm: s["1000"]["later"] == s["300"]["later"] for arm, s in zip(x["start"], x["states"])}
        later = later and all(v == (arm != "R") for arm, v in same.items())
    say("side by side", alike and draws and later, f"{len(bets)} bet(s): all parts of a bet have the same start, the same games and the same tosses in pass 1, and at passes 300, 995 and 1,000 the same state of the generator that draws the games; the one for later rounds is used by R alone")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, repeat=repeat, rounds=rounds, coin=coin, after=after)[what](*rest)
    sys.exit(bool(FAILED))
