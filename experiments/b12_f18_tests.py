"""Follow-up F18 of batch 12: tests of the training (C:/Users/Sam/.venvs/t29-torch). Started by b12_f18_runs.py, one section at a time. Prints no error of a player

    python b12_f18_tests.py settings     all 18 parts' settings against a list written by hand here, and against F14's stored parts
    python b12_f18_tests.py repeat       S and KS with lambda 0.95 on the OLD file thin_1_4, passes 1 to 100 of 1,000, against b11-f14/parts bit for bit, both seeds
    python b12_f18_tests.py credit       L.advantages on drawn games of the new file at lambda 0 and 0.95 against a calculation game by game in plain Python; games that end in a fold, old file against new one, at both lambdas
    python b12_f18_tests.py errors       the trainer's own NashConv of stored policies in the old and the new files: only the largest difference
    python b12_f18_tests.py empty        S-l0 and KS-l0 for 10 of 1,000 passes: the empty moves' chance stays exactly 1, their logits get no gradient, and the credit the trainer uses is that of lambda 0
    python b12_f18_tests.py after ARM ...   once all parts of these arms are there: settings, sizes, finite numbers, 2,000 games a pass, last weights against last policies, empty moves
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/b12-f18/bin"
sys.path.insert(0, BIN)
import b12_f18_core as K                                                    # the pinned copies, from here on
import b12_f18_learn as R

N, L, V, torch = R.N, R.L, R.V, R.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (K, R, N, L, V))
FAILED, BET = [], "1-4"

#             game, arm, pull, rate, clip, brake, lambda, seeds. Written by hand from the plan
PLAN = """1-1 S-l0  0.1 0.001 0.2 0 0    1,2
          1-1 KS-l0 0.1 0.003 0   4 0    1,2
          1-1 S-l95 0.1 0.001 0.2 0 0.95 1
          1-2 S-l0  0.1 0.001 0.2 0 0    1,2
          1-2 KS-l0 0.1 0.003 0   4 0    1,2
          1-2 S-l95 0.1 0.001 0.2 0 0.95 1
          2-4 S-l0  0.1 0.001 0.2 0 0    1,2
          2-4 KS-l0 0.1 0.003 0   4 0    1,2
          2-4 S-l95 0.1 0.001 0.2 0 0.95 1
          1-4 S-l0  0.1 0.001 0.2 0 0    1,2
          1-4 KS-l0 0.1 0.003 0   4 0    1,2
          1-4 S-l95 0.1 0.001 0.2 0 0.95 1
          3-3 S-l0  0.1 0.001 0.2 0 0    1,2
          3-3 KS-l0 0.1 0.003 0   4 0    1,2
          3-3 S-l95 0.1 0.001 0.2 0 0.95 1
          2-2 S-l0  0.1 0.001 0.2 0 0    1,2
          2-2 KS-l0 0.1 0.003 0   4 0    1,2
          2-2 S-l95 0.1 0.001 0.2 0 0.95 1"""
FIXED = dict(kind="net", end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=2000, scale="each", norm=1.0, ref="own", decay=0.99, window=50, double=0, every=100, share=0.05, share_end=0.05, fall=0, avg=0.99,
             avg_from=200, last_copy=0, width=64, odd=0.0, touch=1, turned=0.0)
KEPT = [0, 100, 200, 300, 400, 460, 480, 500, 600, 700, 800, 900, 960, 980, 1000]


def plan():
    """(game, arm) -> (settings, lambda, seeds)"""
    out = {}
    for line in PLAN.splitlines():
        bet, arm, pull, rate, clip, brake, lam, seeds = line.split()
        out[bet, arm] = FIXED | dict(alpha=float(pull), alpha_end=float(pull), rate=float(rate), clip=float(clip), brake=float(brake)), float(lam), [int(s) for s in seeds.split(",")]
    return out


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


class Stop(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies' one: ends the training after pass `stop`"""

    def __init__(self, stop):
        super().__init__()
        self.stop = stop

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.stop:
            raise Stop


def upto(job, stop):
    """The way of the runs that count, ended after pass `stop` -> kept policies, visits"""
    keep, seen = {}, Until(stop)
    try:
        R.learn(job, keep, {}, seen, {}, {})
    except Stop:
        return keep, seen
    raise AssertionError("it didn't stop")


def meta(stem):
    return json.load(open(f"{stem}.json"))


def settings():
    want = plan()
    say("the order", list(want) == K.PARTS and len(want) == 18 and K.KEPT == KEPT, f"{len(want)} parts, game by game; policies kept at {', '.join(map(str, K.KEPT))}")
    bad = []
    for (bet, arm), (o, lam, seeds) in want.items():
        j, there = K.job(bet, arm), meta(K.stored(bet, arm.split("-")[0]))
        got = N.options(j["variant"])
        ok = (got[1], j["lambda"], j["seeds"], j["passes"], j["keep"]) == (o, lam, seeds, 1000, KEPT) and got[0] == "net" and j["game"].endswith(f"b12-f18/games/thin_{bet.replace('-', '_')}.json") and j["exact"].endswith(f"exact/thin_{bet.replace('-', '_')}.pt")
        ok = ok and there["variant"] == j["variant"] and all(there["settings"].get(k, 0) == v for k, v in o.items()) and set(there["settings"]) <= set(o) and there["passes"] == 1000 and there["game"] == f"thin_{bet.replace('-', '_')}"      # topic 64's parts are older than `turned` and `brake`
        bad += [] if ok else [K.name(bet, arm)]
    say("settings", not bad, f"{len(want) - len(bad)} of {len(want)} parts as in the list, and as in the stored part of the plain game but for lambda, seeds and pass 0" + "".join(f"; NOT {x}" for x in bad))
    a, b = K.job(BET, "S-l0"), K.job(BET, "S-l95")
    say("the control", {k for k in a if a[k] != b[k]} == {"lambda", "seeds"}, "S-l0 and S-l95 differ in lambda and seeds alone")
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "in the pinned files lambda is 0.95, value weight 0.5, 16 minibatches")


def repeat():
    for arm, lam in (("S-l0", 0.95), ("KS-l0", 0.95)):
        stem = K.stored(BET, arm.split("-")[0])
        keep, seen = upto(K.job(BET, arm, plain=True) | {"lambda": lam}, 100)
        old, m = V.policies(str(stem)), meta(stem)
        same = [torch.equal(keep[100][r], old["net", s, 100]) for r, s in enumerate((1, 2))]
        x = torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(-1, 2, K.PLACES)
        visits = torch.equal(seen[100], x[[t for w, s, t in m["index"] if w == "net" and s == 1].index(100)])
        say(f"repeat {stem.name}", all(same) and visits and L.LAMBDA == 0.95 and not torch.equal(keep[100], keep[0]), f"old file, lambda 0.95, pass 100 of 1,000: policies of seeds 1 and 2 {'bit for bit' if all(same) else 'NOT the same'}, visits {'the same' if visits else 'NOT the same'}")


def network(weights, x):
    """The network written out: two layers of GELUs, then moves and value -> log-policy's logits, values"""
    w, b = weights[:3], weights[3:]
    h = x
    for k in range(3):
        h = torch.matmul(h, w[k]) + b[k]
        h = torch.nn.functional.gelu(h) if k < 2 else h
    return h[..., :-1], h[..., -1]


def credit():
    job = K.job(BET, "S-l0")
    new, old, raw = L.Game(job["game"]), L.Game(str(K.old_game(BET))), json.load(open(job["game"]))
    last = V.policies(str(K.stored(BET, "S")))["net", 1, 1000]
    q = torch.cat([last, new.legal[K.PLACES:].double()])
    draw = torch.Generator().manual_seed(12018)
    leaves = torch.multinomial(new.reach(new.plan(q)), 2000, replacement=True, generator=draw)
    values = network([w[:1] for w in torch.load(f"{K.stored(BET, 'S')}.pt")["weights"]], new.inputs)[1][0]
    values = values + 0.3 * torch.randn(len(values), generator=draw)        # so that no two places are alike by training
    v, A = values.double().tolist(), raw["actions"]
    for lam in (0.0, 0.95):
        L.LAMBDA = lam
        drawn = N.Drawn(new, leaves)
        adv, ret = L.advantages(drawn, values)
        places, mine, aims, kinds = [], [], [], dict(before=0, next_empty=0, empty=0, fold=0)
        cases = 0.0
        for seat in (0, 1):
            for z in leaves.tolist():                                       # one game after the other
                own, result = [s // A for s in raw["own"][z][seat]], raw["value"][z] * (1 - 2 * seat)
                aim = result                                                # what a choice aims at: the result for the last one, before it (1 - lambda) x next value + lambda x next aim
                back = []
                for k in reversed(range(len(own))):
                    if k + 1 < len(own):
                        aim = (1 - lam) * v[own[k + 1]] + lam * aim
                    back.append((own[k], aim - v[own[k]], aim))
                    if own[k] >= K.PLACES:
                        kind, plain = "empty", result - v[own[k]]
                    elif k + 1 == len(own):
                        kind, plain = "fold", result - v[own[k]]
                    else:
                        kind, plain = "next_empty" if own[k + 1] >= K.PLACES else "before", v[own[k + 1]] - v[own[k]]
                    kinds[kind] += 1
                    if lam == 0 or kind in ("empty", "fold"):
                        cases = max(cases, abs(back[-1][1] - plain))
                for p, a, r in reversed(back):
                    places.append(p); mine.append(a); aims.append(r)
        off = max((torch.tensor(mine, dtype=torch.float64) - adv).abs().max().item(), (torch.tensor(aims, dtype=torch.float64) - ret).abs().max().item())
        say(f"credit, lambda {lam:g}", drawn.place.tolist() == places and off < 1e-6 and cases < 1e-12 and min(kinds.values()) > 100,
            f"2,000 drawn games, {len(mine)} places on their way: advantages and returns off by at most {off:.0e} (single precision). " + (f"{kinds['next_empty']} real choices before an empty move and {kinds['before']} before another real one get value(next own place) - value, "
            if lam == 0 else "") + f"{kinds['empty']} empty moves and {kinds['fold']} last places of games that end in a fold get result - value")
        short = N.Drawn(old, leaves)                                        # the same games in the old file, the same values at its places
        adv2, ret2 = L.advantages(short, values[:K.PLACES])
        folded = torch.tensor([any(s % A == 0 for o in raw["own"][z] for s in o) for z in leaves.tolist()])
        a, b = folded[drawn.game], folded[short.game]
        far = max((adv[a] - adv2[b]).abs().max().item(), (ret[a] - ret2[b]).abs().max().item())
        rest = (adv[~a & (drawn.place < K.PLACES)] - adv2[~b]).abs().max().item()
        say(f"folds, old file against new, lambda {lam:g}", torch.equal(drawn.place[a], short.place[b]) and torch.equal(drawn.action[a], short.action[b]) and far == 0 and rest > 0.01,
            f"{int(folded.sum())} of the 2,000 games end in a fold, {int(a.sum())} choices: advantage and return differ by at most {far:g}. (In the other {int((~folded).sum())} games they do differ, as they should.)")


def errors():
    off, count = 0.0, 0
    for bet in K.BETS:
        old, new = L.Game(str(K.old_game(bet))), L.Game(str(K.game(bet)))
        for recipe in ("S", "KS"):
            for key, q in V.policies(str(K.stored(bet, recipe))).items():
                if key[2] in ((100, 460, 1000) if bet == BET else (1000,)):
                    off, count = max(off, abs(old.nash_conv(q) - new.nash_conv(torch.cat([q, new.legal[K.PLACES:].double()])))), count + 1
    say("errors, the trainer's own", off < 1e-12 and count > 24, f"{count} stored policies of the six games: NashConv in the new file off by at most {off:.0e} of the range")


def empty():
    for arm in ("S-l0", "KS-l0"):
        usual, adv_of, tops, credit_ok, looked = N.loss_of, L.advantages, [], [], []

        def loss_of(game, model, *rest):
            one = game.legal.sum(-1) == 1                                   # runs x places of this minibatch

            def watched():
                logits, values = model()
                logits.register_hook(lambda g: tops.append((g[one].abs().max().item(), g[~one].abs().max().item(), int(one.sum()))) and None)
                return logits, values
            return usual(game, watched, *rest)

        def advantages(drawn, values):
            adv, ret = adv_of(drawn, values)
            v = torch.cat([values, torch.zeros(1)])[drawn.infosets]
            later = torch.where(torch.cat([drawn.valid[:, 1:], torch.zeros(len(v), 1, dtype=torch.bool)], 1), torch.cat([v[:, 1:], v[:, :1]], 1), drawn.final[:, None])      # the next own place's value, or the result
            credit_ok.append(torch.equal(adv, (later - v)[drawn.valid]))
            looked.append(len(adv))
            return adv, ret
        N.loss_of, L.advantages = loss_of, advantages
        try:
            keep, _ = upto(K.job(BET, arm) | dict(keep=[0, 10]), 10)
        finally:
            N.loss_of, L.advantages = usual, adv_of
        sure = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64).expand(2, K.EMPTY, 3)
        exact = all(torch.equal(keep[t][:, K.PLACES:], sure) for t in (0, 10))
        moved = (keep[10] - keep[0]).abs().max().item()
        none, some, places = max(x[0] for x in tops), min(x[1] for x in tops), sum(x[2] for x in tops)
        say(f"empty moves, {arm}", exact and none == 0 and some > 0 and moved > 0.001 and len(tops) == 320 and all(credit_ok) and len(credit_ok) == 20,
            f"10 of 1,000 passes, two seeds: chance {'exactly 1' if exact else 'NOT 1'} at all {K.EMPTY} empty moves; largest gradient of their logits {none:g} in {len(tops)} steps ({places} empty places looked at), of the real ones' never under {some:.0e}; "
            f"real play has moved. Credit of all {sum(looked)} drawn moves {'is' if all(credit_ok) else 'is NOT'} next value (or result) - value to the last digit")


def after(*arms):
    want, bad, notes, off, starts = plan(), {}, set(), 0.0, {}
    parts = [(b, a) for b, a in K.PARTS if a in arms]
    for bet, arm in parts:
        stem, (o, lam, seeds), no = str(K.HOME / "parts" / K.name(bet, arm)), want[bet, arm], []
        m, w, game = meta(stem), torch.load(f"{stem}.pt"), L.Game(str(K.game(bet)))
        index = [["net", s, t] for t in KEPT for s in seeds] + [["avg", s, t] for t in KEPT if t >= 200 for s in seeds]
        n = len(game.player)
        if not (m["settings"] == o and m["lambda"] == lam and m["passes"] == 1000 and m["index"] == index and m["game"] == f"thin_{bet.replace('-', '_')}" and "/b12-f18/games/" in m["file"] and (m["infosets"], m["actions"]) == (12_080, 3) == (n, game.A)):
            no.append("settings or index")
        if os.path.getsize(f"{stem}.f64") != 8 * len(index) * n * 3 or os.path.getsize(f"{stem}-seen.i64") != 8 * len(KEPT) * len(seeds) * n:
            no.append("size")
        plays = V.policies(stem)
        at = w["at"][1000]
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for k in ("weights", "avg", "m", "v") for x in at[k]] + list(plays.values())
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        readings = [(x, name, int(r[4])) for r in rows[1:] for x, name in zip(r[3:], rows[0][3:])]
        blank = {name for x, name, t in readings if x == "" and not (name == "average" and t < 200)}
        if not all(torch.isfinite(x).all() for x in tensors) or not all(math.isfinite(float(x)) for x, _, _ in readings if x) or blank or len(rows) != 1 + 151 * len(seeds) and len(rows) != 1 + 152 * len(seeds):
            no.append("not finite")
        if at["steps"] != 32_000 or not all(torch.equal(a, b) for k in ("weights", "avg") for a, b in zip(w[k], at[k])):
            no.append("saved weights")
        seen = torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(KEPT), len(seeds), n)
        first = game.before == game.A * game.NI
        for seat in (0, 1):
            begins = seen[:, :, first & (game.player == seat)].sum(2)
            if not torch.equal(begins, 2000 * torch.tensor(KEPT)[:, None].expand_as(begins)):
                no.append("games a pass")
        if not torch.equal(*(seen[:, :, K.PLACES:][:, :, game.player[K.PLACES:] == seat].sum(2) for seat in (0, 1))):
            no.append("showdowns")
        for who, key in (("net", "weights"), ("avg", "avg")):
            logits, _ = network(w[key], game.inputs)
            x = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2).double().exp()
            off = max(off, *((x[r] - plays[who, s, 1000]).abs().max().item() for r, s in enumerate(seeds)))
        if not all(torch.equal(p[K.PLACES:], torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64).expand(K.EMPTY, 3)) for p in plays.values()):
            no.append("empty moves")
        if max((p.sum(1) - 1).abs().max().item() for p in plays.values()) > 1e-5 or any((p[~game.legal] != 0).any() for p in plays.values()):
            no.append("policies")
        for s in seeds:
            starts.setdefault((bet, s), []).append(plays["net", s, 0])
        if no:
            bad[K.name(bet, arm)] = no
    apart = max((x - y[0]).abs().max().item() for y in starts.values() for x in y[1:])
    say("parts", not bad, f"{len(parts) - len(bad)} of {len(parts)} have the list's settings, lambda, passes, kept policies and sizes, finite numbers everywhere (policies, weights, Adam's memories, readings), 2,000 games a pass for both seats, as many empty moves "
        "for one seat as for the other, and chance exactly 1 at every empty move in every kept policy" + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("last weights", off < 1e-6, f"the stored weights, latest and averaged, give the policies of pass 1,000, off by at most {off:.0e}")
    say("the same start", apart < 1e-6, f"the arms of a game begin with the same play for each seed, off by at most {apart:.0e}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, repeat=repeat, credit=credit, errors=errors, empty=empty, after=after)[what](*rest)
    sys.exit(bool(FAILED))
