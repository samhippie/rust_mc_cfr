"""Topic 84: tests of the trainer and of the branches' settings (C:/Users/Sam/.venvs/t29-torch). Started by t84_runs.py tests, one section at a time. Prints no error of a player

    python t84_tests.py settings     every arm's and trunk's settings against the plan's table, written out here once more
    python t84_tests.py off          the new trainer against F14's pinned one (b11-f14/bin/t45_learn.py): without the additions, and with all of them on, the same numbers bit for bit; five ways to train, on 1-2
    python t84_tests.py steps        Adam's step length: recomputed in plain Python from the gradients the trainer got, with memories of its own, on a small network (8 wide) over 3 passes with a falling rate
    python t84_tests.py n0           what noise:0 does from P's trunk on 1-2: counts against products of probabilities taken end by end in plain Python, the same rows in all 32 steps, no random number drawn, pull, share and clip of P
    python t84_tests.py luck         N0's first gradient against the mean over 256 sampled passes' first gradients, from the same start
    python t84_tests.py touch        P1 from P's trunk on 1-2 for 20 passes, only what was drawn against the whole game
    python t84_tests.py start        every start of every branch: the policy at pass 0 against the trunk's at its pass 1,000, and against F14's or topic 64's stored one
    python t84_tests.py weights A B  the last weights of a repeated trunk against the stored part's

CHANGED after the first round of tests (2026-12-27, by the coordinator's decision, before any branch): `touch` is decided in double precision, and single precision is only printed. In the first round single precision had a mark of its
own, 1e-2 after 20 passes, and failed it with 0.78 (t84/tests/failed.json), while double precision agreed to 2e-13. The reason: a rounding error of 5e-7 after pass 1 changes a few of the 2,000 draws in the next passes, and that snowballs.
Two runs that both have touch:1 part just as far (0.78 and 0.90) if the start's weights differ by 1e-7 of themselves. So it is draws tipping over, not the two ways of counting. The mark for double precision, 1e-9, is as it was.

The repeated trunks are compared in t84_runs.py, because they go the way of the runs that count.
"""

import importlib.util
import json
import math
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t84/bin"
sys.path.insert(0, BIN)
import t84_core as K                                                        # the pinned copies, from here on
import t84_learn as R

N, L, V, torch = R.N, R.L, R.V, R.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (K, R, N, L, V))
FAILED, BET = [], "1-2"


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


class Stop(Exception):
    pass


def known(bet=BET):
    return V.read_exact(str(K.exact(bet)), R.H.name_of(str(K.game(bet))))


def flat(weights):
    return torch.cat([w.flatten().double() for w in weights])


def settings():
    plan = """slow P 0.045 0.00001 2000 -
              goes P 0.045 0.0001 2000 -
              P1 P 0.045 0.001 2000 -
              R P 0.045 0.002 2000 -
              G P 0.045 0.001 8000 -
              GR P 0.045 0.002 8000 -
              N0 P 0.045 0.001 0 -
              S1 P 0.1 0.001 2000 -
              KS1 P 0.1 0.003 2000 hard
              stays KS 0.1 0.003 2000 hard
              eased KS 0.045 0.003 2000 hard
              N new 0.1 0.003 2000 hard"""
    fixed = dict(kind="net", noisy="all", value="shared", layers="shared", scale="each", norm=1.0, ref="own", decay=0.99, window=50, double=0, every=100, share=0.05, share_end=0.05, fall=0, avg=0.99, last_copy=0, width=64, odd=0.0, turned=0.0)
    assert [x.split()[0] for x in plan.splitlines()] == list(K.ARMS) and sorted(K.FIRST + K.THEN) == sorted(K.ARMS)
    for line in plan.splitlines():
        arm, start, pull, rate, games, hard = line.split()
        pull, rate, games = float(pull), float(rate), int(games)
        o = N.options(K.text(arm))[1]
        want = fixed | dict(alpha=pull, alpha_end=pull, rate=rate, end=1.0, noise=int(games > 0), games=games or 2000, clip=0.0 if hard == "hard" else 0.2, brake=4.0 if hard == "hard" else 0.0, avg_from=0, touch=int(games > 0))
        say(f"settings {arm}", o == want and K.ARMS[arm][0] == (None if start == "new" else start), f"from {start}, pull {o['alpha']}, rate {o['rate']} to {o['rate'] * o['end']}, " + (f"{o['games']} games" if o["noise"] else "no luck") + f", clip {o['clip']}, brake {o['brake']}")
    for which in K.TRUNKS:
        for bet in K.BETS:
            m = json.loads(K.stored(bet, which).with_name(K.stored(bet, which).name + ".json").read_text())
            o = N.options(K.TRUNKS[which])[1]
            say(f"trunk {which}, {bet}", m["settings"] == {k: v for k, v in o.items() if k in m["settings"]} and all(o[k] == 0 for k in o if k not in m["settings"]) and m["game"] == R.H.name_of(str(K.game(bet))) and m["passes"] == K.FULL and [tuple(x) for x in m["index"] if x[0] == "net"] == [("net", s, t) for t in K.KEPT for s in K.SEEDS],
                "settings, passes and kept policies as stored")
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "lambda 0.95, value weight 0.5, 16 minibatches")


def off():
    spec = importlib.util.spec_from_file_location("old_trainer", str(K.F14 / "bin/t45_learn.py"))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    assert old.L is L and open(L.__file__, "rb").read() == open(K.F14 / "bin/t29_learn.py", "rb").read()
    policies, mixed = known()
    start, game = R.weights_of(K.stored(BET, "KS")), L.Game(str(K.game(BET)))
    for what, text, passes, begin in (("trunk P", K.TRUNKS["P"] + ",every:5,avg_from:3", 14, None), ("trunk KS", K.TRUNKS["KS"] + ",every:5,avg_from:3", 14, None), ("stays", K.text("stays") + ",every:5", 14, start),
                                      ("P1 on the whole game", K.text("P1", False) + ",every:2", 3, start), ("N0", K.text("N0") + ",every:2", 3, start)):
        got = []
        for trainer, more in ((old, False), (N, False), (N, True)):
            keep, avg, end, seen, at = {}, {}, {}, {}, [2, passes]
            extra = dict(lengths=[], save_at=at, saved={}) if more else {}
            rows, last = trainer.learn(game, [1, 2], passes, trainer.options(text)[1], policies, mixed, keep, avg, start=begin, end=end, keep_at=[0] * more + at, kept_seen=seen, **extra)
            zero = more and 0 in keep and 0 in seen and (0 in avg) == (begin is not None)
            got.append((rows, [last, *(keep[t] for t in at), *(avg[t] for t in at if t in avg), *(seen[t] for t in at), *end["weights"], *end["avg"]]))
        saved = extra["saved"]
        same = [got[0][0] == x[0] and len(got[0][1]) == len(x[1]) and all(torch.equal(a, b) for a, b in zip(got[0][1], x[1])) for x in got[1:]]
        whole = all(torch.equal(a, b) for k in ("weights", "avg") for a, b in zip(saved[passes][k], end[k])) and saved[passes]["steps"] == 32 * passes and len(extra["lengths"]) == 2 * passes
        say(f"additions, {what}", all(same) and zero and whole, f"{passes} passes, two runs: policies, visits, weights, averages and readings {'bit for bit' if same[0] else 'NOT the same'} without the additions, {'bit for bit' if same[1] else 'NOT the same'} with them all; "
            "what was saved after the last pass is the last weights")


def steps():
    policies, mixed = known()
    for double in (1, 0):
        o = N.options(K.TRUNKS["KS"] + f",width:8,double:{double}")[1]
        grads, lengths, saved, grad = [], [], {}, torch.autograd.grad

        def spy(*a, **k):
            g = grad(*a, **k)
            grads.append([x.double().tolist() for x in g])
            return g
        torch.autograd.grad = spy
        try:
            N.learn(L.Game(str(K.game(BET))), [1, 2], 3, o, policies, mixed, lengths=lengths, save_at=[3], saved=saved)
        finally:
            torch.autograd.grad = grad

        def numbers(x):                                                     # a run's part of a parameter, as one plain list
            return [z for y in x for z in numbers(y)] if isinstance(x, list) else [x]
        worst, memory, bites, count = 0.0, 0.0, 0, 0
        for r in (0, 1):
            m = v = None
            for t in range(3):
                rms, size = [], []
                for k in range(32):
                    d = [z for p in grads[32 * t + k] for z in numbers(p[r])]
                    norm = math.sqrt(math.fsum(z * z for z in d))
                    shrink = min(1.0, 1 / (norm + 1e-6))
                    bites, count, n = bites + (shrink < 1), len(d), 32 * t + k + 1
                    m = [0.9 * a + 0.1 * shrink * z for a, z in zip(m or [0.0] * count, d)]
                    v = [0.999 * a + 0.001 * (shrink * z) ** 2 for a, z in zip(v or [0.0] * count, d)]
                    x = [a / (1 - 0.9 ** n) / (math.sqrt(b / (1 - 0.999 ** n)) + 1e-8) for a, b in zip(m, v)]
                    rms.append(math.sqrt(math.fsum(z * z for z in x) / count))
                    size.append(math.fsum(map(abs, x)) / count)
                mine, theirs = (sum(rms) / 32, sum(size) / 32), next(x for x in lengths if x[:2] == (t + 1, r + 1))[2:]
                worst = max(worst, *(abs(a / b - 1) for a, b in zip(mine, theirs)))
            for ours, key in ((m, "m"), (v, "v")):
                theirs = [z for p in saved[3][key] for z in numbers(p[r].double().tolist())]
                memory = max(memory, math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(ours, theirs)) / math.fsum(b * b for b in theirs)))
        far = 1e-12 if double else 1e-5
        say(f"step length, {'double' if double else 'single'} precision", worst < far and memory < far and len(grads) == 96 and saved[3]["steps"] == 96 and len(lengths) == 6,
            f"3 passes of 32 steps, two runs of {count} numbers: root mean square and mean absolute value off by at most {worst:.0e} of themselves, Adam's two memories by {memory:.0e}; the norm's limit bit in {bites} of 192 steps. Last line: {lengths[-1]}")


def n0():
    policies, mixed = known()
    begin = R.weights_of(K.trunk(BET, "P"))
    g, game = json.load(open(K.game(BET))), L.Game(str(K.game(BET)))
    calls, usual, keep, state, made = [], N.loss_of, {}, [], torch.Generator

    def watched():
        state.append(made())
        return state[-1]
    torch.Generator = watched

    def spy(*a):
        calls.append((a[2], a[3], a[4], a[5], a[6], a[7], a[8], L.CLIP))
        return usual(*a)
    N.loss_of = spy
    try:
        N.learn(game, [1, 2], 2, N.options(K.text("N0"))[1], policies, mixed, keep, start=begin, keep_at=[0, 1])
    finally:
        N.loss_of, torch.Generator = usual, made
    fresh = [made().manual_seed(1000 + s) for s in K.SEEDS]
    drawn = not all(torch.equal(a.get_state(), b.get_state()) for a, b in zip(state, fresh))
    first, second = calls[:32], calls[32:]
    rows = all(all(torch.equal(x, y) for x, y in zip(c[4], half[0][4])) and torch.equal(c[0], half[0][0]) and torch.equal(c[1], half[0][1]) for half in (first, second) for c in half) and not torch.equal(first[0][4][2], second[0][4][2])
    A, worst, most, total = g["actions"], 0.0, 0.0, []
    for r in (0, 1):
        for call, t in ((first[0], 0), (second[0], 1)):                     # both passes: each counts with the play at its own start
            p, mine = keep[t][r].flatten().tolist(), [0.0] * game.NI
            for own, chance in zip(g["own"], g["chance"]):
                reach = chance * math.prod(p[s] for seat in own for s in seat)
                for seat in own:
                    for s in seat:
                        mine[s // A] += reach
            theirs = call[4][2][r].double().tolist()
            total.append(sum(theirs) / sum(mine))
            worst = max(worst, max(abs(a - 50_000 * b) for a, b in zip(theirs, mine)))
            most = max(most, max(abs(a / (50_000 * b) - 1) for a, b in zip(theirs, mine) if b > 1e-9))
    legal = game.legal
    toward = max((call[1][r].double().exp() - (0.95 * keep[0][r] + 0.05 * legal / legal.sum(1, keepdim=True)))[legal].abs().max().item() for call in (first[0], second[0]) for r in (0, 1))      # the copy is the start's play in both passes
    given = first[0][3].tolist() == [torch.tensor(0.045).item()] * 2 and first[0][5] is None and first[0][6] is None and first[0][7] == 0.2
    say("no luck", len(calls) == 64 and rows and worst < 0.02 and most < 1e-3 and toward < 1e-6 and given and not drawn and len(state) == 2,
        f"32 steps a pass, all with the same rows, other rows in the next pass; expected visits by place off by at most {worst:.0e} of 50,000 games' and by {most:.0e} of themselves (their sum counts for nothing: the loss is divided by it); no random number was drawn; "
        f"the pull 0.045 goes to 0.95 x the start's own play + 0.05 x even play (off by {toward:.0e}), clip 0.2, no turned pull and no brake")


def first_gradients(game, text, seeds, begin, steps):
    """The gradients (runs x numbers, before the norm's limit) of the first `steps` steps of a pass at rate 0, so that all of them are taken at the start"""
    got, grad = [], torch.autograd.grad

    def spy(*a, **k):
        g = grad(*a, **k)
        got.append(torch.cat([x.flatten(1).double() for x in g], 1))
        if len(got) == steps:
            raise Stop
        return g
    policies, mixed = known()
    torch.autograd.grad = spy
    try:
        N.learn(game, seeds, 1, N.options(text + ",rate:0")[1], policies, mixed, start=[w.repeat(len(seeds), *[1] * (w.dim() - 1)) for w in begin])
    except Stop:
        pass
    finally:
        torch.autograd.grad = grad
    return got


def luck():
    begin = [w[:1] for w in R.weights_of(K.trunk(BET, "P"))]                # seed 1's trunk
    game = L.Game(str(K.game(BET)))
    sure = first_gradients(game, K.text("N0"), [1], begin, 1)[0][0]
    one, whole = [], []
    for k in range(4):
        got = first_gradients(game, K.text("P1"), list(range(1 + 64 * k, 65 + 64 * k)), begin, 16)      # 64 passes with seeds of their own, side by side
        one.append(got[0]); whole.append(torch.stack(got).mean(0))
    for what, x in (("first step alone, 125 games", torch.cat(one)), ("mean of the first round's 16 steps, 2,000 games", torch.cat(whole))):
        n, mean = len(x), x.mean(0)
        error = (x.var(0) / n).sum().sqrt()
        off = (mean - sure).norm()
        z = ((mean - sure) / (x.var(0) / n).sqrt())[x.var(0) > 0]
        cos = (mean @ sure / mean.norm() / sure.norm()).item()
        say(f"luck, {what}", n == 256 and off < 1.5 * error, f"mean of {n} passes' gradients is off N0's by {off / sure.norm():.3f} of its length; {error / sure.norm():.3f} to be expected from the luck of the draw alone (ratio {off / error:.2f}). "
            f"Angle's cosine {cos:.4f}; {(z.abs() > 2).double().mean():.1%} of {len(z)} numbers beyond two standard errors. A single one is off by {(x - sure).norm(dim=1).mean() / sure.norm():.1f} lengths")
    print(f"     N0's first gradient has length {sure.norm():.3f}, single sampled ones {torch.cat(one).norm(dim=1).mean():.3f} on average; the limit of 1 bites in {(torch.cat(one).norm(dim=1) > 1).double().mean():.1%} of them", flush=True)


def touch():
    policies, mixed = known()
    begin = R.weights_of(K.trunk(BET, "P"))
    passes = 20
    for double in (0, 1):
        got, seen = {}, {}
        for how in (1, 0):
            got[how], seen[how] = {}, {}
            N.learn(L.Game(str(K.game(BET))), [1, 2], passes, N.options(K.text("P1", bool(how)) + f",double:{double}")[1], policies, mixed, got[how], start=begin, keep_at=[0, 1, 5, 20], kept_seen=seen[how])
        gap = {t: (got[0][t] - got[1][t]).abs().max().item() for t in got[0]}
        moved = (got[1][passes] - got[1][0]).abs().max().item()
        counts = torch.equal(seen[0][passes], seen[1][passes])
        text = (f"P1 from P's trunk, {passes} passes, two runs: largest difference of a probability " + ", ".join(f"{x:.1e} after pass {t}" for t, x in gap.items())
                + f"; the largest change since the start is {moved:.2f}. Games visited {'the same places as often' if counts else 'other places'}")
        if double:
            say("only what was drawn, double precision", gap[passes] < 1e-9 and counts, text)
        else:
            print(f"     only what was drawn, single precision, decides nothing: {text}", flush=True)


def start():
    for bet in K.BETS:
        game, exact = L.Game(str(K.game(bet))), known(bet)
        for which in ("P", "KS"):
            stem, begin, keep, avg = K.trunk(bet, which), R.weights_of(K.trunk(bet, which)), {}, {}
            N.learn(game, [1, 2], 1, N.options(K.text("P1"))[1], *exact, keep, avg, start=begin, keep_at=[0])
            theirs, old = V.policies(str(stem)), V.policies(str(K.stored(bet, which)))
            off = [max((x[0][r] - y["net", s, K.FULL]).abs().max().item() for r, s in enumerate(K.SEEDS)) for x in (keep, avg) for y in (theirs, old)]
            say(f"start {which}, {bet}", not any(off), "latest and averaged policy at pass 0 " + ("equal the trunk's and the stored part's latest at pass 1,000 to the last digit" if not any(off) else f"off by {off}"))


def weights(a, b):
    """The last weights of two parts"""
    x, y = (torch.load(f"{stem}.pt") for stem in (a, b))
    same = all(len(x[k]) == len(y[k]) and all(torch.equal(p, q) for p, q in zip(x[k], y[k])) for k in ("weights", "avg"))
    at = x["at"][K.FULL]
    whole = at["steps"] == 32 * K.FULL and all(torch.equal(p, q) for p, q in zip(at["weights"], x["weights"])) and all(len(at[k]) == len(at["weights"]) and all(p.shape == q.shape for p, q in zip(at[k], at["weights"])) for k in ("m", "v"))
    print(("bit for bit" if same else "NOT the same") + (", Adam's memories beside them" if whole else ", Adam's memories NOT whole"))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, off=off, steps=steps, n0=n0, luck=luck, touch=touch, start=start, weights=weights)[what](*rest)
    sys.exit(bool(FAILED))
