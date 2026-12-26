"""F3: tests of the attacker (C:/Users/Sam/.venvs/t29-torch), started by `f3_runs.py tests`. No result of the ten games is looked at

    python f3_tests.py exact        the rule itself: summed over all ends of a game, with the chance of every end, the weighted advantages, returns and counts of each place per arrival there equal those without even
                                    play. On Kuhn, the small signal game and one of topic 61's games, for policies that differ much, in double precision. And three wrong rules must be seen
    python f3_tests.py same         without even play, against a learner that doesn't learn (rate 0), topic 61's trainer and this attacker agree bit for bit: the games, the policies after every pass, all weights
    python f3_tests.py counts       games on each seat and in each step, rounds, and how often each move is really played
    python f3_tests.py learns       the 90% line (amendment 6), fixed before the first run: one decision from an even start, and Kuhn and the small signal game from new weights, each with and without 20% even play,
                                    two seeds. The target is a network with new weights of other seeds, which plays nearly evenly. Settings, games and 200 passes as in F3. Every run has to win at least 90% of
                                    what a perfect answer wins
    python f3_tests.py dropped      beside it, no line: Kuhn, a target fitted to play one move with a chance of 1e-5, the move that a perfect answer can do without least; what all four kinds win, and how often they play that move
"""

import json
import os
import sys

sys.dont_write_bytecode = True
import f3_core as F
import f3_attack as K
import torch

E, N, L = K.E, K.N, K.L
DATA = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
KUHN, SMALL = DATA + "t29/games/kuhn_3.json", DATA + "t29/games/signal_seed_10.json"
LARGE = str(F.C.json_of(F.C.draws()[0]))
results = []


def say(name, good, text):
    results.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)


def some_policy(game, seed, sharp):
    draw = torch.Generator().manual_seed(seed)
    x = torch.randn(game.NI, game.A, dtype=torch.float64, generator=draw) * sharp
    return torch.softmax(torch.where(game.legal, x, -1e9), 1)


def exact():
    wrong = {"no weights at all": lambda c: (torch.ones_like(c), torch.ones_like(c)), "the row alone": lambda c: (torch.ones_like(c), c), "a cap at 1": lambda c: (c.clamp_max(1), c.clamp_max(1))}
    for name, path in (("Kuhn", KUHN), ("small signal", SMALL), ("one of the ten games", LARGE)):
        game = L.Game(path)
        game.final = torch.cat([game.value, -game.value])                   # double precision
        uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
        values = torch.randn(game.NI, dtype=torch.float64, generator=torch.Generator().manual_seed(9))

        def by_place(plays, own_weight, later_weight, policy, target):
            """Per arrival at each place: sum of weighted advantages by slot, rows, returns"""
            adv, ret = K.advantages(game, values, later_weight)
            x, y, (a, b) = game.plan(plays), game.plan(target), game.last
            chance = torch.cat([game.chance * x[a] * y[b], game.chance * y[a] * x[b]])                  # of every row
            w = chance[game.d_row] * own_weight.flatten()[game.d_slot]
            gain = torch.zeros(game.NI * game.A, dtype=torch.float64).index_add_(0, game.d_slot, w * adv).view(game.NI, game.A)
            rows, returns = (torch.zeros(game.NI, dtype=torch.float64).index_add_(0, game.d_infoset, z) for z in (w, w * ret))
            there = torch.zeros(game.NI, dtype=torch.float64).index_add_(0, game.d_infoset, chance[game.d_row])                         # arrivals
            up, down, visits, back = K.sums(game, adv, ret, chance[:, None], own_weight.flatten()[game.d_slot])                         # what training calls gives the same numbers
            assert torch.allclose((up + down)[0].view(game.NI, game.A), gain, atol=1e-14) and torch.allclose(visits[0], rows, atol=1e-14) and torch.allclose(back[0], returns, atol=1e-14)
            return gain / there[:, None], rows / there, returns / there

        worst, seen, most = 0.0, {k: 0.0 for k in wrong}, 0.0
        for seed in range(6):
            policy, target = some_policy(game, seed, 3.0), some_policy(game, 100 + seed, 2.0)
            mixed = 0.8 * policy + 0.2 * uniform
            c = torch.where(game.legal, policy / mixed, 1.0)
            most = max(most, c.max().item())
            one = torch.ones_like(c)
            right = by_place(policy, one, one, policy, target)
            assert torch.isfinite(right[0]).all() and (right[1] - 1).abs().max() < 1e-12
            off = lambda x: max((p - q).abs().max().item() for p, q in zip(right, x))                   # noqa: E731
            worst = max(worst, off(by_place(mixed, c, c, policy, target)))
            for k, f in wrong.items():
                later, own = f(c)
                seen[k] = max(seen[k], off(by_place(mixed, own, later, policy, target)))
        say(f"exact, {name}", worst < 1e-11 and min(seen.values()) > 1e-3 and most <= 1.25 + 1e-12, f"{game.NI:,} places, {game.L:,} ends, six pairs of policies: off by at most {worst:.0e} for an arrival (gain of each move, rows, returns). Largest weight {most:.3f}. Wrong rules seen: "
            + ", ".join(f"{k} {v:.2f}" for k, v in seen.items()))


def same():
    for name, path, passes in (("Kuhn", KUHN, 30), ("one of the ten games", LARGE, 12)):
        game = L.Game(path)
        start = K.new_weights(game, F.SEEDS)
        still = K.policy_of(game, start)
        text = "x=alpha:0.045,share:0.05,rate:0,games:49880,foe:0.25,foe_even:0,foe_rate:0.0003,foe_rounds:4,foe_ent:0.003,foe_every:200"
        o, kept, end, ends, policies, learn = N.options(text)[1], {}, {}, [], {}, N.Foe.learn

        def watched(self, x):
            ends.append([y.clone() for y in x])
            learn(self, x)

        N.Foe.learn = watched
        try:
            N.learn(game, list(F.SEEDS), passes, o, {t: torch.zeros(game.NI, game.A, dtype=torch.float64) for t in range(1, passes + 1)}, torch.zeros(game.NI, dtype=torch.bool), policies, start=start, end=end,
                    keep_at=range(1, passes + 1), kept_foe=kept)
        finally:
            N.Foe.learn = learn
        stood = all(torch.equal(p, still) for p in policies.values())
        kinds, draws = [37_410, 6_235, 6_235], [torch.Generator().manual_seed(1000 + s) for s in F.SEEDS]

        def numbers(r):                                                     # that trainer's numbers: a pass's games, then two shuffles of each kind
            u = torch.rand(49_880, dtype=torch.float64, generator=draws[r]).split(kinds)
            for _ in range(2):
                for c in kinds:
                    torch.randperm(c, generator=draws[r])
            return u[1:]

        seen = []
        mine, foe = K.attack(game, F.SEEDS, start, still, 0.0, passes, F.settings, range(1, passes + 1), numbers=numbers, seen=seen)
        games = all(torch.equal(a, b) for x, y in zip(ends, seen) for a, b in zip(x, y)) and len(ends) == len(seen) == passes
        equal = all(torch.equal(kept[t], mine[t]) for t in range(1, passes + 1))
        weights = all(torch.equal(a, b) for a, b in zip(end["foe"], foe.params))
        moved = (mine[passes] - still).abs().max().item()
        say(f"same as topic 61, {name}", stood and games and equal and weights and moved > 1e-3 and (foe.weight == 1).all(), f"{passes} passes, two seeds: the learner {'stood still' if stood else 'MOVED'}, games {'equal' if games else 'NOT equal'}, policies {'equal' if equal else 'NOT equal'}, "
            f"weights {'equal' if weights else 'NOT equal'}; the attacker's policy moved by up to {moved:.2f}")


def counts():
    game = L.Game(LARGE)
    start = K.new_weights(game, F.SEEDS)
    target, seen, steps, usual, inner = K.policy_of(game, start), [], [], K.sums, K.Attacker.step

    def sums(which, adv, ret, weight, own):
        steps.append((weight[:game.L].sum(0).tolist(), weight[game.L:].sum(0).tolist()))
        return usual(which, adv, ret, weight, own)

    calls = []
    K.sums, K.Attacker.step = sums, lambda self, *a: calls.append(1) or inner(self, *a)
    try:
        _, foe = K.attack(game, F.SEEDS, start, target, 0.2, 2, F.settings, (), seen=seen)
    finally:
        K.sums, K.Attacker.step = usual, inner
    seats = {(int((x < game.L).sum()), int((x >= game.L).sum())) for ends in seen for x in ends}
    each = {int(v) for s in steps for k in s for v in k}
    again = K.Attacker(game, F.SEEDS, N.options(F.settings(0.2))[1], start, F.GAMES)                     # as in pass 1: what it means to play against what it played
    first = game.before == game.A * game.NI
    slots = game.d_slot[None].expand(2, -1)
    far = 0.0
    for r in range(2):
        n = torch.bincount(seen[0][r], minlength=2 * game.L)[game.d_row]
        got = torch.zeros(game.NI * game.A).index_add_(0, slots[r], n.float()).view(game.NI, game.A)
        there, plays = got.sum(1), again.played[r].exp()
        big = first & (there >= 500)
        far = max(far, ((got / there[:, None] - plays).abs() / (plays * (1 - plays) / there[:, None]).clamp_min(1e-9).sqrt())[big & (game.legal.sum(1) > 1)][:, 1:].max().item())
    say("counts", seats == {(6235, 6235)} and len(calls) == 2 * 64 and each <= {389, 390}, f"games on its two seats {seats}, {len(calls) // 2} steps a pass, {min(each)} to {max(each)} games a seat in each; moves played at first decisions within {far:.1f} standard errors of 0.8 x policy + 0.2 x even")


def one_decision():
    """Player 1 picks one of three moves that win with chances 0.35, 0.5 and 0.65; player 2 has nothing to decide"""
    wins_ = (0.35, 0.5, 0.65)
    g = dict(game="one decision", actions=3, player=[0], before=[-1], legal=[[0, 1, 2]], inputs=[[0.0, 1.0]], chance=[x for p in wins_ for x in (p, 1 - p)], value=[1.0, -1.0] * 3, own=[[[a], []] for a in range(3) for _ in range(2)])
    path = str(F.HOME / "tests/one-decision.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(g, f)
    return path


def share(game, kept, target):
    return {t: [K.wins(game, p[r], target[r]) / game.nash_conv(target[r]) for r in range(len(target))] for t, p in kept.items()}


def told(x):
    return "; ".join(f"pass {t} " + ", ".join(f"{100 * v:.1f}%" for v in y) for t, y in x.items())


def learns():
    for name, path, first in (("one decision, even start", one_decision(), "target"), ("Kuhn, new weights", KUHN, "new"), ("small signal, new weights", SMALL, "new")):
        game = L.Game(path)
        weights = [p.detach() for p in L.Network(game, [9001, 9002]).parameters()]
        target = K.policy_of(game, weights)
        for even in (0.0, 0.2):
            kept, _ = K.attack(game, F.SEEDS, weights if first == "target" else K.new_weights(game, F.SEEDS), target, even, F.PASSES, F.settings, F.KEPT)
            x = share(game, kept, target)
            say(f"90%, {name}, {'20% even play' if even else 'no even play'}", min(x[200]) >= 0.9, f"{told(x)} of a perfect answer's {game.nash_conv(target[0]):.3f}, {game.nash_conv(target[1]):.3f}")


def dropped():
    game = L.Game(KUHN)
    base = K.policy_of(game, [p.detach() for p in L.Network(game, [9001]).parameters()])[0]
    q = torch.where((game.player == 0)[:, None], N.values(game, base, 0)[0], N.values(game, base, 1)[0])
    best, cost = game.nash_conv(base), torch.zeros(game.NI, game.A, dtype=torch.float64)            # what a perfect answer loses if it has to do without one move at one place
    for i, a in game.legal.nonzero().tolist():
        if game.legal[i].sum() > 1:
            game.legal[i, a] = False
            cost[i, a] = best - game.nash_conv(base)
            game.legal[i, a] = True
    place, move = divmod(int(cost.argmax()), game.A)
    want = base.clone()
    want[place, move] = 0
    want[place] *= (1 - 1e-5) / want[place].sum()
    want[place, move] = 1e-5
    net = L.Network(game, [9001, 9002])
    adam = torch.optim.Adam(net.parameters(), lr=1e-3)
    aim = torch.where(game.legal, want.clamp_min(1e-12).log(), 0.0).float()
    value = (q * base).sum(1).float()
    for k in range(6000):
        logits, v = net()
        p = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
        loss = (torch.where(game.legal, p - aim, 0.0) ** 2).mean() + ((v - value) ** 2).mean()
        adam.zero_grad(); loss.backward(); adam.step()
    weights = [p.detach().clone() for p in net.parameters()]
    target = K.policy_of(game, weights)
    print(f"     Kuhn's place {place}, move {move}: without it a perfect answer wins {100 * cost[place, move] / best:.0f}% less; the target plays it with {target[0][place, move]:.1e}, {target[1][place, move]:.1e}")
    for arm in ("copy", "copy+odd", "fresh", "fresh+odd"):
        first, even = F.ARMS[arm]
        kept, _ = K.attack(game, F.SEEDS, weights if first == "target" else K.new_weights(game, F.SEEDS), target, even, F.PASSES, F.settings, F.KEPT)
        print(f"     {arm}: wins {told(share(game, kept, target))}; plays the dropped move at pass 200 with " + ", ".join(f"{kept[200][r][place, move]:.1e}" for r in range(2)), flush=True)


if __name__ == "__main__":
    dict(exact=exact, same=same, counts=counts, learns=learns, dropped=dropped)[sys.argv[1]]()
    if E.TURN:
        E.TURN.__exit__(None, None, None)
    if results:
        print(f"{sum(results)} of {len(results)} hold")
    print(f"cpu {__import__('time').process_time():.2f}")
    sys.exit(not all(results))
