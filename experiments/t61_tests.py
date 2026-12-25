"""Topic 61: tests of the trainer's additions (C:/Users/Sam/.venvs/t29-torch); started by `t61_runs.py tests`, with a section and the arms' settings as arguments. No result of an arm is looked at

  settings   what the trainer makes of each arm: only what the plan names is different from arm a
  slow, blind   whole training runs with the attacker, on two small games, against t61_slow.py, which follows every game and every decision by itself: both players' policies after every pass and all weights
             at the end. Six passes, the attacker anew after every second one, a copy after every third, in double precision. And that the comparison can fail: the same with one thing changed in the slow one
  counts     two passes of x and x20 on a game of topic 55: how many games each player learns from in each step, how many decisions, and PPO's first ratio
  restarts   the passes in which the attacker starts anew in a run of 1,000 passes (a tiny game), that it then is the learner, and its optimizer empty
"""

import os
import sys
import time

sys.dont_write_bytecode = True
import t61_learn as E                                                       # first: the trainer from t61/bin
import t61_slow
import torch

N, L = E.N, E.L
DATA = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
SMALL = [DATA + "t29/games/kuhn_3.json", DATA + "t29/games/signal_seed_10.json"]
LARGE = DATA + "t55/games/signal_seed_40750_ranks_5_cap_3_suits_1_rounds_2_independent_0.json"
ARMS = sys.argv[2:]                                                         # NAME=SETTINGS
results = []


def say(name, good, text):
    results.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)


def settings():
    o = dict(N.options(x) for x in ARMS)
    base = N.DEFAULTS | dict(rate=0.001, alpha=0.045, share=0.05, alpha_end=0.045, share_end=0.05, games=49_880, avg=0.99, avg_from=200)
    foe = dict(foe=0.25, foe_even=0.0, foe_rate=0.0003, foe_rounds=4, foe_ent=0.003, foe_every=200)
    want = {"a": {}, "b": dict(alpha=0.1, alpha_end=0.1), "s": {}, "w": {}, "x": foe, "x20": foe | dict(foe_even=0.2), "ta": dict(kind="table", rate=0.003333), "tb": dict(kind="table", rate=0.003333, alpha=0.1, alpha_end=0.1)}
    common = dict(end=0.1, noise=1, clip=0.2, norm=1.0, every=100, width=64, odd=0.0, ref="own", value="shared", last_copy=0, fall=0)
    say("settings", set(o) == set(want) and all(o[k] == base | w for k, w in want.items()) and all(base[k] == v for k, v in common.items()) and (L.LAMBDA, L.VALUE, L.MINIBATCHES) == (0.95, 0.5, 16),
        "; ".join(f"{k}: " + (", ".join(f"{q} {v}" for q, v in w.items()) or "as a") for k, w in want.items()))


# ---------------------------------------------------------------- against the slow one


def flat(xs):
    return torch.cat([x.detach().flatten() for x in xs])


def compare(path, name, even=0.0, limit=1.0, games=320, rate=0.01, change=None, entropy=0.003, quiet=False):
    """The largest difference of a policy after any pass and of a weight at the end, over the largest change of a weight. change: settings only the slow one gets"""
    torch.set_default_dtype(torch.float64)                                  # nothing in single precision, as in follow-up F2
    try:
        passes, game, seeds = 6, L.Game(path), [1, 2]
        text = f"x=alpha:0.045,share:0.05,every:3,games:{games},rate:{rate},norm:{limit},double:1,foe:0.25,foe_even:{even},foe_rate:{0.3 * rate},foe_every:2,foe_ent:{entropy}"
        o = N.options(text)[1]
        game.final = torch.cat([game.value, -game.value])
        keep, foes, end = {}, {}, {}
        net = L.Network(game, seeds)                                        # the trainer makes the same one again: the start comes from the seeds alone
        start = [[w[r].detach().clone() for w in net.weights] for r in range(2)], [[b[r, 0].detach().clone() for b in net.biases] for r in range(2)]
        N.learn(game, seeds, passes, o, {}, torch.zeros(game.NI, dtype=torch.bool), keep, end=end, keep_at=range(1, passes + 1), kept_foe=foes)
        worst, clipped, limited, size = dict(policy=0.0, foe=0.0, weights=0.0, foe_weights=0.0), [], 0, [0.0, 0.0]
        for r, seed in enumerate(seeds):
            have = dict(games=games, rate=rate, alpha=0.045, share=0.05, every=3, foe_games=games // 8, even=even, foe_rate=0.3 * rate, foe_rounds=4, entropy=entropy, foe_every=2, limit=limit) | (change or {})
            slow = t61_slow.Run(path, start[0][r], start[1][r], seed, passes, **have).train()
            for t in range(1, passes + 1):
                for which, kept, mine in (("policy", keep, 0), ("foe", foes, 1)):
                    worst[which] = max(worst[which], (kept[t][r] - torch.tensor(slow.after[t - 1][mine])).abs().max().item())
            first = flat(start[0][r] + start[1][r])
            for which, fast, own in (("weights", end["weights"], slow.net), ("foe_weights", end["foe"], slow.foe)):
                fast = torch.cat([x[r].flatten() for x in fast])
                mine = flat(own.parameters())
                size[which == "foe_weights"] = max(size[which == "foe_weights"], (mine - first).abs().max().item())
                worst[which] = max(worst[which], (fast - mine).abs().max().item())
            clipped.append(slow.clipped)
            limited += slow.limited
    finally:
        torch.set_default_dtype(torch.float32)
    if not quiet:
        up, down, of = (sum(c["foe"][k] for c in clipped) for k in range(3))
        u2, d2, o2 = (sum(c["learner"][k] for c in clipped) for k in range(3))
        say(f"slow, {name}", max(worst.values()) < 1e-9 and up + down and u2 + d2, f"largest difference of a policy after any pass {worst['policy']:.0e} (learner), {worst['foe']:.0e} (attacker), of a weight at the end {worst['weights']:.0e}, {worst['foe_weights']:.0e}, "
            f"where weights moved by up to {size[0]:.2f}, {size[1]:.2f}. Clip active: attacker {up} upwards, {down} downwards of {of:,}, learner {u2 + d2} of {o2:,}; gradient's limit active in {limited} of {2 * passes * 96} steps")
    return max(worst.values())


def slow():
    compare(SMALL[0], "Kuhn, x")
    compare(SMALL[0], "Kuhn, x20", even=0.2)
    compare(SMALL[1], "signal 10, x", games=240)
    compare(SMALL[1], "signal 10, x20, gradient's limit 0.05", even=0.2, limit=0.05, games=240)


def blind():
    """What the comparison would miss if it were blind"""
    wrong = {"advantages not centred": dict(centred=False), "no entropy": dict(entropy=0.0), "three rounds": dict(foe_rounds=3), "never anew": dict(foe_every=99), "old probability without the even play": None}
    found = {}
    for text, change in wrong.items():
        if change is None:                                                  # the slow one plays the mixture but takes the policy as the old probability
            usual = t61_slow.Run.step
            t61_slow.Run.step = lambda self, net, adam, rows, old, *a: usual(self, net, adam, rows, [[(x - 0.2 / len(m)) / 0.8 if k in m else 0.0 for k, x in enumerate(row)] for row, m in zip(old, self.legal)] if a[-1] == "foe" else old, *a)
            try:
                found[text] = compare(SMALL[0], "", even=0.2, quiet=True)
            finally:
                t61_slow.Run.step = usual
        else:
            found[text] = compare(SMALL[0], "", change=change, quiet=True)
    say("the comparison sees", min(found.values()) > 1e-6, "; ".join(f"{k}: {v:.0e}" for k, v in found.items()))


# ---------------------------------------------------------------- in the size of the runs


def counts():
    game = L.Game(LARGE)
    root = game.before == game.A * game.NI
    first = root & (game.player == 0)                                       # where player 1 begins: once a game
    for text in ARMS:
        label, o = N.options(text)
        if not o["foe"]:
            continue
        seen, mine, ratios, usual = [], [], [], N.sums

        def sums(which, adv, ret, weight, real):
            if which is not game and getattr(which, "NI", 0) and weight.shape[0] == 2 * game.L:
                w = weight[game.d_row]
                visits = torch.zeros(game.NI, weight.shape[1]).index_add_(0, game.d_infoset, w)
                (mine if inside[0] else seen).append((weight.sum(0), visits, (weight[:game.L].sum().item(), weight[game.L:].sum().item())))
            return usual(which, adv, ret, weight, real)

        inside, learn = [False], N.Foe.learn

        def watched(self, ends):
            inside[0] = True
            r = (self.old - self.played).exp()[:, game.legal]
            ratios.append((r.min().item(), r.max().item()))
            try:
                return learn(self, ends)
            finally:
                inside[0] = False

        N.sums, N.Foe.learn = sums, watched
        try:
            N.learn(game, [1, 2], 2, o, {}, torch.zeros(game.NI, dtype=torch.bool), keep_at=[])
        finally:
            N.sums, N.Foe.learn = usual, learn
        # each entry: one run's one round
        foe_games, foe_seats = {tuple(x[0].tolist()) for x in mine}, {x[2] for x in mine}
        begun = {(x[1][first].sum().item()) for x in seen}
        in_step = [n for x in seen for n in x[1][first].sum(0).tolist()]
        top = 1 / (0.8 + 0.2 / 3) if o["foe_even"] else 1.0
        good = len(mine) == 2 * 2 * 4 and len(seen) == 2 * 2 * 2 and foe_seats == {(6235.0, 6235.0)} and all(abs(n - 12_470 / 16) <= 2 for x in foe_games for n in x) and begun == {49_880.0 - 6_235} and max(in_step) - min(in_step) <= 3
        good &= all(hi <= top + 1e-5 for _, hi in ratios) and (o["foe_even"] > 0 or all(lo == hi == 1 for lo, hi in ratios))
        share = sum(x[1].sum().item() for x in mine) / 4 / (sum(x[1].sum().item() for x in seen) / 2)
        say(f"counts, {label}", good, f"attacker: {len(mine) // 4} rounds a pass, {foe_seats} games on its two seats, {min(min(x) for x in foe_games):.0f} to {max(max(x) for x in foe_games):.0f} games a step; learner: {len(seen) // 4} rounds, player 1 learns from {begun} games, "
            f"{min(in_step):.0f} to {max(in_step):.0f} a step; the attacker's decisions are {share:.3f} of the learner's; ratio before the first step {min(x[0] for x in ratios):.3f} to {max(x[1] for x in ratios):.3f}")


def restarts():
    game, when, same, now = L.Game(SMALL[0]), [], [], [0]
    usual, learn = N.Foe.restart, N.Foe.learn

    def restart(self):
        usual(self)
        when.append(now[0] + 1)
        same.append(all(torch.equal(p, w) and torch.isfinite(p).all() for p, w in zip(self.params, self.learner)) and self.steps == 0 and not any(m.any() or v.any() for m, v in self.moments))

    def counted(self, ends):
        now[0] += 1
        learn(self, ends)

    N.Foe.restart, N.Foe.learn = restart, counted
    try:
        o = N.options("x=alpha:0.045,share:0.05,games:320,foe:0.25,foe_rounds:1")[1]
        N.learn(game, [1], 1000, o, dict.fromkeys(range(1, 1001), game.legal / game.legal.sum(1, keepdim=True)), torch.zeros(game.NI, dtype=torch.bool), keep_at=[])
    finally:
        N.Foe.restart, N.Foe.learn = usual, learn
    say("restarts", when == [1, 201, 401, 601, 801] and all(same), f"in passes {when}; it then has the learner's weights and an empty optimizer: {all(same)}")


if __name__ == "__main__":
    dict(settings=settings, counts=counts, slow=slow, blind=blind, restarts=restarts)[sys.argv[1]]()
    print(f"{sum(results)} of {len(results)} hold")
    print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(results))
