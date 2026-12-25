"""Topic 56: the trainer t56_learn.py against the trainers of topics 45 and 52, on games of earlier topics            (Python with PyTorch; started by t56_runs.py test)

1  one update with `old:1` and two passes against t45_learn.py from the same start and the same games, in single and in double precision; then 25 updates with the 5% share, copies and averages
2  `old:0` against t52_learn.py's own training loop, 25 updates with four passes and one, on games that both can read. Topic 52's network has 16 more inputs, a disguise: it is one disguise of
   zeros here, and its other weights start as ours do, so that the 16 change nothing. Its games are ours: only t52_learn's walk down the tree is put aside, everything after it is its own
3  one row for each place a minibatch visits, one for each decision, and one for every place: the same update
4  the loss by a plain loop over single decisions, with the pull undivided
5  a copy after every 10th round, the average from round 100 on. (That the rate falls to a tenth in a straight line is part of 1 and 2: both older loops do the same)
Every line says what was compared and the largest difference, over how far the weights moved. Stops with an error if one is too large.
"""

import math
import sys
import time

sys.dont_write_bytecode = True
import t56_learn as T                                                       # first: puts the pinned folder in front
import torch
import t52_learn as D

N, L, M = T.N, T.L, T.M
assert D.__file__.replace("\\", "/").startswith(T.BIN)
DATA = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
G53 = [DATA + "t53/games/" + x for x in sys.argv[1].split(",")]
G52 = [DATA + "t52/games/" + x for x in sys.argv[2].split(",")]
failed = []


def say(what, found, limit):
    ok = found <= limit
    print(f"{'ok  ' if ok else 'FAIL'} {what}: {found:.1e} (at most {limit:.0e})", flush=True)
    if not ok:
        failed.append(what)


def mine(path, rounds, seed=1, kept=None, **o):
    game = L.Game(path)
    l = T.Learner(game, T.options("") | o, seed)
    w, average, spreads = l.train(rounds, kept)
    return l, w, average, spreads


def theirs45(path, rounds, seed=1, **o):
    """t45_learn.learn: the last weights and the averaged ones in one vector each, and the readings"""
    game = L.Game(path)
    _, settings = N.options("x=" + ",".join(f"{k}:{x}" for k, x in o.items()))
    none = torch.zeros(game.NI, dtype=torch.bool)
    uniform, end = game.legal.double() / game.legal.sum(1, keepdim=True), {}
    rows, _ = N.learn(game, [seed], rounds, settings, {t: uniform for t in range(rounds + 1)}, none, end=end)
    flat = lambda ps: None if ps is None else torch.cat([p[0].flatten() for p in ps])
    return flat(end["weights"]), flat(end["avg"]), rows


def off(a, b, start):
    return ((a - b).abs().max() / (a - start).abs().max()).item()


# ---------------------------------------------------------------- 1

for path in G53:
    name = path.rsplit("/", 1)[1]
    for double, limit in ((0, 2e-2), (1, 1e-9)):
        l, w, _, s = mine(path, 1, passes=2, old=1, double=double)
        x, _, _ = theirs45(path, 1, games=4000, double=double)
        say(f"1  {name}, one update, {'double' if double else 'single'} precision, against topic 45", off(w, x, l.start), limit)
    levels = {}
    game = L.Game(path)
    l = T.Learner(game, T.options("") | dict(passes=2, old=1, double=1, share=0.05, avg_from=12, pull=0.4, rate=0.003), 2)
    w, a, s = l.train(35, lambda t, q, _: levels.setdefault(t, game.nash_conv(q)))
    x, y, rows = theirs45(path, 35, seed=2, games=4000, double=1, share=0.05, avg=0.99, avg_from=12, alpha=0.4, rate=0.003, every=10)
    say(f"1  {name}, 35 updates with share, copies and averages: last weights", off(w, x, l.start), 1e-9)
    other = mine(path, 35, seed=2, passes=2, old=0, double=1, share=0.05, avg_from=12, pull=0.4, rate=0.003)[1]
    say(f"1  {name}, the same with the pull undivided must NOT agree: 0.01 over the difference found", 0.01 / off(w, other, l.start), 1)
    say(f"1  {name}, the same: averaged weights", off(a, y, l.start), 1e-9)
    say(f"1  {name}, the same: spread and NashConv at rounds 7 to 35", max(max(abs(levels[r[1]] / r[2] - 1), abs(s[r[1] - 1] / r[9] - 1)) for r in rows), 1e-9)

# ---------------------------------------------------------------- 2

for path in G52:
    name = path.rsplit("/", 1)[1]
    for passes, share, rate in ((1, 0.05, 0.003), (4, 0.0, 0.001)):
        rounds = 25
        l, w, a, s = mine(path, rounds, passes=passes, share=share, rate=rate, pull=0.4, old=0, double=1, avg_from=5)
        game = D.Game(path)
        o = D.options(f"games:4000,passes:{passes},one:1,rate:{rate},alpha:0.4,share:{share},every:10,avg_from:5,old:0,double:1")
        d = D.Learner(game, o, 1)
        d.only = d.unseen = torch.zeros(1, D.DIM, dtype=torch.float64)
        d.places = torch.cat([d.x, d.only.expand(game.NI, -1)], 1)
        inputs = game.inputs.shape[1]
        first = l.cuts[0]
        widen = lambda v: torch.cat([v[:first], torch.zeros(D.DIM * T.WIDTH, dtype=torch.float64), v[first:]])
        narrow = lambda v: torch.cat([v[:first], v[first + D.DIM * T.WIDTH:]])

        def play(w, games, draws, masks):                                   # the games our trainer draws, handed to topic 52's `batch`
            with torch.no_grad():
                table = d.table(w)
                ends = game.reach(game.plan(table[0].exp())).cumsum(0)
                leaf = torch.searchsorted(ends, torch.rand(games, dtype=torch.float64, generator=draws) * ends[-1], right=True).clamp_max(game.L - 1)
                at = game.infosets[torch.cat([leaf, leaf + game.L])]        # by player and game, then by decision; NI pads
                pad = lambda x: torch.cat([x, torch.zeros(1, *x.shape[1:], dtype=x.dtype)])[at]
                return d.batch(leaf, None, pad(table[0]), pad(table[1]))
        d.play = play
        seen = []
        x, y, theirs, _ = d.train(widen(l.start), rounds, lambda t: (0.4, share), lambda t: rate * (1 - 0.9 * (t - 1) / (rounds - 1)), avg_from=5, reading=lambda t, w, *_: seen.append(d.policies(w)[0]))
        say(f"2  {name}, {passes} passes, share {share}, 25 updates against topic 52's loop: last weights", off(w, narrow(x), l.start), 1e-9)
        say(f"2  {name}, the same: averaged weights", off(a, narrow(y), l.start), 1e-9)
        say(f"2  {name}, the same: spreads", max(abs(p / q - 1) for p, q in zip(s, theirs)), 1e-9)
        say(f"2  {name}, the same: last policy", (l.everywhere(w)[2] - seen[-1]).abs().max().item(), 1e-9)

# ---------------------------------------------------------------- 3 and 4

for path in G53:
    name = path.rsplit("/", 1)[1]
    runs = {rows: mine(path, 20, passes=4, share=0.05, pull=0.4, double=1, rows=rows, avg_from=5) for rows in ("seen", "single", "all")}
    for rows in ("single", "all"):
        say(f"3  {name}, 20 updates, rows `{rows}` against `seen`", off(runs["seen"][1], runs[rows][1], runs["seen"][0].start), 1e-9)

    l = T.Learner(L.Game(path), T.options("double:1,share:0.05,pull:0.4,rows:seen"), 3)
    old, values, policy = l.everywhere(l.start)
    moved = l.start + 0.15 * torch.randn(len(l.start), generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    toward = N.with_share(l.game, torch.log_softmax(torch.where(l.game.legal, 0.0, L.MASKED), 1).double(), 0.05)
    which, slot, adv, ret, spread = l.play(policy, values)
    state = l.draws.get_state()
    found = [l.loss(moved, spread, *b).item() for b in l.minibatches(which, slot, adv, ret, old, toward)]
    l.draws.set_state(state)
    place = {int(g): k * M // 4000 for k, g in enumerate(torch.randperm(4000, generator=l.draws))}
    q, v, _ = l.everywhere(moved)
    A, sums = l.game.A, [[0.0] * 5 for _ in range(M)]
    clipped = 0
    for g, z, a, r in zip(which.tolist(), slot.tolist(), adv.tolist(), ret.tolist()):
        i, k = divmod(z, A)
        ratio = math.exp(q[i, k] - old[i, k])
        clipped += abs(ratio - 1) > 0.2
        x = sums[place[g]]
        x[0] += 1
        x[1] += min(ratio * a, min(max(ratio, 0.8), 1.2) * a)
        x[2] += sum(math.exp(q[i, b]) * (q[i, b].item() - toward[i, b].item()) for b in range(A) if l.game.legal[i, b])
        x[3] += (v[i].item() - r) ** 2
        x[4] += r * r
    mean = adv.sum().item() / len(adv)
    width = math.sqrt(sum((a - mean) ** 2 for a in adv.tolist()) / len(adv)) + 1e-8
    by_hand = [0.4 * p / n - g / n / width + 0.5 * (e - rr) / n for n, g, p, e, rr in sums]
    assert clipped > 0.02 * len(adv)
    say(f"4  {name}, the loss of 16 minibatches by a loop over {len(adv):,} decisions, {clipped / len(adv):.0%} of the ratios clipped", max(abs(a - b) for a, b in zip(found, by_hand)), 1e-9)

# ---------------------------------------------------------------- 5

path = G53[0]
game = L.Game(path)
l = T.Learner(game, T.options("double:1,rate:0.003,share:0.05"), 1)
copies, averages, policies, keep = [], [], [], N.with_share
N.with_share = lambda game, copy, share: (copies.append(copy.clone()), keep(game, copy, share))[1]
try:
    l.train(120, lambda t, q, a: (policies.append(q), averages.append(None if a is None else a.clone())))
finally:
    N.with_share = keep
right = all(torch.equal(copies[t - 1], copies[t]) == bool(t % 10) for t in range(1, 120)) and all(torch.allclose(copies[t].exp(), policies[t - 1], atol=1e-12) for t in range(10, 120, 10))
uniform = torch.allclose(copies[0].exp()[game.legal], (game.legal.double() / game.legal.sum(1, keepdim=True))[game.legal])
say("5  copies: uniform play until round 10, then the policy after rounds 10, 20, ... (0 is right)", float(not (right and uniform)), 0)
say("5  no average before round 100, one from then on (0 is right)", float(any(a is not None for a in averages[:99]) or any(a is None for a in averages[99:])), 0)

print(f"{len(failed)} failed{': ' + '; '.join(failed) if failed else ''}\ncpu {time.process_time():.2f}")
sys.exit(bool(failed))
