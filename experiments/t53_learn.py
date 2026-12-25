"""Topic 53: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Started by t53_games.py and t53_runs.py

    python t53_learn.py signs                 reads one game a line (JSON: path, stem, ranks, rounds, cap), runs the exact update (STEM.csv, .pt, .f64) and answers with both signs
    python t53_learn.py work LIST.json        the parts of one game, one after the other; a part whose file is there is left out. Prints the core-seconds of each, no result
    python t53_learn.py test                  both signs, folds and holes against the analysis session's stored numbers

The trainer is that of commit c03aba3: t45_learn, t29_learn, t46_learn and t51_learn are taken from F:/claude-hdd-scratch/rust_mc_cfr-lab/t53/bin and from nowhere else.

SIGNS (part 3), all at the exact update's policy after pass 1,000 (pull 0.1, a copy every 100 passes):
  wins      places where every game that ends right after a call pays the caller more than 0, and the call can't lead to another decision of the caller (`nuts` in t51_folds.py)
  factor    the habit factor. w: visits in 50,000 games. A place's look-alikes: same player, same legal actions, same inputs except the own card. Where their summed visits W exceed w, its
            answer becomes (w own + K m) / (w + K), K = 0.01, m the look-alikes' mean answer weighted by visits. All places at once. NashConv after over before
WORK's parts: `exact`, `train` and `holes` are t51_learn.py's, `one_sign` both signs of a poker game of part 2. `beside`, one row for each seed and each of network (or table) and averaged weights, after pass 1,000:
  as_is, no_folds    NashConv over the range as it is, and with no fold at places where a call can't lose (every game that ends right after it pays at least 0): the fold's share goes to the
                     other actions in their proportions. Without such places, as in every duel, it is the same number
and one row `uniform`: NashConv of uniform play.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t53/bin"
sys.path.insert(0, BIN)

import torch
import t51_learn as T                                                       # sets idle priority, one thread and the core
import t45_learn as N
import t46_learn as H

L = N.L
assert all(os.path.dirname(m.__file__).replace("\\", "/") == BIN for m in (T, N, H, L)), "not the pinned trainer"
K, GAMES = 0.01, 50_000


# ---------------------------------------------------------------- places and signs


def calls(game):
    """Infosets x 2: can't lose by calling, always wins by calling. Only where folding is possible; actions are 0 fold, 1 call, 2 raise"""
    safe = torch.zeros(game.NI, 2, dtype=torch.bool)
    if game.A != 3:
        return safe
    least = torch.full((game.NI,), float("inf"), dtype=torch.float64)
    for p in (0, 1):
        s = game.last[p]
        m = (s < game.A * game.NI) & (s % game.A == 1)
        least.scatter_reduce_(0, s[m] // game.A, (game.value if p == 0 else -game.value)[m], "amin")
    on = torch.zeros(game.NI * game.A + 1, dtype=torch.bool)
    on[game.before] = True                                                  # slots with another own decision behind them
    can = game.legal[:, 0] & game.legal[:, 1] & ~on[:-1].view(game.NI, game.A)[:, 1] & torch.isfinite(least)
    return torch.stack([can & (least >= 0), can & (least > 0)], 1)


def look_alikes(game, card):
    """Infosets x infosets: true where j is a look-alike of i; card: the columns of the own card"""
    rest = torch.ones(game.inputs.shape[1], dtype=torch.bool)
    rest[card] = False
    key = torch.cat([game.player[:, None].float(), game.legal.float(), game.inputs[:, rest]], 1)
    _, group = torch.unique(key, dim=0, return_inverse=True)
    same = group[:, None] == group[None]
    same.fill_diagonal_(False)
    return same.double()


def habit(game, policy, card, k=K, games=GAMES):
    w, same = T.visits(game, policy, games), look_alikes(game, card)
    total = same @ w
    mean = (same @ (w[:, None] * policy)) / total.clamp_min(1e-300)[:, None]
    put = (w[:, None] * policy + k * mean) / (w + k)[:, None]
    return game.nash_conv(torch.where((total > w)[:, None], put, policy)) / game.nash_conv(policy)


def own_card(ranks, rounds):
    return list(range(1 + rounds, 1 + rounds + ranks))                      # t29_views.poker: the player, the round, the own rank


def both_signs(path, stem, ranks, rounds, cap):
    game = L.Game(path)
    policy = T.read_exact(stem + ".pt", H.name_of(path))[0][1000]
    card = own_card(ranks, rounds)
    assert (game.inputs[:, card].sum(1) == 1).all()
    safe = calls(game)
    return dict(ranks=ranks, cap=cap, wins=int(safe[:, 1].sum()), safe=int(safe[:, 0].sum()), exact=game.nash_conv(policy), factor=habit(game, policy, card))


def signs():
    for line in sys.stdin:
        x = json.loads(line)
        if not os.path.exists(x["stem"] + ".csv"):
            T.exact(x["stem"], x["path"])
        print(json.dumps(both_signs(**x)), flush=True)


def one_sign(out, path, stem, card):
    """The same for a game of part 2, without a line"""
    with open(out + ".tmp", "w") as f:
        json.dump(both_signs(path, stem, **card), f)
    os.replace(out + ".tmp", out)


# ---------------------------------------------------------------- the parts of a game


def no_folds(policy, where):
    x = policy.clone()
    x[where, 0] = 0
    x[where] /= x[where].sum(1, keepdim=True).clamp_min(1e-300)
    return x


def folds(game, path):
    """Places where a call can't lose; none in a duel, whose three actions are no fold, call and raise"""
    return torch.zeros(game.NI, dtype=torch.bool) if H.name_of(path).startswith("duel") else calls(game)[:, 0]


def beside(out, path, *stems):
    game = L.Game(path)
    safe = folds(game, path)
    with open(out + ".tmp", "w") as f:
        f.write("what,who,seed,as_is,no_folds,safe\n")
        for what, stem in stems:
            for (who, seed, t), p in T.policies(stem).items():
                if t == 1000:
                    f.write(f"{what},{who},{seed},{game.nash_conv(p):.17g},{game.nash_conv(no_folds(p, safe)):.17g},{int(safe.sum())}\n")
        f.write(f"uniform,,,{game.nash_conv(game.legal.double() / game.legal.sum(1, keepdim=True)):.17g},,{int(safe.sum())}\n")
    os.replace(out + ".tmp", out)


def work(path):
    """[{kind, out, args}]"""
    do = dict(exact=T.exact, train=T.train, holes=T.holes, beside=beside, one_sign=one_sign)
    for x in json.load(open(path)):
        if os.path.exists(x["out"]):
            continue
        begun = time.process_time()
        do[x["kind"]](*x["args"])
        assert os.path.exists(x["out"])
        print(f"part {x['name']} {time.process_time() - begun:.2f}", flush=True)


# ---------------------------------------------------------------- tests against stored numbers


def test():
    """Topic 51's games with a stored policy of the exact update, against sorted.csv and habit.csv (research_topics_6/candidates/a-scripts), and the holes against topic 51's own files"""
    import csv
    import glob
    A, F = "C:/Users/Sam/repos/claude-scratch/research_topics_6/candidates/a-scripts/", "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
    frozen = {(r["set"], r["shape"], r["draw"]): r for r in csv.DictReader(open(A + "sorted.csv"))}
    tried = {(r["set"], r["shape"], r["draw"]): r for r in csv.DictReader(open(A + "habit.csv"))}
    off, n, wins, yes, no, rule, other = 0.0, 0, True, [0, 0], [0, 0], [0, 0], [0, 0]
    for (group, shape, draw), r in frozen.items():
        if not group.startswith("51"):
            continue
        root, (ranks, cap) = F + ("t51/" if "without" in group else "t51/v2/"), map(int, shape.split("-"))
        path = glob.glob(f"{root}games/signal_seed_{draw}_ranks_{ranks}_cap_{cap}_*.json")[0].replace("\\", "/")
        game = L.Game(path)
        policy = torch.frombuffer(bytearray(open(f"{root}exact/{draw}-{shape}.f64", "rb").read()), dtype=torch.float64).view(game.NI, game.A)
        card = own_card(ranks, 2)
        pairs = [(habit(game, policy, card), float(r["habit"]))] + [(habit(game, policy, card, k), float(tried[group, shape, draw][f"factor{t}"])) for k, t in ((0.1, "0.1"), (1, "1"), (10, "10"))]
        off, n = max(off, *(abs(a / b - 1) for a, b in pairs)), n + 1
        w = int(calls(game)[:, 1].sum())
        wins &= w == int(r["wins"]) and int(r["cap"]) == cap
        hole = r["is_hole"] == "True"
        for where, m in ((yes, pairs[0][0] >= 3), (no, pairs[0][0] < 1.5), (rule, w > 0 and cap >= 2), (other, not (w > 0 and cap >= 2))):
            where[0] += m and hole; where[1] += m
    print(f"{n} games of topic 51: habit factors off the stored ones by at most {off:.1e} of themselves; places that always win {'the same' if wins else 'NOT the same'}")
    print(f"  holes: factor 3 or more {yes[0]} of {yes[1]}, under 1.5 {no[0]} of {no[1]}; rule yes {rule[0]} of {rule[1]}, no {other[0]} of {other[1]}  (the plan's counts also have topic 46's four games)")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(signs=signs, work=work, test=test)[what](*rest)
    if what != "signs":
        print(f"cpu {time.process_time():.2f}")
