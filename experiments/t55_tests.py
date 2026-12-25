"""Topic 55: tests of t55_learn.py          (Python with PyTorch; started by `t55_runs.py tests`)

  score    all 30 runs of topic 51's first version on the largest shape: errors, hole factors, errors without folds, places and folds against the numbers of the separate check there
           (research_topics_5/checks/t51-folds.csv in claude-scratch: another author, another scorer, no code of the lab)
  deals    one pass of arm d on a game of topic 51: who learns from how many games, in both rounds, and who learns in the other arms
  arms     what the trainer makes of the five settings
"""
import csv
import math
import os
import sys
import tempfile

sys.dont_write_bytecode = True
import t55_learn as E                                                       # first: the pinned trainer
import torch

N, L = E.N, E.L
OLD, FOLDS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t51/", "C:/Users/Sam/repos/claude-scratch/research_topics_5/checks/t51-folds.csv"
ARMS = sys.argv[1:]                                                         # NAME=SETTINGS of all five, from t55_runs.py


def say(name, good, text):
    print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)
    return bool(good)


def path(draw):
    return f"{OLD}games/signal_seed_{draw}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json"


def test_score():
    off, counts, n = dict.fromkeys(("error", "hole factor", "without folds", "fold, rare", "fold, common"), 0.0), 0, 0
    with tempfile.TemporaryDirectory() as folder:
        done = {}
        for r in csv.DictReader(open(FOLDS)):
            if (r["topic"], r["form"]) != ("51", "without"):
                continue
            key = r["draw"], r["arm"]
            if key not in done:
                out = os.path.join(folder, "-".join(key) + ".csv")
                E.score(out, path(r["draw"]), f"{OLD}exact/{r['draw']}-5-3.pt", f"{OLD}parts/{r['draw']}-5-3-{r['arm']}")
                done[key] = {(x["who"], x["seed"], x["t"]): x for x in csv.DictReader(open(out))}
            x = done[key]["net", r["seed"], "1000"]
            f = {k: float(x[k]) for k in ("as_is", "exact", "nofold", "fold_rare", "fold_common")}
            for k, a, b in (("error", f["as_is"], r["nc"]), ("hole factor", f["as_is"] / f["exact"], r["hole"]), ("without folds", f["as_is"] / f["nofold"], r["nofold"]), ("fold, rare", f["fold_rare"], r["fold_safe_rare"]), ("fold, common", f["fold_common"], r["fold_safe_common"])):
                off[k] = max(off[k], abs(a / float(b) - 1))
            counts += [x[k] for k in ("rare", "safe", "safe_rare")] != [r[k] for k in ("rare", "safe", "safe_rare")]
            n += 1
    return say("score", n == 30 and counts == 0 and max(off.values()) < 1e-6, f"{n} runs of topic 51, largest relative differences " + ", ".join(f"{k} {v:.0e}" for k, v in off.items()) + f"; {counts} runs with other places")


def test_deals():
    ok, game = [], L.Game(path(46302))
    first = (game.before == game.A * game.NI) & (game.player == 0)          # where player 1 begins: once a game
    second = torch.tensor([bool(b) for b in (game.before == game.A * game.NI) & (game.player == 1)])
    exact = {t: game.legal.double() / game.legal.sum(1, keepdim=True) for t in (100,)}
    usual = L.loss_of
    for text in ARMS:
        label, o = N.options(text)
        seen = []
        def loss_of(*a):
            seen.append(a[8].clone())                                       # visits: runs x infosets of one minibatch
            return usual(*a)
        L.loss_of = loss_of
        try:
            N.learn(L.Game(path(46302)), [1, 2], 1, o, exact, torch.zeros(game.NI, dtype=torch.bool))
        finally:
            L.loss_of = usual
        x = torch.stack(seen)                                               # 32 steps
        one, two = (x[:, :, m].sum(2) for m in (first, second))
        want = 49_880 - 6_235 if label == "d" else 49_880
        good = len(x) == 32 and all((one[k:k + 16].sum(0) == want).all() for k in (0, 16)) and one.max() - one.min() <= 3 and (label == "d") == bool((two[:16].sum(0) < 43_645.5).all())
        ok.append(say(f"deals, arm {label}", good, f"{len(x)} steps; player 1 learns from {int(one[:16].sum(0)[0]):,} games a round, {int(one.min()):,} to {int(one.max()):,} in a step; player 2 decides in {int(two[:16].sum(0)[0]):,}"))
    return all(ok)


def test_arms():
    o = {k: v for k, v in (N.options(x) for x in ARMS)}
    want = {"a": (0.045, 0.05, 0, 64), "b": (0.1, 0.05, 0, 64), "c": (0.1, 0, 0, 64), "d": (0.045, 0.05, 0.25, 64), "e": (0.045, 0.05, 0, 256)}
    same = dict(kind="net", rate=0.001, end=0.1, noise=1, noisy="all", games=49_880, ref="own", every=100, avg=0.99, avg_from=200, last_copy=0, fall=0, clip=0.2, norm=1.0, double=0, layers="shared", value="shared", scale="each")
    good = set(o) == set(want) and all(tuple(o[k][x] for x in ("alpha", "share", "odd", "width")) == w and all(o[k][a] == b for a, b in same.items()) for k, w in want.items())
    return say("arms", good, "pull, share, odd games and width as in the plan; everything else alike in all five")


if __name__ == "__main__":
    good = [test_arms(), test_deals(), test_score()]
    print("cpu", __import__("time").process_time())
    sys.exit(not all(good))
