"""Topic 55: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Started by t55_runs.py, which says what they are for

    python t55_learn.py exact STEM GAME.json                                        the exact update, as in topic 51 (pull 0.1, a copy every 100 passes, 1,000 passes)
    python t55_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS    one arm on one game -> STEM.csv (readings; written last), STEM.f64, STEM.json (kept policies)
    python t55_learn.py score OUT.csv GAME.json EXACT.pt STEM                       every kept policy of one arm on one game: its error, with exact play at the rare places, and without folds

None of them prints a result. The trainer is the pinned one: every import of it comes from BIN, never from this folder.

SCORE, a row for who (`net` or `avg`, the averaged weights), seed and kept pass:
  as_is        NashConv over the payoff range
  exact        the same with exact play (the exact update after pass 1,000) at the arm's rare places. as_is / exact is the hole factor
  nofold       the same with the policy's own answers, but at safe rare places the fold's share goes to the other actions in proportion
  exact_now    as `exact`, but at the places this run visits less than once in this very pass
  rare, safe, safe_rare, rare_now    how many places
  fold_rare, fold_common             mean probability of the fold at safe rare and at safe other places
RARE: the median of the expected visits in a pass over both seeds and passes 800, 900 and 1,000 is under 1; `avg` has its own list. SAFE: the fold is legal, the call ends the game, and every game that
ends right after the call pays the caller at least 0.
"""

import os
import sys
import time

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t55/bin"
sys.path.insert(0, BIN)
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__
GAMES, JUDGED = 49_880, (800, 900, 1000)
KEPT = sorted({*range(100, 1001, 100), 460, 480, 960, 980})
COLUMNS = "who,seed,t,as_is,exact,nofold,exact_now,rare,safe,safe_rare,rare_now,fold_rare,fold_common"


def train(stem, path, exact_path, seeds, passes, variant):
    """t51_learn.train with KEPT instead of every 100th pass"""
    usual = N.learn
    N.learn = lambda *a, **k: usual(*a, **k, keep_at=[t for t in KEPT if t <= int(passes)])
    try:
        V.train(stem, path, exact_path, seeds, passes, variant)
    finally:
        N.learn = usual


def safe_places(game):
    fold, call = 0, 1
    worst = torch.full((game.NI,), float("inf"), dtype=torch.float64)       # the caller's worst payoff in the games that end right after the call
    for p in (0, 1):
        here = (game.last[p] < game.NI * game.A) & (game.last[p] % game.A == call)
        worst.scatter_reduce_(0, game.last[p][here] // game.A, (game.value if p == 0 else -game.value)[here], "amin")
    goes_on = torch.zeros(game.NI, dtype=torch.bool)                        # places whose call can lead to another own decision
    after = game.before[(game.before < game.NI * game.A) & (game.before % game.A == call)]
    goes_on[after // game.A] = True
    return game.legal[:, fold] & ~goes_on & (worst >= 0) & torch.isfinite(worst)


def without_folds(policy, places):
    x, rest = policy.clone(), policy[places, 1:].sum(1, keepdim=True)
    assert (rest > 0).all()
    x[places, 1:] = policy[places, 1:] / rest
    x[places, 0] = 0
    return x


def score(out, path, exact_path, stem):
    game = L.Game(path)
    exact = V.read_exact(exact_path, H.name_of(path))[0][1000]
    d, safe = V.policies(stem), safe_places(game)
    seeds = sorted({s for _, s, _ in d})
    mean = lambda p, m: f"{p[m, 0].mean().item():.17g}" if m.any() else ""
    with open(out + ".tmp", "w") as f:
        f.write(COLUMNS + "\n")
        for who in ("net", "avg"):
            passes = sorted({t for w, _, t in d if w == who})
            seen = {(s, t): V.visits(game, d[who, s, t], GAMES) for s in seeds for t in passes}
            rare = H.rare_places([{t: (None, seen[s, t]) for t in JUDGED} for s in seeds])
            for s in seeds:
                for t in passes:
                    p, now = d[who, s, t], seen[s, t] < 1
                    levels = [game.nash_conv(x) for x in (p, torch.where(rare[:, None], exact, p), without_folds(p, safe & rare), torch.where(now[:, None], exact, p))]
                    f.write(f"{who},{s},{t}," + ",".join(f"{x:.17g}" for x in levels) + f",{int(rare.sum())},{int(safe.sum())},{int((safe & rare).sum())},{int(now.sum())},{mean(p, safe & rare)},{mean(p, safe & ~rare)}\n")
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=V.exact, train=train, score=score)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
