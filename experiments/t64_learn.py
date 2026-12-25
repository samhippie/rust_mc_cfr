"""Topic 64: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Started by t64_runs.py, which says what they are for

    python t64_learn.py exact EXACT GAME.json                                       exact play (EXACT.f64, t64_games.py) -> EXACT.pt, as the trainer reads it
    python t64_learn.py part STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS SCORES.csv     one player with one pull on one game, both seeds side by side; then its scores
    python t64_learn.py score STEM GAME.json EXACT.pt SCORES.csv

None of them prints a result. The trainer is t64/bin's: every import of it comes from there, never from this folder. t45_learn.py there is t64_trainer.py here, the other three files are topic 55's.
A PART: STEM.csv (the trainer's readings, written last), STEM.f64 and .json (kept policies: `net` the network or table itself, `avg` its averaged weights), STEM-seen.i64 (how often each place was visited so far in
the games that were played: kept passes x seeds x places). The trainer's columns that compare with exact play have the same solution in every pass. Training doesn't see it.

SCORES, a row for who, seed and kept pass; errors are NashConv over the payoff range:
  error          of the policy as it is
  exact_unseen   the same with exact play at the places this run hasn't visited once so far; unseen: how many these are
  exact_under10  the same at those visited less than ten times so far; under10: how many
  median_seen    median over places of the visits so far; rare_now: places the policy itself would visit less than once a pass in expectation
  unseen_even    largest distance of the policy from even play at the unseen places: 0 for a table, which hasn't begun there
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t64_core as C
BIN = str(C.BIN).replace("\\", "/")
sys.path.insert(0, BIN)
os.environ.setdefault("T51_CORE", str(C.CORE))
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__
COLUMNS = "who,seed,t,error,exact_unseen,exact_under10,unseen,under10,median_seen,rare_now,unseen_even"


def exact(stem, path):
    game = L.Game(path)
    p = torch.frombuffer(bytearray(open(stem + ".f64", "rb").read()), dtype=torch.float64).view(game.NI, game.A).clone()
    assert not p[~game.legal].any() and (p.sum(1) - 1).abs().max() < 1e-9 and game.nash_conv(p) < 1e-4
    torch.save(dict(game=H.name_of(path), marks=V.MARKS, policies=p.expand(len(V.MARKS), -1, -1), mixed=N.mixed_infosets(game, p)), stem + ".pt.tmp")
    os.replace(stem + ".pt.tmp", stem + ".pt")


def train(stem, path, exact_path, seeds, passes, variant):
    """t51_learn.train with KEPT instead of every 100th pass, and the visits beside it"""
    learn, write, seen = N.learn, V.write, {}

    def both(where, x):                                                     # STEM.f64 is written before STEM.csv, and that one last: the visits go in between
        write(where, x)
        write(stem + "-seen.i64", torch.stack(list(seen.values())))         # eight bytes a number, as doubles have

    N.learn, V.write = (lambda *a, **k: learn(*a, **k, keep_at=[t for t in C.KEPT if t <= int(passes)], kept_seen=seen)), both
    try:
        V.train(stem, path, exact_path, seeds, passes, variant)
    finally:
        N.learn, V.write = learn, write


def visits(stem):
    """{(seed, pass): visits so far by place} of one part"""
    m = json.load(open(stem + ".json"))
    seeds, passes = (list(dict.fromkeys(k[n] for k in m["index"] if k[0] == "net")) for n in (1, 2))
    x = torch.frombuffer(bytearray(open(stem + "-seen.i64", "rb").read()), dtype=torch.int64).view(len(passes), len(seeds), m["infosets"])
    return {(s, t): x[i, r] for i, t in enumerate(passes) for r, s in enumerate(seeds)}, N.options(m["variant"])[1]["games"]


def score(stem, path, exact_path, out):
    game = L.Game(path)
    best = V.read_exact(exact_path, H.name_of(path))[0][1000]
    (seen, games), even = visits(stem), game.legal.double() / game.legal.sum(1, keepdim=True)
    with open(out + ".tmp", "w") as f:
        f.write(COLUMNS + "\n")
        for (who, s, t), p in V.policies(stem).items():
            n = seen[s, t]
            never, few = n == 0, n < 10
            errors = [game.nash_conv(x) for x in (p, torch.where(never[:, None], best, p), torch.where(few[:, None], best, p))]
            far = (p - even)[never].abs().max().item() if never.any() else 0.0
            f.write(f"{who},{s},{t}," + ",".join(f"{x:.17g}" for x in errors) + f",{int(never.sum())},{int(few.sum())},{n.double().quantile(0.5).item():g},{int((V.visits(game, p, games) < 1).sum())},{far:.3g}\n")
    os.replace(out + ".tmp", out)


def part(stem, path, exact_path, seeds, passes, variant, out):
    if not os.path.exists(stem + ".csv"):
        train(stem, path, exact_path, seeds, passes, variant)
    score(stem, path, exact_path, out)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=exact, part=part, train=train, score=score)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
