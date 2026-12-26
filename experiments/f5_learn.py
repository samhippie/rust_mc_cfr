"""Follow-up F5: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Started by f5_runs.py, which says what they are for

    python f5_learn.py exact SEED.f64 GAME.json OUT.pt                              exact play (f5_games.py) in the form in which the trainer reads it
    python f5_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS [STOP]    one arm on one game -> STEM.csv (readings; written last), STEM.f64, STEM.json (kept policies: `net` the network or table
                                                                                    itself, `avg` its averaged weights). STOP: ends after this pass, though the rate falls as for PASSES; no readings then
    python f5_learn.py score OUT.csv GAME.json EXACT.pt STEM                        every kept policy: who, seed, t, as_is (NashConv over the range), exact (the same with exact play at the arm's rare places),
                                                                                    rare (their number), rare_now (places under 1 visit in this very pass), places
    python f5_learn.py time OUT.json SEEDS PASSES GAME=PATH=EXACT.pt ... -- NAME=SETTINGS ...     core-seconds a pass of each game and setting, from a few passes. Keeps nothing else
    python f5_learn.py pull GAME.json ...                                           what `alpha` means: see `pull`

Rare places as in topic 61: under 1 visit a pass in the arm's own self-play, median over passes 800, 900, 1,000 and both seeds. None of them prints a result of an arm.
The trainer is f5/bin's, topic 61's pinned files byte by byte; every import of it comes from there, never from this folder. `train` is t61_learn.train without the attacker.
With T61_LOCK=1 in the environment (f5_runs.py sets it) it takes the lock of processor 22 itself and lets it go for a moment after about every 50 seconds, between two passes.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import f5_core as F
from f5_core import C

BIN = str(F.BIN)
TURN = C.turn(60) if os.environ.get("T61_LOCK") == "1" else None
if TURN:
    TURN.__enter__()
    HAD, HOLD = time.time(), 50
os.environ["T51_CORE"] = "22"
sys.path.insert(0, BIN)
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__


class Stopped(Exception):
    pass


def exact(policy, path, out):
    game, good = L.Game(path), json.load(open(policy[:-4] + ".json"))["good"]
    p = torch.frombuffer(bytearray(open(policy, "rb").read()), dtype=torch.float64).view(game.NI, game.A)
    assert not p[~game.legal].any() and (p.sum(1) - 1).abs().max() < 1e-9 and (not good or game.nash_conv(p) < 1e-4)
    torch.save(dict(game=H.name_of(path), marks=V.MARKS, policies=torch.stack([p] * len(V.MARKS)), mixed=N.mixed_infosets(game, p)), out + ".tmp")
    os.replace(out + ".tmp", out)


def train(stem, path, exact_path, seeds, passes, variant, stop=0):
    learn, eased, stop = N.learn, N.eased, int(stop)

    def between(o, t):                                                      # the trainer calls it once at the beginning of every pass
        global TURN, HAD
        if stop and t > stop:
            raise Stopped
        if TURN and time.time() - HAD > HOLD:
            TURN.__exit__(None, None, None)
            TURN = C.turn(0)
            TURN.__enter__()
            HAD = time.time()
        return eased(o, t)

    def run(*a, **k):
        try:
            return learn(*a, **k, keep_at=[t for t in F.KEPT if t <= int(passes)])
        except Stopped:
            return [], None

    N.learn, N.eased = run, between
    try:
        V.train(stem, path, exact_path, seeds, passes, variant)
    finally:
        N.learn, N.eased = learn, eased


def score(out, path, exact_path, stem):
    game, d = L.Game(path), V.policies(stem)
    right = V.read_exact(exact_path, H.name_of(path))[0][1000]
    with open(out + ".tmp", "w") as f:
        f.write("who,seed,t,as_is,exact,rare,rare_now,places\n")
        for who in dict.fromkeys(w for w, _, _ in d):
            seeds, passes = (sorted({k[n] for k in d if k[0] == who}) for n in (1, 2))
            seen = {(s, t): V.visits(game, d[who, s, t], F.GAMES) for s in seeds for t in passes}
            rare = H.rare_places([{t: (None, seen[s, t]) for t in F.JUDGED} for s in seeds])
            for s in seeds:
                for t in passes:
                    p = d[who, s, t]
                    f.write(f"{who},{s},{t},{game.nash_conv(p):.17g},{game.nash_conv(torch.where(rare[:, None], right, p)):.17g},{int(rare.sum())},{int((seen[s, t] < 1).sum())},{game.NI}\n")
    os.replace(out + ".tmp", out)


def time_(out, seeds, passes, *rest):
    games, variants, passes, found = rest[:rest.index("--")], rest[rest.index("--") + 1:], int(passes), {}
    for g in games:
        name, path, exact_path = g.split("=")
        policies, mixed = V.read_exact(exact_path, H.name_of(path))
        for v in variants:
            label, o = N.options(v)
            game, begun = L.Game(path), time.process_time()
            N.learn(game, [int(s) for s in seeds.split(",")], passes, o, policies, mixed)
            found[f"{name}-{label}"] = (time.process_time() - begun) / passes
    with open(out, "w") as f:
        json.dump(found, f, indent=0)


def pull(*paths):
    """With uniform play as the reference that never changes, the loss is at rest where alpha x (ln p(a) - ln p(b)) = the difference of the two moves' advantages. At a player's last decision an advantage is the
    payoff minus the place's value, so there the slope of alpha x (ln p(a) - ln p(b)) on the difference of what the moves bring, in the payoffs of the learner's file (range 2), has to be 1. Tables, expected games"""
    for path in paths:
        game = L.Game(path)
        dummy, mixed = game.legal.double() / game.legal.sum(1, keepdim=True), torch.zeros(game.NI, dtype=torch.bool)
        mixed[0] = True
        for alpha in (0.045, 0.1):
            o = N.options(f"x=kind:table,alpha:{alpha},noise:0,every:100000,rate:0.02,end:0.001")[1]
            _, last = N.learn(game, [1], 300, o, dict.fromkeys(V.MARKS, dummy), mixed)
            p, x, y = last[0], [], []
            seen, more = V.visits(game, p, F.GAMES), {b // game.A for b in game.before.tolist() if b < game.A * game.NI}
            for seat in (0, 1):
                q, _ = N.values(game, p, seat)
                for i in range(game.NI):
                    if game.player[i] == seat and i not in more and seen[i] > 50:
                        k = game.legal[i].nonzero()[:, 0].tolist()
                        for a in k[1:]:
                            if min(p[i, a], p[i, k[0]]) > 1e-3:
                                x.append((q[i, a] - q[i, k[0]]).item())
                                y.append(alpha * (p[i, a] / p[i, k[0]]).log().item())
            slope = sum(a * b for a, b in zip(x, y)) / sum(a * a for a in x)
            off = max(abs(a - b) for a, b in zip(x, y))
            span = (game.value.max() - game.value.min()).item()
            print(f"{'ok  ' if abs(slope - 1) < 0.01 and len(x) > 3 and span == 2 else 'FAIL'} {H.name_of(path)}, alpha {alpha}: payoffs' range {span:g}, {len(x)} pairs of moves, slope {slope:.4f}, "
                  f"furthest from the line {off:.4f}, where the moves differ by up to {max(map(abs, x)):.3f}", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=exact, train=train, score=score, time=time_, pull=pull)[what](*rest)
    if TURN:
        TURN.__exit__(None, None, None)
    print(f"cpu {time.process_time():.2f}")
