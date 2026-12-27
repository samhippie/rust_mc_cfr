"""Topic 89, part 2: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t89/part2/bin, by t89_part2_runs.py. Prints no result

    python t89_part2_learn.py train STEM JOB        b12_f18_learn.py's `train`; the job has `lambda_value` beside `lambda`
    python t89_part2_learn.py exact BET             exact play (EXACT.f64, t89_part2_games.py) -> EXACT.pt, as the trainer reads it

TWO LAMBDAS. Around t29_learn's `advantages`: a call with the moves' lambda gives the credit, one with the target's lambda the value's aim (credit plus own guess). Both take the guesses from the pass's start. Nothing else is changed.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t89_part2_core as K                                                  # moves b12_f18_core's HOME, so it has to come first
import b12_f18_learn as R

L, N, V, torch = R.L, R.N, R.V, R.torch
once = L.advantages


def twice(credit, aim):
    def advantages(game, values):
        L.LAMBDA = aim
        ret = once(game, values)[1]
        L.LAMBDA = credit
        return once(game, values)[0], ret
    return advantages


def learn(job, *rest):
    """As b12_f18_learn.learn. Every run and every test that trains goes through `twice`"""
    L.advantages = twice(job["lambda"], job["lambda_value"])
    try:
        return R.learn(job, *rest)
    finally:
        L.advantages = once


def train(stem, text):
    job = json.loads(text)
    L.advantages = twice(job["lambda"], job["lambda_value"])
    R.train(stem, text)
    m = json.load(open(stem + ".json")) | dict(lambda_value=job["lambda_value"])
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


def exact(bet):
    """As t64_learn.exact: one solution for all passes"""
    out, path = str(K.exact(bet)), next((K.HOME / "plain/games").glob(f"*bets_{bet.replace('-', '_')}.json"))
    game = L.Game(str(path))
    p = torch.frombuffer(bytearray(open(out[:-3] + ".f64", "rb").read()), dtype=torch.float64).view(game.NI, game.A).clone()
    assert game.NI == K.F.PLACES and not p[~game.legal].any() and (p.sum(1) - 1).abs().max() < 1e-9 and game.nash_conv(p) < 1e-4
    torch.save(dict(game=K.file(bet), marks=V.MARKS, policies=p.expand(len(V.MARKS), -1, -1), mixed=N.mixed_infosets(game, p)), out + ".tmp")
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    assert R.BIN.endswith("/t89/part2/bin"), __doc__
    dict(train=train, exact=exact)[sys.argv[1]](*sys.argv[2:])
    print(f"cpu {time.process_time():.2f}")
