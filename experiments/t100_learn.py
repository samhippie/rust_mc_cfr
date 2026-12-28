"""Topic 100: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t100/bin/T/bin, by t100_run.py. Prints no result

    python t100_learn.py STEM JOB        b14_learn.py's `train`; the job is t100_core.py's `job`

Beside it lie topic 94's pinned files and b14_learn.py as they are. Changed in this process while `ours` holds, each at one place:
  G.learn    the loop ends after pass `stop` of the job; the rate still falls over its `passes`
  T.twice    topic 89's function for credit and aim. It does what it did; with `credit` "exact" the credit is worked out a second time, with the exact worths in the place of the player's guesses. Whose play a pass's games are drawn from is told by the game itself: its `reach` is asked for just before
  A.Watch    called once a pass after all rounds, lessons too: writes down the spread of the credit in use and, at kept passes, how far the own guesses are off
  A.B.More   lessons of fewer than four rounds take the shuffles of the first ones every time
"""

import contextlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import b14_learn as B                                                       # moves the HOMEs, so it has to come first; STOP is looked for in t100

A, G, C = B.A, B.G, B.C
L, T, torch = A.L, A.T, A.torch
usual = G.learn, T.twice, A.Watch, A.B.More


class Schedule(int):
    """The passes of the whole schedule, for the rate's fall over `passes - 1`; the trainer's loop, over range(1, passes + 1), ends after `stop` of them"""

    def __new__(cls, passes, stop):
        x = super().__new__(cls, passes)
        x.stop = stop
        return x

    def __add__(self, one):
        return self.stop + one


def worths(game, policy):
    """The exact worth of every place if both seats go on by this play: over all hidden cards, for the seat that moves there, payoffs from -1 to 1, without the coin"""
    out = torch.zeros(game.NI, dtype=torch.float64)
    for p in (0, 1):
        out = torch.where(game.player == p, (G.values(game, policy, p)[0] * policy).sum(1), out)
    return out


def comes_by(game, policy):
    """How often a game of this play comes by each place"""
    seats = [G.values(game, policy, p)[1] for p in (0, 1)]
    return torch.where(game.player == 0, *seats) * game.plan(policy)[game.before]


class Credit:
    """What is judged by what in one training"""

    def __init__(self, job):
        assert job["credit"] in ("own", "exact")
        self.exact, self.job, self.rows, self.play, self.follows = job["credit"] == "exact", job, [], None, None

    def watch(self, game):
        plan, reach, choice = game.plan, game.reach, game.legal.sum(1) > 1
        before = game.before.clamp_max(game.NI * game.A - 1) // game.A
        self.follows = (game.before < game.NI * game.A) & choice[before]   # places that come after a real choice of the same seat
        self.game = game

        def plan_(policy):
            x = plan(policy)
            x.policy = policy
            return x

        def reach_(x):
            self.play = x.policy                                            # the trainer draws this run's games next, and asks for their credit after that
            return reach(x)
        game.plan, game.reach = plan_, reach_

    def twice(self, credit, aim):
        both = usual[1](credit, aim)

        def advantages(drawn, own):
            adv, aims = both(drawn, own)                                    # from the own guesses, as ever
            if self.exact:
                assert L.LAMBDA == credit
                adv = T.once(drawn, worths(self.game, self.play).to(own.dtype))[0]
            return adv, aims
        return advantages

    def after(self, t, spread, model, inputs):
        gaps = [None] * len(spread)
        if self.exact and t in self.job["keep"]:
            with torch.no_grad():
                model.x = inputs
                logits, own = model()
            for r, play in enumerate(torch.log_softmax(torch.where(self.game.legal, logits, L.MASKED), 2).double().exp()):
                w = comes_by(self.game, play)[self.follows]
                gaps[r] = ((w * (own[r].double() - worths(self.game, play))[self.follows] ** 2).sum() / w.sum()).sqrt().item()
        self.rows += [(t, s, x, g) for s, x, g in zip(self.job["seeds"], spread.tolist(), gaps)]


class More(A.B.More):
    def rounds_over(self, t, *rest):
        whole = (int(self.past[0][0][1].max()) + 1) * len(self.past)
        super().rounds_over(t, *rest)
        for d in self.dice:
            for _ in range(C.TEN["rounds"] - self.rounds):
                torch.randperm(whole, generator=d)


@contextlib.contextmanager
def ours(job):
    credit = Credit(job)

    class Watch(A.Watch):
        def __call__(self, t, played, **rest):
            super().__call__(t, played, **rest)
            credit.after(t, rest["spread"], rest["model"], rest["inputs"])

    def learn(game, seeds, passes, *rest, **more):
        credit.watch(game)
        return usual[0](game, seeds, Schedule(passes, job["stop"]), *rest, **more)
    G.learn, T.twice, A.Watch, A.B.More = learn, credit.twice, Watch, More
    try:
        yield credit
    finally:
        G.learn, T.twice, A.Watch, A.B.More = usual


def learn(job, *rest):
    """As t94_learn.learn. Every run and every test that trains goes through `ours` -> what that gives, and the Credit"""
    with ours(job) as credit:
        return A.learn(job, *rest), credit


def number(x):
    return "" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x)


def train(stem, text):
    job = json.loads(text)
    with ours(job) as credit:
        B.train(stem, text)
    with open(stem + "-credit.csv", "w") as f:
        f.write("t,seed,spread" + ",gap" * credit.exact + "\n" + "".join(",".join(map(number, r if credit.exact else r[:3])) + "\n" for r in credit.rows))
    m = json.load(open(stem + ".json")) | {k: job[k] for k in ("credit", "stop")}
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert len(sys.argv) == 3 and C.HOME.name == "t100", __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
