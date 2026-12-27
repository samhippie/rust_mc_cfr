"""Topic 95: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t95/bin, by t95_runs.py. Prints no result

    python t95_learn.py train JOB        a phase's job as t95_core.py's `job` gives it

COUNTS in a branch's .csv, from plays divided by their sum at every place (they come from 32-bit logs, so the sums are off 1 by about 1e-7, which would drown a first step's KL):
  gain, gain_300    what the play after pass t wins from the play before it, and from the play at 300: seat 0's winnings against the old one and seat 1's, exact, added, over the payoff range of 2
  kl_first, kl_last KL(new || old) after the pass's first and last step, old = the play before the pass: over places with two legal moves or more, weighted by how often a game of old against old comes by, over the sum of the weights
  error             exact error at t, over the payoff range, as the trainer's nash_conv
"""

import contextlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t95_core as C
BIN = C.text(C.HOME / "bin")
sys.path.insert(0, BIN)
os.environ.setdefault("T51_CORE", "22")
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import t95_trainer as G
import torch

N, L = V.N, V.L                                                             # N: topic 84's trainer as it was, for the tests alone
for m in (C, V, N, L, G):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__
assert G.L is L
FIRST = C.START + 1


# ---------------------------------------------------------------- the counts


def even_sum(logs):
    """A log-policy (places x moves) -> the policy in double precision, divided by its sum at every place"""
    p = logs.double().exp()
    return p / p.sum(1, keepdim=True)


def wins(game, new, old):
    """new, old: plans"""
    x, y = game.last
    return ((game.value * game.chance * (new[x] * old[y] - old[x] * new[y])).sum() / 2).item()


def visits(game, plan):
    return torch.zeros(game.NI, dtype=torch.float64).index_add_(0, game.d_infoset, game.reach(plan)[game.d_leaf])


def kl(game, new, old, weight):
    real = game.legal.sum(1) > 1
    each = torch.where(game.legal, new * (new.clamp_min(1e-300).log() - old.clamp_min(1e-300).log()), 0).sum(1)
    return ((weight * each)[real].sum() / weight[real].sum()).item()


# ---------------------------------------------------------------- the three phases


LONGEST = [0]


@contextlib.contextmanager
def watched():
    """LONGEST gets the places of the longest minibatch without its filling"""
    usual, LONGEST[0] = G.touched, 0

    def touched(*rest):
        for x in usual(*rest):
            LONGEST[0] = max(LONGEST[0], int((x[3] > 0).sum(1).max()))
            yield x
    G.touched = touched
    try:
        yield
    finally:
        G.touched = usual


def of_runs(state, runs):
    """The stored state's runs with these numbers, one after the other, each a copy of its own"""
    i = torch.tensor(runs)
    out = {k: state[k][i] for k in ("old", "values", "reference", "visited")} | {k: [x[i] for x in state[k]] for k in ("weights", "avg", "m", "v")}
    return out | dict(draws=[state["draws"][r].clone() for r in runs], steps=state["steps"], t=state["t"])


def go(game, job, seeds, **more):
    """Every run and every test that trains goes through here"""
    _, o = G.options(job["variant"])
    L.LAMBDA = job["lambda"]
    with watched():
        G.learn(game, seeds, job["passes"], o, None, torch.zeros(game.NI, dtype=torch.bool), schedule=C.SCHEDULE, pad=job["pad"], **more)
    assert L.LAMBDA == job["lambda"]
    return o


def player(job):
    game, keep, avg, saved = L.Game(job["game"]), {}, {}, {}
    o = go(game, job, job["seeds"], keep=keep, kept_avg=avg, keep_at=C.KEPT, save_at=[C.START], saved=saved)
    return game, o, keep, avg, saved[C.START] | dict(seeds=job["seeds"])


def groups(job):
    """A setting's runs, group by group -> what `branch` gives, joined in the runs' order, and each group's longest minibatch"""
    done, longest = [], []
    for multiples, pad in job["groups"]:
        while True:
            try:
                x = branch(job | dict(pad=pad), [(k, s) for k in multiples for s in job["seeds"]])
                break
            except ValueError as e:
                if e.args != ("pad",):
                    raise
                pad += pad // 2                                             # nothing is cut off: the whole group from pass 300 again
        done.append(x[:2] + ([r | dict(pad=pad) for r in x[2]],) + x[3:]); longest.append(LONGEST[0])
    rows = sorted((r for x in done for r in x[5]), key=lambda r: r[3])      # by pass; within a pass the runs stay in order
    return done[0][0], done[0][1], [r for x in done for r in x[2]], torch.cat([x[3] for x in done]), torch.cat([x[4] for x in done]), rows, longest


def branch(job, runs=None, falling=False, state=None, **more):
    """runs: (multiple, seed), those of the job's first group if none are given. falling: the usual fall times the multiple, for the tests. -> game, settings, runs, plays (runs x passes 300 to END), plays after a pass's first step, rows"""
    game, state = L.Game(job["game"]), state or torch.load(job["state"])
    runs = runs or [(k, s) for k in job["groups"][0][0] for s in job["seeds"]]
    usual = lambda t: C.usual(job["setting"], t)                            # noqa: E731
    rates = [k * usual(FIRST) for k, _ in runs]
    begin = of_runs(state, [state["seeds"].index(s) for _, s in runs])
    plays, firsts, rows = [begin["old"].double().exp()], [], []
    start = [even_sum(x) for x in begin["old"]]
    plans = [game.plan(p) for p in start]
    last, done = [(p, q, visits(game, q)) for p, q in zip(start, plans)], begin["steps"]
    for r, (k, s) in enumerate(runs):
        rows.append((s, k, rates[r], C.START, done, None, None, None, None, game.nash_conv(start[r])))
    each = 2 * G.options(job["variant"])[1]["batches"]

    def heard(t, before, early, now, rate):
        plays.append(now.double().exp()); firsts.append(early.double().exp())
        for r, (k, s) in enumerate(runs):
            old, plan, weight = last[r]
            new = even_sum(now[r])
            here = game.plan(new)
            rows.append((s, k, rate[r], t, done + each * (t - C.START), wins(game, here, plan), wins(game, here, plans[r]), kl(game, even_sum(early[r]), old, weight), kl(game, new, old, weight), game.nash_conv(new)))
            last[r] = new, here, visits(game, here)
    o = go(game, job, [s for _, s in runs], begin=begin, rates=(lambda t: [k * usual(t) for k, _ in runs]) if falling else (lambda t: rates), tell=heard, **more)
    return game, o, [dict(multiple=k, seed=s, rate=x) for (k, s), x in zip(runs, rates)], torch.stack(plays, 1), torch.stack(firsts, 1), rows


def long(job, state=None, keep_at=C.LONG):
    game, state = L.Game(job["game"]), state or torch.load(job["state"])
    usual = lambda t: C.usual("base", t)                                    # noqa: E731
    size = {n: 1.0 if x is None else x * job["border"] / usual(FIRST) for n, x in C.LONGS.items()}
    keep, avg, runs = {}, {}, [state["seeds"].index(s) for s in job["seeds"] for _ in size]
    o = go(game, job, [s for s in job["seeds"] for _ in size], begin=of_runs(state, runs), rates=lambda t: [x * usual(t) for x in size.values()], keep=keep, kept_avg=avg, keep_at=keep_at)
    return game, o, size, keep, avg


# ---------------------------------------------------------------- files


def table(path, head, rows):
    with open(path + ".tmp", "w") as f:
        f.write(head + "\n" + "".join(",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + "\n" for r in rows))
    os.replace(path + ".tmp", path)


def usual_files(stem, name, about, game, plays, rates=None):
    """plays: [((who, seed, t), policy)] -> .f64, .json, .csv"""
    V.write(stem + ".f64", torch.stack([p for _, p in plays]))
    with open(stem + ".json", "w") as f:
        json.dump(about | dict(infosets=game.NI, actions=game.A, index=[list(k) for k, _ in plays]), f)
    error = lambda p: game.nash_conv(p / p.sum(1, keepdim=True))            # noqa: E731
    even = error(game.legal.double())
    table(stem + ".csv", "game,setting,seed,who,t," + ("error,even" if rates is None else "rate,error"), [(about["game"], name, s, who, t, *((error(p), even) if rates is None else (rates(t), error(p)))) for (who, s, t), p in plays])


def train(text):
    job, clock = json.loads(text), time.process_time()
    name = C.file(job["bet"])
    about = {"game": name, "file": job["game"], "setting": job["setting"], "variant": job["variant"], "lambda": job["lambda"], "schedule": C.SCHEDULE}
    if job["phase"] == "players":
        game, o, keep, avg, state = player(job)
        stem = C.text(C.stem("players", job["bet"], job["setting"]))
        torch.save(state | dict(setting=job["setting"], game=name), stem + ".pt")
        usual_files(stem, job["setting"], about | dict(settings=o, passes=job["passes"], seconds=time.process_time() - clock), game, [((who, s, t), p[r]) for who, x in (("net", keep), ("avg", avg)) for t, p in x.items() for r, s in enumerate(job["seeds"])])
    elif job["phase"] == "branches":
        game, o, runs, plays, firsts, rows, longest = groups(job)
        stem = C.text(C.stem("branches", job["bet"], job["setting"]))
        V.write(stem + ".f64", plays); V.write(stem + "-first.f64", firsts)
        with open(stem + ".json", "w") as f:
            json.dump(about | dict(settings=o, start=C.START, usual=C.usual(job["setting"], FIRST), runs=runs, passes=list(range(C.START, C.END + 1)), first_passes=list(range(FIRST, C.END + 1)), shape=list(plays.shape), shape_first=list(firsts.shape), steps_a_pass=2 * o["batches"],
                                  games_a_minibatch=o["games"] // o["batches"], longest=longest, infosets=game.NI, actions=game.A, seconds=time.process_time() - clock), f)
        table(stem + ".csv", "game,setting,seed,multiple,rate,t,steps,gain,gain_300,kl_first,kl_last,error", [(name, job["setting"], *r) for r in rows])
    else:
        game, o, size, keep, avg = long(job)
        begin = V.policies(C.text(C.stem("players", job["bet"], "base")))
        for r, (n, k) in enumerate(size.items()):
            keep_, avg_ = ({C.START: begin[who, 1, C.START]} | {t: p[r] for t, p in x.items()} for who, x in (("net", keep), ("avg", avg)))
            usual_files(C.text(C.stem("long", job["bet"], n)), n, about | dict(setting=n, settings=o, passes=job["passes"], border=job["border"], times=k, start=C.START, pad=job["pad"], longest=LONGEST[0], seconds=time.process_time() - clock), game,
                        [((who, 1, t), p) for who, x in (("net", keep_), ("avg", avg_)) for t, p in x.items()], lambda t, k=k: k * C.usual("base", t))


if __name__ == "__main__":
    assert sys.argv[1] == "train" and len(sys.argv) == 3, __doc__
    train(sys.argv[2])
    print(f"cpu {time.process_time():.2f}")
