"""Follow-up F15 of batch 11: tests and trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python b11_f15_run.py pin                 unchanged copies of t79/bin-split -> b11-f15/bin, with their hashes. Refused once a run is there
    python b11_f15_run.py test                the tests that must hold before the first run (below) -> tests/tested.json
    python b11_f15_run.py time dice|cards     60 passes of a whole piece on the used game -> tests/time-FAMILY.json. Both at once, as the runs will be
    python b11_f15_run.py price               the cost of everything -> price.json. Over ASK the runs refuse to start
    python b11_f15_run.py run dice|cards      the family's four pieces -> parts. Dice on logical processor 22, cards on 20, so both can run at once
    python b11_f15_run.py check               every part's settings, passes and seeds, and that all its numbers are finite and its policies sum to 1. Opens no file with an error in it
    python b11_f15_run.py left

A PIECE is one game with all nine runs, in one company or in two one after the other (b11_f15_core.WAYS). What is there is skipped. b11-f15/STOP ends a script between two pieces, never inside one. A piece isn't begun if it could cross the limit together with one that the other family may be running.
No result is printed, and none is read here.

TESTS. (1) In the company they are trained in, to pass 100 of 1,000, P and S (seed 1) are bit for bit what t79/parts has, and K what t79/split has: policy, weights, and every pass's KL as written there. S's seed 2 is looked at beside, without a say in
t79_split_learn.py: on dice it meets the clip's edge at pass 27 (b11_f15_core.py). (2) R, S's seed 2, RS and KS, each seed, are the same to the last digit in this company as with one other run beside them, 20 passes: every pass's KL, all weights and values.
(3) The trainer reads the arms' texts as the plan's numbers, and the check of written parts holds on topic 79's P, S1 and K; every written part is held against them again after its piece (and by `check`).
"""

import ctypes
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import b11_f15_core as F
from b11_f15_core import C, K

TESTED, PRICE, TOOK = F.TESTS / "tested.json", F.HOME / "price.json", F.HOME / "took.jsonl"
FILES, TRAINER = ("t29_learn.py", "t45_learn.py", "t76_learn.py", "t79_learn.py", "t79_split_learn.py"), K.HOME / "bin-split"
PAIRS = {"one": [((("R", 1), ("RS", 1)), (("KS", 1), ("S", 2)), (("RS", 2), ("KS", 2)))], "two": [((("R", 1), ("RS", 1)), (("S", 2), ("RS", 2))), ((("KS", 1), ("KS", 2)),)]}      # by company
TURN = C.Turn()


def hashes(folder):
    return dict(reversed(x.split(" *")) for x in (folder / "sha256.txt").read_text().splitlines())


def pinned():
    """The pinned files are what sha256.txt says, and topic 79's are still the same"""
    h = hashes(F.BIN)
    assert set(h) == set(FILES) and h == hashes(TRAINER) and all(C.sha(F.BIN / n) == x for n, x in h.items())
    return h


def pin():
    if F.PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    F.BIN.mkdir(parents=True, exist_ok=True)
    for n in (*FILES, "sha256.txt"):
        shutil.copyfile(TRAINER / n, F.BIN / n)
    pinned()
    print((F.BIN / "sha256.txt").read_text(), end="")


def learner():
    """The pinned trainer"""
    pinned()
    sys.path.insert(0, str(F.BIN))
    import t79_split_learn as S
    assert all(Path(m.__file__).resolve().parent == F.BIN.resolve() for m in (S, S.T, S.L, S.N, S.M))
    return S


def pause(t):
    """At the beginning of every pass: the lock is let go for a moment about every minute. STOP and quiet times wait for the end of the piece; only the hard limit doesn't"""
    if TURN.held and time.time() - TURN.begun > 55:
        usual, C.quiet = C.quiet, lambda seconds=0.0: None
        try:
            TURN.end()
            TURN.piece(50)
        finally:
            C.quiet = usual


def short(S, trainer, game, runs, stop):
    """The first passes of a training of 1,000 on a used game -> the trainer's own output, core-seconds"""
    TURN.piece(0.09 * stop * len(runs))
    X, begun = dict(t79_learn=S.T, t79_split_learn=S)[trainer], time.process_time()
    args = [S.L.Game(str(K.file(game))), [s for _, s in runs], F.PASSES, [X.options(F.ARMS[a][0]) for a, _ in runs]]
    if X is S:
        return X.learn(*args, stop, pause), time.process_time() - begun
    usual, seen = S.L.Network, []                                           # t79_learn.py gives out its weights every 100th pass only; `end` as the split's has it
    S.L.Network = lambda *a: seen.append(usual(*a)) or seen[-1]
    try:
        x = X.learn(*args, None, None, stop, pause)                         # no given weights, no tree of states
    finally:
        S.L.Network = usual
    assert len(seen) == 1
    return x | dict(end=[p.detach().clone() for p in seen[0].parameters()]), time.process_time() - begun


def raw(p):
    p = p.contiguous()
    return ctypes.string_at(p.data_ptr(), p.element_size() * p.numel())


def as_stored(torch, x, r, folder, arm, seed, game):
    """Run r at pass 100 against a stored part of topic 79 -> what holds"""
    s = K.stem(folder, game, arm)
    j = json.loads(Path(f"{s}.json").read_text())
    n, i = 8 * j["infosets"] * j["actions"], j["index"].index(["net", seed, 100])
    with open(f"{s}.f64", "rb") as f:
        f.seek(i * n)
        policy = f.read(n) == raw(x["net"][100][r])
    row, old = [q for _, q, t in j["index"] if t == 100].index(seed), torch.load(f"{s}.pt")["at"][100]["weights"]      # the stored arm's runs lie in this order
    new = x["weights"][100]
    weights = len(old) == x.get("moves", len(new)) and all(raw(a[row]) == raw(b[r]) for a, b in zip(old, new))
    kl = [(m["kl"], m["kl_of_the_brakes_optimum"]) for m in C.rows_of(f"{s}.moved.csv") if int(m["seed"]) == seed and int(m["t"]) <= 100]
    mine = [(f"{a:.6g}", "" if b is None else f"{b:.6g}") for q, _, _, a, b in x["moved"] if q == r]
    parts = next((t for t, (p, q) in enumerate(zip(kl, mine), 1) if p != q), None)
    return policy, weights, kl == mine and len(kl) == 100, parts, s.relative_to(C.DATA).as_posix()


def test():
    S, ok, took = learner(), [], {}
    torch = S.torch

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)

    # 3. the settings
    for trainer, arms in F.companies():
        for arm in arms:
            o = dict(t79_learn=S.T, t79_split_learn=S)[trainer].options(F.ARMS[arm][0])
            say(f"settings of {arm}", o == F.wanted(trainer, arm), f"{trainer}.py: " + ", ".join(f"{k} {o[k]}" for k in ("alpha", "rate", "clip", "brake", "own") if k in o))
    for family in F.FAMILIES:                                               # the check of written parts, tried on topic 79's
        for arm, trainer, seeds in (("P", "t79_learn", (1, 2)), ("S", "t79_learn", (1, 2)), ("K", "t79_split_learn", (1,))):
            try:
                verify(torch, F.used(family), arm, trainer, seeds)
                good = True
            except AssertionError as e:
                good = False
                print(repr(e))
            say(f"`check` on topic 79's {F.OLD[arm][1]}, {family}", good, "settings, seeds, passes, finite numbers, sums")
    # 1. side by side against topic 79's files
    for family in F.FAMILIES:
        game, took[family], by = F.used(family), 0.0, set()
        for trainer, arms in F.companies():
            runs = F.runs_of(arms)
            x, seconds = short(S, trainer, game, runs, 100)
            took[family] += seconds
            for arm, seed in runs:
                if arm not in F.OLD or (arm, seed) not in (("P", 1), ("S", 1), ("S", 2), ("K", 1)):
                    continue
                policy, weights, kl, parts, where = as_stored(torch, x, runs.index((arm, seed)), *F.OLD[arm], seed, game)
                word = lambda good, yes: yes if good else "NOT"             # noqa: E731
                text = f"to pass 100 among {len(runs)}: policy {word(policy, 'bit for bit')}, weights {word(weights, 'bit for bit')}, KL of 100 passes {word(kl, 'as written')}, as {where}"
                if (arm, seed) == ("S", 2) and trainer == "t79_split_learn" and parts:
                    print(f"beside, no test: {arm}, seed {seed}, {family}: {text}; the first pass that differs is {parts}", flush=True)
                else:
                    say(f"{arm}, seed {seed}, {family}", policy and weights and kl, text)
            by |= {tuple(m[3] for m in x["moved"] if m[0] == r) for r in range(len(runs))}
        say(f"nine different runs, {family}", len(by) == 9, f"{len(by)} different courses of KL; {took[family]:.1f} core-seconds for 100 passes")
    # 2. in their company and with one other
    for family in F.FAMILIES:
        game = F.used(family)
        for (trainer, arms), pairs in zip(F.companies(), PAIRS[F.WAY], strict=True):
            runs = F.runs_of(arms)
            x, _ = short(S, trainer, game, runs, 20)
            for pair in pairs:
                y, _ = short(S, trainer, game, pair, 20)
                for k, run in enumerate(pair):
                    r = runs.index(run)
                    kl = [m[3:] for m in x["moved"] if m[0] == r] == [m[3:] for m in y["moved"] if m[0] == k]
                    weights = all(raw(a[r]) == raw(b[k]) for a, b in zip(x["end"], y["end"], strict=True))
                    say(f"{run[0]}, seed {run[1]}, {family}", kl and weights and len(y["moved"]) == 40, f"20 passes among {len(runs)} and beside {pair[1 - k][0]} seed {pair[1 - k][1]} only: every pass's KL {'the same to the last digit' if kl else 'NOT the same'}, "
                        f"all weights {'bit for bit' if weights else 'NOT the same'}")
    TURN.end()
    C.write(TESTED, json.dumps(dict(go=all(ok), tests=len(ok), hold=sum(ok), way=F.WAY, bin=pinned(), took_100=took), indent=1))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def tested():
    x = json.loads(TESTED.read_text())
    assert x["go"] and x.get("way") == F.WAY and F.companies() and x["bin"] == pinned(), "the tests come first"
    return x


def time_(family):
    tested()
    S = learner()
    took = sum(short(S, trainer, F.used(family), F.runs_of(arms), 60)[1] for trainer, arms in F.companies())
    TURN.end()
    C.write(F.TESTS / f"time-{family}.json", json.dumps(dict(passes=60, cpu=took)))
    print(f"{family}: {took:.1f} core-seconds for 60 passes of a piece, {1000 * took / 60:.0f} ms a pass")


def pieces(family):
    return [g for g in F.fresh(family) if not all(K.there(F.stem(g, a)) for a in F.ARMS)]


def price():
    """The dearer of the two measurements, 3% more for reading and writing"""
    x = tested()["took_100"]
    each = {f: 1.03 * F.PASSES * max(x[f] / 100, json.loads((F.TESTS / f"time-{f}.json").read_text())["cpu"] / 60) for f in F.FAMILIES}
    todo = {f: len(pieces(f)) for f in F.FAMILIES}
    everything = C.spent() + sum(each[f] * todo[f] for f in F.FAMILIES)
    C.write(PRICE, json.dumps(dict(each=each, pieces=todo, spent=C.spent(), everything=everything), indent=1))
    print(f"core-seconds a piece: {', '.join(f'{f} {x:.0f}' for f, x in each.items())}; spent so far {C.spent():.0f}; everything {everything:.0f}, {everything / 3600:.2f} core-hours. To be told from {F.ASK}, hard stop at {F.MOST}: "
          f"{'OVER, stop and tell' if everything > F.ASK else 'go on'}")
    return everything <= F.ASK


def verify(torch, game, arm, trainer, old=None):
    """A written part: its settings, seeds and passes are the plan's, all numbers are finite, every policy sums to 1. Its .csv, which has errors in it, isn't opened. old: seeds of topic 79's part of the same arm, which is read instead; only there S is called S1"""
    s, seeds, name = F.stem(game, arm), F.ARMS[arm][1], arm
    if old:
        (folder, name), seeds = F.OLD[arm], old
        s = K.stem(folder, game, name)
    j = json.loads(Path(f"{s}.json").read_text())
    assert j["settings"] == F.wanted(trainer, arm) and (j["game"], j["variant"], j["passes"], j["stop"], j["arm"], j["start"]) == (game, F.ARMS[arm][0], F.PASSES, 0, name, None), s
    assert j["index"] == [[who, q, t] for who, t in F.INDEX for q in seeds], s
    x = torch.frombuffer(bytearray(Path(f"{s}.f64").read_bytes()), dtype=torch.float64).view(len(j["index"]), j["infosets"], j["actions"])
    assert bool(torch.isfinite(x).all()) and float(x.min()) >= 0 and float((x.sum(2) - 1).abs().max()) < 1e-5, s
    w = torch.load(f"{s}.pt")
    assert sorted(w["at"]) == list(range(100, 1001, 100)) and all(p.shape[0] == len(seeds) and bool(torch.isfinite(p).all()) for a in w["at"].values() for k in ("weights", "avg") if a[k] is not None for p in a[k]), s
    assert [t for t in w["at"] if w["at"][t]["avg"] is None] == [100], s
    return j["settings"]


def run(family):
    tested()
    p = json.loads(PRICE.read_text())
    assert p["everything"] <= F.ASK, "over the limit: the coordinator has to be told"
    S, other = learner(), next(f for f in F.FAMILIES if f != family)
    F.PARTS.mkdir(exist_ok=True)
    for game in F.fresh(family):
        assert game not in C.HELD
        if game not in pieces(family):
            continue
        if TURN.held:
            TURN.end()                                                      # notes what is used so far
        need = 1.08 * p["each"][family] + (1.08 * p["each"][other] if pieces(other) else 0) + 60
        if C.spent() + need > F.MOST:
            print(f"STOP: {C.spent():.0f} core-seconds are used; {C.file_of(game)} could cross {F.MOST}", flush=True)
            return False
        TURN.piece(p["each"][family])                                       # here b11-f15/STOP counts
        begun, wall = time.process_time(), time.time()
        for trainer, arms in F.companies():
            if all(K.there(F.stem(game, a)) for a in arms):
                continue
            X = dict(t79_learn=S.T, t79_split_learn=S)[trainer]
            X.train([str(F.stem(game, a)) for a in arms], str(F.file(game)), [list(F.ARMS[a][1]) for a in arms], F.PASSES, [F.ARMS[a][0] for a in arms], pause=pause, more=[dict(arm=a, start=None) for a in arms])
            for a in arms:
                verify(S.torch, game, a, trainer)
        took = time.process_time() - begun
        C.note(f"parts/{C.file_of(game)}")
        with open(TOOK, "a") as f:
            f.write(json.dumps(dict(game=game, cpu=round(took, 1), wall=round(time.time() - wall))) + "\n")
        print(f"  {time.strftime('%H:%M:%S')} {C.file_of(game)}: nine runs, settings as planned; {took:.0f} core-seconds, {time.time() - wall:.0f} s; {C.spent():.0f} in all", flush=True)
    TURN.end()
    print(f"{time.strftime('%H:%M:%S')} all of {family} is there", flush=True)
    return True


def check():
    torch, n = learner().torch, 0
    for game in F.fresh():
        TURN.piece(3)
        assert all(K.there(F.stem(game, a)) for a in F.ARMS), game
        settings = [verify(torch, game, a, trainer) for trainer, arms in F.companies() for a in arms]
        n += sum(len(q) for _, q in F.ARMS.values())
        assert len({json.dumps(s) for s in settings}) == len(F.ARMS)
    names = {p.name.split("-")[-1] for p in F.PARTS.iterdir()}
    want = {f"{a}{e}" for a in F.ARMS for e in (".csv", ".f64", ".json", ".moved.csv", ".pt")}
    assert names == want and len(list(F.PARTS.iterdir())) == 8 * len(want), names ^ want
    TURN.end()
    print(f"{8 * len(F.ARMS)} parts, {n} runs: settings, seeds and passes as planned, all numbers finite, every policy sums to 1")


def left():
    print(f"{C.spent():.0f} of {F.MOST} core-seconds;", ", ".join(f"{f}: {4 - len(pieces(f))} of 4 pieces there" for f in F.FAMILIES))


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    calls = dict(pin=pin, test=test, time=time_, price=price, run=run, check=check, left=left)
    if what not in calls or (what in ("time", "run")) != (len(rest) == 1 and rest[0] in F.CORES):
        sys.exit(__doc__)
    if what in ("test", "time", "run", "check"):
        F.begin(" ".join([what, *rest]), F.CORES[rest[0]] if rest else 22)
    sys.exit(calls[what](*rest) is False)
