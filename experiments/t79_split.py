"""Topic 79, amendment 16: which part of B helps? Tests and trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t79_split.py pin               this folder's t79_split_learn.py and unchanged copies of t79/bin -> t79/bin-split, with their hashes. Refused once a run is there
    python t79_split.py test              the tests that must hold before the first run (below) -> t79/tests/tested-split.json
    python t79_split.py run dice|cards    K and V on the family's four fresh games, seed 1, 1,000 passes -> t79/split/GAME-K.* and GAME-V.*, in the formats of t79/parts. Dice on logical processor 22, cards on 20, so both can run at once

  K   the brake: no clip, brake 4, rate 0.003 as chosen with it; values on the moves' network, as P
  V   the values: a network of their own, the gradient limit for each network alone; clip 0.2 and rate 0.001, as P

A PIECE is one game with K and V side by side, 175 to 220 core-seconds. What is there is skipped. t79/STOP ends a script between two pieces, never inside one. A piece isn't begun if it could cross the limit, together with one that the other family
may be running. No result is printed.

TESTS. (1) B and P in one company are bit for bit what t79/parts has (seed 1, to pass 100): policy, weights, and every pass's KL as written there. (2) K and V in one piece are the same to the last digit as K alone and V alone. (3) The first gradient:
K's has a value part on the moves' network and V's has none, V's own value network gets one and K's gets exactly 0; after the passes K's own value network and V's unused value output are still at their start.
A SINGLE RUN BY ITSELF: PyTorch works out a layer with one output another way then, up to 3e-8 off. Test 2 failed on that at first (t79/tests/split-first-version.log); t79_split_learn.py now takes the way of several runs always. t79_learn.py does not:
B's gate (t79/gates, one seed by itself) ran on the other way. That is rounding only; every other run of B had two seeds or more side by side.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t79_core as K
from t79_core import C

import quiet_6v6

C.BUDGET["t79"] = 12_100                                                   # amendment 16's 11,880, raised on 2026-12-27 after the first two pieces; for these runs only
C.use("t79")
BIN, SPLIT, TESTED = K.HOME / "bin-split", K.HOME / "split", K.TESTS / "tested-split.json"
OLDER, NEW = ("t29_learn.py", "t45_learn.py", "t76_learn.py", "t79_learn.py"), "t79_split_learn.py"
ARMS = {"K": "rate:0.003,brake:4,clip:0", "V": "own:1"}
WHOLE = "rate:0.003,brake:4,clip:0,own:1"                                   # B
SEED, PRICE, CORES = 1, {"dice": 220, "cards": 180}, {"dice": 22, "cards": 20}      # core-seconds a piece, on the high side of the first ones
TURN = C.Turn()


def begin(what, core):
    """t79_core.begin for either processor"""
    C.CORE, C.LOCK = core, C.DATA / f"lock{core}"
    os.environ["T51_CORE"] = str(core)
    C.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {core}; {C.spent():.0f} core-seconds of {C.MOST:.0f} so far", flush=True)


def pause(t):
    """At the beginning of every pass: the lock is let go for a moment about every minute. STOP waits for the end of the piece"""
    if TURN.held and time.time() - TURN.begun > 55:
        usual, C.quiet = C.quiet, quiet_6v6.busy
        try:
            TURN.end()
            TURN.piece(50)
        finally:
            C.quiet = usual


def pin():
    if SPLIT.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    old = dict(reversed(x.split(" *")) for x in (K.BIN / "sha256.txt").read_text().splitlines())
    for n in OLDER:
        shutil.copyfile(K.BIN / n, BIN / n)
        assert C.sha(BIN / n) == old[n], n
    shutil.copyfile(Path(__file__).resolve().parent / NEW, BIN / NEW)
    C.write(BIN / "sha256.txt", "".join(f"{C.sha(BIN / n)} *{n}\n" for n in (*OLDER, NEW)))
    print((BIN / "sha256.txt").read_text(), end="")


def learner():
    """The pinned trainer"""
    for line in (BIN / "sha256.txt").read_text().splitlines():
        h, name = line.split(" *")
        assert C.sha(BIN / name) == h, name
    sys.path.insert(0, str(BIN))
    import t79_split_learn as S
    assert Path(S.__file__).resolve().parent == BIN.resolve() == Path(S.T.__file__).resolve().parent
    return S


def test():
    import ctypes
    S, ok = learner(), []
    torch, L = S.torch, S.L

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)

    def run(game, texts, stop):
        TURN.piece(0.2 * stop)
        return S.learn(L.Game(str(K.file(game))), [SEED] * len(texts), K.PASSES, [S.options(x) for x in texts], stop)

    raw = lambda p: ctypes.string_at(p.contiguous().data_ptr(), 8 * p.numel())      # noqa: E731
    games = {f: K.fresh(f)[0] for f in ("dice", "cards")}
    # 1. B and P in one company against t79/parts
    for family, game in games.items():
        x = run(game, [WHOLE, ""], 100)
        for r, arm in enumerate(("B-0.003-4", "P")):
            s = K.stem(K.PARTS, game, arm)
            j = json.loads(Path(f"{s}.json").read_text())
            n = 8 * j["infosets"] * j["actions"]
            i = j["index"].index(["net", SEED, 100])
            with open(f"{s}.f64", "rb") as f:
                f.seek(i * n)
                policy = f.read(n) == raw(x["net"][100][r])
            old = torch.load(f"{s}.pt")["at"][100]["weights"]
            row = [q for _, q, t in j["index"] if t == 100].index(SEED)     # the stored arm's runs lie in this order
            weights = len(old) == (len(x["end"]) if arm != "P" else x["moves"]) and all(torch.equal(a[row], b[r]) for a, b in zip(old, x["end"]))
            kl = [(m["kl"], m["kl_of_the_brakes_optimum"]) for m in C.rows_of(f"{s}.moved.csv") if int(m["seed"]) == SEED and int(m["t"]) <= 100]
            mine = [(f"{a:.6g}", "" if b is None else f"{b:.6g}") for q, _, _, a, b in x["moved"] if q == r]
            say(f"{arm}, {family}", policy and weights and kl == mine and len(kl) == 100, f"seed 1 to pass 100 beside {'P' if r == 0 else 'B'}: policy {'bit for bit' if policy else 'NOT'}, weights {'bit for bit' if weights else 'NOT'}, "
                f"KL of {len(kl)} passes {'as written' if kl == mine else 'NOT'}, as {s.relative_to(C.DATA).as_posix()}")
    # 2. in company and alone
    for family, game in games.items():
        x = run(game, list(ARMS.values()), 20)
        for r, (arm, text) in enumerate(ARMS.items()):
            y = run(game, [text], 20)
            kl = [m[3:] for m in x["moved"] if m[0] == r] == [m[3:] for m in y["moved"]]
            weights = all(torch.equal(a[r], b[0]) for a, b in zip(x["end"], y["end"]))
            say(f"{arm}, {family}", kl and weights, f"20 passes beside the other part and alone: every pass's KL and all weights {'the same to the last digit' if kl and weights else 'NOT the same'}")
    # 3. the first gradient, seen inside the trainer
    usual, model_of = S.T.loss_of, S.Both
    for family, game in games.items():
        seen = {}

        class Seen(model_of):
            def __init__(self, *a):
                super().__init__(*a)
                seen["model"] = self

        def spy(game_, logits, v, *rest):
            if "whole" not in seen:
                every = [p for net in seen["model"].nets() for p in net]
                seen["whole"] = torch.autograd.grad(usual(game_, logits, v, *rest).sum(), every, retain_graph=True)
                seen["blind"] = [torch.zeros_like(p) if g is None else g for p, g in zip(every, torch.autograd.grad(usual(game_, logits, v.detach(), *rest).sum(), every, retain_graph=True, allow_unused=True))]
            return usual(game_, logits, v, *rest)
        S.T.loss_of, S.Both = spy, Seen
        try:
            x = run(game, list(ARMS.values()), 5)
        finally:
            S.T.loss_of, S.Both = usual, model_of
        n, whole, blind = x["moves"], seen["whole"], seen["blind"]
        size = lambda gs, r: float(sum((g[r].double() ** 2).sum() for g in gs).sqrt())      # noqa: E731
        part = [size([a - b for a, b in zip(whole[:n], blind[:n])], r) for r in (0, 1)]
        trunk = size([whole[0] - blind[0]], 0)
        exact = all(torch.equal(a[1], b[1]) for a, b in zip(whole[:n], blind[:n]))
        say(f"K's first gradient, {family}", part[0] > 0 and trunk > 0, f"its value part on the moves' network has size {part[0]:.3g} beside {size(blind[:n], 0):.3g} for the rest; {trunk:.3g} of it in the first layer")
        say(f"V's first gradient, {family}", part[1] == 0 and exact and size(whole[n:], 1) > 0, f"no value part on the moves' network, exactly; on its own value network {size(whole[n:], 1):.3g}")
        still = all(torch.equal(a[0], b[0]) for a, b in list(zip(x["begin"], x["end"]))[n:]) and size(whole[n:], 0) == 0
        moved = all(not torch.equal(a[1], b[1]) for a, b in list(zip(x["begin"], x["end"]))[n:])
        say(f"K's own value network, {family}", still, "gradient exactly 0, and after 5 passes not a bit has moved")
        # the last layer's weights and biases: the value output is the last column
        output = [(a[1][..., -1], b[1][..., -1]) for a, b in list(zip(x["begin"], x["end"]))[:n] if a.shape[-1] == seen["model"].moves.biases[2].shape[-1]]
        say(f"V's two value outputs, {family}", moved and len(output) == 2 and all(torch.equal(a, b) for a, b in output), "after 5 passes the unused one on the moves' network is where it began, every layer of its own network has moved")
    TURN.end()
    C.write(TESTED, json.dumps(dict(go=all(ok), tests=len(ok), sha=C.sha(BIN / NEW)), indent=1))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def run(family):
    x = json.loads(TESTED.read_text())
    assert x["go"] and x["sha"] == C.sha(BIN / NEW), "the tests come first"
    S = learner()
    SPLIT.mkdir(exist_ok=True)
    for game in K.fresh(family):
        assert game not in C.HELD
        stems = [K.stem(SPLIT, game, a) for a in ARMS]
        if all(map(K.there, stems)):
            continue
        other = next(f for f in CORES if f != family)
        running = PRICE[other] if any(not K.there(K.stem(SPLIT, g, "V")) for g in K.fresh(other)) else 0
        if TURN.held:
            TURN.end()                                                      # notes what is used so far
        if C.spent() + PRICE[family] + running > C.MOST:
            print(f"STOP: {C.spent():.0f} core-seconds are used; {C.file_of(game)} could cross {C.MOST:.0f}", flush=True)
            return False
        TURN.piece(PRICE[family])                                           # here STOP counts
        begun, wall = time.process_time(), time.time()
        S.train([str(s) for s in stems], str(K.file(game)), [[SEED]] * 2, K.PASSES, list(ARMS.values()), pause, [dict(arm=a, start=None) for a in ARMS])
        took = time.process_time() - begun
        C.note(f"split/{C.file_of(game)}: K V")
        with open(SPLIT / "took.jsonl", "a") as f:
            f.write(json.dumps(dict(game=game, cpu=round(took, 1), wall=round(time.time() - wall))) + "\n")
        print(f"  {time.strftime('%H:%M:%S')} split/{C.file_of(game)}: K V: {took:.0f} core-seconds, {time.time() - wall:.0f} s; {C.spent():.0f} in all", flush=True)
    TURN.end()
    print(f"{time.strftime('%H:%M:%S')} all of {family} is there", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    if what == "pin":
        pin()
    elif what == "test":
        begin("split test", 22)
        sys.exit(test() is False)
    elif what == "run" and rest and rest[0] in CORES:
        begin(f"split run {rest[0]}", CORES[rest[0]])
        sys.exit(run(rest[0]) is False)
    else:
        sys.exit(__doc__)
