"""Follow-ups F25 to F28 of batch 14: tests (C:/Users/Sam/.venvs/t29-torch). Started by b14_run.py under its lock, one section at a time. Prints no error or level of a player

    python b14_tests.py step-T        f26t: the jobs against the stored rivals' files; `eased` pass by pass; without a change of the pull (alpha_end 0.1) topic 94's stored L75 on 2-2-3 bit for bit up to pass 100; a schedule shortened to a step after pass 3: the pull in
                                      the loss on either side, the reference it goes to; STOP
    python b14_tests.py step-98       f26s: the same, against topic 98's stored S on one game of each kind that isn't among the seven
    python b14_tests.py lessons       f25: jobs; with 0 lesson rounds the stored L75 on 2-2-3 bit for bit up to pass 100; the lessons' aims against a plain loop at lambda 0.75
    python b14_tests.py rate          f27: jobs; pass 1's start, games and tosses are the stored rivals'; the rate in the first and the last pass, and how far the first step goes
    python b14_tests.py machine       two processes share a WHAT in a folder of their own, no part is made twice and none is left out; what is refused; and that `check` finds what is wrong with a part made from its rival's files
    python b14_tests.py check WHAT    what finished parts hold, beside their rivals
"""

import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
SECTION = sys.argv[1] if len(sys.argv) > 1 else ""
FAMILY = {"step-T": "T", "lessons": "T", "rate": "T", "step-98": "98"}.get(SECTION)
if FAMILY:
    sys.path.insert(0, f"{ROOT}b14/bin/{FAMILY}/bin")                       # the pinned copies come first, from here on
import b14_core as K
import torch

FAILED = []
# written by hand from the plan: what a part's settings have that its rival's haven't
CHANGES = {"L75-E": dict(fall=501, alpha_end=0.045), "SE": dict(fall=501, alpha_end=0.045), "L75-V": {}, "L75-H": dict(rate=0.003), "L0-H": dict(rate=0.003)}
RIVALS = {"L75-E": "L75", "SE": "S", "L75-V": "L75", "L75-H": "L75", "L0-H": "L0"}


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def policies(stem, m=None):
    """{(who, seed, pass): policy}"""
    m = m or meta(stem)
    x = torch.frombuffer(bytearray(open(f"{stem}.f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {(w, s, t): p for (w, s, t), p in zip(m["index"], x)}


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == m["index"][0][1]]
    return dict(zip(kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])))


def alike(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(alike(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(alike(x, y) for x, y in zip(a, b)) if isinstance(a, (list, tuple)) else a == b


def jobs(what, options):
    """The jobs beside what the stored rivals' files say they were trained with"""
    bad, names = [], []
    for p in K.parts(what):
        j, m, no = p["job"], meta(p["job"]["rival"]), []
        arm, rival = j["arm"], RIVALS[j["arm"]]
        want = m["settings"] | CHANGES[arm]
        got = options(j["variant"])[1]
        no += [f"settings {k}" for k in set(want) | set(got) if want.get(k) != got.get(k)]
        no += ["rival"] if not j["rival"].endswith(f"-{rival}") or p["stem"].name != os.path.basename(j["rival"])[:-len(rival)] + arm else []
        kept = sorted({t for w, s, t in m["index"]})
        seeds = sorted({s for w, s, t in m["index"]})
        if what == "f26s":
            no += [k for k, v in dict(seeds=(j["seeds"], seeds, [3, 4]), passes=(j["passes"], m["passes"], 1000), stop=(m["stop"], 0), kept=(kept, list(range(100, 1001, 100))), game=(json.load(open(j["game"]))["game"], m["game"])).items() if any(x != v[0] for x in v)]
        else:
            v = meta(j["rival"][:-len(rival)] + "V")["extra"]
            extra = {k: x for k, x in v.items() if k != "steps"} if arm == "L75-V" else None
            no += [k for k, v in dict(seeds=(j["seeds"], seeds, [1, 2]), passes=(j["passes"], m["passes"], 1000), kept=(j["keep"], kept), saved=(j["save"], [int(t) for t in m["states"]]), game=(j["game"], m["file"]), credit=(j["lambda"], m["lambda"], 0.0 if rival == "L0" else 0.75),
                                      aim=(j["lambda_value"], m["lambda_value"], j["lambda"]), extra=(j["extra"], extra), pull=(m["pull"], 0.1), coin=(m["coin"], 0.6)).items() if any(x != v[0] for x in v)]
            no += ["exact play"] if os.path.basename(j["exact"]) != os.path.basename(j["game"])[:-5] + ".pt" or not os.path.exists(j["exact"]) else []
        no += ["step"] if j["step"] != (500 if "fall" in CHANGES[arm] else None) else []
        names.append(p["stem"].name)
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    n = {"f26t": 8, "f26s": 7, "f25": 8, "f27": 16}[what]
    say("jobs", not bad and len(set(names)) == n, f"{len(names)} parts, each with its stored rival's game, seeds, passes, kept passes and settings but for {CHANGES[K.ARMS[what][0]] or 'the lessons, which are V' + chr(39) + 's'}" + "".join(f"; NOT {x}" for x in bad))


# ---------------------------------------------------------------- short runs in game T


class Ended(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies and the saved state: ends the training there"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Ended


def upto(B, job, last, **more):
    keep, seen, saved = {}, Until(last), {}
    try:
        B.A.learn(job | dict(keep=sorted({0, last}), save=[last]) | more, keep, {}, seen, {}, saved)
    except Ended:
        return keep, seen, saved
    raise AssertionError("it didn't stop")


def stored_100(B, job, name):
    """Up to pass 100 of 1,000 on 2-2-3 against topic 94's stored L75"""
    stem = f"{ROOT}t94/look/T-2_2_3-L75"
    m = meta(stem)
    old, seen_ = policies(stem, m), visits(stem, m)
    keep, seen, _ = upto(B, job, 100)
    same = all(torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate((1, 2))) and torch.equal(seen[100], seen_[100]) and not torch.equal(keep[0], keep[100])
    say("bit for bit", same, f"{name}: play at passes 0 and 100 of 1,000 on 2-2-3, seeds 1 and 2, and the visits up to pass 100 are {'bit for bit' if same else 'NOT'} those of topic 94's stored L75")


def pull_in(loss, legal, logits, spread, alpha, visits_):
    """The pull a loss has in it, for each run: what it adds times the spread, over the KL to a reference far enough away to be seen in single precision"""
    masked = -1e9
    other = torch.log_softmax(torch.where(legal, torch.randn(logits.shape, generator=torch.Generator().manual_seed(1)), masked), 2)
    with torch.no_grad():
        a, b = loss(other, alpha), loss(other, 0 * alpha)
        logp = torch.log_softmax(torch.where(legal, logits, masked), 2).double()
        kl = (visits_ * (logp.exp() * (logp - other)).masked_fill(~legal, 0).sum(2)).sum(1) / visits_.sum(1)
    return ((a - b) * spread / kl).tolist()


def table_of(eased, o, name):
    """What `eased` says in every pass of the real schedule"""
    x = [eased(o, t) for t in range(1, 1001)]
    say("the step", all(p == (0.1 if t <= 500 else 0.045) and s == 0.05 for t, (p, s) in enumerate(x, 1)) and o["every"] == 100, f"{name}: pull and share are {x[0]} in pass 1, {x[499]} in 500, {x[500]} in 501, {x[999]} in 1,000, and nothing else in between; copies after every {o['every']} passes, so after 500")


def around(found, refs, keep, plain, name):
    """found: {(pass, step): pull by run}. The shortened schedule: 0.1 up to pass 3, copies after 3 and 6, the step at pass 4"""
    side = lambda ps: [x for (t, _), v in found.items() if t in ps for x in v]      # noqa: E731
    before, after = side((1, 2, 3)), side((4, 5, 6))
    say("the pull in the loss", max(abs(x / 0.1 - 1) for x in before) < 1e-3 and max(abs(x / 0.045 - 1) for x in after) < 1e-3 and len(before) == len(after) == 12, f"{name}, a step after pass 3: measured in the first and last training step of each pass, both seeds: {min(before):.5f} to {max(before):.5f} in passes 1 to 3, {min(after):.5f} to {max(after):.5f} in 4 to 6")
    fresh = torch.equal(refs[4][0].double().exp(), keep[3]) and all(torch.equal(refs[t][0], refs[4][0]) for t in (5, 6)) and all(torch.equal(refs[t][0], refs[1][0]) for t in (2, 3)) and not torch.equal(refs[1][0], refs[4][0]) and all(s == 0.05 for _, s in refs.values())
    say("the reference", fresh, "the first pass with the new pull is the first one that is pulled to the play after pass 3; share 0.05 throughout")
    say("nothing before", torch.equal(keep[3], plain[3]) and not torch.equal(keep[4], plain[4]), "play after pass 3 is bit for bit that of a run without the step, after pass 4 it isn't")


def ends_with(f):
    try:
        f()
    except SystemExit as e:
        return e.code


def step_t():
    import b14_learn as B
    G, C = B.G, K.C94
    assert all(m.__file__.replace("\\", "/").startswith(f"{ROOT}b14/bin/T/bin/") for m in (B, B.A, B.C, G, B.A.T, B.A.R, B.A.L, B.A.N))
    jobs("f26t", G.options)
    job = K.job_t(C.LOOK, "L75-E")
    table_of(G.eased, G.options(job["variant"])[1], "in t94_trainer.py")
    stored_100(B, job | dict(variant=job["variant"].replace("alpha_end:0.045", "alpha_end:0.1")), "with the step but alpha_end 0.1")
    found, refs, count, loss_of, with_share = {}, {}, [0], G.loss_of, G.with_share

    def loss(game, model, old, toward, spread, alpha, batch, turned, brake):
        t, n = count[0] // 32 + 1, count[0] % 32
        count[0] += 1
        if n in (0, 31):
            found[t, n] = pull_in(lambda other, a: loss_of(game, model, old, other, spread, a, batch, turned, brake), game.legal, model()[0], spread, alpha, batch[2])
        return loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

    def share(game, copy, s):
        refs[len(refs) + 1] = copy.clone(), s
        return with_share(game, copy, s)
    short = job["variant"].replace("fall:501", "fall:4") + ",every:3"
    G.loss_of, G.with_share = loss, share
    try:
        keep, _, _ = upto(B, job | dict(variant=short), 6, keep=[0, 3, 4, 6])
    finally:
        G.loss_of, G.with_share = loss_of, with_share
    plain, _, _ = upto(B, job | dict(variant=short.replace(",fall:4,alpha_end:0.045", "")), 4, keep=[0, 3, 4])
    around(found, refs, keep, plain, "2-2-3")
    home, call = B.C.HOME, B.A.Watch.__call__
    with tempfile.TemporaryDirectory(dir=K.HOME / "tests") as d:
        passes, stem = [], pathlib.Path(d) / "x"

        def later(watch, t, played, **rest):
            passes.append(t)
            (pathlib.Path(d) / "STOP").touch() if t == 3 else None
            return call(watch, t, played, **rest)
        real = home == K.HOME
        B.C.HOME, B.A.Watch.__call__ = pathlib.Path(d), later
        try:
            code = ends_with(lambda: B.train(str(stem), json.dumps(job | dict(passes=20, keep=[0, 20], save=[20]))))
        finally:
            B.C.HOME, B.A.Watch.__call__ = home, call
        files = sorted(x.name for x in pathlib.Path(d).iterdir())
        say("STOP", real and code == 3 and passes == [1, 2, 3] and files == ["STOP"], f"looked for in b14; made in pass 3 of a part: ended in pass {passes[-1]} with code {code}, files of the part: {[x for x in files if x != 'STOP'] or 'none'}")


def step_98():
    import b14_learn98 as B
    T, N = B.T, B.T.N
    assert all(m.__file__.replace("\\", "/").startswith(f"{ROOT}b14/bin/98/bin/") for m in (B, T, N, N.L))
    jobs("f26s", N.options)
    table_of(N.eased, N.options(K.job_98("K3", 54492)["variant"])[1], "in topic 98's t45_learn.py")
    for kind, seed in (("K3", 54492), ("D3", 64991)):
        j = K.job_98(kind, seed)
        old = policies(j["rival"])
        _, _, _, keep, _, _ = T.run(j["game"], [3, 4], 1000, j["variant"].replace("alpha_end:0.045", "alpha_end:0.1"), 100)
        same = all(torch.equal(keep[100][r], old["net", s, 100]) for r, s in enumerate((3, 4)))
        say("bit for bit", same and set(keep) == {100}, f"with the step but alpha_end 0.1, {kind} {seed}: play at pass 100 of 1,000, seeds 3 and 4, is {'bit for bit' if same else 'NOT'} that of topic 98's stored S")
        found, refs, count, loss_of, with_share = {}, {}, [0], N.L.loss_of, N.with_share

        def loss(game, model, old, toward, spread, alpha, *batch):
            t, n = count[0] // 32 + 1, count[0] % 32
            count[0] += 1
            if n in (0, 31):
                found[t, n] = pull_in(lambda other, a: loss_of(game, model, old, other, spread, a, *batch), game.legal, model()[0], spread, alpha, batch[2])
            return loss_of(game, model, old, toward, spread, alpha, *batch)

        def share(game, copy, s):
            refs[len(refs) + 1] = copy.clone(), s
            return with_share(game, copy, s)
        short = j["variant"].replace("fall:501", "fall:4") + ",every:3"
        N.L.loss_of, N.with_share = loss, share
        try:
            _, _, _, keep, _, _ = T.run(j["game"], [3, 4], 1000, short, 6, keep_at=[3, 4, 6])
        finally:
            N.L.loss_of, N.with_share = loss_of, with_share
        _, _, _, plain, _, _ = T.run(j["game"], [3, 4], 1000, short.replace(",fall:4,alpha_end:0.045", ""), 4, keep_at=[3, 4])
        around(found, refs, keep, plain, f"{kind} {seed}")
    home, eased = B.HOME, N.eased
    with tempfile.TemporaryDirectory(dir=K.HOME / "tests") as d:
        passes = []

        def later(o, t):
            passes.append(t)
            (pathlib.Path(d) / "STOP").touch() if t == 3 else None
            return eased(o, t)
        real = home == K.HOME
        B.HOME, N.eased = pathlib.Path(d), later
        try:
            code = ends_with(lambda: B.train(str(pathlib.Path(d) / "x"), json.dumps(j | dict(passes=20))))
        finally:
            B.HOME, N.eased = home, eased
        files = sorted(x.name for x in pathlib.Path(d).iterdir())
        say("STOP", real and code == 3 and passes == [1, 2, 3] and files == ["STOP"], f"looked for in b14; made at the beginning of pass 3 of a part: ended there with code {code}, files of the part: {[x for x in files if x != 'STOP'] or 'none'}")


# ---------------------------------------------------------------- lessons


def slowly(ways, finals, coins, values, lam, empty_from):
    """Game after game, seat after seat: ways[row] a seat's own places in order. A toss is paid at each empty place, the result after the last one; the credit is the sum of the surprises from there on, each step further times lambda -> places, aims"""
    places, aims, games = [], [], len(coins)
    for row, way in enumerate(ways):
        side, number, pay = 1 if row < games else -1, 0, []
        for p in way:
            pay.append(side * coins[row % games][number] if p >= empty_from else 0.0)
            number += p >= empty_from
        pay[-1] += finals[row]
        surprise = [pay[k] + (values[way[k + 1]] if k + 1 < len(way) else 0.0) - values[way[k]] for k in range(len(way))]
        for k, p in enumerate(way):
            places.append(p)
            aims.append(math.fsum(lam ** (n - k) * surprise[n] for n in range(k, len(way))) + values[p])
    return places, torch.tensor(aims, dtype=torch.float64)


def lessons():
    import b14_learn as B
    A, C = B.A, K.C94
    jobs("f25", B.G.options)
    job = K.job_t(C.LOOK, "L75-V")
    asked, over, once = [], A.B.More.rounds_over, A.T.once
    stored_100(B, job | dict(extra=job["extra"] | dict(rounds=0)), "with 0 lesson rounds")
    zero = A.LAST["watch"].more.steps
    given = []

    def once_(game, values):
        asked.append((A.L.LAMBDA, game, values.clone()))
        return once(game, values)

    def rounds_over(self, t, *rest):
        given.append((t, list(self.past)))
        return over(self, t, *rest)
    A.T.once, A.B.More.rounds_over = once_, rounds_over
    try:
        upto(B, job, 20)
    finally:
        A.T.once, A.B.More.rounds_over = once, over
    steps = A.LAST["watch"].more.steps
    off, apart, order, n = 0.0, 0.0, True, 0
    for t in (11, 15, 20):
        for r in range(2):
            place, number, aim = given[1][1][t - 11][r]
            _, d, values = asked[4 * (t - 1) + 2 * r]
            ways = [[p for p in w if p >= 0] for w in torch.where(d.valid, d.infosets, -1).tolist()]
            for lam in (0.75, 0.0):
                places, plain = slowly(ways, d.final.double().tolist(), d.coins.double().tolist(), values.double().tolist(), lam, C.REAL)
                order = order and places == place.tolist()
                if lam:
                    off, n = max(off, (aim - plain).abs().max().item()), n + len(places)
                else:
                    apart = max(apart, (aim - plain).abs().max().item())
    say("the aims", {x[0] for x in asked} == {0.75} and [t for t, _ in given] == [10, 20] and [len(x) for _, x in given] == [10, 10] and order and off < 1e-5 and apart > 0.1,
        f"lambda 0.75 in every call for credit and aim; the lessons after pass 20 are given passes 11 to 20, and {n:,} aims of three of them are off a plain loop at lambda 0.75 by at most {off:.0e} (off one at lambda 0 by up to {apart:.2f})")
    say("the lessons", zero == 0 and steps == 1_280 and (A.B.C.HOLD, A.B.C.EACH, A.B.C.DICE, A.B.C.KINDS["ten"], job["extra"]["rounds"]) == (0.1, 125, 23_000, 10, 4), "V's own: every ten passes four rounds of 160 steps with 125 games each, 1,280 in 20 passes, KL 0.1 over the spread, shuffles 23,000 + seed")


# ---------------------------------------------------------------- rate


def rate():
    import b14_learn as B
    A, G, L, C = B.A, B.G, B.A.L, K.C94
    jobs("f27", G.options)
    bad = []
    for bet in ("2-2-3", "1-1-3", "1-3-4"):
        for arm in ("L75-H", "L0-H"):
            j = K.job_t(bet, arm)
            keep, _, _ = upto(B, j, 1)
            old, first = policies(j["rival"]), torch.load(j["rival"] + ".pt")["first"]
            now = A.LAST["watch"].first
            ok = all(torch.equal(keep[0][r], old["net", s, 0]) for r, s in enumerate((1, 2))) and alike(now, first) and len(first) == 2 and not torch.equal(keep[0], keep[1])
            bad += [] if ok else [f"{bet} {arm}"]
    say("pass 1", not bad, "on 2-2-3, 1-1-3 and 1-3-4, both arms: start, games and tosses are bit for bit the stored rival's" + "".join(f"; NOT {x}" for x in bad))
    rates, call, network, loss_of = [], A.Watch.__call__, L.Network, G.loss_of

    def call_(watch, t, played, **rest):
        rates.append((t, rest["rate"]))
        return call(watch, t, played, **rest)
    A.Watch.__call__ = call_
    try:
        upto(B, K.job_t("2-2-3", "L75-H"), 1)
        whole = list(rates)
        rates.clear()
        upto(B, K.job_t("2-2-3", "L75-H") | dict(passes=10), 10)
    finally:
        A.Watch.__call__ = call
    far = {}
    for arm in ("L75-H", "L75"):
        models, weights = [], []

        class Seen(network):
            def __init__(self, *a):
                super().__init__(*a)
                models.append(self)

        def loss(*a):
            weights.append([p.detach().clone() for p in models[-1].parameters()]) if len(weights) < 2 else None
            return loss_of(*a)
        L.Network, G.loss_of = Seen, loss
        try:
            j = K.job_t("2-2-3", "L75-H")
            upto(B, j if arm == "L75-H" else j | dict(variant=j["variant"].replace(",rate:0.003", "")), 1)
        finally:
            L.Network, G.loss_of = network, loss_of
        far[arm] = torch.cat([(b - a).double().flatten() for a, b in zip(*weights)])
    ratio, most = (far["L75-H"].norm() / far["L75"].norm()).item(), {k: v.abs().max().item() for k, v in far.items()}
    say("the rate", whole == [(1, 0.003)] and rates[0] == (1, 0.003) and rates[-1][0] == 10 and abs(rates[-1][1] - 0.0003) < 1e-12 and abs(ratio - 3) < 1e-2 and abs(most["L75-H"] - 0.003) < 1e-5, f"{whole[0][1]:g} in pass 1 of 1,000; in a run of ten passes {rates[0][1]:g} in the first and {rates[-1][1]:.6g} in the last; "
        f"the first step moves a weight by {most['L75-H']:.6f} at most, the rival's by {most['L75']:.6f}, all weights together {ratio:.3f} times as far")


# ---------------------------------------------------------------- two processes, refusals, and the check itself


def moved(folder):
    """b14_run.py with everything it writes in another folder; nothing is trained"""
    import b14_run as R
    R.HOME = K.HOME = K.M.HOME = pathlib.Path(folder)
    R.allowed = lambda what: None

    class Job:
        noted = used = 0.0
        seconds = lambda self: self.used                                    # noqa: E731
    K.M.JOB, K.M.WHAT = Job(), "x"
    return R


def worker(folder, core):
    R = moved(folder)
    K.M.CORE = int(core)

    def make(what, family, stem, job, seconds):
        with open(R.HOME / f"made-{core}", "a") as f:
            f.write(stem.name + "\n")
        time.sleep(0.03 if core == "20" else 0.05)
        K.M.JOB.used += 1                                                   # one core-second
        R.M.note(f"{what}/{stem.name}")
        stem.parent.mkdir(exist_ok=True)
        K.with_end(stem, K.last_file(family)).touch()
    R.make = make
    while not (R.HOME / "begin").exists():
        time.sleep(0.005)
    for what in ("f27", "f26s"):
        R.train(what)


def machine():
    (K.HOME / "tests").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=K.HOME / "tests") as d:
        two = [subprocess.Popen([sys.executable, "-B", __file__, "worker", d, core], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for core in ("20", "22")]
        time.sleep(4)
        (pathlib.Path(d) / "begin").touch()
        said = [p.communicate()[0] for p in two]
        made = [(pathlib.Path(d) / f"made-{c}").read_text().split() for c in ("20", "22")]
        R = moved(d)
        every = [p["stem"].name for w in ("f27", "f26s") for p in K.parts(w)]
        lines = [r["what"].split(" [")[0].split("/")[1] for r in R.entries()]
        say("two processes", [p.returncode for p in two] == [0, 0] and sorted(made[0] + made[1]) == sorted(every) == sorted(lines) and min(map(len, made)) > 3 and abs(R.spent() - len(every)) < 1e-9, f"{len(every)} parts of two follow-ups, {len(made[0])} made by one and {len(made[1])} by the other, none twice, none left out, {len(lines)} lines in the count"
            + ("" if [p.returncode for p in two] == [0, 0] else "".join(said)[-1500:]))
        without = ends_with(lambda: R.go("f25"))
        price = R.price(K.parts("f25")[0])
        (pathlib.Path(d) / "cpu.jsonl").write_text(json.dumps(dict(at="", what="x", cpu=K.MOST - price + 1)) + "\n")
        over = ends_with(lambda: R.take("f25"))
        (pathlib.Path(d) / "cpu.jsonl").write_text(json.dumps(dict(at="", what="x", cpu=K.MOST - price - 50)) + "\n")
        n, _ = R.take("f25")
        R.freed(R.claims("f25"), n)
        hold = f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); import b14_tests as t; R = t.moved({d!r}); print(R.locked(R.claims('f26t'), 0), flush=True); sys.stdin.read()"
        other = subprocess.Popen([sys.executable, "-B", "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        held = other.stdout.readline().strip()
        both = ends_with(lambda: R.take("f25"))                             # the other one's part (74) counts, too
        other.kill()                                                        # that ends the starter of the environment's Python, which takes the real one with it a moment later
        begun, n2 = time.time(), None
        while n2 is None and time.time() - begun < 10:
            try:
                n2, _ = R.take("f25")
            except SystemExit:
                time.sleep(0.1)
        say("refusals", "GO-f25" in str(without) and "over 5400" in str(over) and n == n2 == 0 and held == "True" and "over 5400" in str(both), "no part without its GO; none that would cross the budget, by itself or together with the one another process is making; the claim of a process that was killed is free again")
        print(f"     (after {time.time() - begun:.1f} s)")
        for f in R.CLAIMS.values():
            f.close()
    with tempfile.TemporaryDirectory(dir=K.HOME.parents[1] if K.HOME.name != "b14" else K.HOME / "tests") as d:
        K.HOME = pathlib.Path(d)
        p = K.parts("f26t")[0]
        stem, rival = K.text(p["stem"]), p["job"]["rival"]
        p["stem"].parent.mkdir()
        for end in (".f64", ".csv", ".pt", "-seen.i64"):
            shutil.copyfile(rival + end, stem + end)
        m = meta(rival)
        json.dump(m, open(stem + ".json", "w"))
        plain = faults(p, "f26t")
        json.dump(m | {k: p["job"][k] for k in ("arm", "step", "rival", "differs", "variant")} | dict(settings=m["settings"] | CHANGES["L75-E"]), open(stem + ".json", "w"))
        copy = faults(p, "f26t")
        size, at = 8 * m["infosets"] * m["actions"], {tuple(k): i for i, k in enumerate(m["index"])}

        def swap(to, by):
            """The policy of `to` becomes that of `by`"""
            with open(rival + ".f64", "rb") as f, open(stem + ".f64", "r+b") as g:
                f.seek(size * at[by]); x = f.read(size)
                g.seek(size * at[to]); g.write(x)
        for who in ("net", "avg"):
            for s in (1, 2):
                swap((who, s, 600), (who, s, 700))
        good = faults(p, "f26t")
        swap(("avg", 2, 500), ("avg", 2, 400))
        bad = faults(p, "f26t")
        say("the check", len(plain) > 2 and copy == ["pass 600 is the rival's"] and good == [] and len(bad) == 1 and "('avg', 2, 500)" in bad[0], "of a part made from the rival's files: a mere copy is found by its settings, one with the right settings by pass 600; with another pass 600 it holds; with one policy of pass 500 changed that one is named" + ("" if good == [] else f". Found: {plain} {copy} {good} {bad}"))


# ---------------------------------------------------------------- finished parts


def finite(x):
    """Every tensor in it is finite"""
    if isinstance(x, torch.Tensor):
        return bool(torch.isfinite(x).all())
    return all(finite(y) for y in (x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else True


def rows_of(stem, n):
    """The first columns of the .csv alone: game, seed, pass. The readings behind them aren't looked at"""
    with open(f"{stem}.csv") as f:
        return [x.split(",", n)[:n] for x in f][1:]


def faults(p, what):
    """What is wrong with a part, in words"""
    j, stem, family, out = p["job"], K.text(p["stem"]), K.FAMILY[what], []
    if not K.there(p["stem"], family):
        return ["missing"]
    rival, arm = j["rival"], j["arm"]
    m, r = meta(stem), meta(rival)
    same = ["passes", "infosets", "actions", "index", "game"] + (["file", "lambda", "lambda_value", "coin", "pull", "states"] if family == "T" else ["stop", "inputs"])
    out += [f"{k} isn't the rival's" for k in same if m[k] != r[k]]
    out += ["settings"] if m["settings"] != r["settings"] | CHANGES[arm] else []
    out += ["description"] if any(m[k] != j[k] for k in ("arm", "step", "rival", "differs", "variant")) else []
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(json.load(open(j["game"]))["legal"]):
        legal[i, moves] = True
    if os.path.getsize(f"{stem}.f64") != os.path.getsize(f"{rival}.f64"):
        return [*out, "size of .f64"]
    new, old = policies(stem, m), policies(rival, r)
    x = torch.stack(list(new.values()))
    if not finite(x) or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5:
        out.append("not finite, or not chances that add up to 1")
    w, v = torch.load(f"{stem}.pt"), torch.load(f"{rival}.pt")
    out += [".pt isn't finite"] if not finite(w) else []
    columns = 5 if family == "T" else 2                                     # game,variant,passes,seed,t or seed,t
    out += ["rows of .csv"] if rows_of(stem, columns) != rows_of(rival, columns) else []
    if family == "T":
        out += ["start, games or tosses of pass 1"] if not alike(w["first"], v["first"]) or not all(torch.equal(new["net", s, 0], old["net", s, 0]) for s in j["seeds"]) else []
        steps = lambda a: {t: (y["steps"], y["extra"]["steps"] if "extra" in y else None) for t, y in a["at"].items()}      # noqa: E731
        out += ["steps"] if steps(w) != {t: (s, 64 * (t - t % 10) if arm == "L75-V" else None) for t, (s, _) in steps(v).items()} else []
        out += ["lessons"] if m.get("extra") != (j["extra"] | dict(steps=64_000) if j["extra"] else None) else []
        a, b = visits(stem, m), visits(rival, r)
    if j["step"]:
        early = [k for k in old if k[2] <= j["step"]]
        differ = [k for k in early if not torch.equal(new[k], old[k])]
        whos = {(w_, t) for w_, _, t in early}
        if family == "T":
            differ += [f"visits {t}" for t in a if t <= j["step"] and not torch.equal(a[t], b[t])] + [f"weights {t}" for t in w["at"] if t <= j["step"] and not alike(w["at"][t], v["at"][t])]
        out += [f"NOT bit for bit the rival's up to pass {j['step']}: {differ}"] if differ or len(whos) != (14 if family == "T" else 9) else []
        out += ["pass 600 is the rival's"] if any(torch.equal(new[who, s, 600], old[who, s, 600]) for who in ("net", "avg") for s in j["seeds"]) else []
    else:
        out += ["pass 100 is the rival's"] if any(torch.equal(new["net", s, 100], old["net", s, 100]) for s in j["seeds"]) else []
    return out


def check(what):
    rows = K.parts(what)
    bad = {p["stem"].name: x for p in rows if (x := faults(p, what))}
    told = f"every kept policy up to and including pass 500, latest and averaged{', the visits and the weights of pass 300' if what == 'f26t' else ''}, bit for bit the rival's, and pass 600 differs" if rows[0]["job"]["step"] else "start, games and tosses of pass 1 are the rival's, and pass 100 differs"
    say(what, not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole, finite, their chances add up to 1, their settings, kept passes and schedule are the plan's; {told}" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    {"step-T": step_t, "step-98": step_98, "lessons": lessons, "rate": rate, "machine": machine, "worker": worker, "check": check}[SECTION](*sys.argv[2:])
    sys.exit(bool(FAILED))
