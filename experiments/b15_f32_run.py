"""Follow-up F32 of batch 15, "Which push carries, the gain's or the pull's?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b15_f32_run.py pin             b15-f32/bin/96/bin: topic 101's pinned files as they are and b15_f32_learn.py, hashes in bin/sha256.txt. Stays as it is once a part is there
    python experiments/b15_f32_run.py tests [CORE]    see `trial` below, and a short part of both arms on the used bet 1-2 through the whole way -> tests/tested.json
    python experiments/b15_f32_run.py train CORE      the parts that are missing, on logical processor CORE (20 or 22). Refused without HOME/GO-f32, which the coordinator makes, and before the tests hold
    python experiments/b15_f32_run.py check [CORE]    what finished parts hold. Reads no error, lead or rise
    python experiments/b15_f32_run.py left | status

Plan and amendment 2: research_topics_15/follow-ups.md in claude-scratch; the reading is the coordinator's (b15_f32_recount.py). Both arms are topic 101's Loud with its factor 9 at few random's winning places split:
  GainLoud   the gain's sums count 9 times there, the pull once          PullLoud   the pull counts 9 times there, the gain once
Games, sets, start (phase 1's last weights), seeds, 200 passes and kept passes are topic 101's and are read where they lie; nothing is written into t101.
FOLDERS in HOME (b15-f32): bin, parts, tests, work-20 and work-22, cpu.jsonl, GO-f32, STOP. A PART'S FILES are topic 101's: parts/thin-1_6-GainLoud-1 and -2 with .f64, -seen.i64, .pt, .json, -steps.csv, .csv. In .json `loud_gain` and `loud_pull` are 9 and 1 or 1 and 9, `loud` is null.
The machine part is b14_run.py's: idle priority, one thread, lock20 or lock22 only while something computes, one count of core-seconds, STOP. At most 400 core-seconds in all, 150 of them for tests and checks.
"""

import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True
if sys.argv[1:] == ["torch", "trial"]:
    sys.path.insert(0, "F:/claude-hdd-scratch/rust_mc_cfr-lab/b15-f32/bin/96/bin")      # the pinned copies come first, from here on
import t101_core as Q                                                       # topic 101's jobs and paths. It moves batch 14's machine to t101; the next lines move it on, before b14_run.py takes it

K, M = Q.K, Q.M
HOME = M.DATA / "b15-f32"
ARMS = {"GainLoud": dict(loud_gain=9, loud_pull=1), "PullLoud": dict(loud_gain=1, loud_pull=9)}
ENDS = (".f64", "-seen.i64", ".pt", ".json", "-steps.csv", ".csv")


def job(bet, arm):
    return Q.job(bet, "Loud") | dict(arm=arm, loud=None, **ARMS[arm])


def stem(bet, arm, folder="parts"):
    return HOME / folder / f"thin-{Q._(bet)}-{arm}"


def differs(m, j, r):
    """What a part's .json has otherwise than its job; topic 101's list but for the loudness"""
    return usual(m | dict(loud=1), j, r) + [k for k in ("loud", "loud_gain", "loud_pull") if m.get(k, "missing") != j[k]]


usual, Q.differs = Q.differs, differs
K.HOME, K.MOST, K.TESTS = HOME, 400, 150
M.BUDGET["b15-f32"] = K.MOST
M.use("b15-f32")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
K.FAMILY, K.ARMS, K.PRICE = {"f32": "96"}, {"f32": tuple(ARMS)}, dict.fromkeys(ARMS, 16)
K.SOURCES = {"96": (Q.HOME / "bin/96/bin", None, ("b15_f32_learn.py",))}
K.parts = lambda what="f32": [dict(stem=stem(b, a), job=job(b, a), price=K.PRICE[a]) for b in Q.BETS for a in ARMS]
import b14_run as R

GO = HOME / "GO-f32"
assert R.HOME == HOME == M.HOME and R.TESTED.parent.parent == HOME
R.same_kind = lambda a, b: True


def wanted(family):
    """Topic 101's pinned files by the list beside them, which lies two folders up"""
    return {n.split("/")[-1]: h for n, h in R.hashes(Q.HOME / "bin/sha256.txt").items()}


R.wanted = wanted


def make(what, family, stem, job, seconds):
    """One training in a process of its own, made in work-CORE; its files go to their place when all are there, the .csv last"""
    R.pinned(family)
    work = HOME / f"work-{M.CORE}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    begun = time.time()
    p, cpu = R.child(f"{what}/{stem.name}", seconds, K.bin_of(family) / "b15_f32_learn.py", K.text(work / stem.name), json.dumps(job))
    if p.returncode:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(f"{time.strftime('%H:%M:%S')} {stem.name}: {p.stdout.strip()}; nothing of it was kept, start me again later" if p.returncode == 3 else f"{stem.name} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    stems = Q.by_seed(stem)
    wrong = [x for r, one in enumerate(stems) for x in differs(K.read(work / f"{one.name}.json"), job, r)]
    assert {x.name for x in work.iterdir()} == {x.name + e for x in stems for e in ENDS} and not wrong, f"{stem.name}: files or settings aren't what was asked for: {wrong}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for e in ENDS:
        for one in stems:
            os.replace(work / (one.name + e), K.with_end(one, e))
    work.rmdir()
    print(f"  {time.strftime('%H:%M:%S')} {what}/{stem.name}: {cpu:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


R.make = make


def section(name, seconds):
    if (now := R.early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {name} could cross the {K.TESTS} core-seconds of tests and checks ({now:.0f} so far): tell the coordinator")
    p, cpu = R.child(name, seconds, pathlib.Path(__file__).resolve(), "torch", name)
    out = p.stdout.rstrip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{cpu:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def tests():
    bin_, jobs, script = R.pinned("96"), R.jobs_of("f32"), pathlib.Path(__file__).resolve()
    done = [section("trial", 45)]
    for arm in ARMS:
        s = stem(Q.OLD, arm, "tests")
        for one in Q.by_seed(s):
            for e in ENDS:
                K.with_end(one, e).unlink(missing_ok=True)
        make("tests", "96", s, job(Q.OLD, arm) | dict(passes=25, keep=[0, 25]), 8)
    done.append(section("short", 10))
    ok = all(x for x, _ in done)
    M.write(R.TESTED, json.dumps(dict(f32=dict(ok=ok, at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=jobs, tests=M.sha(script), log=[x for _, x in done])), indent=1))
    print(f"tests: {'all hold' if ok else 'FAIL'}; {R.early():.0f} core-seconds for tests so far", flush=True)
    return ok


def train():
    R.train("f32")


def check():
    return section("check", 20)[0]


def status():
    t = K.read(R.TESTED) if R.TESTED.exists() else {}
    print(f"f32: {len(K.parts()) - len(R.missing('f32'))} of {len(K.parts())} parts; tests {'hold' if t.get('f32', {}).get('ok') else 'missing or failed'}; GO-f32 {'is' if GO.exists() else 'is not'} there, STOP {'is' if (HOME / 'STOP').exists() else 'is not'}; {M.spent():.0f} of {K.MOST} core-seconds")


# ---------------------------------------------------------------- with PyTorch, in a process of its own


def trial():
    """On 1-6, from topic 101's stored phase 1: with 9 and 9 its stored Loud, with 1 and 1 its stored FewRandom, bit for bit up to pass 25; the start; what the two factors do to the loss; STOP"""
    import torch
    import b15_f32_learn as F
    B, N = F.B, F.N
    assert all(os.path.samefile(os.path.dirname(m.__file__), K.bin_of("96")) for m in (F, B, B.T, N, B.L)) and B.HOME.name == HOME.name
    TT.torch, j = torch, job("1-6", "GainLoud")
    one = K.text(Q.first("1-6"))
    turn, first = TT.policies(one), torch.load(one + ".pt")["at"][300]["weights"]
    bad = []
    for times, like in (((9, 9), "Loud"), ((1, 1), "FewRandom")):
        kept = B.learn(j | dict(loud_gain=times[0], loud_pull=times[1], passes=25, keep=[0, 25]))[2]
        for r, s in enumerate(Q.SEEDS):
            old = f"{K.text(Q.stem('1-6', like))}-{s}"
            m = TT.load(old + ".json")
            same = torch.equal(kept["keep"][25][r], TT.policies(old, m)["net", s, 25]) and torch.equal(kept["kept_seen"][25][r:r + 1], TT.visits(old, m)[25]) and TT.alike([w[r:r + 1] for w in kept["kept_weights"][25]], torch.load(old + ".pt")["at"][25]["weights"])
            start = torch.equal(kept["keep"][0][r], turn["net", s, 300]) and TT.alike([w[r] for w in kept["kept_weights"][0]], [w[r] for w in first])
            bad += [f"{like}, seed {s}"] if not same else []
            bad += [f"the start, seed {s}"] if not start else []
    TT.say("bit for bit", not bad, "1-6, both seeds, 25 passes through the new loss: with 9 and 9 topic 101's stored Loud, with 1 and 1 its stored FewRandom, play, visits and weights; pass 0 is phase 1's last player, play and weights" + (f" NOT: {bad}" if bad else ""))

    inner, worst, n = N.loss_of, dict(sum=0.0, slope=0.0, gain=0.0, pull=0.0, differ=9.0), [0]

    def loss(game, model, old, toward, spread, alpha, batch, turned, brake):
        n[0] += 1
        if n[0] in (1, 40):                                                 # the first minibatch of pass 1 and one of pass 2
            with torch.no_grad():
                z, v = (x.clone() for x in model())
            usual, places = dict(F.TIMES), F.TIMES["gain"] > 1

            def at(gain, pull, alpha):
                F.TIMES.update(gain=torch.where(places, float(gain), 1.0), pull=torch.where(places, float(pull), 1.0))
                l, u = z.clone().requires_grad_(), v.clone().requires_grad_()
                x = inner(game, lambda: (l, u), old, toward, spread, alpha, batch, turned, brake)
                return x.detach(), torch.cat([y.flatten() for y in torch.autograd.grad(x.sum(), (l, u))])
            four = {k: at(*k, alpha) for k in ((9, 1), (1, 9), (9, 9), (1, 1))}
            none = {k: at(*k, 0 * alpha) for k in four}                     # without the pull only the gain's factor may count
            F.TIMES.update(usual)
            off = lambda a, b: ((a - b).abs().max() / b.abs().max()).item()      # noqa: E731
            worst["sum"] = max(worst["sum"], off(four[9, 1][0] + four[1, 9][0], four[9, 9][0] + four[1, 1][0]))
            worst["slope"] = max(worst["slope"], off(four[9, 1][1] + four[1, 9][1], four[9, 9][1] + four[1, 1][1]))
            worst["gain"] = max(worst["gain"], *(off(none[a][i], none[b][i]) for a, b in (((9, 1), (9, 9)), ((1, 9), (1, 1))) for i in (0, 1)))
            rest = [four[k][1] - none[k][1] for k in ((9, 1), (1, 1), (1, 9), (9, 9))]      # the pull's part: only its own factor may count
            worst["pull"] = max(worst["pull"], off(rest[0], rest[1]), off(rest[2], rest[3]))
            worst["differ"] = min(worst["differ"], off(none[9, 1][1], none[1, 1][1]), off(rest[2], rest[0]))
        return inner(game, model, old, toward, spread, alpha, batch, turned, brake)
    N.loss_of = loss
    try:
        B.learn(j | dict(variant=j["variant"] + ",double:1", passes=2, keep=[0, 2]))
    finally:
        N.loss_of = inner
    good = max(worst[k] for k in ("sum", "slope", "gain", "pull")) < 1e-10 and worst["differ"] > 0.1
    TT.say("the two factors", good, f"two real minibatches (passes 1 and 2) in double precision: (9, 1) and (1, 9) add up to (9, 9) and (1, 1), losses off by {worst['sum']:.0e}, slopes by {worst['slope']:.0e}; without the pull (9, 1) is (9, 9) and (1, 9) is (1, 1) ({worst['gain']:.0e}), and the pull's own part of the slope follows the second factor alone ({worst['pull']:.0e}); the two do differ")

    home, eased = B.HOME, N.eased
    with tempfile.TemporaryDirectory(dir=HOME / "tests") as d:
        passes, code = [], None

        def later(o, t):
            passes.append(t)
            (pathlib.Path(d) / "STOP").touch() if t == 3 else None
            return eased(o, t)
        B.HOME, N.eased = pathlib.Path(d), later
        try:
            F.train(K.text(pathlib.Path(d) / "x"), json.dumps(j | dict(passes=10, keep=[0, 10])))
        except SystemExit as e:
            code = e.code
        finally:
            B.HOME, N.eased = home, eased
        left_ = sorted(x.name for x in pathlib.Path(d).iterdir())
    TT.say("STOP", home.resolve() == HOME.resolve() and code == 3 and passes == [1, 2, 3] and left_ == ["STOP"], f"looked for in b15-f32; made at the beginning of pass 3: ended there with code {code} and no file")


def looked(rows, text):
    import torch
    TT.torch = torch
    bad = {p["stem"].name: x for p in rows if (x := TT.faults(p))}
    TT.say(text[0], not bad, f"{len(rows) - len(bad)} of {len(rows)} trainings, two seeds each, are whole and finite, with the settings, factors, winning places, kept passes and files asked for, 2,000 games a pass, chances that add up to 1, a log of all steps, no error written, and pass 0 is phase 1's last player bit for bit" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))
    return torch, not bad


def shorts():
    looked([dict(stem=stem(Q.OLD, a, "tests"), job=job(Q.OLD, a) | dict(passes=25, keep=[0, 25])) for a in ARMS], ("the whole way, 1-2, 25 passes",))


def checked():
    torch, whole = looked(K.parts(), ("f32",))
    if whole:
        same = []
        for b in Q.BETS:
            for s in Q.SEEDS:
                x = {a: TT.policies(f"{K.text(p)}-{s}")["net", s, 25] for a, p in {**{a: stem(b, a) for a in ARMS}, "Loud": Q.stem(b, "Loud"), "FewRandom": Q.stem(b, "FewRandom")}.items()}
                same += [f"{b} seed {s}: {a}, {c}" for a in x for c in x if a < c and torch.equal(x[a], x[c])]
        TT.say("four different arms", not same, "at pass 25 no two of GainLoud, PullLoud and topic 101's Loud and FewRandom play alike in any run" + (f" NOT: {same}" if same else ""))


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    if what == "torch":
        sys.argv = sys.argv[:1]
        import t101_tests as TT                                             # its helpers and `faults`
        dict(trial=trial, short=shorts, check=checked)[rest[0]]()
        sys.exit(bool(TT.FAILED))
    if what not in ("pin", "tests", "train", "check", "left", "status") or rest not in ([], ["20"], ["22"]) or what in ("pin", "left", "status") and rest or what == "train" and not rest:
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(dict(left=R.left, status=status)[what]())
    if what == "train" and not GO.exists():
        sys.exit("refused: the training waits for the coordinator's GO-f32")
    M.CORE = int(rest[0]) if rest else 22
    M.LOCK = M.DATA / f"lock{M.CORE}"
    M.begin(what)
    print(f"{time.strftime('%H:%M:%S')} b15-f32 {what}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = dict(pin=R.pin, tests=tests, train=train, check=check)[what]()
    sys.exit(good is False)
