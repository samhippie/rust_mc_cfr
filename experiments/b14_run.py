"""Follow-ups F25 to F28 of batch 14: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b14_run.py pin [T|98]          b14/bin: the rivals' pinned trainer files as they are and ours beside them, with bin/sha256.txt. A bin stays as it is once a part has been made with it
    python experiments/b14_run.py tests [WHAT ...]    b14_tests.py's sections for these follow-ups (all without a name), and a short part through the whole way -> tests/tested.json
    python experiments/b14_run.py train WHAT CORE     the parts of WHAT that are missing, on logical processor CORE (20 or 22). Two processes may share a WHAT. Refused without HOME/GO-WHAT, which the coordinator makes, and before the tests of WHAT hold
    python experiments/b14_run.py check WHAT [CORE]   what finished parts hold, against the stored rivals. Reads no error
    python experiments/b14_run.py left
    python experiments/b14_run.py status

WHAT: f26t f26s f25 f27. Arms, parts and files: b14_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, one thread, logical processor 20 under lock20 or 22 under lock22, no graphics card; its look at the quiet times of 26 December is off.
A PART is one process of its own, made in work-CORE and moved to its folder when it is whole. STOP in HOME is looked for before each part and once a pass; a stopped part leaves nothing.
TWO PROCESSES: a part is claimed by a lock on one byte of claims-WHAT.lock, which Windows takes back if the process dies. Claims, count (cpu.jsonl) and budget are looked at under one small lock, cpu.lock.
CORE-SECONDS: at most 5,400 in all; no part starts that would cross it together with the ones another process is making. Tests and checks: at most 400 of them. No error or level of any player is read or printed anywhere here.
"""

import contextlib
import hashlib
import json
import msvcrt
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import b14_core as K

M, HOME, HERE = K.M, K.HOME, K.M.ROOT / "experiments"
SHA, TESTED = HOME / "bin/sha256.txt", HOME / "tests/tested.json"
SECTIONS = {"f26t": (("step-T", 40), ("machine", 25)), "f26s": (("step-98", 40),), "f25": (("lessons", 40),), "f27": (("rate", 30),)}      # with their core-seconds at most


# ---------------------------------------------------------------- one count and one list of claims for two processes


DEEP = [0]


@contextlib.contextmanager
def counting():
    """The small lock; inside another one of this process it does nothing"""
    if DEEP[0]:
        yield
        return
    HOME.mkdir(parents=True, exist_ok=True)
    with open(HOME / "cpu.lock", "a+b") as f:
        while not locked(f, 0):
            time.sleep(0.02)
        DEEP[0] = 1
        try:
            yield
        finally:
            DEEP[0] = 0
            freed(f, 0)


def locked(f, at):
    f.seek(at)
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


def freed(f, at):
    f.seek(at)
    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


_note, _spent, CLAIMS = M.note, M.spent, {}


def note(what):
    with counting():
        return _note(f"{what} [{M.CORE}]")


def spent():
    with counting():
        return _spent()


M.note, M.spent = note, spent                                               # t71_core.py's own functions look them up at each call


def claims(what):
    if what not in CLAIMS:
        CLAIMS[what] = open(HOME / f"claims-{what}.lock", "a+b")
    return CLAIMS[what]


def entries():
    f = HOME / "cpu.jsonl"
    with counting():
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def early():
    """Core-seconds of everything that isn't a listed part or a `train`"""
    return sum(r["cpu"] for r in entries() if not r["what"].startswith(("train ", *(f"{w}/" for w in K.ARMS))))


def price(part):
    """The rival's, or the dearest of the same kind so far"""
    made = ((r["what"].split(" [")[0].split("/"), r["cpu"]) for r in entries())
    return max([part["price"], *(cpu for (what, *name), cpu in made if what in K.ARMS and name and same_kind(name[0], part["stem"].name))])


def same_kind(a, b):
    """T-1_1_3-L75-E: the arm; the two kinds of topic 98's games by their first letters"""
    of = lambda n: n.split("-", 2)[2] if n.startswith("T-") else n[:5]      # noqa: E731
    return of(a) == of(b)


# ---------------------------------------------------------------- the pinned files


def hashes(path):
    """{name: hash}; both ways of writing them, with ` *` and with two spaces"""
    return {x[64:].strip(" *"): x[:64] for x in path.read_text().splitlines()} if path.exists() else {}


def wanted(family):
    """{name: hash} of the old files, by the list that lies beside them where they come from"""
    source, some, _ = K.SOURCES[family]
    old = hashes(source / "sha256.txt")
    return {n: h for n, h in old.items() if n in (some or old)}


def pinned(family):
    """The bin is whole and unchanged -> {name: hash}"""
    now = {n.split("/")[-1]: h for n, h in hashes(SHA).items() if n.startswith(f"{family}/")}
    old, ours = wanted(family), K.SOURCES[family][2]
    assert set(now) == set(old) | set(ours) and all(now[n] == h for n, h in old.items()) and all(M.sha(K.bin_of(family) / n) == h for n, h in now.items()), f"bin/{family} has changed, or `pin` is missing"
    assert {x.name for x in K.bin_of(family).iterdir()} == set(now)
    return now


def pin(*families):
    for family in families or K.SOURCES:
        made = [p["stem"].name for w, f in K.FAMILY.items() if f == family for p in K.parts(w) if K.there(p["stem"], family)]
        if made:
            sys.exit(f"parts have been made with bin/{family} ({made[0]}); it stays")
        source, _, ours = K.SOURCES[family]
        to = K.bin_of(family)
        to.mkdir(parents=True, exist_ok=True)
        for n in wanted(family):
            shutil.copyfile(source / n, to / n)
        for n in ours:
            shutil.copyfile(HERE / n, to / n)
        lines = {n: h for n, h in hashes(SHA).items() if not n.startswith(f"{family}/")} | {f"{family}/bin/{n}": M.sha(to / n) for n in (*wanted(family), *ours)}
        M.write(SHA, "".join(f"{h}  {n}\n" for n, h in sorted(lines.items())))
        pinned(family)
    print(SHA.read_text(), end="")


# ---------------------------------------------------------------- one part


def child(what, seconds, script, *args):
    """One program with PyTorch under the lock -> how it ended, its core-seconds"""
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        return p, M.note(what)


def make(what, family, stem, job, seconds):
    """One part in a process of its own; its files go to their place when all are there, the one that marks it as finished last"""
    pinned(family)
    work = HOME / f"work-{M.CORE}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    begun = time.time()
    p, used = child(f"{what}/{stem.name}", seconds, K.bin_of(family) / K.SOURCES[family][2][0], K.text(work / stem.name), json.dumps(job))
    if p.returncode:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(f"{time.strftime('%H:%M:%S')} {stem.name}: {p.stdout.strip()}; nothing of it was kept, start me again later" if p.returncode == 3 else f"{stem.name} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    ends = {".f64", ".json", ".csv", ".pt"} | ({"-seen.i64"} if family == "T" else set()) | ({"-extra.csv"} if job.get("extra") else set())
    m = K.read(work / f"{stem.name}.json")
    assert {x.name for x in work.iterdir()} == {stem.name + e for e in ends} and all(m[k] == job[k] for k in ("arm", "step", "rival", "differs", "variant", "passes")), f"{stem.name}: files or settings aren't what was asked for"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for e in sorted(ends, key=lambda e: e == K.last_file(family)):
        os.replace(work / (stem.name + e), K.with_end(stem, e))
    work.rmdir()
    print(f"  {time.strftime('%H:%M:%S')} {what}/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


def take(what):
    """The next part that isn't there and that no other process has, claimed -> its number and itself, or None"""
    family = K.FAMILY[what]
    with counting():
        for n, p in enumerate(K.parts(what)):
            if K.there(p["stem"], family) or not locked(claims(what), n):
                continue
            others = 0.0
            for w in K.ARMS:
                for m, q in enumerate(K.parts(w)):
                    if (w, m) != (what, n) and not K.there(q["stem"], K.FAMILY[w]):
                        if locked(claims(w), m):
                            freed(claims(w), m)
                        else:
                            others += price(q)
            need = spent() + M.JOB.seconds() - M.JOB.noted + price(p) + others
            if need > K.MOST:
                freed(claims(what), n)
                sys.exit(f"STOP: with {p['stem'].name} the count would come to {need:.0f} core-seconds, over {K.MOST}: tell the coordinator")
            return n, p
    return None


def go(what):
    if not (HOME / f"GO-{what}").exists():
        sys.exit(f"refused: {what} waits for the coordinator's GO-{what}")


def jobs_of(what):
    return hashlib.sha256(json.dumps([[p["stem"].name, p["job"]] for p in K.parts(what)]).encode()).hexdigest()


def allowed(what):
    t = K.read(TESTED).get(what) if TESTED.exists() else None
    assert t and t["ok"] and t["bin"] == pinned(K.FAMILY[what]) and t["jobs"] == jobs_of(what), f"the tests of {what} come first"


def train(what):
    allowed(what)
    while x := take(what):
        n, p = x
        try:
            make(what, K.FAMILY[what], p["stem"], p["job"], price(p))
        finally:
            freed(claims(what), n)
    rest = missing(what)
    print(f"{what}: " + (f"all {len(K.parts(what))} parts are there" if not rest else f"{len(rest)} still being made by the other process: {', '.join(p['stem'].name for p in rest)}"))


# ---------------------------------------------------------------- tests, checks, counts


def section(what, seconds, *args):
    if (now := early() + M.JOB.seconds() - M.JOB.noted) + seconds > K.TESTS:
        sys.exit(f"STOP: {what} could cross the {K.TESTS} core-seconds of tests and checks ({now:.0f} so far): tell the coordinator")
    p, used = child(what, seconds, HERE / "b14_tests.py", *args)
    out = p.stdout.strip() + (p.stderr[-2500:] if p.returncode else "")
    print(out + f"   [{used:.1f} core-seconds]", flush=True)
    return p.returncode == 0, out


def short(what):
    """A part of a few passes on a bet or game used before, through `make`: its files, its .json, and that nothing is left in the work folder"""
    family = K.FAMILY[what]
    if family == "T":
        arm = K.ARMS[what][0]
        stem, job = HOME / "tests" / K.C94.name(K.C94.LOOK, arm), K.job_t(K.C94.LOOK, arm) | dict(passes=20, keep=[0, 20], save=[20])
        job["variant"] = job["variant"].replace("fall:501", "fall:11") + ",every:10"
    else:
        stem, job = HOME / "tests" / f"{K.file_98('K3', 54492)}-SE", K.job_98("K3", 54492) | dict(passes=100)
        job["variant"] = job["variant"].replace("fall:501", "fall:51") + ",every:10"
    for f in stem.parent.glob(stem.name + "[-.]*") if stem.parent.exists() else ():
        f.unlink()
    make("tests", family, stem, job, 12)
    ok = K.there(stem, family) and not (HOME / f"work-{M.CORE}").exists()
    line = f"{'ok  ' if ok else 'FAIL'} the whole way: {job['passes']} passes of {stem.name} made in a folder of its own and moved: {', '.join(sorted(f.name[len(stem.name):] for f in stem.parent.glob(stem.name + '[-.]*')))}"
    print(line, flush=True)
    return ok, line


def tests(*some):
    good = []
    for what in some or K.ARMS:
        bin_, jobs = pinned(K.FAMILY[what]), jobs_of(what)
        done = [short(what), *(section(f"tests {x}", s, x) for x, s in SECTIONS[what])]
        good.append(all(x for x, _ in done))
        all_ = K.read(TESTED) if TESTED.exists() else {}
        M.write(TESTED, json.dumps(all_ | {what: dict(ok=good[-1], at=time.strftime("%Y-%m-%d %H:%M:%S"), bin=bin_, jobs=jobs, tests=M.sha(HERE / "b14_tests.py"), log=[x for _, x in done])}, indent=1))
        print(f"tests of {what}: {'all hold' if good[-1] else 'FAIL'}", flush=True)
    return all(good)


def check(what):
    ok, _ = section(f"check {what}", 25, "check", what)
    return ok


def missing(what):
    return [p for p in K.parts(what) if not K.there(p["stem"], K.FAMILY[what])]


def left():
    whole = 0.0
    for what in K.ARMS:
        rest = missing(what)
        cost = sum(price(p) for p in rest)
        whole += cost
        print(f"{what:5}: {len(rest):2} of {len(K.parts(what)):2} parts missing, about {cost:.0f} core-seconds")
    print(f"{spent():.0f} core-seconds spent ({early():.0f} of them for tests and checks, {K.TESTS} at most), about {spent() + whole:.0f} at the end; {K.MOST} at most")


def status():
    tested = K.read(TESTED) if TESTED.exists() else {}
    for what in K.ARMS:
        n = len(K.parts(what))
        print(f"{what:5}: {n - len(missing(what))} of {n} parts; tests {'hold' if tested.get(what, {}).get('ok') else 'missing or failed'}; GO {'is' if (HOME / f'GO-{what}').exists() else 'is not'} there")
    print(f"STOP {'is' if (HOME / 'STOP').exists() else 'is not'} there; {spent():.0f} of {K.MOST} core-seconds")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    cores = ["20"], ["22"]
    fine = dict(pin=all(x in K.SOURCES for x in rest), tests=all(x in K.ARMS for x in rest), train=len(rest) == 2 and rest[0] in K.ARMS and rest[1:] in cores, check=len(rest) in (1, 2) and rest[0] in K.ARMS and (len(rest) == 1 or rest[1:] in cores), left=not rest, status=not rest)
    if not fine.get(what):
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(dict(left=left, status=status)[what]())
    if what == "train":
        go(rest[0])                                                         # refused before anything is started or counted
    M.CORE = int(rest.pop()) if what in ("train", "check") and len(rest) == 2 else 20
    M.LOCK = M.DATA / f"lock{M.CORE}"
    M.begin(f"{what} {' '.join(rest)}".strip())
    print(f"{time.strftime('%H:%M:%S')} b14 {what} {' '.join(rest)}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = dict(pin=pin, tests=tests, train=train, check=check)[what](*rest)
    sys.exit(good is False)
