"""Topic 98, "Does the weak pull's run foretell what the strong pull will bring?": the trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch; `check`, `left` and `status` run with any)

Plan: research_topics_14/98-does-a-weak-pulls-run-foretell-the-strong-pull.md in claude-scratch. The reading is the coordinator's (t98_sum.py and what follows it).

    python t98_run.py again [20|22]       first of all: topic 72's stored network (pull 0.045, seeds 1 and 2) on one game of each kind once more with this driver, a run of 1,000 passes ended after pass 100 -> HOME/again, the policies of pass 100
                                          bit for bit. HOME/again/holds is written if both are the same. Nothing else trains before that
    python t98_run.py tables 20|22        the tables that are missing in this processor's half of the games
    python t98_run.py nets 20|22          the networks that are missing in this processor's half, game by game, P then S. Refused unless HOME/GO is there, which only the coordinator makes
    python t98_run.py check [tables|nets] every part (of all 48, or of these) is there, whole, finite, its probabilities sum to 1, the settings in its .json are the ones below, its index is complete, payoffs have a range of 2. Trains nothing, reads no error
    python t98_run.py left                what is missing and what it will cost, by topic 72's core-seconds
    python t98_run.py status

PARTS. Everything as stored for topic 72 (two seeds side by side, 1,000 passes, 49,880 games a pass, share 0.05, averages 0.99 from pass 200, a copy every 100 passes, the rate from 0.001, table 0.003333, to a tenth) but
  T01  table, pull 0.1, seeds 1 and 2;    P  network, pull 0.045, seeds 3 and 4;    S  network, pull 0.1, seeds 3 and 4
HOME/parts/GAME-T01, -P, -S with .f64, .json, .pt, .csv (written last) as topic 72's. Its games and parts are read where they lie and never written. The trainer is topic 61's in t71/bin, unchanged (its hashes are looked at before each command that
trains), called through t71_learn.py's hook, which lets the lock go for a moment about every minute.

TWO PROCESSES at most, one on logical processor 20 under lock20, one on 22 under lock22, each with a half of the games of its own (every second game of each kind). HOME/STOP is looked for before each part and before every pass; nothing of a part that
was stopped is written. Core-seconds go to HOME/cpu.jsonl under a small lock of its own, as two processes write there; 1,980 at most, and as one of them can't see what the other hasn't counted yet, each keeps 55 clear. A table over 30 or a network over
55 core-seconds ends the program (code 4). No error or level of any player is read or printed anywhere here.
"""

import array
import contextlib
import json
import math
import msvcrt
import sys
import time
import zipfile

sys.dont_write_bytecode = True
import t71_core as C
import t72_core as K

CORES, MOST, CLEAR = (20, 22), 1980, 55
C.BUDGET["t98"] = MOST - CLEAR
C.use("t98")
STORED, PARTS = C.DATA / "t72", C.HOME / "parts"
SAME = "share:0.05,games:49880,avg:0.99,avg_from:200"
OLD = f"alpha:0.045,{SAME}"                                                 # t71_learn.BOT, topic 72's setting
ARMS = {"T01": ("table", 0.1, (1, 2), f"kind:table,alpha:0.1,{SAME}"), "P": ("net", 0.045, (3, 4), OLD), "S": ("net", 0.1, (3, 4), f"alpha:0.1,{SAME}")}      # player, pull, seeds, setting
STAGES = {"tables": ("T01",), "nets": ("P", "S")}
KINDS = {"K3": (28120, 54492, 54858, 67190, 70745, 89593, 93884, 98152), "D3": (30727, 45350, 56246, 64134, 64991, 71988, 96749, 98223)}
AGAIN = (("K3", 54492), ("D3", 64991))
PRICE = {("K3", "table"): 18, ("D3", "table"): 22, ("K3", "net"): 34, ("D3", "net"): 41}      # core-seconds of topic 72's parts, rounded up
LIMIT = {"table": 30, "net": 55}
PASSES, KEPT = 1000, range(100, 1001, 100)
TRAINER = ("t29_learn.py", "t45_learn.py", "t69_learn.py")


# ---------------------------------------------------------------- the machine: a processor by argument, and one count for two processes


def on(core):
    """Before t71_learn.py is imported, which hands the processor on to the trainer"""
    core = int(core)
    assert core in CORES and "t71_learn" not in sys.modules
    C.CORE, C.LOCK = core, C.DATA / f"lock{core}"


@contextlib.contextmanager
def counting():
    C.HOME.mkdir(parents=True, exist_ok=True)
    with open(C.HOME / "cpu.lock", "a+b") as f:
        while True:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.02)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


_note, _spent = C.note, C.spent


def note(what):
    with counting():
        return _note(f"{what} [{C.CORE}]")


def spent():
    with counting():
        return _spent()


C.note, C.spent = note, spent                                               # t71_core.py's own functions look them up at each call


# ---------------------------------------------------------------- games and parts


def games(core=None):
    """[(kind, seed, name)], poker and dice in turn; with a processor its half"""
    name = {(k, s): g for k in KINDS for _, s, g in K.chosen(k)}
    assert all(tuple(sorted(s for k, s in name if k == kind)) == seeds for kind, seeds in KINDS.items())
    x = [(k, KINDS[k][i], name[k, KINDS[k][i]]) for i in range(8) for k in KINDS]
    return [g for g in x if core is None or CORES[KINDS[g[0]].index(g[1]) % 2] == int(core)]


def file(game):
    return STORED / "games" / f"{C.file_of(game)}.json"


def stem(game, arm):
    return PARTS / f"{C.file_of(game)}-{arm}"


def with_end(s, end):
    return s.with_name(s.name + end)


def there(s):
    return with_end(s, ".csv").exists()                                     # written last


def missing(stage, core=None):
    """Game by game, a game's arms one after the other"""
    return [(k, s, g, a) for k, s, g in games(core) for a in STAGES[stage] if not there(stem(g, a))]


def price(jobs):
    return sum(PRICE[k, ARMS[a][0]] for k, _, _, a in jobs)


# ---------------------------------------------------------------- training


def trainer():
    """t71_learn.py with the pinned trainer, and the look for STOP before every pass"""
    import t71_learn as L
    pinned = dict(reversed(x.split(" *")) for x in (C.BIN / "sha256.txt").read_text().splitlines())
    assert all(C.sha(C.BIN / n) == pinned[n] for n in TRAINER), "the trainer in t71/bin has changed"
    assert L.BOT == OLD and L.PASSES == PASSES and C.TOPIC == "t98"
    for player, pull, _, setting in ARMS.values():
        o = L.T.N.options(f"x={setting}")[1]
        assert settings_hold(o, player, pull), o

    def look(o, t):
        x = L.between(o, t)
        if (C.HOME / "STOP").exists():
            C.leave_if_quiet()                                              # says so and ends the program; the trainer writes a part's files only after the last pass
        return x

    L.T.N.eased = look
    return L


def settings_hold(o, player, pull):
    """A part's settings are topic 72's but for the pull"""
    want = dict(kind=player, alpha=pull, alpha_end=pull, share=0.05, share_end=0.05, games=49880, avg=0.99, avg_from=200, every=100, rate=0.003333 if player == "table" else 0.001, end=0.1, fall=0, last_copy=0, width=64, odd=0.0, foe=0.0, noise=1, noisy="all",
                value="shared", layers="shared", scale="each", norm=1.0, clip=0.2, ref="own", double=0)
    return all(o[k] == v for k, v in want.items())


def train(L, game, out, variant, seeds, seconds, most, stop=0):
    out.parent.mkdir(parents=True, exist_ok=True)
    L.TURN.piece(seconds)
    if there(out):                                                          # made by another process while this one waited for the lock
        return
    L.STAMPS.clear()
    begun, wall = time.process_time(), time.time()
    L.T.train(str(out), str(file(game)), ",".join(map(str, seeds)), PASSES, variant, stop)
    used = time.process_time() - begun
    C.note(f"{out.parent.name}/{out.name}")
    print(f"  {time.strftime('%H:%M:%S')} {out.parent.name}/{out.name}: {used:.1f} core-seconds, {time.time() - wall:.0f} s", flush=True)
    if used > most:
        print(f"STOP: over {most} core-seconds for this part; tell the coordinator", flush=True)
        sys.exit(4)


def again():
    L, ok = trainer(), []
    (C.HOME / "again/holds").unlink(missing_ok=True)
    for kind, seed in AGAIN:
        game = next(g for k, s, g in games() if (k, s) == (kind, seed))
        out = C.HOME / "again" / f"{C.file_of(game)}-net"
        with_end(out, ".csv").unlink(missing_ok=True)
        train(L, game, out, f"net={OLD}", (1, 2), 6, LIMIT["net"] / 5, stop=100)
        good, n, all_ = L.same(out, STORED / "parts" / out.name)
        ok.append(good and n == all_ == 2 and set(L.kept(out)) == {("net", 1, 100), ("net", 2, 100)})
        print(f"{'ok  ' if ok[-1] else 'FAIL'} topic 72's network on {game}: pass 100, {n} of {all_} policies compared, {'the same bit for bit' if good else 'NOT the same'}", flush=True)
    if all(ok):
        C.write(C.HOME / "again/holds", f"{time.strftime('%Y-%m-%d %H:%M:%S')} {', '.join(f'{k} {s}' for k, s in AGAIN)}: pass 100 of seeds 1 and 2 bit for bit topic 72's\n")
    return all(ok)


def run(stage, core):
    if not (C.HOME / "again/holds").exists():
        sys.exit("first `again`")
    if stage == "nets" and not (C.HOME / "GO").exists():
        sys.exit("refused: the networks wait for the coordinator's GO")
    todo = missing(stage, core)
    print(f"{stage}, processor {core}: {len(todo)} parts to do, about {price(todo)} core-seconds; {C.spent():.0f} of {MOST} spent so far", flush=True)
    if not todo:
        return
    L = trainer()
    for kind, _, game, arm in todo:
        player, _, seeds, setting = ARMS[arm]
        train(L, game, stem(game, arm), f"{arm}={setting}", seeds, PRICE[kind, player], LIMIT[player])
    L.TURN.end()
    print(f"{stage}, processor {core}: all {len(games(core)) * len(STAGES[stage])} parts are there; {C.spent():.0f} core-seconds", flush=True)


# ---------------------------------------------------------------- looking at the files


def faults(kind, seed, game, arm):
    """What is wrong with a part, in words; [] if nothing is"""
    s, (player, pull, seeds, setting) = stem(game, arm), ARMS[arm]
    if not there(s):
        return ["missing"]
    out, g, j = [], json.loads(file(game).read_text()), json.loads(with_end(s, ".json").read_text())
    places, moves = len(g["player"]), g["actions"]
    if not (g["game"] == j["game"] == game and (j["infosets"], j["actions"]) == (places, moves) == ((40, 3) if kind == "K3" else (192, 7))):
        out.append("another game")
    if abs(max(g["value"]) - min(g["value"]) - 2) > 1e-9:
        out.append("payoffs don't have a range of 2")
    if not (settings_hold(j["settings"], player, pull) and j["variant"] == f"{arm}={setting}" and (j["passes"], j["stop"]) == (PASSES, 0)):
        out.append("other settings")
    if j["index"] != [[w, x, t] for w, ts in (("net", KEPT), ("avg", KEPT[1:])) for t in ts for x in seeds]:
        out.append("index")
    x = array.array("d", with_end(s, ".f64").read_bytes())
    if len(x) != len(j["index"]) * places * moves:
        return [*out, "size of .f64"]
    if not all(map(math.isfinite, x)):
        return [*out, "not finite"]
    legal, off = [set(k) for k in g["legal"]], 0.0
    for i in range(0, len(x), moves):
        row, may = x[i:i + moves], legal[i // moves % places]
        off = max(off, abs(sum(row) - 1))
        if min(row) < 0 or any(p for k, p in enumerate(row) if k not in may):
            return [*out, "a chance under 0 or for a move that isn't there"]
    if off > 2e-6:                                                          # the policies are exponentials of single-precision logarithms
        out.append(f"probabilities off 1 by {off:.1e}")
    if not zipfile.is_zipfile(with_end(s, ".pt")) or zipfile.ZipFile(with_end(s, ".pt")).testzip():
        out.append(".pt")
    with open(with_end(s, ".csv")) as f:                                    # seeds and passes only
        rows = [y.split(",", 2)[:2] for y in f][1:]
    if rows != [[str(y), str(t)] for t in range(1, PASSES + 1) if t % 7 == 0 or t % 100 == 0 for y in seeds]:
        out.append("rows of .csv")
    twin = STORED / "parts" / f"{C.file_of(game)}-table" if arm == "T01" else stem(game, "S") if arm == "P" else stem(game, "P")      # the same seeds with the other pull
    if there(twin):
        n = 8 * len(seeds) * places * moves
        with open(with_end(s, ".f64"), "rb") as a, open(with_end(twin, ".f64"), "rb") as b:
            if a.read(n) == b.read(n):
                out.append("pass 100 is that of the other pull")
    return out


def check(stage=None):
    ok = []
    with C.lock(20):
        for name in [stage] if stage else STAGES:
            for arm in STAGES[name]:
                bad = {f"{k} {s}": x for k, s, g in games() if (x := faults(k, s, g, arm))}
                ok.append(not bad)
                print(f"{'ok  ' if ok[-1] else 'FAIL'} {arm}: {len(games()) - len(bad)} of {len(games())} parts whole, with the settings of the plan (pull {ARMS[arm][1]:g}, seeds {ARMS[arm][2]}, payoffs of range 2)" + "".join(f"\n     {k}: {', '.join(v)}" for k, v in bad.items()), flush=True)
    return all(ok)


def left():
    whole = 0
    for stage in STAGES:
        for core in CORES:
            x = missing(stage, core)
            whole += price(x)
            print(f"{stage:6} on {core}: {len(x):2} of {len(games(core)) * len(STAGES[stage])} parts missing, about {price(x)} core-seconds")
    print(f"{C.spent():.0f} core-seconds spent, about {C.spent() + whole:.0f} at the end; {MOST} at most")


def status():
    for arm in ARMS:
        print(f"{arm:3}: " + ", ".join(f"{kind} {sum(there(stem(g, arm)) for k, _, g in games() if k == kind)} of 8" for kind in KINDS))
    print("; ".join(f"{n} {'is there' if (C.HOME / n).exists() else 'is not there'}" for n in ("again/holds", "GO", "STOP")) + f"; {C.spent():.0f} of {MOST} core-seconds")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    fine = dict(again=rest in ([], ["20"], ["22"]), tables=rest in (["20"], ["22"]), nets=rest in (["20"], ["22"]), check=rest in ([], ["tables"], ["nets"]), left=not rest, status=not rest)
    if not fine.get(what):
        sys.exit(__doc__)
    if what in ("left", "status"):
        sys.exit(dict(left=left, status=status)[what]())
    on(rest[0] if rest and rest[0].isdigit() else 20)
    C.begin(f"{what} {' '.join(rest)}".strip())
    try:
        good = again() if what == "again" else check(*rest) if what == "check" else run(what, rest[0])
    finally:
        if "t71_learn" in sys.modules:
            sys.modules["t71_learn"].TURN.end()                             # the lock goes back, whatever happened
    sys.exit(good is False)
