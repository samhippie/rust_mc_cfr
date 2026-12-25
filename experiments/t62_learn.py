"""Topic 62: the runs. One process does everything, one part after the other            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t62_learn.py test          the games in the trainer, the call of the trainer, the counts. Prints no result
    python t62_learn.py time          a few passes of a table and of a network, 5 and 10 seeds side by side, and the price of all parts. Keeps nothing
    python t62_learn.py run --go      what is missing of the 38 parts
    python t62_learn.py cause --go    the look at the cause, 8 parts more; refuses unless P1 holds in results/t62-verdicts.json
    python t62_learn.py long --go     amendment 19: a third of the rate over 3,000 passes, both pulls -> HOME/long
    python t62_learn.py again         two parts once more, compared bit for bit
    python t62_learn.py status

Plan and amendments: research_topics_7/62-the-question-seldom-asked.md in claude-scratch. Games: t62_games.py. Trainer: topic 55's pinned one (t55/bin), unchanged, called as t51_learn.train calls it.

A PART is one player on one game with one pull, all seeds side by side: HOME/parts/PLAYER-KIND-BLUFFS-PULL with
  .f64    the chance of action 1 (bluff or call) after every pass: seeds x passes x 4 places, doubles
  .i32    games played by leaf: seeds x passes x 10 leaves. Read off the counts the trainer hands to its own `sums` in the first round over a pass; no number of the training is changed (test)
  .csv    the trainer's readings (seed, pass, NashConv over the range, the advantages' spread, share of steps the norm cut, share of passes in which a ratio moved over 0.2); written last
  .json   settings, seeds, seconds
Every part takes the lock on lock20 for itself and lets it go. Nothing starts that would run into 15:15 to 16:45, and a part that gets there all the same ends itself without writing.
"""

import atexit
import contextlib
import ctypes
import datetime
import hashlib
import json
import math
import msvcrt
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ |= dict(T51_CORE="20", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import t62_games as G
import t55_learn as X                                                       # takes the trainer from t55/bin; sets idle priority, one thread, one logical processor
import torch

V, N, H, L = X.V, X.N, X.H, X.L
HOME, LOCK = G.HOME, G.HOME.parent / "lock20"
PASSES, MOST = 1000, 0.8 * 3600                                            # core-seconds; the plan stops at an hour
PULLS, FIVE, TEN = (0.045, 0.1), (1, 2, 3, 4, 5), tuple(range(1, 11))
QUIET, OVER = datetime.time(15, 15), datetime.time(16, 45)
PINNED = {"t29_learn.py": None, "t45_learn.py": None, "t46_learn.py": None, "t51_learn.py": None}
BEGUN = time.time()


# ---------------------------------------------------------------- the clock and the lock


def leave_if_quiet(seconds=0.0):
    """Ends the program if now or the next `seconds` touch the quiet time"""
    now = datetime.datetime.now()
    a, b = (datetime.datetime.combine(now.date(), t) for t in (QUIET, OVER))
    if now < b and now + datetime.timedelta(seconds=seconds) > a - datetime.timedelta(seconds=30):
        sys.exit(f"{now:%H:%M:%S}: nothing runs from {QUIET:%H:%M} to {OVER:%H:%M}; start me again after that")


@contextlib.contextmanager
def lock(seconds):
    """The exclusive lock on byte 0 of lock20, for work of about `seconds`"""
    with open(LOCK, "a+b") as f:
        while True:
            leave_if_quiet(1.5 * seconds)
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    time.sleep(1.5)                                                         # so that another one waiting for it gets a turn


# ---------------------------------------------------------------- the parts


def settings(player, pull, more=""):
    return f"kind:{player},alpha:{pull},share:0.05,games:{G.GAMES}" + more


def part(player, kind, bluffs, pull, more="", tag="", start=None):
    """start: `exact` begins with exact play, its values and, as the first copy, itself (tables only); None as always"""
    seeds = TEN if bluffs == 0.3 else FIVE
    stem = f"{player}-{kind}-{bluffs}-{pull}{tag}".replace(".", "p")
    return dict(stem=stem, player=player, kind=kind, bluffs=bluffs, pull=pull, seeds=seeds, start=start, settings=settings(player, pull, more))


def causes():
    """P1's cell with one thing changed (amendments 10 and 14)"""
    change = {"-third": (",rate:0.001111", None), "-common": (",scale:common", None), "-fromexact": ("", "exact"), "-common-fromexact": (",scale:common", "exact")}
    return [part("table", "same", 0.3, a, more, tag, start) for tag, (more, start) in change.items() for a in PULLS]


def longer():
    """The rate falls to a tenth over all 3,000 passes, a copy after every 100th as always"""
    return [part("table", "same", 0.3, a, ",rate:0.001111", "-third") | dict(passes=3000) for a in PULLS]


def parts():
    """In the order of the lines: tables for P1, P2, P4 and P5 first, then the networks"""
    order = (0.3, 10, 1, 300, 0.1)
    out = [part("table", "same", h, a) for h in order for a in PULLS]
    out += [part("table", k, 0.3, a) for k in ("cost96", "cost90", "cost33", "opposite") for a in PULLS]        # the last is P3's control, amendment 15
    return out + [part("net", k, h, a) for h in order for a in PULLS for k in ("same", "opposite")]


class Exactly:
    """Exact play, whatever pass is asked for. The trainer uses it for its extra columns alone"""

    def __init__(self, kind):
        x = torch.tensor(G.exact(kind), dtype=torch.float64)
        self.policy = torch.stack([1 - x, x], 1)

    def __getitem__(self, _):
        return self.policy


def train(p, passes=PASSES, watch=None):
    """One part -> policies (seeds x passes x places), games by leaf (seeds x passes x leaves), the trainer's rows. watch: gets the leaf counts of both rounds"""
    game, exact, o = L.Game(str(G.path(p["kind"], p["bluffs"]))), Exactly(p["kind"]), N.options("x=" + p["settings"])[1]
    R, keep, usual, calls, start = len(p["seeds"]), {}, N.sums, 0, None
    if p["start"] == "exact":                                               # logits and values of the table; both players' value of a place is what giving up or folding costs them
        assert p["player"] == "table"
        worth = [-G.KINDS[p["kind"]][c] for c in (0, 0, 1, 1)]
        start = [exact[0].log().float().repeat(R, 1, 1), torch.tensor(worth).repeat(R, 1)]
    played = torch.zeros(R, passes, game.L, dtype=torch.int32)

    def counting(game, adv, ret, weight, real):
        nonlocal calls
        r, turn, t = calls % R, calls // R % 2, calls // (2 * R)
        calls += 1
        if turn == 0:
            played[r, t] = weight.sum(1).to(torch.int32)
            if r == 0:
                leave_if_quiet()
        if watch is not None:
            watch.append((r, turn, t, weight.clone()))
        return usual(game, adv, ret, weight, real)

    N.sums = counting
    try:
        rows, _ = N.learn(game, list(p["seeds"]), passes, o, exact, N.mixed_infosets(game, exact[0]), keep, start=start, keep_at=range(1, passes + 1))
    finally:
        N.sums = usual
    assert calls == 2 * R * passes and sorted(keep) == list(range(1, passes + 1))
    return torch.stack([keep[t] for t in range(1, passes + 1)], 1)[..., 1].contiguous(), played, rows, o


def put(path, x):
    x = x.contiguous()
    with open(path, "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), x.numel() * x.element_size()))


def took():
    f = HOME / "took.json"
    return json.loads(f.read_text()) if f.exists() else {}


def price(p):
    """Core-seconds of a part, from `time`"""
    t = took()["ms"]
    return t[f"{p['player']}-{len(p['seeds'])}"] * p.get("passes", PASSES) / 1000


def do(p, folder="parts"):
    stem = HOME / folder / p["stem"]
    if Path(f"{stem}.csv").exists():
        return stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    with lock(price(p)):
        begun = time.process_time()
        passes = p.get("passes", PASSES)
        policy, played, rows, o = train(p, passes)
        sec = time.process_time() - begun
        assert torch.isfinite(policy).all() and (played.sum(2) == G.GAMES).all()
        put(f"{stem}.f64", policy)
        put(f"{stem}.i32", played)
        Path(f"{stem}.json").write_text(json.dumps(p | dict(passes=passes, all_settings=o, seconds=sec, written=time.strftime("%Y-%m-%d %H:%M:%S"))))
        at = [N.COLUMNS.split(",")[3:].index(c) for c in ("seed", "t", "level", "spread", "norm_bites", "moved20")]
        text = "seed,t,level,spread,norm_bites,moved20\n" + "".join(",".join(f"{r[k]:.17g}" if isinstance(r[k], float) else str(r[k]) for k in at) + "\n" for r in rows)
        Path(f"{stem}.tmp").write_text(text)
        os.replace(f"{stem}.tmp", f"{stem}.csv")
        (HOME / "took.json").write_text(json.dumps(took() | {f"{folder}/{p['stem']}": sec}, indent=0))
    print(f"  {time.strftime('%H:%M:%S')} {folder}/{p['stem']}: {len(p['seeds'])} seeds, {sec:.0f} core-seconds", flush=True)
    return stem


def spent():
    """Core-seconds of everything this topic has run, tests included"""
    return sum(json.loads(f.read_text())["cpu"] for f in (HOME / "cpu").glob("*.json"))


# ---------------------------------------------------------------- stages


def cause():
    v = json.loads((Path(__file__).resolve().parents[1] / "results/t62-verdicts.json").read_text())
    if v["P1"]["verdict"] != "holds":
        sys.exit(f"P1: {v['P1']['verdict']}. The look at the cause is for the case that it holds")
    run(causes())


def long_():
    run(longer(), "long")


def run(which=None, folder="parts"):
    if "--go" not in sys.argv:
        sys.exit("--go is missing")
    which = which or parts()
    todo = [p for p in which if not (HOME / folder / f"{p['stem']}.csv").exists()]
    print(f"{len(todo)} parts to do, about {sum(map(price, todo)) / 60:.0f} core-minutes", flush=True)
    for p in todo:
        if spent() + time.process_time() + price(p) > MOST:
            sys.exit("STOP: this would cross 0.8 core-hours")
        do(p, folder)
    print(f"all {len(which)} parts are there; {(spent() + time.process_time()) / 60:.1f} core-minutes for everything so far")


def again():
    ok = []
    for p in (part("table", "same", 0.3, 0.045), part("net", "opposite", 1, 0.1)):
        a, b = do(p, "again"), HOME / "parts" / p["stem"]
        same = [Path(f"{a}{x}").read_bytes() == Path(f"{b}{x}").read_bytes() for x in (".f64", ".i32", ".csv")]
        ok.append(all(same))
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {p['stem']}: policies, counts and readings {'the same bit for bit' if ok[-1] else same}")
    sys.exit(not all(ok))


def time_():
    ms = {}
    for player in ("table", "net"):
        for seeds in (FIVE, TEN):
            cost = []
            for passes in (30, 130):
                p = part(player, "same", 300, 0.045) | dict(seeds=seeds)
                with lock(20):
                    begun = time.process_time()
                    train(p, passes)
                    cost.append(time.process_time() - begun)
            ms[f"{player}-{len(seeds)}"] = 1000 * (cost[1] - cost[0]) / 100
            print(f"{player}, {len(seeds)} seeds side by side: {ms[f'{player}-{len(seeds)}']:.1f} ms a pass, so {ms[f'{player}-{len(seeds)}']:.0f} core-seconds for 1,000 passes; {cost[0] - 0.03 * ms[f'{player}-{len(seeds)}']:.1f} s besides", flush=True)
    HOME.mkdir(exist_ok=True)
    (HOME / "took.json").write_text(json.dumps(took() | dict(ms=ms), indent=0))
    all_, runs = sum(map(price, parts() + causes())), sum(len(p["seeds"]) for p in parts() + causes())
    print(f"all {len(parts())} parts and the {len(causes())} for the cause, {runs} runs: {all_ / 3600:.2f} core-hours; spent on tests so far {spent() / 60:.1f} core-minutes")


def status():
    done = [p for p in parts() if (HOME / "parts" / f"{p['stem']}.csv").exists()]
    print(f"{len(done)} of {len(parts())} parts there; {spent() / 60:.1f} core-minutes spent")


def test():
    results = []

    def say(name, ok, text):
        results.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)

    here = Path(__file__).resolve().parent
    lines = lambda f: f.read_bytes().replace(b"\r\n", b"\n")                # noqa: E731
    say("the trainer", all(lines(Path(X.BIN) / f) == lines(here / f) for f in PINNED), "t55/bin is what the experiments folder has, line by line; t45_learn.py "
        + hashlib.sha256((Path(X.BIN) / "t45_learn.py").read_bytes()).hexdigest()[:12])

    G.write()
    draw, worst, off, dial, reach = random.Random(62), 0.0, 0.0, 0.0, 0.0
    for kind, h in G.ALL:
        game, exact = L.Game(str(G.path(kind, h))), Exactly(kind)[0]
        assert (game.NI, game.L, game.A) == (4, 10, 2) and game.value.min() == -1 and game.value.max() == 1
        worst = max(worst, abs(game.nash_conv(exact)), *map(abs, G.errors(kind, G.exact(kind))))
        k = G.share_of_rare(kind, h)
        for i in range(300):
            q = [draw.random() if i % 3 else draw.choice((0.0, 1.0, draw.random())) for _ in range(4)]
            common, rare = G.errors(kind, q)
            x = torch.tensor(q, dtype=torch.float64)
            off = max(off, abs((1 - k) * common + k * rare - game.nash_conv(torch.stack([1 - x, x], 1))))
        leaves = G.GAMES * game.reach(game.plan(exact))
        dial = max(dial, abs(leaves[[5 + b for b in G.BLUFFS]].sum().item() / h - 1))
        reach = max(reach, abs(V.visits(game, exact, G.GAMES)[3].item() / G.visits_of(kind, h) - 1))
    say("exact play", worst < 1e-15, f"its error is at most {worst:.0e} in all {len(G.ALL)} games, by the trainer's NashConv and by the closed form")
    say("the error of a copy", off < 1e-14, f"both copies' errors, weighted by their chances, are the trainer's NashConv: off by at most {off:.0e} on {300 * len(G.ALL):,} random policies")
    say("the dial", dial < 1e-12 and reach < 1e-12, f"bluffs a pass at exact play are the dial's to {dial:.0e} of their size, player 2's visits the table's to {reach:.0e}")

    for p in (part("table", "same", 0.3, 0.045), part("net", "opposite", 0.3, 0.1)):
        o = N.options("x=" + p["settings"])[1]
        want = dict(N.DEFAULTS) | dict(kind=p["player"], rate=dict(table=0.003333, net=0.001)[p["player"]], end=0.1, noise=1, games=49_880, scale="each", norm=1.0, clip=0.2, ref="own", alpha=p["pull"], alpha_end=p["pull"],
                                       share=0.05, share_end=0.05, every=100, width=64, value="shared", layers="shared", noisy="all", double=0, fall=0, avg=0.0, last_copy=0, odd=0.0)
        say(f"settings, {p['player']}", o == want and (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), f"`{p['settings']}`: rate {o['rate']} to a tenth, copy every {o['every']}, clip {o['clip']}, norm {o['norm']}, 16 minibatches, width {o['width']}")
    x = [len(q["seeds"]) for q in parts()]
    say("the parts", len(x) == 38 and sum(x) == 260 and len({q["stem"] for q in parts() + causes()}) == 46, f"{len(x)} parts, {sum(x)} runs: {sum(len(q['seeds']) for q in parts() if q['player'] == 'table')} of tables, {sum(len(q['seeds']) for q in parts() if q['player'] == 'net')} of networks")

    # my call against topic 55's own `train`, which reads the reference policies from a file and counts nothing. 100 passes
    (HOME / "check").mkdir(parents=True, exist_ok=True)
    for player, kind in (("table", "cost96"), ("net", "opposite")):
        p = part(player, kind, 0.3, 0.045) | dict(seeds=(1, 2))
        path, stem, seen = str(G.path(kind, 0.3)), str(HOME / "check" / player), []
        game = L.Game(path)
        torch.save(dict(game=H.name_of(path), marks=V.MARKS, policies=Exactly(kind)[0].repeat(len(V.MARKS), 1, 1), mixed=N.mixed_infosets(game, Exactly(kind)[0])), stem + ".pt")
        with lock(20):
            X.train(stem, path, stem + ".pt", "1,2", 100, "x=" + p["settings"])
            policy, played, rows, _ = train(p, 100, seen)
        old = V.policies(stem)
        same = len(old) == 2 and all(torch.equal(old["net", s, 100][:, 1], policy[r, 99]) for r, s in enumerate((1, 2)))
        read = [x.split(",")[3:-1] for x in Path(stem + ".csv").read_text().splitlines()[1:]]      # its header has a column `average` that these rows don't have
        mine = [["" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r] for r in rows]
        say(f"the call, {player}", same and read == mine and len(read) == 2 * 15, f"against topic 55's own `train`, bit for bit, with the counting switched on: policies after pass 100 {'the same' if same else 'NOT the same'}, all {len(read)} readings {'the same' if read == mine else 'NOT the same'}")
        a, b = ({(r, t): w for r, turn, t, w in seen if turn == k} for k in (0, 1))
        rounds = all(torch.equal(a[k].sum(1), b[k].sum(1)) and not torch.equal(a[k], b[k]) and torch.equal(a[k].sum(1).int(), played[k]) for k in a) and len(a) == 200
        sizes = {int(w.sum(0).min()) for w in a.values()} | {int(w.sum(0).max()) for w in a.values()}
        even = G.GAMES * game.reach(game.plan(torch.full((4, 2), 0.5, dtype=torch.float64)))
        z = ((played[:, 0] - even) / even.sqrt()).abs().max().item()
        lag = G.GAMES * torch.stack([game.reach(game.plan(torch.stack([1 - q, q], 1))) for q in policy[0]])      # the games of pass t + 1 are played with the policy after pass t
        fit = ((played[0, 1:].double() - lag[:-1]) ** 2 / lag[:-1])[:, :5].sum(1).mean().item()
        say(f"the counts, {player}", rounds and (played.sum(2) == G.GAMES).all() and z < 5 and 2.5 < fit < 5.5, f"every pass has 49,880 games, both rounds the same ones in minibatches of {min(sizes):,} to {max(sizes):,}; the first pass lies within {z:.1f} "
            f"standard deviations of even play, the later ones fit the policy before them (mean chi-square of the five common leaves {fit:.1f}, expected 4)")
    # from exact play: the first pass is played with it, its values make the mean advantage of every place 0, and the first copy is exact play itself
    p, first = next(q for q in causes() if q["start"]) | dict(seeds=(1, 2)), []
    loss_of = L.loss_of
    L.loss_of = lambda game, model, old, reference, *rest: (first.append((old.clone(), reference.clone(), model()[1].detach().clone())) if not first else None, loss_of(game, model, old, reference, *rest))[1]
    try:
        with lock(5):
            _, played, _, _ = train(p, 1)
    finally:
        L.loss_of = loss_of
    exact, (old, toward, values) = Exactly("same")[0], first[0]
    game = L.Game(str(G.path("same", 0.3)))
    worth = torch.stack([sum(N.values(game, exact, q)[0][:, a] * (game.player == q) for q in (0, 1)) for a in (0, 1)], 1)
    ok = (old.double().exp() - exact).abs().max() < 1e-6 and (toward.double().exp() - (0.95 * exact + 0.025)).abs().max() < 1e-6 and (values.double()[..., None] - worth).abs().max() < 1e-6
    even = G.GAMES * game.reach(game.plan(exact))
    z = ((played[:, 0] - even) / even.sqrt())[:, :5].abs().max().item()
    say("the start from exact play", ok and z < 5, f"first policy exact play, first reference 95% of it and 5% even play, first values those of both moves; the first pass lies within {z:.1f} standard deviations")
    print(f"{sum(results)} of {len(results)} hold")
    (HOME / "tested.json").write_text(json.dumps(all(results)))
    sys.exit(not all(results))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    stages = dict(test=test, time=time_, run=run, cause=cause, long=long_, again=again, status=status)
    if what not in stages:
        sys.exit(__doc__)
    if what != "status":
        (HOME / "cpu").mkdir(parents=True, exist_ok=True)
        mine = HOME / "cpu" / f"{int(BEGUN)}-{what}.json"
        atexit.register(lambda: mine.write_text(json.dumps(dict(what=what, wall=time.time() - BEGUN, cpu=time.process_time()))))
        leave_if_quiet(60)
    stages[what]()
