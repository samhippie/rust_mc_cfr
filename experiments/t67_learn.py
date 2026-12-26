"""Topic 67, part 1: the runs. One process does everything, one part after the other            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t67_learn.py test          the games in the trainer, the call of the trainer, the counts. Prints no result
    python t67_learn.py time          a few passes of a table and of a network, and the price of all parts. Keeps nothing
    python t67_learn.py run --go      the parts that are missing: tables A to E, the control (table, A with *low*), then the networks on A, as far as the imitation lets them (amendments 2 and 11)
    python t67_learn.py again         one part once more, compared bit for bit
    python t67_learn.py status

Plan and amendments: research_topics_8/67-smallest-games-that-fail.md in claude-scratch. Games: t67_games.py. Trainer: topic 55's pinned one (t55/bin), unchanged, called as in t62_learn.py.
If B or C came to 0.03 or more in the imitation, `run` stops after A's table, unless HOME/answered.txt holds the analysis session's answer.

A PART is one player on one cell, 20 seeds side by side: HOME/parts/PLAYER-CELL-COMMON with
  .f64       the chance of action 1 (bluff or call) after every pass: seeds x passes x 4 places, doubles
  .avg.f64   the same for the averaged weights (0.99 a pass, from pass 200 on, as in topics 55 and 61): seeds x passes 200 to 1,000 x 4 places
  .i32       games played by leaf: seeds x passes x 10 leaves. Read off the counts the trainer hands to its own `sums` in the first round over a pass; no number of the training is changed (test)
  .csv       the trainer's readings (seed, pass, NashConv over the range, that of the averaged weights, the advantages' spread, share of steps the norm cut, share of passes in which a ratio moved over 0.2); written last
  .json      settings, seeds, seconds
"""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ |= dict(T51_CORE="20", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import t67_core as C
import t67_games as G
import t55_learn as X                                                       # takes the trainer from t55/bin; sets idle priority, one thread, one logical processor
import torch

V, N, H, L = X.V, X.N, X.H, X.L
HOME = C.HOME
PASSES, SEEDS, AVG_FROM = 1000, tuple(range(1, 21)), 200
PINNED = ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py")


def part(player, cell, common):
    pull = G.CELLS[cell]["pull"]
    return dict(stem=f"{player}-{cell}-{common}", player=player, cell=cell, common=common, pull=pull, seeds=SEEDS, settings=f"kind:{player},alpha:{pull},share:0.05,games:{G.GAMES},avg:0.99,avg_from:{AVG_FROM}")


TABLES = [part("table", c, "alike") for c in "ABCDE"] + [part("table", "A", "low")]
NETS = [part("net", "A", "alike"), part("net", "A", "low")]


def PLAYERS():
    """The kinds of players that will run: networks only if the imitation lets them (amendment 2)"""
    return ("table", "net") if json.loads((HOME / "imitation.json").read_text())["networks"] else ("table",)


class Exactly:
    """Exact play, whatever pass is asked for. The trainer uses it for its extra columns alone"""

    def __init__(self, p):
        x = torch.tensor(G.exact(p["cell"], p["common"]), dtype=torch.float64)
        self.policy = torch.stack([1 - x, x], 1)

    def __getitem__(self, _):
        return self.policy


def train(p, passes=PASSES, watch=None):
    """One part -> policies (seeds x passes x places), those of the averaged weights (from AVG_FROM on), games by leaf (seeds x passes x leaves), the trainer's rows, all settings"""
    game, exact, o = L.Game(str(G.path(p["cell"], p["common"]))), Exactly(p), N.options("x=" + p["settings"])[1]
    R, keep, kept_avg, usual, calls = len(p["seeds"]), {}, {}, N.sums, 0
    played = torch.zeros(R, passes, game.L, dtype=torch.int32)

    def counting(game, adv, ret, weight, real):
        nonlocal calls
        r, turn, t = calls % R, calls // R % 2, calls // (2 * R)
        calls += 1
        if turn == 0:
            played[r, t] = weight.sum(1).to(torch.int32)
            if r == 0:
                C.leave_if_quiet()
        if watch is not None:
            watch.append((r, turn, t, weight.clone()))
        return usual(game, adv, ret, weight, real)

    N.sums = counting
    try:
        rows, _ = N.learn(game, list(p["seeds"]), passes, o, exact, N.mixed_infosets(game, exact[0]), keep, kept_avg, keep_at=range(1, passes + 1))
    finally:
        N.sums = usual
    assert calls == 2 * R * passes and sorted(keep) == list(range(1, passes + 1)) and sorted(kept_avg) == list(range(AVG_FROM, passes + 1))
    pick = lambda d: torch.stack([d[t] for t in sorted(d)], 1)[..., 1].contiguous()      # noqa: E731
    return pick(keep), pick(kept_avg), played, rows, o


def put(path, x):
    x = x.contiguous()
    with open(path, "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), x.numel() * x.element_size()))


def price(p):
    """Core-seconds of a part, from `time`"""
    return json.loads((HOME / "ms.json").read_text())[p["player"]] * PASSES / 1000


def do(p, folder="parts"):
    stem = HOME / folder / p["stem"]
    if Path(f"{stem}.csv").exists():
        return stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    with C.lock(price(p)):
        begun = time.process_time()
        policy, avg, played, rows, o = train(p)
        sec = time.process_time() - begun
        assert torch.isfinite(policy).all() and torch.isfinite(avg).all() and (played.sum(2) == G.GAMES).all()
        put(f"{stem}.f64", policy)
        put(f"{stem}.avg.f64", avg)
        put(f"{stem}.i32", played)
        C.write(f"{stem}.json", json.dumps(p | dict(passes=PASSES, avg_from=AVG_FROM, all_settings=o, seconds=sec, written=time.strftime("%Y-%m-%d %H:%M:%S"))))
        names = N.COLUMNS.split(",")[3:-1] + ["average"]
        assert all(len(r) == len(names) for r in rows)
        cols = ["seed", "t", "level", "average", "spread", "norm_bites", "moved20"]
        at = [names.index(c) for c in cols]
        C.write(f"{stem}.csv", ",".join(cols) + "\n" + "".join(",".join("" if r[k] is None else f"{r[k]:.17g}" if isinstance(r[k], float) else str(r[k]) for k in at) + "\n" for r in rows))
        C.note(f"{folder}/{p['stem']}")
    print(f"  {time.strftime('%H:%M:%S')} {folder}/{p['stem']}: {len(p['seeds'])} seeds, {sec:.0f} core-seconds", flush=True)
    return stem


def run():
    if "--go" not in sys.argv:
        sys.exit("--go is missing")
    assert json.loads((HOME / "tested.json").read_text()) and json.loads((HOME / "games-tested.json").read_text())
    said = json.loads((HOME / "imitation.json").read_text())
    which = TABLES + (NETS if said["networks"] else [])
    if said["against_P2"] and not (HOME / "answered.txt").exists():
        print(f"the imitation speaks against P2 in {said['against_P2']}: A's table alone, then tell the analysis session (amendment 11)")
        which = TABLES[:1]
    todo = [p for p in which if not (HOME / "parts" / f"{p['stem']}.csv").exists()]
    print(f"{len(todo)} of {len(which)} parts to do, about {sum(map(price, todo)) / 60:.0f} core-minutes", flush=True)
    for p in todo:
        do(p)
    print(f"all {len(which)} parts are there; {C.spent() / 60:.1f} core-minutes for everything so far")


def again():
    p = TABLES[0]
    a, b = do(p, "again"), HOME / "parts" / p["stem"]
    same = {x: Path(f"{a}{x}").read_bytes() == Path(f"{b}{x}").read_bytes() for x in (".f64", ".avg.f64", ".i32", ".csv")}
    print(f"{'ok  ' if all(same.values()) else 'FAIL'} {p['stem']}: policies of both kinds, counts and readings {'the same bit for bit' if all(same.values()) else same}")
    sys.exit(not all(same.values()))


def time_():
    ms = {}
    for player in PLAYERS():
        cost = []
        for passes in (210, 270):                                           # past 200, so that the averaged weights are in the price
            with C.lock(20):
                begun = time.process_time()
                train(part(player, "D", "alike"), passes)
                cost.append(time.process_time() - begun)
        ms[player] = 1000 * (cost[1] - cost[0]) / 60
        print(f"{player}, 20 seeds side by side: {ms[player]:.1f} ms a pass with averaged weights, {1000 * cost[0] / 210:.1f} mostly without", flush=True)
    C.write(HOME / "ms.json", json.dumps(ms))
    nets, cost = f"{len(NETS)} networks" if len(ms) > 1 else "no networks", sum(price(p) for p in TABLES + NETS if p["player"] in ms) / 3600
    print(f"{len(TABLES)} tables, {nets}: {cost:.3f} core-hours at most; spent so far {C.spent() / 60:.1f} core-minutes")


def status():
    print(", ".join(f"{p['stem']}: {'there' if (HOME / 'parts' / (p['stem'] + '.csv')).exists() else 'missing'}" for p in TABLES + NETS), f"| {C.spent() / 60:.1f} core-minutes spent")


def test():
    results = []

    def say(name, ok, text):
        results.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)

    here = Path(__file__).resolve().parent
    lines = lambda f: f.read_bytes().replace(b"\r\n", b"\n")                # noqa: E731
    say("the trainer", all(lines(Path(X.BIN) / f) == lines(here / f) for f in PINNED), "t55/bin is what the experiments folder has, line by line")
    G.write()
    draw, worst, off = torch.Generator().manual_seed(67), 0.0, 0.0
    for cell, common in G.ALL:
        p = part("table", cell, common)
        game, exact = L.Game(str(G.path(cell, common))), Exactly(p)[0]
        assert (game.NI, game.L, game.A) == (4, 10, 2) and game.value.min() == -1 and game.value.max() == 1
        worst = max(worst, abs(game.nash_conv(exact)))
        for x in torch.rand(300, 4, dtype=torch.float64, generator=draw):
            off = max(off, abs(G.errors(cell, common, x.tolist())[0] - game.nash_conv(torch.stack([1 - x, x], 1))))
    say("the error", worst < 1e-15 and off < 1e-15, f"exact play has {worst:.0e} by the trainer's NashConv, and the closed form is off by at most {off:.0e} on {300 * len(G.ALL):,} random policies")
    for p in (TABLES[0], TABLES[1], NETS[1]):
        o = N.options("x=" + p["settings"])[1]
        want = dict(N.DEFAULTS) | dict(kind=p["player"], rate=dict(table=0.003333, net=0.001)[p["player"]], end=0.1, noise=1, games=49_880, scale="each", norm=1.0, clip=0.2, ref="own", alpha=p["pull"], alpha_end=p["pull"],
                                       share=0.05, share_end=0.05, every=100, width=64, value="shared", layers="shared", noisy="all", double=0, fall=0, avg=0.99, avg_from=200, last_copy=0, odd=0.0)
        say(f"settings, {p['stem']}", o == want and (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), f"`{p['settings']}`: rate {o['rate']} to a tenth, copy every {o['every']}, clip {o['clip']}, norm {o['norm']}, 16 minibatches, width {o['width']}")
    say("the parts", [p["stem"] for p in TABLES + NETS] == ["table-A-alike", "table-B-alike", "table-C-alike", "table-D-alike", "table-E-alike", "table-A-low", "net-A-alike", "net-A-low"] and [p["pull"] for p in TABLES + NETS] == [.045, .1] + [.045] * 6 and len(SEEDS) == 20,
        "six tables and two networks, 20 seeds each, 160 runs")
    # my call against topic 55's own `train`, which reads the reference policies from a file and counts nothing. 300 passes, so that averaged weights are in
    (HOME / "check").mkdir(parents=True, exist_ok=True)
    for player, common in zip(PLAYERS(), ("alike", "low")):
        p = part(player, "A", common) | dict(seeds=(1, 2))
        path, stem, seen = str(G.path("A", common)), str(HOME / "check" / player), []
        game = L.Game(path)
        torch.save(dict(game=H.name_of(path), marks=V.MARKS, policies=Exactly(p)[0].repeat(len(V.MARKS), 1, 1), mixed=N.mixed_infosets(game, Exactly(p)[0])), stem + ".pt")
        with C.lock(25):
            X.train(stem, path, stem + ".pt", "1,2", 300, "x=" + p["settings"])
            policy, avg, played, rows, _ = train(p, 300, seen)
        old = V.policies(stem)
        same = len(old) == 10 and all(torch.equal(old["net", s, t][:, 1], policy[r, t - 1]) for r, s in enumerate((1, 2)) for t in (100, 200, 300)) and all(torch.equal(old["avg", s, t][:, 1], avg[r, t - AVG_FROM]) for r, s in enumerate((1, 2)) for t in (200, 300))
        read = [x.split(",")[3:-1] for x in Path(stem + ".csv").read_text().splitlines()[1:]]
        mine = [["" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r] for r in rows]
        say(f"the call, {player}", same and read == mine, f"against topic 55's own `train`, with the counting switched on: last and averaged policies after passes 100, 200 and 300 {'the same bit for bit' if same else 'NOT the same'}, all {len(read)} readings {'the same' if read == mine else 'NOT the same'}")
        a, b = ({(r, t): w for r, turn, t, w in seen if turn == k} for k in (0, 1))
        rounds = all(torch.equal(a[k].sum(1), b[k].sum(1)) and not torch.equal(a[k], b[k]) and torch.equal(a[k].sum(1).int(), played[k]) for k in a) and len(a) == 600
        even = G.GAMES * game.reach(game.plan(torch.full((4, 2), 0.5, dtype=torch.float64)))
        z = ((played[:, 0] - even) / even.sqrt())[:, [0, 1, 2, 3, 4, 7, 8, 9]].abs().max().item()
        lag = G.GAMES * torch.stack([game.reach(game.plan(torch.stack([1 - q, q], 1))) for q in policy[0]])      # the games of pass t + 1 are played with the policy after pass t
        fit = ((played[0, 1:].double() - lag[:-1]) ** 2 / lag[:-1])[:, :5].sum(1).mean().item()
        strong, due = played[..., list(G.STRONG_LEAVES)].sum().item(), 600 * G.counts("A")[1]
        say(f"the counts, {player}", rounds and (played.sum(2) == G.GAMES).all() and z < 5 and 3 < fit < 6 and abs(strong - due) < 4 * due ** 0.5, f"every pass has 49,880 games, both rounds the same ones; the first pass lies within {z:.1f} standard deviations of even play, "
            f"the later ones fit the policy before them (mean chi-square of the five common leaves {fit:.1f}, expected about 4.5); {strong} strong hands in the seldom question in 600 passes, {due:.0f} expected")
    print(f"{sum(results)} of {len(results)} hold")
    C.write(HOME / "tested.json", json.dumps(all(results)))
    sys.exit(not all(results))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    stages = dict(test=test, time=time_, run=run, again=again, status=status)
    if what not in stages:
        sys.exit(__doc__)
    if what != "status":
        C.begin(f"learn {what}")
    if what in ("test", "time"):
        with C.lock(120):
            stages[what]()
    else:
        stages[what]()
