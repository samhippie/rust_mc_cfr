"""Topics 71 and 72: the trainings. One process, one part after the other            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t71_learn.py old                   topic 61's stored network on signal 68386 once more: the kept policies, bit for bit
    python t71_learn.py time KIND ...         the first 240 passes of a run of 1,000, network and table, on the first game of each kind (`real`, `blank`; K3, K1, K3s, D3, D4, G): the price of a part. Its policies are
                                              written nowhere; only after t70/TIMING-DONE
    python t71_learn.py run TOPIC [KIND ...]  the parts that are missing: t71 the first four pairs; t72 the kinds named, and `first` for signal 92502, G1 for the Goofspiel beside
    python t71_learn.py again TOPIC PART ...  these parts once more in a process of their own -> HOME/again, compared bit for bit

A PART is one player on one game, seeds 1 and 2 side by side, 1,000 passes: HOME/parts/GAME-PLAYER.f64 with .json (policies after every 100th pass, `net` for the last weights and `avg` for the averaged ones), .pt (the end's
weights), .csv (readings; written last). It prints no result.

THE TRAINER is topic 61's t45_learn.py, called by topic 69's t69_learn.train; both lie unchanged in t71/bin and are taken from there. THE SETTING is topic 61's arm a: pull 0.045 in payoffs of range 2, share 0.05, 49,880 games
a pass, average 0.99 from pass 200; the rate falls from 0.001 (table 0.003333) to a tenth; two hidden layers of 64; a copy every 100 passes.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t71_core as C
import t71_games as G
import t72_core as K

os.environ["T51_CORE"] = str(C.CORE)
sys.path.insert(0, str(C.BIN))
import t69_learn as T                                                       # sets idle priority, one thread, one logical processor

assert Path(T.__file__).parent.resolve() == C.BIN.resolve() == Path(T.N.__file__).parent.resolve()
BOT = "alpha:0.045,share:0.05,games:49880,avg:0.99,avg_from:200"
PLAYERS = {"net": BOT, "table": f"kind:table,{BOT}"}
SEEDS, PASSES, STOP = "1,2", 1000, 240
TURN, EASED = C.Turn(), T.N.eased
STAMPS = []


def between(o, t):
    """The trainer calls it at the beginning of every pass: the lock is let go for a moment about every minute"""
    if len(STAMPS) < t:
        STAMPS.append(time.process_time())
    if TURN.held and time.time() - TURN.begun > 55:
        TURN.end()
        TURN.piece(50)
    return EASED(o, t)


T.N.eased = between


def first(kind):
    """The first game of a kind, and its file"""
    if kind in G.MODES:
        return G.pairs()[0][1 + G.MODES.index(kind)]["game"]
    return K.FIRST if kind == "first" else K.chosen(kind)[0][2]


def price(game, player):
    """Core-seconds of a part, from `time`"""
    f = C.DATA / "t71/price.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    return d.get(f"{kind_of(game)}-{player}", 110)


def kind_of(game):
    if game.startswith(G.BASE):
        return "blank" if G.TURN in game else "real"
    return "K3" if game == K.FIRST else next(k for k, v in K.KINDS.items() if game.startswith(v[0] + "+"))


def jobs(topic, kinds):
    if topic == "t71":
        games = [p[m]["game"] for p in G.pairs()[:G.LEARNED] for m in (1, 2)]
    else:
        games = [g for k in kinds for g in ([K.FIRST] if k == "first" else [n for _, _, n in K.chosen(k)])]
        assert games, kinds
    return [(g, p) for g in games for p in PLAYERS]


def train(game, player, folder, stop=0):
    stem = C.HOME / folder / f"{C.file_of(game)}-{player}"
    if Path(f"{stem}.csv").exists():
        return stem
    assert game not in C.HELD
    stem.parent.mkdir(parents=True, exist_ok=True)
    seconds = price(game, player) * (1 if not stop else stop / PASSES)
    TURN.piece(seconds)
    STAMPS.clear()
    begun, wall = time.process_time(), time.time()
    T.train(str(stem), str(G.json_of(game)), SEEDS, PASSES, f"{player}={PLAYERS[player]}", stop)
    C.note(f"{folder}/{stem.name}")
    print(f"  {time.strftime('%H:%M:%S')} {folder}/{stem.name}: {time.process_time() - begun:.0f} core-seconds, {time.time() - wall:.0f} s", flush=True)
    return stem


def same(new, old):
    """The kept policies of two parts at the passes both have, and how many"""
    x, y = (kept(s) for s in (new, old))
    both = [k for k in x if k in y]
    return bool(both) and all(x[k] == y[k] for k in both), len(both), len(x)


def kept(stem):
    j, b = json.loads(Path(f"{stem}.json").read_text()), Path(f"{stem}.f64").read_bytes()
    n = 8 * j["infosets"] * j["actions"]
    assert len(b) == n * len(j["index"])
    return {tuple(k): b[i * n:(i + 1) * n] for i, k in enumerate(j["index"])}


def old():
    game = "signal:seed=68386:ranks=5:cap=3:suits=1:rounds=2:independent=0"
    if not G.json_of(game).exists():
        G.json_of(game).parent.mkdir(exist_ok=True)
        shutil.copyfile(G.json_of(game, C.DATA / "t61"), G.json_of(game))   # t71_games.py check rebuilt it byte for byte
    stem = C.HOME / "old" / "68386-a"
    stem.parent.mkdir(exist_ok=True)
    if not Path(f"{stem}.csv").exists():
        TURN.piece(110)
        T.train(str(stem), str(G.json_of(game)), SEEDS, PASSES, f"a={BOT}", 0)
        C.note("old/68386-a")
    good, n, all_ = same(stem, C.DATA / "t61/parts/68386-a")
    print(f"{'ok  ' if good and n == all_ == 38 else 'FAIL'} topic 61's network on 68386: {n} of {all_} kept policies compared, {'the same bit for bit' if good else 'NOT the same'}")
    return good


def time_(*kinds):
    if not C.TIMED:
        sys.exit("t70/TIMING-DONE isn't there yet")
    f = C.DATA / "t71/price.json"
    for kind in kinds:
        C.use("t71" if kind in G.MODES else "t72")
        for player in PLAYERS:
            game = first(kind)
            shutil.rmtree(C.HOME / "times", ignore_errors=True)
            train(game, player, "times", STOP)
            assert len(STAMPS) == STOP                                      # one at the beginning of each pass
            ms = [1000 * (STAMPS[b] - STAMPS[a]) / (b - a) for a, b in ((40, 199), (200, STOP - 1))]      # without and with averaged weights
            whole = STAMPS[40] - STAMPS[0] + 160 * ms[0] / 1000 + 800 * ms[1] / 1000
            d = json.loads(f.read_text()) if f.exists() else {}
            C.write(f, json.dumps(d | {f"{kind}-{player}": whole}, indent=0))
            print(f"{kind} {player}: {ms[0]:.1f} ms a pass, {ms[1]:.1f} with averaged weights (both seeds): {whole:.0f} core-seconds a part", flush=True)
        shutil.rmtree(C.HOME / "times", ignore_errors=True)


def run(topic, *kinds):
    C.use(topic)
    todo = [j for j in jobs(topic, kinds) if not (C.HOME / "parts" / f"{C.file_of(j[0])}-{j[1]}.csv").exists()]
    print(f"{len(todo)} parts to do, about {sum(price(*j) for j in todo) / 60:.1f} core-minutes; {C.spent():.0f} core-seconds of {topic} so far", flush=True)
    for j in todo:
        train(*j, "parts")
    TURN.end()
    print(f"all {len(jobs(topic, kinds))} parts are there; {C.spent():.0f} core-seconds")


def again(topic, *parts):
    C.use(topic)
    ok = []
    for g, p in jobs(topic, () if topic == "t71" else [k for k in (*K.KINDS, "first")]):
        name = f"{C.file_of(g)}-{p}"
        if name in parts:
            good, n, all_ = same(train(g, p, "again"), C.HOME / "parts" / name)
            ok.append(good and n == all_)
            print(f"{'ok  ' if ok[-1] else 'FAIL'} {name}: {n} of {all_} kept policies {'the same bit for bit' if good else 'NOT the same'}", flush=True)
    assert len(ok) == len(parts)
    return all(ok)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(old=old, time=time_, run=run, again=again)
    if what not in stages:
        sys.exit(__doc__)
    if what in ("run", "again"):
        C.use(rest[0])
    elif what == "old" or rest[0] not in G.MODES:                          # the check on topic 61's run serves both topics; it is counted for topic 72
        C.use("t72")
    C.begin(f"learn {what} {' '.join(rest)}"[:100])
    good = stages[what](*rest)
    TURN.end()
    sys.exit(good is False)
