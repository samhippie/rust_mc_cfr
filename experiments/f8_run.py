"""Follow-up F8 of topic 72, "Why do networks go pure in Goofspiel: a weak pull, or large steps?": arms, games and trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

Plan and amendments 5 to 9: research_topics_9/follow-ups.md in claude-scratch. The reading is f8_read.py's, which takes the names from here.

    python f8_run.py again                first of all: topic 72's stored network on the first Goofspiel once more with this driver, at topic 72's setting -> HOME/again, bit for bit. Nothing else trains before it holds
    python f8_run.py run [BLOCK ...]      the parts that are missing, in this order: S-goofspiel (a game's network and table together), R-goofspiel, S-dice. If the time gets short, S-dice goes first
    python f8_run.py repeat ARM PLAYER    this part on the first Goofspiel once more in a process of its own -> HOME/again, compared bit for bit
    python f8_run.py left                 what is missing and what it will cost, by the stored runs' core-seconds. Trains nothing

ARMS. Everything as in topic 72 (t71_learn.py: seeds 1 and 2 side by side, 1,000 passes, share 0.05, 49,880 games a pass, averages from pass 200) but
  S   a pull of 0.25 in place of 0.045, network and table, on the eight Goofspiels that count and on four dice games with four sides
  R   the old pull, a rate of 0.00025 in place of 0.001, which falls to a tenth as before, network only, on the eight Goofspiels
Topic 72's own runs (`stored`) are the baseline; its game files and policies are read where they lie and never written. The trainer is topic 61's in t71/bin, called by t71_learn.py's hook, which lets the lock go for a moment about
every minute. Core-seconds are counted in f8/cpu.jsonl; the scripts refuse to cross 0.7 core-hours. It prints no result.
"""

import sys
import time

sys.dont_write_bytecode = True
import t71_core as C
import t72_core as K

C.BUDGET["f8"] = 0.7 * 3600                                                 # core-seconds; 0.52 core-hours are planned
C.use("f8")
STORED = C.DATA / "t72"
SAME = "share:0.05,games:49880,avg:0.99,avg_from:200"
OLD = f"alpha:0.045,{SAME}"                                                 # t71_learn.BOT, topic 72's setting; `run` and `again` compare them
ARMS = {"S": {"net": f"alpha:0.25,{SAME}", "table": f"kind:table,alpha:0.25,{SAME}"}, "R": {"net": f"rate:0.00025,{OLD}"}}
DICE = (33221, 37692, 44630, 54464)                                         # the first by seed of the six D4 games that failed in topic 72
PRICE = {("G", "net"): 63, ("G", "table"): 26, ("D4", "net"): 90, ("D4", "table"): 44}      # core-seconds of topic 72's runs, both seeds
BLOCKS = {"S-goofspiel": ("S", "G"), "R-goofspiel": ("R", "G"), "S-dice": ("S", "D4")}


def games(kind):
    """[(seed, name)]"""
    x = [(s, g) for _, s, g in K.chosen(kind)]
    if kind == "D4":
        x = sorted(y for y in x if y[0] in DICE)
        assert [s for s, _ in x] == list(DICE)
    return x


def file(game):
    return STORED / "games" / f"{C.file_of(game)}.json"


def stem(game, arm, player):
    """Where a part's policies lie; `stored` is topic 72's"""
    return STORED / "parts" / f"{C.file_of(game)}-{player}" if arm == "stored" else C.HOME / "parts" / f"{C.file_of(game)}-{arm}-{player}"


def jobs(blocks=()):
    assert all(b in BLOCKS for b in blocks), blocks
    return [(arm, kind, game, player) for b, (arm, kind) in BLOCKS.items() if not blocks or b in blocks for _, game in games(kind) for player in ARMS[arm]]


def missing(blocks=()):
    return [j for j in jobs(blocks) if not there(stem(j[2], j[0], j[3]))]


def there(s):
    return s.with_name(s.name + ".csv").exists()                            # written last


def trainer():
    import t71_learn as L
    assert L.BOT == OLD and L.SEEDS == "1,2" and L.PASSES == 1000 and C.TOPIC == "f8"
    assert [L.T.N.options(f"x={s}")[1][k] for s in (OLD, *ARMS["S"].values(), *ARMS["R"].values()) for k in ("alpha", "rate", "end", "every")] == [0.045, 0.001, 0.1, 100, 0.25, 0.001, 0.1, 100, 0.25, 0.003333, 0.1, 100, 0.045, 0.00025, 0.1, 100]
    return L


def train(L, game, out, name, setting, seconds):
    out.parent.mkdir(parents=True, exist_ok=True)
    L.TURN.piece(seconds)
    L.STAMPS.clear()
    begun, wall = time.process_time(), time.time()
    L.T.train(str(out), str(file(game)), L.SEEDS, L.PASSES, f"{name}={setting}", 0)
    C.note(f"{out.parent.name}/{out.name}")
    print(f"  {time.strftime('%H:%M:%S')} {out.parent.name}/{out.name}: {time.process_time() - begun:.0f} core-seconds, {time.time() - wall:.0f} s", flush=True)


def again():
    L, (_, game) = trainer(), games("G")[0]
    out, old = C.HOME / "again" / f"{C.file_of(game)}-net", stem(game, "stored", "net")
    if not there(out):
        train(L, game, out, "net", OLD, PRICE["G", "net"])
        L.TURN.end()
    good, n, all_ = L.same(out, old)
    good = good and n == all_ == 38
    if good:
        C.write(C.HOME / "again/holds", f"{out.name}: {n} policies\n")
    print(f"{'ok  ' if good else 'FAIL'} topic 72's network on {game}: {n} of {all_} kept policies compared, {'the same bit for bit' if good else 'NOT the same'}")
    return good


def repeat(arm, player):
    L, (_, game) = trainer(), games("G")[0]
    old = stem(game, arm, player)
    out = C.HOME / "again" / old.name
    if not there(out):
        train(L, game, out, arm, ARMS[arm][player], PRICE["G", player])
        L.TURN.end()
    good, n, all_ = L.same(out, old)
    good = good and n == all_ == 38
    print(f"{'ok  ' if good else 'FAIL'} {out.name}: {n} of {all_} kept policies {'the same bit for bit' if good else 'NOT the same'}")
    return good


def left(*blocks):
    x = missing(blocks)
    for b in BLOCKS:
        y = [j for j in x if j in jobs((b,))]
        print(f"{b:12} {len(y):3} of {len(jobs((b,)))} parts missing, about {sum(PRICE[j[1], j[3]] for j in y)} core-seconds")
    print(f"about {(C.spent() + sum(PRICE[j[1], j[3]] for j in x)) / 3600:.2f} core-hours with the {C.spent():.0f} core-seconds spent so far; stop at {C.MOST / 3600:g}")
    return x


def run(*blocks):
    if not (C.HOME / "again/holds").exists():
        sys.exit("first `again`")
    todo, L = left(*blocks), trainer()
    for arm, kind, game, player in todo:
        train(L, game, stem(game, arm, player), arm, ARMS[arm][player], PRICE[kind, player])
    L.TURN.end()
    print(f"all {len(jobs(blocks))} parts are there; {C.spent():.0f} core-seconds", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    if what not in ("again", "run", "repeat", "left"):
        sys.exit(__doc__)
    if what != "left":
        C.begin(f"{what} {' '.join(rest)}".strip())
    sys.exit(dict(again=again, run=run, repeat=repeat, left=lambda *b: None if left(*b) is not None else None)[what](*rest) is False)
