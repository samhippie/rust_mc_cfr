"""Topic 76: the aim played as a table, without any network. SEEN BEFORE THE PLAN RAN (2026-12-26, before 10:28; it led to amendment 1), on used games only            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t76_aim.py            -> results/t76-aim.csv, a row for a game, a way and a step
    python t76_aim.py own        the aim as the arms take it (in turn, a whole step) on the games that the lines read: the six of Goofspiel, the six of cards, the four of K1 -> results/t76-aim-own.csv. Not seen before the plan ran

Exact updates: 1,000 passes from even play, pull 0.045, 5% share in the copy, a copy every 100 passes, moves under 1e-4 lifted to 1e-4 after every pass. WAY: `at once`, both seats from the same play; `in turn`, seat 1 first, then seat 2 against
seat 1's new play. STEP: how much of worth and pull a pass takes (1: all). The aim is t76_learn.aims, the very function that the networks are taught with.
  play       whole error of the play, mean of passes 800, 900, 1,000; play_800 ... each of them
  averaged   of the play's average (0.99 of the old one a pass, from pass 200)
SIZES: both seats together, in payoffs of range 2 on cards and in Goofspiel's own payoffs (a win is about 1), as in topic 72. The analysis session's first scripts printed t29_learn.nash_conv, which is HALF of that.
"""

import glob
import sys

sys.dont_write_bytecode = True
import t71_core as C
import t76_run as R

SEEN, WAYS = "before the plan ran", [("at once", 1.0), ("at once", 0.3), ("at once", 0.1), ("at once", 0.03), ("in turn", 1.0), ("in turn", 0.3)]


def used():
    """As in the first scripts: the first four Goofspiels of topic 72 by file name and the one with small noise, four signal games of topic 69, two K1 games of topic 72"""
    def of(pattern):
        return sorted(glob.glob(str(C.DATA / pattern)))
    return ([("goofspiel", f) for f in of("t72/games/goof*0.2*.json")[:4] + of("t72/games/goof*0.02*.json")[:1]] + [("signal", f) for f in of("t69/games/signal*.json")[:4]]
            + [("K1", f) for f in of("t72/games/leduc*cap_1*.json")[:2]])


def table(T, game, way, step, passes=1000):
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    play, copy, average, out = even.clone(), even.clone(), None, {}
    for t in range(1, passes + 1):
        toward = T.N.with_share(game, copy.clamp_min(1e-300).log(), 0.05)
        play = T.lift(game, T.torch.where(game.legal, T.aims(game, play, toward, 0.045, step, way == "in turn").exp(), 0.0))
        if t >= 200:
            average = play.clone() if average is None else 0.99 * average + 0.01 * play
        if t % 100 == 0:
            copy = play.clone()
        if t in (800, 900, 1000):
            out[t] = 2 * game.nash_conv(play), 2 * game.nash_conv(average)
    return out


def main():
    T, rows, turn = R.learner(), [], C.Turn()
    for family, f in used():
        game = T.L.Game(f)
        name = T.json.load(open(f))["game"]
        for way, step in WAYS:
            turn.piece(8)
            x = table(T, game, way, step)
            rows.append(dict(seen=SEEN, family=family, game=name, way=way, step=step, play=sum(a for a, _ in x.values()) / 3, averaged=sum(b for _, b in x.values()) / 3, **{f"play_{t}": a for t, (a, _) in x.items()}))
        print(f"{name}: " + " | ".join(f"{r['way']} {r['step']:g}: {r['play']:.4f}, averaged {r['averaged']:.4f}" for r in rows[-len(WAYS):]), flush=True)
    turn.end()
    C.table(C.RESULTS / "t76-aim.csv", rows)
    C.note("aim")
    print(f"{C.spent():.0f} core-seconds")


def own():
    T, rows, turn = R.learner(), [], C.Turn()
    for family in ("goofspiel", "cards", "k1"):
        for name in R.games(family):
            turn.piece(4)
            x = table(T, T.L.Game(str(R.file(name))), "in turn", 1.0)
            rows.append(dict(seen="after P", family=family, game=name, way="in turn", step=1.0, play=sum(a for a, _ in x.values()) / 3, averaged=sum(b for _, b in x.values()) / 3))
        print(f"{family}: the play's whole error is at most {max(r['play'] for r in rows if r['family'] == family):.4f}")
    turn.end()
    C.table(C.RESULTS / "t76-aim-own.csv", rows)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["own"]):
        sys.exit(__doc__)
    C.begin(" ".join(["aim", *sys.argv[1:]]))
    own() if sys.argv[1:] else main()
