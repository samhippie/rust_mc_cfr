"""Topic 64's games: three bet sizes with 5 and with 20 ranks, their files for the learner, whether they are unsettled, and exact play

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/t64_games.py        -> results/t64-games.csv, HOME/games, HOME/exact, HOME/bets.json; can be ended and repeated

Plan and amendments: research_topics_7/64-practice-too-thin.md in claude-scratch. Nothing here looks at a player.

FILES. t29_views.prepare on the game with one suit (HOME/plain), then two more inputs at each place (amendment 7): the own card and the public card as (rank - 1) / (ranks - 1), the public one 0 before it is dealt.
CHECKS, for each game: as many places as planned, payoffs from -1 to 1, chances that add up to 1 under even play, no two places with the same inputs. Every end of the file against the plan's rules written out here (`by_rules`),
read back from the inputs of the places on its way: cards, moves, chance and payoff. For 5 ranks the same with the lab's tree of the game with two suits, its ends taken together by what the players see.
UNSETTLED. Plain CFR's last strategy after 5,000 full passes is above 10^-12 of the payoff range. A bet size that is settled with 5 or 20 ranks is replaced in both by the next spare one.
EXACT PLAY. The lab's recommended exact rule (UC, as in t51_traits.solve) to 1e-7 of the range with 20 ranks, 1e-12 with 5, 20,000 passes at most: the better of its average and its last strategy. Its error by
t51_traits.nash_conv on the tree and from the learner's file alone (`error`), both under 0.0001 of the range.
"""

import io
import itertools
import json
import math
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import t64_core as C

C.settle()
import t45_games as G                                                       # sets JOBS; the lab's modules read it when they are first imported
import os
os.environ["JOBS"] = "1"
import numpy as np
import pandas as pd
import t27_noise
import t29_views
import t51_traits as U

LAB = C.DATA / "t56/bin/lab-2982ba6+t35.exe"                                # topic 35's program, as topic 61 takes it
assert t29_views.VIEWS == str(C.DATA / "t29" / "bin" / "t29_views-d76e79e+t29b.exe")
TABLE = C.RESULTS / "t64-games.csv"


def read(path):
    return json.loads(path.read_text())


# ---------------------------------------------------------------- the files


def plain(kind, bet, suits=1):
    """t29_views' own file"""
    t29_views.HOME = C.HOME / ("plain" if suits == 1 else "two-suits")      # where it writes; its program keeps its place
    text = C.game_of(kind, bet, suits)
    if not t29_views.path(text).exists():
        t29_views.prepare(text)
    return t29_views.path(text)


def cards(x, R):
    """(own rank, public rank or None, round) from a place's inputs in t29_views' order: player, round (2), own card (R), public card (R), moves"""
    assert len(x) >= 3 + 2 * R and set(x[:3 + 2 * R]) <= {0, 1} and sum(x[3:3 + R]) == 1 and sum(x[1:3]) == 1
    seen = x[3 + R:3 + 2 * R]
    assert sum(seen) == x[2]                                                # the public card is there in round 2 only
    return x[3:3 + R].index(1), seen.index(1) if x[2] else None, x[2]


def write(kind, bet):
    path, (R, places, _) = C.json_of(kind, bet), C.KINDS[kind]
    if path.exists():
        return
    g = read(plain(kind, bet))
    for x in g["inputs"]:
        own, seen, _ = cards(x, R)
        x += [own / (R - 1), 0.0 if seen is None else seen / (R - 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(g))
    path.with_suffix(".tmp").replace(path)


# ---------------------------------------------------------------- the rules, written out a second time


def by_rules(R, bet):
    """(card 1, card 2, public card or None, moves of both rounds) -> (chance, payoff of player 1 over half the range)"""
    sizes, out = [int(b) for b in bet.split("-")], {}
    top = 1 + sum(sizes)                                                    # the most a player can lose
    goes_on = {"cc": 0, "rc": 1, "crc": 1}                                  # a round that ends without a fold, and how many raises both have paid
    folds = {"rf": 1, "crf": 0}                                             # who folds: player 1 is 0
    for a, b in itertools.product(range(R), repeat=2):
        for m, who in folds.items():
            out[a, b, None, (m, "")] = (1 / R ** 2, (1 if who else -1) / top)      # the ante is lost
        for (m, paid), p in itertools.product(goes_on.items(), range(R)):
            pot = 1 + paid * sizes[0]
            for k, who in folds.items():
                out[a, b, p, (m, k)] = (1 / R ** 3, (1 if who else -1) * pot / top)
            for k, more in goes_on.items():
                x, y = ((c == p, c) for c in (a, b))                        # a pair beats every high card
                out[a, b, p, (m, k)] = (1 / R ** 3, ((x > y) - (x < y)) * (pot + more * sizes[1]) / top)
    return out


def ends(g, R):
    """The same from a learner's file, by what the places on the way say. Ends with the same cards, public card and moves are taken together"""
    A, out = g["actions"], {}
    names = ["f", "c", "r"]
    assert A == 3
    longest = (len(g["inputs"][0]) - 3 - 2 * R) // 4
    look = []
    for i, x in enumerate(g["inputs"]):
        own, seen, turn = cards(x, R)
        flags = x[3 + 2 * R:3 + 2 * R + 4 * longest]
        moves = ["".join("c" if flags[2 * (r * longest + m)] else "r" if flags[2 * (r * longest + m) + 1] else "" for m in range(longest)) for r in (0, 1)]
        assert x[0] == g["player"][i] and len(moves[turn]) % 2 == g["player"][i]      # player 1 moves first in both rounds
        look.append((own, seen, turn, moves))
    first = {}
    for chance, value, own in zip(g["chance"], g["value"], g["own"]):
        a, b = (look[o[0] // A][0] for o in own)                            # both players move at least once in every game
        last = max((s for o in own for s in o), key=lambda s: (look[s // A][2], len(look[s // A][3][look[s // A][2]])))
        _, seen, turn, moves = look[last // A]
        moves = list(moves)
        moves[turn] += names[last % A]
        for p, o in enumerate(own):                                         # all places on the way agree with this end
            for s in o:
                c, q, t, m = look[s // A]
                assert g["player"][s // A] == p and c == (a, b)[p] and (q == seen or t == 0) and moves[t].startswith(m[t] + names[s % A]) and (t == 0 or m[0] == moves[0]), "a way that doesn't fit its end"
        key = (a, b, seen, tuple(moves))
        c, v = out.get(key, (0.0, value))
        assert v == value
        out[key] = (c + chance, v)
        first[key] = first.get(key, 0) + 1
    return out, max(first.values())


def same(x, y):
    assert x.keys() == y.keys(), (len(x), len(y))
    return max(abs(x[k][0] / y[k][0] - 1) for k in x), max(abs(x[k][1] - y[k][1]) for k in x)


def check(kind, bet):
    R, places, _ = C.KINDS[kind]
    g, sizes = read(C.json_of(kind, bet)), [int(b) for b in bet.split("-")]
    r = dict(kind=kind, bets=bet, places=len(g["player"]), ends=len(g["value"]), inputs=len(g["inputs"][0]), payoffs=f"{min(g['value']):g} to {max(g['value']):g}", range_in_chips=2 * (1 + sum(sizes)))
    assert r["places"] == places == len({tuple(x) for x in g["inputs"]}) == len({tuple(x[:-2]) for x in g["inputs"]}), "two places look alike"
    even = sum(c / math.prod(len(g["legal"][s // g["actions"]]) for o in own for s in o) for c, own in zip(g["chance"], g["own"]))       # chance's part of every end times that of even play
    assert min(g["value"]) == -1 and max(g["value"]) == 1 and abs(even - 1) < 1e-9
    for x in g["inputs"]:
        own, seen, turn = cards(x, R)
        assert x[-2:] == [own / (R - 1), 0 if seen is None else seen / (R - 1)] and 0 <= x[-2] <= 1 and 0 <= x[-1] <= 1
    mine, most = ends(g, R)
    off = same(mine, by_rules(R, bet))
    assert most == 1 and max(off) < 1e-9, off
    r["off_rules"] = max(off)
    if kind == "thick":
        two, most = ends(read(plain(kind, bet, 2)), R)
        off = same(two, mine)
        assert most == 8 and max(off) < 1e-9, (off, most)
        r["off_two_suits"] = max(off)
    return r


# ---------------------------------------------------------------- unsettled, and exact play


def last_error(kind, bet):
    n = C.game_of(kind, bet)
    p = subprocess.run([str(LAB), "run", "--games", n, "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", "1"], check=True, capture_output=True, text=True, creationflags=C.IDLE)
    d = pd.read_csv(io.StringIO(p.stdout), comment="#").sort_values("steps")
    assert set(d.game) == {n} and d.steps.iloc[-1] == 5000, d.tail()
    return float(d.nash_conv_last.iloc[-1]) / (2 * (1 + sum(int(b) for b in bet.split("-"))))


def error(g, policy):
    """NashConv over the range (2), straight from the learner's file: each player's best answer, last decisions first"""
    A, NI = g["actions"], len(g["player"])
    x, total = policy.reshape(-1).tolist(), 0.0
    depth = [0] * NI
    for i in range(NI):
        b = g["before"][i]
        while b >= 0:
            depth[i], b = depth[i] + 1, g["before"][b // A]
    order = sorted(range(NI), key=lambda i: -depth[i])
    for p in (0, 1):
        q, root = [0.0] * (NI * A), 0.0
        for c, v, own in zip(g["chance"], g["value"], g["own"]):
            for z in own[1 - p]:
                c *= x[z]
            q[own[p][-1]] += c * (v if p == 0 else -v)                      # both players move in every game
        for i in order:
            if g["player"][i] == p:
                best = max(q[i * A + a] for a in g["legal"][i])
                if g["before"][i] >= 0:
                    q[g["before"][i]] += best
                else:
                    root += best
        total += root
    return total / 2


def solve(kind, bet):
    out, n = C.exact_of(kind, bet), C.game_of(kind, bet)
    out.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    with tempfile.TemporaryDirectory(dir=C.HOME) as d:                      # t51_traits.solve with its goal as an argument
        subprocess.run([str(U.RUN), n, U.UC, "0", "20000", "1e-12" if kind == "thick" else "1e-7", "-", "1", f"{d}/x"], check=True, capture_output=True, creationflags=C.IDLE)
        c, m = pd.read_csv(f"{d}/x.csv").iloc[-1], int(open(f"{d}/x.info").read().split()[1])
        x = np.fromfile(f"{d}/x.bin")
    x = x[-2 * m:-m] if c.nash_conv <= c.nash_conv_last else x[-m:]
    t, g = t27_noise.tree_of(n), read(C.json_of(kind, bet))
    A, NI = g["actions"], len(g["player"])
    assert t.NI == NI and t.player.tolist() == g["player"] and [int(k) for k in t.nact] == [len(k) for k in g["legal"]] and len(x) == t.NS
    p = np.zeros((NI, A))
    for i in range(NI):
        p[i, g["legal"][i]] = x[t.off[i]:t.off[i] + t.nact[i]]
    assert np.isfinite(p).all() and (p >= 0).all() and np.abs(p.sum(1) - 1).max() < 1e-9
    r = dict(game=n, passes=int(c.iteration), tree=float(U.nash_conv(t, x)), file=error(g, p), seconds=time.time() - begun)
    assert r["file"] < 1e-4 and abs(r["file"] - r["tree"]) < 1e-12, r
    p.tofile(f"{out}.f64")
    out.with_suffix(".json").write_text(json.dumps(r))
    print(f"  exact play, {kind} {bet}: error {r['file']:.1e} of the range from the learner's file, {r['tree']:.1e} from the tree, {r['passes']} passes, {r['seconds']:.0f} s", flush=True)


def look(kind, bet):
    """Everything about one game but its solution, once"""
    f = C.HOME / "looked.json"
    done = read(f) if f.exists() else {}
    key = f"{kind} {bet}"
    if key not in done:
        with C.turn(60 if kind == "thin" else 10):
            begun = time.time()
            write(kind, bet)
            r = check(kind, bet)
            r["cfr_last"] = last_error(kind, bet)
            r["unsettled"] = r["cfr_last"] > 1e-12
            f.write_text(json.dumps(done | {key: r}, indent=0))
        print(f"  {key}: {r['places']} places, {r['ends']:,} ends, unsettled: {r['unsettled']}, {time.time() - begun:.0f} s", flush=True)
        return r
    return done[key]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.HOME.mkdir(parents=True, exist_ok=True)
    meter = C.Meter("games")
    chosen, spare, rows = [], list(C.SPARE), []
    for bet in C.BETS:
        while True:
            x = [look(kind, bet) for kind in C.KINDS]
            rows += x
            if all(r["unsettled"] for r in x):
                chosen.append(bet)
                break
            bet = spare.pop(0)                                              # an IndexError here means that no bet size is left
    (C.HOME / "bets.json").write_text(json.dumps(chosen))
    for kind, bet in itertools.product(C.KINDS, chosen):
        if not C.exact_of(kind, bet).with_suffix(".json").exists():
            with C.turn(60 if kind == "thin" else 15):
                solve(kind, bet)
    for r in rows:
        f = C.exact_of(r["kind"], r["bets"]).with_suffix(".json")
        r |= dict(exact_error=read(f)["file"], exact_passes=read(f)["passes"]) if f.exists() else {}
    pd.DataFrame(rows).to_csv(TABLE, index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
