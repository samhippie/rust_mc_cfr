"""Topics 71 and 72: what the kept policies are worth            (C:/Users/Sam/.venvs/cfr-lab)

    python t71_score.py run TOPIC [KIND ...]     every part that is there -> HOME/scores/PART.csv, all together -> results/TOPIC-learned.csv
    python t71_score.py apart                    topic 72: how far the tables' play differs between a kind's draws -> results/t72-apart.csv
    python t71_score.py check                    against dropped_moves.py and topic 69's stored scores, and one policy with moves put in by hand

ALL ERRORS ARE IN THE PAYOFFS OF THE LEARNER'S FILE, both seats together: of range 2 for cards and dice, for Goofspiel the game's own, where a win is about 1 (topic 72, amendment 10). t68_score.py and dropped_moves.py scale
every file to a range of 2 themselves; `unit` takes that back, so that the 0.1 of a lead, too, is in the file's payoffs. The errors are t68_score.py's, worth, leads and visits are dropped_moves.py's; both files are only called. A line is one policy: game, player, who (`avg` the averaged weights,
which the lines take; `net` the last ones), seed, pass (800, 900, 1,000).
  err, open, hidden   what perfect answers win; what they win with moves only that the policy plays at 0.1% or more; the difference
  moves               the part of `hidden` in VANISHED MOVES: perfect answers may also use moves under 0.1% at places that come up once a pass or more in the policy's own play (49,880 games), minus `open`
  places              the part in VANISHED PLACES: the same with the places that come up less than once a pass. The two needn't add up to `hidden`
  rare                places with a choice that come up less than once a pass
  drop, lead          dropped good moves: of the places with ten visits or more where one move is worth at least 0.1 more than every other one (`lead`) those where it has under 0.1% (`drop`)
  seldom              places with a choice and under ten visits a pass where one move is worth at least 0.1 more than every other one (topic 72, amendment 6)

APART (topic 72, the answer to amendment 1, and amendment 11). A draw's table is the mean of both seeds' policies (averaged weights, pass 1,000), and its visits are those of this mean policy against itself. For two draws of a kind:
at each place half the summed absolute difference of the two tables' chances; the mean over the places WITH A CHOICE, weighted by the mean of the two tables' visits. Then the median over the 28 pairs of draws: `apart`. Beside it the same
over all places (`all_places`; forced moves can't differ and pull it down), and the distance between the two seeds of one draw.
"""

import itertools
import json
import os
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t71_core as C
import t71_games as G
import t72_core as K

os.environ["T68_CORE"] = str(C.CORE)                                        # t68_core.py pins the process when it is imported
import numpy as np

import dropped_moves as M
import t68_score as S

GAMES, LOW, READ, WHO = 49_880, 1e-3, (800, 900, 1000), ("avg", "net")
COLUMNS = ("err", "open", "hidden", "moves", "places", "rare", "drop", "lead", "seldom")
assert S.K.LOW == LOW and S.GAMES == GAMES


def stored(stem):
    j = json.loads(Path(f"{stem}.json").read_text())
    x = np.fromfile(f"{stem}.f64").reshape(len(j["index"]), j["infosets"], j["actions"])
    return {tuple(i): p for i, p in zip(j["index"], x)}


def unit(g):
    """The file's payoffs per payoff of range 2: 1 for cards and dice, 1.45 to 1.75 for Goofspiel"""
    x = float(g.range) / 2
    return 1.0 if abs(x - 1) < 1e-9 else x


def measure(h, g, p):
    """h: t68_score.Game, g: dropped_moves.Game"""
    r, k = S.measure(h, p[None]), unit(g)
    q, ok = np.where(h.ok, p, 0)[:, :, None], h.ok[:, :, None]
    low, n = q < LOW, g.visits(p, GAMES)
    often = (n >= 1)[:, None, None]
    whole, open_, moves, places = (float(x[0]) for x in h.errors(q, ok, ok & ~low, ok & (~low | often), ok & (~low | ~often)))
    assert abs(whole - r["err"]) < 1e-12 and abs(whole - open_ - r["hidden"]) < 1e-12
    drop, lead, _, ahead, _ = M.dropped(g, p, GAMES, 10, 0.1 / k, LOW)
    return dict(err=k * whole, open=k * open_, hidden=k * (whole - open_), moves=k * (moves - open_), places=k * (places - open_), rare=int((h.choice & (n < 1)).sum()), drop=int(drop.sum()), lead=int(lead.sum()),
                seldom=int((h.choice & (n < 10) & (ahead >= 0.1 / k)).sum()))


def part(game, player):
    out = C.HOME / "scores" / f"{C.file_of(game)}-{player}.csv"
    if not out.exists():
        path, d = str(G.json_of(game)), stored(C.HOME / "parts" / f"{C.file_of(game)}-{player}")
        h, g = S.Game(path), M.Game(path)
        C.table(out, [dict(who=w, seed=s, t=t, **measure(h, g, d[w, s, t])) for w in WHO for s in K.SEEDS for t in READ])
    return C.rows_of(out)


def games(topic, kinds):
    if topic == "t71":
        return [(dict(pair=r[m]["pair"], seed_of=r[0], mode=G.MODES[m - 1]), r[m]["game"]) for r in G.pairs()[:G.LEARNED] for m in (1, 2)]
    return [(dict(kind=k, seed_of=s), n) for k, s, n in K.chosen() if not kinds or k in kinds] + ([(dict(kind="first", seed_of=92502), K.FIRST)] if not kinds or "first" in kinds else [])


def run(topic, *kinds):
    rows, turn = [], C.Turn()
    for key, g in games(topic, kinds):
        for player in ("net", "table"):
            if (C.HOME / "parts" / f"{C.file_of(g)}-{player}.csv").exists():
                turn.piece(8)
                rows += [dict(key, game=g, player=player, **r) for r in part(g, player)]
            else:
                print(f"missing: {player} on {g}")
    turn.end()
    C.table(C.RESULTS / f"{topic}-learned.csv" if not kinds else C.HOME / f"learned-{'-'.join(kinds)}.csv", rows)
    print(f"{len(rows)} policies scored; {C.spent():.0f} core-seconds of {topic}")


def tables(game):
    """(both seeds' mean policy, its visits, the two seeds' own policies)"""
    d = stored(C.HOME / "parts" / f"{C.file_of(game)}-table")
    each = [d["avg", s, 1000] for s in K.SEEDS]
    g = M.Game(str(G.json_of(game)))
    p = np.where(g.mask, sum(each) / len(each), 0)
    return p, g.visits(p, GAMES), each, g.mask.sum(1) > 1


def distance(p, q, weight):
    return float((np.abs(p - q).sum(1) / 2 * weight).sum() / weight.sum())


def apart():
    rows = []
    with C.lock(60):
        for kind in K.KINDS:
            x = [tables(g) for _, _, g in K.chosen(kind)]
            pairs = [(distance(a[0], b[0], (a[1] + b[1]) / 2 * a[3]), distance(a[0], b[0], (a[1] + b[1]) / 2)) for a, b in itertools.combinations(x, 2)]
            rows.append(dict(kind=kind, draws=len(x), pairs=len(pairs), apart=statistics.median(a for a, _ in pairs), all_places=statistics.median(b for _, b in pairs), least=min(a for a, _ in pairs), most=max(a for a, _ in pairs),
                             seeds_apart=statistics.median(distance(*y[2], y[1] * y[3]) for y in x)))
    C.table(C.RESULTS / "t72-apart.csv", rows)
    for r in rows:
        print(r)


def check():
    ok = []

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)

    with C.lock(60):
        old = "signal:seed=68386:ranks=5:cap=3:suits=1:rounds=2:independent=0"
        path = str(G.json_of(old, C.DATA / "t61"))
        h, g, d = S.Game(path), M.Game(path), stored(C.DATA / "t61/parts/68386-a")
        theirs = {(r["who"], int(r["seed"]), int(r["t"])): r for r in C.rows_of(C.RESULTS / "t69-scores.csv") if r["game"] == "68386" and r["arm"] == "a"}
        off, off2, n = 0.0, 0.0, 0
        for k in [(w, s, t) for w in WHO for s in (1, 2) for t in READ]:
            r = measure(h, g, d[k])
            off, off2 = max(off, *(abs(r[c] - float(theirs[k][c])) for c in ("err", "open", "hidden", "drop", "lead"))), max(off2, abs(r["err"] - 2 * g.error(d[k])))
            n += 1
            assert -1e-12 <= r["moves"] <= r["hidden"] + 1e-12 and -1e-12 <= r["places"] <= r["hidden"] + 1e-12
        say("topic 69's stored scores", off < 1e-9 and off2 < 1e-12, f"{n} policies of signal 68386: whole, open and hidden error, dropped moves and leads, off by at most {off:.0e} (stored with ten digits); the whole error against dropped_moves.py: {off2:.0e}")
        # by hand: exact play of a small game with one good move put under 0.1%, at a common place and at one that its own player hardly ever reaches
        game = K.FIRST
        G.json_of(game).parent.mkdir(parents=True, exist_ok=True)
        if not G.json_of(game).exists():
            import t71_views as V
            V.prepare(game, G.json_of(game))
        path = str(G.json_of(game))
        h, g = S.Game(path), M.Game(path)
        base = np.where(g.mask, 0.7 * play(game, h) + 0.3 * g.mask / g.mask.sum(1, keepdims=True), 0)      # every move is played
        r0 = measure(h, g, base)
        say("nothing under 0.1%: no hidden error", abs(r0["hidden"]) < 1e-12 and r0["drop"] == 0, f"open {r0['open']:.3f}")
        value, n = np.nan_to_num(g.worth(base), nan=-9.0), g.visits(base, GAMES)
        lead = np.sort(value, 1)[:, -1] - np.sort(value, 1)[:, -2]
        i = int(np.argmax(np.where(g.mask.sum(1) > 1, lead * n, 0)))
        a = int(value[i].argmax())
        q = base.copy()
        q[i] = q[i] / (1 - q[i, a]) * (1 - 5e-4)
        q[i, a] = 5e-4
        r = measure(h, g, q)
        say("a good move put under 0.1% at a common place", r["hidden"] > 1e-3 and abs(r["moves"] - r["hidden"]) < 1e-12 and abs(r["places"]) < 1e-12 and r["drop"] == 1, f"{n[i]:.0f} visits: hidden {r['hidden']:.4f}, all of it a vanished move")
        # the same at the best place that both players can leave behind: its own player's way there and all raises of the other one get 0.2%
        for i in np.argsort(-np.where(g.mask.sum(1) > 1, lead * n, 0)):
            a, far, last = int(value[i].argmax()), base.copy(), int(g.before[i])
            far[i] = far[i] / (1 - far[i, a]) * (1 - 5e-4)
            far[i, a] = 5e-4
            way = {}
            while last >= 0:
                way[last // g.A], last = last % g.A, int(g.before[last // g.A])
            way |= {j: 2 for j in range(g.n) if g.player[j] != g.player[i] and g.mask[j, 2]}
            for j, b in way.items():
                far[j] = far[j] / (1 - far[j, b]) * (1 - 2e-3)
                far[j, b] = 2e-3
            m, r = g.visits(far, GAMES)[i], measure(h, g, far)
            if m < 1 and r["hidden"] > 0:
                break
        say("a good move put under 0.1% at a place that hardly comes up", m < 1 and r["hidden"] > 1e-9 and abs(r["places"] - r["hidden"]) < 1e-12 and abs(r["moves"]) < 1e-12 and r["drop"] == 0, f"{m:.2f} visits: hidden {r['hidden']:.1e}, all of it a vanished place")
        # one game in two units: every size grows with the payoffs, and a lead has to be 0.1 in the file's own
        big = C.HOME / "check-unit.json"
        j = json.loads(Path(path).read_text())
        good = []
        for f in (1.6, 0.5):
            C.write(big, json.dumps(j | dict(value=[f * v for v in j["value"]])))
            g2, r1 = M.Game(str(big)), measure(h, g, q)
            r2, v = measure(S.Game(str(big)), g2, q), f * np.nan_to_num(g.worth(q), nan=-9.0)
            far1 = np.where(g.mask.sum(1) > 1, np.sort(v, 1)[:, -1] - np.sort(v, 1)[:, -2], 0)
            good.append(all(abs(r2[c] - f * r1[c]) < 1e-12 for c in ("err", "open", "hidden", "moves", "places")) and r2["lead"] == int(((far1 >= 0.1) & (g.visits(q, GAMES) >= 10)).sum()) and abs(unit(g2) - f) < 1e-12)
            seen = (r1["lead"], r2["lead"])
        big.unlink()
        say("payoffs 1.6 times and half as large", all(good), f"errors grow with them; with half of them {seen[1]} leads of 0.1 instead of {seen[0]}")
        w = np.array([3.0, 1.0])
        x, y = np.array([[1.0, 0], [0.5, 0.5]]), np.array([[0.8, 0.2], [0, 1.0]])
        say("the distance of two tables", abs(distance(x, y, w) - (3 * 0.2 + 0.5) / 4) < 1e-15 and distance(x, x, w) == 0)
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def play(game, h):
    """Exact play as places x kinds of moves, by UC (t51_traits.solve's program and call; the tree is exported by this topic's)"""
    import t71_play
    return t71_play.exact(game)[0]


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(run=run, apart=apart, check=check)
    if what not in stages:
        sys.exit(__doc__)
    C.use(rest[0] if rest else "t72")
    C.begin(f"score {what} {' '.join(rest)}"[:100])
    sys.exit(stages[what](*rest) is False)
