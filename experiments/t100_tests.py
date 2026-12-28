"""Topic 100: tests (C:/Users/Sam/.venvs/t29-torch). Started by t100_run.py under its lock, one section at a time, on topic 89's and 94's look bet 2-2-3 alone. Prints no error or level of a player

    python t100_tests.py jobs        every part's settings against the .json of topic 94's L75, topic 94's R and follow-up F25's L75-V
    python t100_tests.py plain       X with its own guesses put in the exact worths' place, 300 of 1,000 passes with the new kept ones, against topic 94's stored L75: plays, averaged plays, visits, weights and Adam's memories, dice, readings
    python t100_tests.py taught      the same for XV up to pass 60, against F25's program as it is
    python t100_tests.py worths OUT  the exact worths of six stored plays -> OUT, for t100_run.py to hold against b12_lib.py; one of them against plain Python here
    python t100_tests.py credit      XV for 11 passes: credit, aims and spread of the games of passes 1, 5 and 11 against a plain loop over every game; X's first pass is L75's; STOP
    python t100_tests.py dice        R75's first two rounds of pass 1 are L75's; V1's lessons are the first rounds of V75's
    python t100_tests.py price       30 passes of every arm: seconds as JSON
    python t100_tests.py check       what finished parts hold
"""

import hashlib
import json
import math
import os
import pathlib
import sys
import tempfile
import time

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t100/bin/T/bin/"
sys.path.insert(0, BIN)                                                     # the pinned copies come first, from here on
import t100_core as K
import t100_learn as Q

A, G, L, T, C, torch = Q.A, Q.G, Q.L, Q.T, Q.C, Q.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (Q, Q.B, A, A.B, C, G, T, A.R, L, A.N))
FAILED, SEEDS = [], (1, 2)


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def policies(stem, m):
    """{(who, seed, pass): policy}"""
    x = torch.frombuffer(bytearray(open(f"{stem}.f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {tuple(k): p for k, p in zip(m["index"], x)}


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == 1]
    return dict(zip(kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), 2, m["infosets"])))


def alike(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(alike(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(alike(x, y) for x, y in zip(a, b)) if isinstance(a, (list, tuple)) else a == b


def run(job, **more):
    """A training -> dict of all it leaves"""
    keep, avg, seen, last, saved = {}, {}, {}, {}, {}
    (_, _, _, rows, took), credit = Q.learn(job | more, keep, avg, seen, last, saved)
    watch = A.LAST["watch"]
    return dict(keep=keep, avg=avg, seen=seen, last=last, saved=saved, rows=rows, took=took, credit=credit, watch=watch, states=A.LAST["states"])


class own_instead:
    """The own guesses take the exact worths' place, which are worked out all the same"""

    def __enter__(self):
        self.once, self.worths, last = T.once, Q.worths, [None]

        def once(game, values):
            last[0] = values
            return self.once(game, values)

        def worths(game, play):
            self.worths(game, play)
            return last[0]
        T.once, Q.worths = once, worths

    def __exit__(self, *_):
        T.once, Q.worths = self.once, self.worths


# ---------------------------------------------------------------- settings


def jobs():
    bad, count = [], {}
    r = meta(K.T94 / "parts/T-1_1_3-R")
    for p in K.parts():
        j, bet, no = p["job"], p["stem"].name.split("-")[1], []
        arm, old = j["arm"], bet.replace("_", "-") in K.STORED
        m = meta(K.T94 / "parts" / f"T-{bet if old else '1_1_3'}-L75")
        v = meta(K.F25 / "parts-T" / f"T-{bet if old else '1_1_3'}-L75-V")
        want = m["settings"] | (dict(rounds=r["settings"]["rounds"]) if arm == "R75" else {})
        lessons = {k: x for k, x in v["extra"].items() if k != "steps"}
        lessons = {"V75": lessons, "XV": lessons, "V1": lessons | dict(rounds=1)}.get(arm)
        got = G.options(j["variant"])[1]
        no += [f"setting {k}" for k in set(want) | set(got) if want.get(k) != got.get(k)]
        no += [k for k, (x, y) in dict(lam=(j["lambda"], m["lambda"]), aim=(j["lambda_value"], m["lambda_value"]), v=(v["settings"], m["settings"]), passes=(j["passes"], m["passes"]), stop=(j["stop"], 300), seeds=(j["seeds"], [1, 2]), extra=(j["extra"], lessons), keep=(j["keep"], [0, 50, 100, 150, 200, 250, 280, 290, 300]),
                                               save=(j["save"], [300]), credit=(j["credit"], "exact" if arm in ("X", "XV") else "own"), coin=(m["coin"], 0.6), pull=(m["pull"], 0.1)).items() if x != y]
        no += ["game"] if j["game"] != (m["file"] if old else f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t100/games/T_{bet}.json") or not all(os.path.exists(j[k]) for k in ("game", "exact")) or f"bets={bet.replace('_', '-')}" not in json.load(open(j["game"]))["game"] else []
        no += ["rival"] if not j["rival"].endswith(f"{'t94' if old else 't100'}/parts/T-{bet}-L75") else []
        count[arm] = count.get(arm, 0) + 1
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    say("jobs", not bad and count == dict(X=12, XV=12, V1=12, R75=12, L75=4, V75=4), f"{sum(count.values())} parts, {count}, each with the settings of topic 94's stored L75 (R75 but for six rounds, as topic 94's R; the lessons F25's, V1's with one round)" + "".join(f"; NOT {x}" for x in bad[:9]))


# ---------------------------------------------------------------- bit for bit


def plain():
    stem = K.rival(K.LOOK)
    m = meta(stem)
    old, seen, at = policies(stem, m), visits(stem, m), torch.load(f"{stem}.pt")
    with own_instead():
        x = run(K.job(K.LOOK, "X"))
    both = [(w, t) for w, d in (("net", x["keep"]), ("avg", x["avg"])) for t in d if (w, 1, t) in old]
    differ = [f"{w} {t}" for w, t in both if not all(torch.equal((x["keep"] if w == "net" else x["avg"])[t][r], old[w, s, t]) for r, s in enumerate(SEEDS))]
    differ += [f"visits {t}" for t in x["seen"] if t in seen and not torch.equal(x["seen"][t], seen[t])]
    say("bit for bit", not differ and [t for w, t in both if w == "net"] == [0, 100, 200, 280, 290, 300] and [t for w, t in both if w == "avg"] == [200, 280, 290, 300] and list(x["keep"]) == K.KEPT == list(x["seen"]) and list(x["avg"]) == [200, 250, 280, 290, 300],
        f"X with its own guesses in the exact worths' place, 2-2-3, both seeds, stopped after pass 300 of 1,000: play at passes 0, 100, 200, 280, 290 and 300, the averaged weights' from 200 on, and all visits are {'topic 94' + chr(39) + 's stored L75' if not differ else 'NOT the stored ones: ' + ', '.join(differ)}; kept beside them: 50, 150, 250")
    now = {k: v for k, v in x["saved"][300].items()}
    stored = {k: v for k, v in at["at"][300].items()}
    say("what is saved", alike(now, stored) and x["states"][300] == m["states"]["300"] and alike(x["last"]["weights"], stored["weights"]) and alike(x["last"]["avg"], stored["avg"]) and alike(x["watch"].first, at["first"]),
        f"weights, averaged weights, Adam's memories, {now['steps']} steps and the states of the three generators after pass 300, and the games and tosses of pass 1, bit for bit")
    with open(f"{stem}.csv") as f:
        lines = [y.rstrip("\n").split(",")[3:-1] for y in f][1:]
    lines = [y for y in lines if int(y[1]) <= 300]                          # seed, t, level, exact_at_mixed, exact_at_others, off_mixed, off_others, norm_bites, moved20, spread, ...
    mine = [[Q.number(y) for y in r] for r in x["rows"]]
    spread = {(int(y[0]), int(y[1])): float(y[9]) for y in lines}
    ours = {(s, t): z for t, s, z, _ in x["credit"].rows}
    say("the readings", mine == lines and len(lines) == 90 and len(ours) == 600 and all(ours[k] == z for k, z in spread.items()), f"{len(lines)} rows of the .csv up to pass 300 are the stored ones, and the spread in {len(spread)} of our {len(ours)} rows is theirs")
    gaps = {(t, s): g for t, s, _, g in x["credit"].rows if g is not None}
    say("the gap", sorted(gaps) == [(t, s) for t in K.KEPT[1:] for s in SEEDS] and all(0 < g < 1 for g in gaps.values()), f"worked out at the {len(gaps)} kept passes and seeds alone")
    print(f"     {x['took']:.1f} core-seconds of training")


class Ended(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies and the saved state: ends the old program there"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Ended


def taught():
    end, keep, seen, saved = 60, {}, Until(60), {}
    marks = dict(keep=[0, 10, 11, 20, 30, 50, 60], save=[end])
    job = K.B14.job_t(K.LOOK, "L75-V")
    try:
        A.learn(job | marks, keep, {}, seen, {}, saved)
        raise AssertionError("it didn't stop")
    except Ended:
        pass
    more = A.LAST["watch"].more
    with own_instead():
        x = run(K.job(K.LOOK, "XV"), stop=end, **marks)
    old = saved[end]
    dice = {k: [hashlib.sha256(bytes(d.tolist())).hexdigest() for d in old.pop(k)] for k in A.GENERATORS}
    now = dict(x["saved"][end])
    extra = now.pop("extra")
    differ = [t for t in keep if not torch.equal(keep[t], x["keep"][t]) or not torch.equal(seen[t], x["seen"][t])]
    say("bit for bit, lessons", not differ and set(keep) == set(x["keep"]) == set(marks["keep"]) and alike(now, old) and alike(extra, more.kept[end]) and x["states"][end] == dice and extra["steps"] == 640 * 6 and more is not x["watch"].more and type(more) is not type(x["watch"].more),
        f"XV with its own guesses in the exact worths' place, 2-2-3, both seeds, against the program of F25's L75-V as it is: play and visits at passes 0, 10, 11, 20, 30, 50 and 60 of 1,000, after six times of lessons, weights and both memories at 60 ({now['steps']} and {extra['steps']} steps) and the dice" + (f"; NOT at {differ}" if differ else ""))


# ---------------------------------------------------------------- worths and credit, by hand


def by_hand(path, q):
    """Every end of the game in plain Python: a place's worth is the mean result over the ends behind it, each weighted by the chance's part, the other seat's moves and the own ones from this place on -> {place: worth}"""
    g, q, sums = json.load(open(path)), q.flatten().tolist(), {}
    for c, v, own in zip(g["chance"], g["value"], g["own"]):
        for p, side in ((0, 1), (1, -1)):
            w = c * math.prod(q[z] for z in own[1 - p])
            for z in reversed(own[p]):
                w *= q[z]
                x = sums.setdefault(z // g["actions"], [0.0, 0.0])
                x[0] += w * v * side; x[1] += w
    return {i: a / b for i, (a, b) in sums.items() if b > 0}


def far(worth, hand, game):
    """-> largest difference at choices of seat 0, of seat 1, at empty places of seat 0, of seat 1, and how many places each"""
    out = []
    for empty in (False, True):
        for p in (0, 1):
            here = [i for i in hand if (i >= C.REAL) == empty and int(game.player[i]) == p]
            out.append((max(abs(worth[i].item() - hand[i]) for i in here), len(here)))
    return out


def worths(out):
    stem = K.rival(K.LOOK)
    m = meta(stem)
    game, old, rows = L.Game(m["file"]), policies(stem, m), []
    for t in (100, 300, 1000):
        for s in SEEDS:
            rows.append(Q.worths(game, old["net", s, t]))
    A.V.write(out, torch.stack(rows))
    x = far(rows[2], by_hand(m["file"], old["net", 1, 300]), game)
    say("worths by hand", max(a for a, _ in x) < 1e-6 and x[0][1] + x[1][1] == 4_820 and x[2][1] == x[3][1] == 240, f"2-2-3, topic 94's L75 at pass 300, seed 1, against plain Python: off by at most {x[0][0]:.0e} and {x[1][0]:.0e} at the {x[0][1]} and {x[1][1]} choices of the two seats, {x[2][0]:.0e} and {x[3][0]:.0e} at their {x[2][1]} and {x[3][1]} empty places")


def surprises(way, pay, v, lam):
    """The credit of each place of one seat's way through one game"""
    s = [pay[k] + (v[way[k + 1]] if k + 1 < len(way) else 0.0) - v[way[k]] for k in range(len(way))]
    return [math.fsum(lam ** (n - k) * s[n] for n in range(k, len(way))) for k in range(len(way))]


def loop(drawn, own, exact):
    """Game after game, seat after seat: a toss is paid at each empty place, the result after the last place -> places, credit by the exact worths, aims by the own guesses, and the credit without the coin and with the own guesses"""
    out, games = [[] for _ in range(5)], len(drawn.coins)
    coins, final = drawn.coins.double().tolist(), drawn.final.double().tolist()
    for row, way in enumerate(torch.where(drawn.valid, drawn.infosets, -1).tolist()):
        way, side, number, pay = [p for p in way if p >= 0], 1 if row < games else -1, 0, []
        for p in way:
            pay.append(side * coins[row % games][number] if p >= C.REAL else 0.0)
            number += p >= C.REAL
        bare = [0.0] * len(way)
        pay[-1] += final[row]; bare[-1] = final[row]
        mine = surprises(way, pay, own, 0.75)
        for x, y in zip(out, (way, surprises(way, pay, exact, 0.75), [a + own[p] for a, p in zip(mine, way)], surprises(way, bare, exact, 0.75), mine)):
            x += y
    return [torch.tensor(x, dtype=torch.float64) for x in out]


def credit():
    real, found, asked = Q.worths, {}, []

    def worths_(game, play):
        w = real(game, play)
        asked.append((play.clone(), w))
        return w
    call, over, given = A.Watch.__call__, Q.More.rounds_over, []

    def watch(self, t, played, **rest):
        found[t] = [(x[0], x[1].clone(), x[2].clone(), x[3].item(), asked[-2 + r]) for r, x in enumerate(played)]      # the two runs' worths asked for last
        return call(self, t, played, **rest)

    def rounds_over(self, t, *rest):
        given.extend(zip(range(t - len(self.past) + 1, t + 1), self.past))
        return over(self, t, *rest)
    once, owns = T.once, []

    def once_(game, values):
        owns.append(values.clone())
        return once(game, values)
    A.Watch.__call__, Q.worths, T.once, Q.More.rounds_over = watch, worths_, once_, rounds_over
    try:
        x = run(K.job(K.LOOK, "XV"), stop=11, keep=[0, 11], save=[11])
    finally:
        A.Watch.__call__, Q.worths, T.once, Q.More.rounds_over = call, real, once, over
    job, off, same, n, coin, other, spreads, lessons = K.job(K.LOOK, "XV"), [0.0] * 3, True, 0, 0.0, 0.0, 0.0, True
    game = L.Game(job["game"])
    draw = torch.Generator().manual_seed(1001)                              # seed 1's games, drawn here once more from the play the worths were worked out for
    for t in (1, 5, 11):
        for r in SEEDS:
            drawn, adv, aims, spread, (play, w) = found[t][r - 1]
            own = owns[6 * (t - 1) + 3 * (r - 1)]
            hand = by_hand(job["game"], play)
            off[0] = max(off[0], *(a for a, _ in far(w, hand, game)))
            place, a, b, bare, mine = loop(drawn, own.double().tolist(), hand)
            same = same and place.long().tolist() == drawn.place.tolist()
            off[1], off[2], n = max(off[1], (adv - a).abs().max().item()), max(off[2], (aims - b).abs().max().item()), n + len(a)
            coin, other = max(coin, (bare - a).abs().max().item()), max(other, (mine - a).abs().max().item())
            spreads = max(spreads, abs(((a - a.mean()) ** 2).mean().sqrt().item() / spread - 1), abs(next(z for t_, s, z, _ in x["credit"].rows if (t_, s) == (t, r)) / spread - 1))
            if t <= 10:
                lessons = lessons and torch.equal(given[t - 1][1][r - 1][2], aims)
    ends = game.reach(game.plan(found[1][0][4][0])).cumsum(0)
    leaves = torch.searchsorted(ends, torch.rand(2000, dtype=torch.float64, generator=draw) * ends[-1], right=True)
    say("the games' own play", torch.equal(game.final[leaves], found[1][0][0].final[:2000]) and torch.equal(game.infosets[leaves], found[1][0][0].infosets[:2000]), "seed 1's games of pass 1, drawn here once more from the play its worths were worked out for, are the games it trained on")
    say("the credit", same and off[0] < 1e-6 and off[1] < 1e-5 and off[2] < 1e-5 and coin > 0.3 and other > 0.05 and spreads < 1e-5 and [t for t, _ in given] == list(range(1, 11)) and lessons,
        f"XV, passes 1, 5 and 11, both seeds, {n:,} places passed in drawn games, against a plain loop with worths by hand: worths of the play that drew the games off by at most {off[0]:.0e}, the moves' credit {off[1]:.0e}, the value's aims {off[2]:.0e} (from the own guesses; the lessons get the same ones), the spread {spreads:.0e} of itself. "
        f"Without the coin credit would be off by up to {coin:.2f}, with the own guesses by up to {other:.2f}")
    a, b = run(K.job(K.LOOK, "X"), stop=1, keep=[0, 1], save=[1]), run(K.job(K.LOOK, "L75"), stop=1, keep=[0, 1], save=[1])
    say("X beside L75", torch.equal(a["keep"][0], b["keep"][0]) and alike(a["watch"].first, b["watch"].first) and a["states"] == b["states"] and not torch.equal(a["keep"][1], b["keep"][1]) and a["credit"].rows[0][2] != b["credit"].rows[0][2], "the same start, games, tosses and dice in pass 1, another spread, and another play after it")
    home, real_home = C.HOME, C.HOME == K.HOME
    with tempfile.TemporaryDirectory(dir=K.HOME / "tests") as d:
        def later(self, t, played, **rest):
            (pathlib.Path(d) / "STOP").touch() if t == 3 else None
            return call(self, t, played, **rest)
        C.HOME, A.Watch.__call__, code = pathlib.Path(d), later, None
        try:
            Q.train(str(pathlib.Path(d) / "x"), json.dumps(job | dict(stop=8, keep=[0, 8], save=[8])))
        except SystemExit as e:
            code = e.code
        finally:
            C.HOME, A.Watch.__call__ = home, call
        say("STOP", real_home and code == 3 and os.listdir(d) == ["STOP"], "looked for in t100 once a pass; made in pass 3 of a part, it ended there with code 3 and left nothing")


# ---------------------------------------------------------------- dice of R75 and V1


def dice():
    rounds, touched = [], G.touched

    def touched_(*a):
        rounds.append(list(touched(*a)))
        yield from rounds[-1]
    G.touched, x = touched_, {}
    try:
        for arm in ("L75", "R75"):
            rounds.clear()
            x[arm] = run(K.job(K.LOOK, arm), stop=1, keep=[0, 1], save=[1]) | dict(rounds=list(rounds))
    finally:
        G.touched = touched
    a, b = x["L75"], x["R75"]
    say("R75", len(a["rounds"]) == 2 and len(b["rounds"]) == 6 and all(len(y) == 16 for y in b["rounds"]) and alike(a["rounds"], b["rounds"][:2]) and not any(alike(y, z) for k, y in enumerate(b["rounds"]) for z in b["rounds"][:k]) and all(a["states"][1][k] == b["states"][1][k] for k in ("draws", "tosses"))
        and a["states"][1]["later"] != b["states"][1]["later"] and (a["saved"][1]["steps"], b["saved"][1]["steps"]) == (32, 96) and alike(a["watch"].first, b["watch"].first),
        "pass 1: the same games and tosses, the 32 minibatches of its first two rounds are L75's bit for bit, 64 others follow from dice of their own; the dice of the next pass's games stand where L75's do")
    lessons, dealt = [], A.B.dealt

    def dealt_(places, games, aims, part, orders, many, NI):
        lessons.append(([o.clone() for o in orders], list(dealt(places, games, aims, part, orders, many, NI))))
        yield from lessons[-1][1]
    A.B.dealt, y = dealt_, {}
    try:
        for arm in ("V75", "V1"):
            lessons.clear()
            x = run(K.job(K.LOOK, arm), stop=30, keep=[0, 9, 10, 30], save=[30])
            y[arm] = list(lessons), x["saved"][30]["extra"]["steps"], x["keep"]
    finally:
        A.B.dealt = dealt
    (v, n, p), (one, k, q) = y["V75"], y["V1"]
    say("V1", len(v) == 12 and len(one) == 3 and (n, k) == (1920, 480) and alike(one[0], v[0]) and len(one[0][1]) == 160 and all(alike(one[i][0], v[4 * i][0]) for i in range(3)) and not alike(v[1][0], v[4][0]) and torch.equal(p[9], q[9]) and not torch.equal(p[10], q[10]),
        "its 160 minibatches after pass 10 are those of V75's first round bit for bit (up to there the two runs are one); after passes 20 and 30, when the games are no longer the same, it still shuffles them as V75's first round does; 480 steps for 1,920 in 30 passes")


def price():
    out, begun = {}, time.process_time()
    for arm in K.ARM:
        out[arm] = run(K.job(K.LOOK, arm), stop=30, keep=[0, 30], save=[30])["took"]
    print(json.dumps(out | dict(all=time.process_time() - begun)))


# ---------------------------------------------------------------- finished parts


def finite(x):
    if isinstance(x, torch.Tensor):
        return bool(torch.isfinite(x).all())
    return all(finite(y) for y in (x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else True


def faults(p):
    """What is wrong with a part, in words"""
    j, stem, out = p["job"], K.text(p["stem"]), []
    if not K.there(p["stem"]):
        return ["missing"]
    arm, m = j["arm"], meta(stem)
    out += [k for k in ("arm", "variant", "lambda", "lambda_value", "passes", "stop", "credit", "step", "rival", "differs") if m[k] != j[k]]
    out += ["game"] if m["file"] != j["game"] else []
    out += ["settings"] if m["settings"] != G.options(j["variant"])[1] or (m["coin"], m["pull"]) != (0.6, 0.1) else []
    out += ["index"] if m["index"] != [[w, s, t] for w, ts in (("net", K.KEPT), ("avg", [200, 250, 280, 290, 300])) for t in ts for s in SEEDS] else []
    out += ["lessons"] if m.get("extra") != (j["extra"] | dict(steps=300 // 10 * 160 * j["extra"]["rounds"]) if j["extra"] else None) else []
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(json.load(open(j["game"]))["legal"]):
        legal[i, moves] = True
    new, w = policies(stem, m), torch.load(f"{stem}.pt")
    x = torch.stack(list(new.values()))
    out += ["not finite, or not chances that add up to 1"] if not finite(x) or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5 else []
    at = w["at"].get(300, {})
    out += [".pt"] if list(w["at"]) != [300] or not finite(w) or at["steps"] != (28_800 if arm == "R75" else 9_600) or len(at["weights"]) != 6 or not alike(at["weights"], w["weights"]) else []
    seen = visits(stem, m)
    games = {t: seen[t][:, legal.sum(1) == 1].sum(1) for t in seen}         # both seats pass as many empty places
    out += ["visits"] if list(seen) != K.KEPT or seen[0].any() or any((seen[b] - seen[a] < 0).any() for a, b in zip(K.KEPT, K.KEPT[1:])) or any((games[t] % 2).any() for t in games) else []
    with open(f"{stem}-credit.csv") as f:
        head, *rows = [y.rstrip("\n").split(",") for y in f]
    exact = arm in ("X", "XV")
    good = head == ["t", "seed", "spread"] + ["gap"] * exact and [(int(y[0]), int(y[1])) for y in rows] == [(t, s) for t in range(1, 301) for s in SEEDS] and all(0 < float(y[2]) < 9 for y in rows)
    good = good and (not exact or all((y[3] != "") == (int(y[0]) in K.KEPT) and (y[3] == "" or 0 < float(y[3]) < 2) for y in rows))
    out += ["-credit.csv"] if not good else []
    if not os.path.exists(f"{j['rival']}.json"):
        return [*out, "its rival is missing"]
    r = meta(j["rival"])
    old, v = policies(j["rival"], r), torch.load(f"{j['rival']}.pt")
    out += ["start, games or tosses of pass 1 aren't L75's"] if not alike(w["first"], v["first"]) or not all(torch.equal(new["net", s, 0], old["net", s, 0]) for s in SEEDS) else []
    if arm != "L75":
        out += ["pass 100 is L75's"] if any(torch.equal(new["net", s, 100], old["net", s, 100]) for s in SEEDS) else []
        out += ["dice"] if any(m["states"]["300"][k] != r["states"]["300"][k] for k in ("draws", "tosses")) else []
    return out


def check():
    rows = K.parts()
    bad = {p["stem"].name: x for p in rows if (x := faults(p))}
    say("check", not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole, finite, their chances add up to 1, settings, kept passes, steps and lessons are the plan's; start, games and tosses of pass 1 and the dice after pass 300 are L75's, and pass 100 isn't; {600} rows of the credit's spread each, the gap at kept passes for X and XV"
        + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    dict(jobs=jobs, plain=plain, taught=taught, worths=worths, credit=credit, dice=dice, price=price, check=check)[what](*rest)
    sys.exit(bool(FAILED))
