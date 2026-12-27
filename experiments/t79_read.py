"""Topic 79: every reading of the plan and the lab's amendments            (C:/Users/Sam/.venvs/cfr-lab)

    python t79_read.py check          the stored runs of topics 61, 69, 72 and F8: must give the plan's table; whole error against the trainers' own; the gate's stuck moves against the coordinator's count
    python t79_read.py tries          -> results/t79-tries.csv, one row a run, and each size's geometric mean
    python t79_read.py gates          -> results/t79-gates.csv, one row a game and arm, and both gates' readings
    python t79_read.py main           -> results/t79-scores.csv (a row a run), t79-games.csv (a row for every seed looked at, with the arms' errors), t79-verdicts.json, and the text

Payoffs have range 2, as in the learner's files. A run is a game and a seed. LAST and AVERAGED weights are the network's at a pass and their running mean.
  error     both sides' gains by a best answer, added; averaged weights, mean of passes 800, 900, 1,000 (`error_last`: last weights)
  look      what a player wins a game who knows the play and leaves it only where a move is worth 0.08 more (exact worths under the play), mean of the two seats, averaged weights at 1,000; look_sunk: only by moves under 0.1%
  asked     last weights: a move goes from 0.15 or more worse than the play to 0.08 or more better within two readings 100 passes apart, at a place with ten visits a pass at the second. sunk, sunk4: under 0.1% and 0.01% then; stand: median chance then
  back      of the sunk ones, 100 passes later: a tenth of the rest or more, and no worse than the play. still: under that, and still 0.08 ahead. Rest: reference x e^(worth / the arm's USUAL pull), normalised, the reference that was in force up to
            that reading, with its 5% share. back45, still45: the rest at 0.045 whatever the arm's pull
  soft      what the play loses a game, both seats, by moves worse than the play by 0.1 or more (chance x loss); spent: the chance alone, decisions a game
  won       exact payoff a game against P's network of the same game and seed, mean of both seats, both averaged weights at 1,000
Lines and bands as in the plan: a game's value is the mean of its seeds, then the log; bands are 90%, t. Bands of counts by redrawing games.
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t79_core as K
from t79_core import C

import numpy as np

GAMES, LEAD, ASKED, VISITS, POOR, FLOOR = 49_880, 0.08, 0.15, 10, 0.1, 1e-12
JUDGED = (800, 900, 1000)
T90 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895}


class Game:
    def __init__(self, path):
        g = json.loads(Path(path).read_text())
        self.n, self.A, self.name = len(g["player"]), g["actions"], g["game"]
        self.player, above = np.array(g["player"]), np.array(g["before"])
        self.legal = np.zeros((self.n, self.A), bool)
        for i, m in enumerate(g["legal"]):
            self.legal[i, m] = True
        self.choice, self.even = self.legal.sum(1) > 1, self.legal / self.legal.sum(1, keepdims=True)
        self.none = self.n * self.A                                         # the slot "nothing yet"
        self.above = np.where(above < 0, self.none, above)
        self.last = np.array([[o[p][-1] if o[p] else self.none for o in g["own"]] for p in (0, 1)])
        self.chance, self.pay = np.array(g["chance"]), np.array(g["value"])
        depth = np.zeros(self.n, int)
        for i in range(self.n):
            j = above[i]
            while j >= 0:
                depth[i], j = depth[i] + 1, above[j // self.A]
        self.layers = [(p, np.flatnonzero((depth == d) & (self.player == p))) for d in range(depth.max() + 1) for p in (0, 1)]
        self.layers = [(p, i) for p, i in self.layers if len(i)]

    def plan(self, q):
        """Each slot's own reach and chance, both seats in one"""
        x = np.zeros(self.none + 1)
        x[-1] = 1
        for _, i in self.layers:
            x[(i[:, None] * self.A + np.arange(self.A)).ravel()] = (x[self.above[i]][:, None] * q[i]).ravel()
        return x

    def look(self, q, plan=None):
        """-> visits a game by place, worth by move, worth less the play's (0 where nobody gets), given that the place is reached"""
        x = self.plan(q) if plan is None else plan
        worth, visits = np.zeros((self.n, self.A)), np.zeros(self.n)
        for p in (0, 1):
            come = self.chance * x[self.last[1 - p]]
            up, down = (np.bincount(self.last[p], w, self.none + 1) for w in (come * self.pay * (1 - 2 * p), come))
            for s, i in reversed(self.layers):
                if s != p:
                    continue
                a, b = (y[:-1].reshape(self.n, self.A)[i] for y in (up, down))
                worth[i] = np.where(b > 0, a / np.where(b > 0, b, 1), 0)
                b0 = (q[i] * b).sum(1)
                visits[i] = x[self.above[i]] * b0
                np.add.at(up, self.above[i], (q[i] * a).sum(1))
                np.add.at(down, self.above[i], b0)
        return visits, worth, np.where(self.legal, worth - (q * worth).sum(1, keepdims=True), 0)

    def error(self, q):
        x, total = self.plan(q), 0.0
        for p in (0, 1):
            up = np.bincount(self.last[p], self.chance * x[self.last[1 - p]] * self.pay * (1 - 2 * p), self.none + 1)
            for s, i in reversed(self.layers):
                if s == p:
                    np.add.at(up, self.above[i], np.where(self.legal[i], up[:-1].reshape(self.n, self.A)[i], -np.inf).max(1))
            total += up[-1]
        return total

    def pays(self, one, two):
        """Seat 1's payoff a game, `one` in seat 1 against `two`"""
        return float((self.chance * self.pay * self.plan(one)[self.last[0]] * self.plan(two)[self.last[1]]).sum())

    def against(self, x, y):
        """Payoff a game of x against y, mean of both seats"""
        return (self.pays(x, y) - self.pays(y, x)) / 2

    def rest(self, copy, worth, pull):
        z = np.where(self.legal, np.log(np.where(self.legal, 0.95 * copy + 0.05 * self.even, 1)) + worth / pull, -np.inf)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


def policies(stem, game):
    """(`last` or `avg`, seed, pass) -> policy, 0 where a move isn't legal"""
    index = json.loads(Path(f"{stem}.json").read_text())["index"]
    x = np.fromfile(f"{stem}.f64").reshape(len(index), game.n, game.A)
    return {("avg" if i[-3] == "avg" else "last", int(i[-2]), int(i[-1])): np.where(game.legal, q, 0) for i, q in zip(index, x)}


def read(game, P, seed, pull, base=None):
    """All readings of one run. base: P's network's averaged play, for `won`"""
    q = P["avg", seed, 1000]
    n, worth, lead = game.look(q)
    r = dict(error=np.mean([game.error(P["avg", seed, t]) for t in JUDGED]), error_last=np.mean([game.error(P["last", seed, t]) for t in JUDGED]))
    best = np.where(game.legal, lead, -9).argmax(1)
    at = np.arange(game.n)
    goes = game.choice & (lead[at, best] > LEAD) & (n > 0)
    for name, m in (("look", goes), ("look_sunk", goes & (q[at, best] < 1e-3))):
        r[name] = 0
        for p in (0, 1):
            x, z = q.copy(), m & (game.player == p)
            x[z] = 0
            x[z, best[z]] = 1
            r[name] += ((game.pays(x, q) - game.pays(q, q)) if p == 0 else (game.pays(q, q) - game.pays(q, x))) / 2
    poor = game.legal & (lead <= -POOR)
    r["soft"], r["spent"] = float((n[:, None] * np.where(poor, -q * lead, 0)).sum()), float((n[:, None] * np.where(poor, q, 0)).sum())
    seen = {}
    for t in range(100, 1001, 100):
        q = P["last", seed, t]
        n, worth, lead = game.look(q)
        copy = P["last", seed, t - 100] if t > 100 else game.even
        seen[t] = q, n * GAMES, lead, game.rest(copy, worth, pull), game.rest(copy, worth, 0.045)
    r |= dict(asked=0, sunk=0, sunk4=0, back=0, still=0, back45=0, still45=0)
    stand = []
    for t in range(200, 1001, 100):
        q, n, lead = seen[t][:3]
        asked = game.legal & (game.choice & (n >= VISITS))[:, None] & (seen[t - 100][2] <= -ASKED) & (lead >= LEAD)
        low = asked & (q < 1e-3)
        r["asked"] += int(asked.sum())
        r["sunk"] += int(low.sum())
        r["sunk4"] += int((asked & (q < 1e-4)).sum())
        stand += q[asked].tolist()
        if t < 1000:
            q, _, lead, *rests = seen[t + 100]
            for tail, rest in zip(("", "45"), rests):
                back = low & (q >= rest / 10) & (lead > 0)
                r["back" + tail] += int(back.sum())
                r["still" + tail] += int((low & ~back & (lead > LEAD)).sum())
    r["stand"] = stand
    r["won"] = game.against(P["avg", seed, 1000], base) if base is not None else None
    return r


def flat(r):
    return {k: float(np.median(v)) if k == "stand" and v else "" if k == "stand" or v is None else v for k, v in r.items()}


def geometric(x):
    return math.exp(sum(map(math.log, x)) / len(x))


def band(x):
    """Values above 0 -> geometric mean and its 90% band, by t"""
    y = np.log(x)
    half = T90[len(y) - 1] * y.std(ddof=1) / math.sqrt(len(y)) if len(y) > 1 else math.nan
    return [math.exp(v) for v in (y.mean(), y.mean() - half, y.mean() + half)]


def seconds(csv_file, seed, who, ts):
    x = [float(r[who]) for r in C.rows_of(csv_file) if int(r["seed"]) == seed and int(r["t"]) in ts]
    assert len(x) == len(ts)
    return sum(x) / len(x)


# ---------------------------------------------------------------- stages


def check():
    ok = []

    def say(good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {text}", flush=True)
    dice = [json.loads(p.read_text())["game"] for p in sorted((C.DATA / "t72/games").glob("liars_dice_4*.json"))]
    cards = [json.loads(p.read_text())["game"] for p in sorted((C.DATA / "t61/games").glob("*.json"))]
    # the plan's table: asked, sunk, back, error, look, won
    plan = {("dice", "P"): (84, 37, 0.21, 0.202, 0.053, None), ("dice", "S2"): (11, 1, None, 0.059, 0.002, -0.0021), ("dice", "tP"): (69, 5, 0.16, 0.045, 0.002, 0.0028),
            ("cards", "P"): (7, 7, 0.00, 0.077, 0.004, None), ("cards", "S1"): (0.3, 0.2, None, 0.018, 0.0003, -0.0019), ("cards", "tP"): (0.1, 0, None, 0.009, 0.0002, 0.0001)}
    plays, nets, worst = {}, {}, 0
    for (family, arm), want in plan.items():
        R = []
        for name in dice if family == "dice" else cards:
            s = K.stored(name, arm)
            if family == "cards" and (alt := C.DATA / f"t61/parts/{s.name}").with_name(s.name + ".json").exists():
                s = alt                                                     # the plan's table has topic 61's ten games
            if s is None:
                continue
            g = plays.setdefault(name, Game(K.file(name)))
            P = policies(s, g)
            for seed in (1, 2):
                nets.setdefault((name, seed), P["avg", seed, 1000] if arm == "P" else None)
                R.append(read(g, P, seed, K.pull_of(arm), None if arm == "P" else nets[name, seed]))
                level = [2 * float(r["average"]) for r in C.rows_of(f"{s}.csv") if int(r["seed"]) == seed and int(r["t"]) in JUDGED]
                worst = max(worst, abs(sum(level) / 3 - R[-1]["error"]))
        m = {k: np.mean([r[k] for r in R]) for k in ("asked", "sunk", "error", "look")}
        back, still = (sum(r[k] for r in R) for k in ("back", "still"))
        won = None if arm == "P" else np.mean([r["won"] for r in R])
        rate = back / (back + still) if back + still >= 10 else None
        got = (m["asked"], m["sunk"], rate, m["error"], m["look"], won)
        digits = ((0 if want[0] >= 1 else 1), (0 if want[1] >= 1 or want[1] == 0 else 1), 2, 3, 4 if want[4] < 0.001 else 3, 4)
        good = all((w is None) or (v is not None and abs(round(v, d + 1) - w) <= 0.5 * 10 ** -d + 1e-9) for v, w, d in zip(got, want, digits))
        say(good, f"{family}, {arm}: {len(R)} runs, asked {got[0]:.1f}, sunk {got[1]:.1f}, back {'-' if rate is None else f'{rate:.2f}'} of {back + still}, error {got[3]:.4f}, look {got[4]:.4f}, won {'-' if won is None else f'{won:+.4f}'}; the plan has {want}")
    say(worst < 1e-12, f"whole errors are the trainers' own, off by {worst:.0e} at most")
    # the gate's start, by the coordinator's count (amendment 4)
    for family, want in (("dice", [58, 20, 7, 36]), ("cards", [28, 13, 28, 54])):
        got = []
        for name in K.GATE[family]:
            g = Game(K.file(name))
            P = policies(K.stored(name, "P"), g)
            got.append(sum(int(stuck_of(g, P["last", s, 1000], P["last", s, 1000], 0.045).sum()) for s in (1, 2)))
        say(got == want, f"stuck moves the gate starts from, {family}: {got}, the amendments have {want}")
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def stuck_of(g, q, copy, pull):
    n, worth, lead = g.look(q)
    return g.legal & (g.choice & (n * GAMES >= VISITS))[:, None] & (lead > LEAD) & (q < g.rest(copy, worth, pull) / 10)


def tries():
    rows = []
    for f in sorted(K.TRIES.glob("*.csv")):
        if f.name.endswith(".moved.csv"):
            continue
        j, moved = json.loads(f.with_suffix(".json").read_text()), C.rows_of(str(f)[:-4] + ".moved.csv")
        for seed in (1, 2):
            short = j["passes"] == 200
            far = [(float(r["kl"]), float(r["kl_of_the_brakes_optimum"])) for r in moved if int(r["seed"]) == seed and r["kl_of_the_brakes_optimum"]]
            rows.append(dict(arm=j["arm"], family=K.family_of(j["game"]), game=j["game"], seed=seed, passes=j["passes"], error=seconds(f, seed, "last", (100, 200)) if short else seconds(f, seed, "average", JUDGED),
                             error_last=seconds(f, seed, "last", (200,) if short else JUDGED), kl_a_pass=np.mean([float(r["kl"]) for r in moved if int(r["seed"]) == seed]), step_over_the_brakes=np.median([a / b for a, b in far if b > 0]) if far else ""))
    C.table(C.RESULTS / "t79-tries.csv", rows)
    stored = {}
    for family, name in K.USED.items():
        s = K.stored(name, "P")
        g = Game(K.file(name))
        P = policies(s, g)
        stored[family] = np.mean([g.error(P["avg", k, t]) for k in (1, 2) for t in JUDGED]), np.mean([g.error(P["last", k, 1000]) for k in (1, 2)])
    print(f"P as stored on the two games: averaged weights cards {stored['cards'][0]:.4f}, dice {stored['dice'][0]:.4f}; last weights at 1,000, from which W begins: {stored['cards'][1]:.4f}, {stored['dice'][1]:.4f}")
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        mine = {f: [r for r in rows if r["arm"] == arm and r["family"] == f] for f in ("cards", "dice")}
        if any(len(x) != 2 for x in mine.values()):
            print(f"{arm}: not complete")
            continue
        game = {f: np.mean([r["error"] for r in x]) for f, x in mine.items()}
        out[arm] = geometric(list(game.values()))
        far = [r["step_over_the_brakes"] for x in mine.values() for r in x if r["step_over_the_brakes"] != ""]
        print(f"{arm:10} cards {game['cards']:.4f} (" + ", ".join(f"{r['error']:.4f}" for r in mine["cards"]) + f")  dice {game['dice']:.4f} (" + ", ".join(f"{r['error']:.4f}" for r in mine["dice"]) + f")  geometric mean {out[arm]:.4f}, of the four runs {geometric([r['error'] for x in mine.values() for r in x]):.4f}"
              + ("" if not far else "; a pass's KL over that of the brake's own optimum: cards " + ", ".join(f"{r['step_over_the_brakes']:.2f}" for r in mine["cards"]) + ", dice " + ", ".join(f"{r['step_over_the_brakes']:.2f}" for r in mine["dice"])))
    for letter in "FBW":
        mine = {a: x for a, x in out.items() if a.startswith(letter)}
        if len(mine) == 3:
            print(f"lowest {letter}: {min(mine, key=mine.get)}")


def way_back(counts, arm):
    """The gate's line in one family: counts = {arm: [(back, still) a game]} with P's. A rate a game, averaged; the pooled rate beside; no verdict if the two fall on different sides"""
    rate = {}
    for a, x in counts.items():
        each = [b / (b + s) if b + s else None for b, s in x]
        real = [e for e in each if e is not None]
        rate[a] = (np.mean(real) if real else math.nan, sum(b for b, _ in x) / max(1, sum(b + s for b, s in x)), each, sum(b + s for b, s in x))
    sides = [x >= 0.5 and x >= 2 * y for x, y in zip(rate[arm][:2], rate["P"][:2])]
    none = not rate[arm][3]
    return dict(mean=float(rate[arm][0]), pooled=float(rate[arm][1]), of=rate[arm][3], by_game=rate[arm][2], P=[float(x) for x in rate["P"][:2]], P_of=rate["P"][3], verdict="nothing to read" if none else "way back" if all(sides) else "none" if not any(sides) else "no verdict")


def gates():
    rows, verdict = [], {}
    for family, names in K.GATE.items():
        for name in names:
            g = Game(K.file(name))
            start = policies(K.stored(name, "P"), g)
            for f in sorted(K.GATES.glob(f"{C.file_of(name)}-*.csv")):
                if f.name.endswith((".moved.csv", "noluck.csv")):
                    continue
                arm = json.loads(f.with_suffix(".json").read_text())["arm"]
                P, pull = policies(str(f)[:-4], g), K.pull_of(arm)
                r = dict(gate="F", family=family, game=name, arm=arm, stuck=0, visited=0, floor=0, floor_poor=0, floor_stuck=0)
                r |= {f"{k}{tail}_{t}": 0 for t in (100, 200) for k in ("back", "still", "gone") for tail in ("", "45", "_above")}
                for seed in (1, 2):
                    q0 = P["last", seed, 0]
                    assert np.abs(q0 - start["last", seed, 1000]).max() < 1e-6
                    stuck = stuck_of(g, q0, q0, 0.045)                      # the same moves for every arm
                    r["stuck"] += int(stuck.sum())
                    n, _, lead = g.look(q0)                                 # what W's floor lifts from its first pass on, whatever a move is worth
                    visited = g.legal & (g.choice & (n * GAMES >= 1))[:, None]
                    low = visited & (q0 < FLOOR)
                    for k, x in (("visited", visited), ("floor", low), ("floor_poor", low & (lead < -LEAD)), ("floor_stuck", low & stuck)):
                        r[k] += int(x.sum())
                    for t in (100, 200):
                        q = P["last", seed, t]
                        _, worth, lead = g.look(q)
                        for tail, a, among in (("", pull, stuck), ("45", 0.045, stuck), ("_above", pull, stuck & (q0 >= FLOOR))):
                            back = among & (q >= g.rest(P["last", seed, t - 100], worth, a) / 10) & (lead > 0)
                            still = among & ~back & (lead > LEAD)
                            for k, x in (("back", back), ("still", still), ("gone", among & ~back & ~still)):
                                r[f"{k}{tail}_{t}"] += int(x.sum())
                r["error_0"], r["error_100"], r["error_200"] = (np.mean([g.error(P["last", s, t]) for s in (1, 2)]) for t in (0, 100, 200))
                rows.append(r)

    def rates(family, arm, t, tail=""):
        x = [(r[f"back{tail}_{t}"], r[f"still{tail}_{t}"]) for r in rows if r["family"] == family and r["arm"] == arm]
        each = [b / (b + s) if b + s else None for b, s in x]
        real = [e for e in each if e is not None]
        return np.mean(real) if real else math.nan, sum(b for b, _ in x) / max(1, sum(b + s for b, s in x)), each, sum(b + s for b, s in x)
    for arm in dict.fromkeys(r["arm"] for r in rows):
        for family in K.GATE:
            if not any(r["arm"] == arm and r["family"] == family for r in rows):
                continue
            mean, pooled, each, many = rates(family, arm, 100)
            p = rates(family, "P", 100)
            sides = [x >= 0.5 and x >= 2 * y for x, y in ((mean, p[0]), (pooled, p[1]))]
            v = "way back" if all(sides) else "none" if not any(sides) else "no verdict"
            verdict.setdefault(arm, {})[family] = dict(mean=mean, pooled=pooled, of=many, by_game=each, verdict=v, at_200=rates(family, arm, 200)[:2], at_pull_045=rates(family, arm, 100, "45")[:2], without_moves_under_the_floor=rates(family, arm, 100, "_above")[:2])
            err = [np.mean([r[k] for r in rows if r["arm"] == arm and r["family"] == family]) for k in ("error_0", "error_100", "error_200")]
            print(f"{arm:8} {family:5} back / (back + still) after 100 passes: mean of games {mean:.2f}, pooled {pooled:.2f} of {many} (by game " + ", ".join("-" if e is None else f"{e:.2f}" for e in each) + f"); after 200 {rates(family, arm, 200)[0]:.2f}, {rates(family, arm, 200)[1]:.2f}"
                  + (f"; with the rest at 0.045: {rates(family, arm, 100, '45')[0]:.2f}, {rates(family, arm, 100, '45')[1]:.2f}" if K.pull_of(arm) != 0.045 else "")
                  + (f"; without moves that began under W's floor: {rates(family, arm, 100, '_above')[0]:.2f}, {rates(family, arm, 100, '_above')[1]:.2f} of {rates(family, arm, 100, '_above')[3]}" if arm[0] in "WX" else "") + f" | whole error, last weights, 0, 100, 200: {err[0]:.3f}, {err[1]:.3f}, {err[2]:.3f}" + ("" if arm == "P" else f" -> {v}"))
    for family in K.GATE:
        for r in (r for r in rows if r["family"] == family and r["arm"] == "P"):
            print(f"  {r['game'][:34]:34} both seeds at the start: {r['stuck']} stuck moves; of {r['visited']} moves at places with a visit a pass {r['floor']} under W's floor of 1e-12, {r['floor_poor']} of them 0.08 or more worse than the play, {r['floor_stuck']} stuck")
    passed = [a for a, v in verdict.items() if any(f["verdict"] == "way back" for f in v.values())]
    decided = {a: v.get("dice", {}).get("verdict") for a, v in verdict.items()}
    differ = [a for a, v in verdict.items() if len({f["verdict"] for f in v.values()}) > 1]
    print(f"way back in some family: {', '.join(passed) or 'none'}; dice decide where the families differ ({', '.join(differ) or 'nowhere'}): " + ", ".join(f"{a} {v}" for a, v in decided.items() if a != "P"))
    if any(a[0] == "W" and v == "way back" for a, v in decided.items()) and not any(a[0] == "F" and v == "way back" for a, v in decided.items()):
        verdict["note"] = "Only W finds a way back, and it does so WITH TURNS: its term teaches one seat a pass, P both at once. Turns alone help small networks (topic 76)"
        print(verdict["note"])
    b = {}
    for name in K.USED.values():
        for f in sorted(K.GATES.glob(f"{C.file_of(name)}-*-noluck.csv")):
            arm = json.loads(f.with_suffix(".json").read_text())["arm"]
            b[arm, name] = seconds(f, 1, "average", JUDGED)                 # one seed (amendment 10)
        s = K.stored(name, "P0")
        if s:
            b["P", name] = np.mean([2 * float(r["average"]) for r in C.rows_of(f"{s}.csv") if int(r["t"]) in JUDGED and int(r["seed"]) == 1])
    for arm in dict.fromkeys(a for a, _ in b if a != "P"):
        x = [b[arm, n] / b["P", n] for n in K.USED.values() if (arm, n) in b and ("P", n) in b]
        rows += [dict(gate="B", family=K.family_of(n), game=n, arm=a, error=b[a, n]) for a in ("P", arm) for n in K.USED.values() if (a, n) in b]
        if len(x) < 2:
            print(f"{arm} without luck: not complete")
            continue
        verdict[arm + ", no luck"] = dict(ratios=x, geometric=geometric(x), games=len(x), leaves=geometric(x) > 0.3)
        print(f"{arm} without luck over P without luck: " + ", ".join(f"{K.family_of(n)} {b[arm, n]:.4f} / {b['P', n]:.4f} = {b[arm, n] / b['P', n]:.2f}" for n in K.USED.values() if (arm, n) in b and ("P", n) in b) + f"; geometric mean {geometric(x):.2f} -> {'B leaves' if geometric(x) > 0.3 else 'B stays'}")
    C.table(C.RESULTS / "t79-gates.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
    C.write(K.GATES / "verdict.json", json.dumps(verdict, indent=1))


def main():
    rows, games = [], K.fresh()
    stands = {}
    for name in games:
        g, nets = Game(K.file(name)), {}
        files = [f for f in K.PARTS.glob(f"{C.file_of(name)}-*.csv") if not f.name.endswith(".moved.csv")]
        for f in sorted(files, key=lambda f: json.loads(f.with_suffix(".json").read_text())["arm"] != "P"):      # P first: the others play against it
            j = json.loads(f.with_suffix(".json").read_text())
            P = policies(str(f)[:-4], g)
            for seed in sorted({s for _, s, _ in P}):
                if j["arm"] == "P":
                    nets[seed] = P["avg", seed, 1000]
                r = read(g, P, seed, K.pull_of(j["arm"]), None if j["arm"] == "P" else nets.get(seed))
                stands.setdefault((j["arm"], K.family_of(name)), []).extend(r["stand"])
                moved = [x for x in C.rows_of(str(f)[:-4] + ".moved.csv") if int(x["seed"]) == seed]
                far = [float(x["kl"]) / float(x["kl_of_the_brakes_optimum"]) for x in moved if x["kl_of_the_brakes_optimum"] and float(x["kl_of_the_brakes_optimum"]) > 0]
                rows.append(dict(arm=j["arm"], family=K.family_of(name), game=name, seed=seed, **flat(r), kl_a_pass=np.mean([float(x["kl"]) for x in moved]), step_over_the_brakes=np.median(far) if far else ""))
    if not rows:
        sys.exit("no part is there")
    C.table(C.RESULTS / "t79-scores.csv", rows)
    # `tS`: the tables of the stronger pull, 0.1 in cards and 0.25 in dice (amendment 10)
    rows += [r | dict(arm="tS") for r in rows if r["arm"] == K.named("tS", r["family"])]
    stands |= {("tS", f): stands[K.named("tS", f), f] for f in K.STRONG if (K.named("tS", f), f) in stands}
    arms = [a for a in dict.fromkeys(r["arm"] for r in rows) if a not in ("tS1", "tS2")]
    value = {(a, n): np.mean([r["error"] for r in rows if r["arm"] == a and r["game"] == n]) for a in arms for n in games if any(r["arm"] == a and r["game"] == n for r in rows)}
    of = {f: [n for n in games if K.family_of(n) == f] for f in K.STRONG}
    whole = {(a, f): all((a, n) in value for n in of[f]) for a in arms for f in of}
    complete = [a for a in arms if all(whole[a, f] for f in of)]
    chosen = C.rows_of(K.CHOSEN)
    for r in chosen:
        r |= {f"error_{a}": value.get((a, r["game"]), "") for a in arms}
    C.table(C.RESULTS / "t79-games.csv", chosen)
    pick = lambda a, k, f=None: [r[k] for r in rows if r["arm"] == a and f in (None, r["family"])]      # noqa: E731
    out = dict(arms={}, complete=complete)
    print(f"{sum(r['arm'] != 'tS' for r in rows)} runs; complete arms: {', '.join(complete)}")
    for a in arms:
        d = out["arms"][a] = {}
        for f in [f for f in of if whole[a, f]]:
            back, still = sum(pick(a, "back", f)), sum(pick(a, "still", f))
            d[f] = {k: float(np.mean(pick(a, k, f))) for k in ("error", "error_last", "look", "look_sunk", "asked", "sunk", "sunk4", "soft", "spent", "kl_a_pass")} | dict(back=back, still=still, rate=back / (back + still) if back + still else None, back45=sum(pick(a, "back45", f)), still45=sum(pick(a, "still45", f)),
                stand=float(np.median(stands[a, f])) if stands.get((a, f)) else None, won=None if a == "P" or not all(isinstance(x, float) for x in pick(a, "won", f)) else float(np.mean(pick(a, "won", f))))
            x = d[f]
            print(f"  {a:9} {f:5} error {x['error']:.4f} (last {x['error_last']:.4f}) | look {x['look']:.4f}, by sunk {x['look_sunk']:.4f} | asked {x['asked']:.1f}, sunk {x['sunk']:.1f}, under 0.01% {x['sunk4']:.1f}, stand at {'-' if x['stand'] is None else format(x['stand'], '.2g')} | back "
                  + ("-" if x["rate"] is None else f"{x['rate']:.2f}") + f" of {back + still} | soft {x['soft']:.4f}, spent {x['spent']:.4f} | won {'-' if x['won'] is None else format(x['won'], '+.4f')} | KL a pass {x['kl_a_pass']:.2e}")
    lost = lambda b, f: -float(np.mean(pick(b, "won", f)))                  # noqa: E731, to P's networks, a game

    def beside(a, strong):
        """Arm a against a stronger pull in each family given: strong = {family: arm}"""
        names = [n for f in strong for n in of[f]]
        level, mine, theirs = band([value[a, n] / value[strong[K.family_of(n)], n] for n in names]), np.mean([lost(a, f) for f in strong]), np.mean([lost(x, f) for f, x in strong.items()])
        cheaper = None if theirs < 0.0005 else bool(mine <= 0.5 * theirs)
        return dict(against=strong, ratio=level, level=level[0] <= 1.33, lost_to_P=float(mine), strong_lost_to_P=float(theirs), cheaper=cheaper)
    if "P" in complete:
        for a in [a for a in complete if a != "P" and not a.startswith("t")]:
            v = out["arms"][a]["verdict"] = {}
            ratio = band([value[a, n] / value["P", n] for n in games])
            v["over_P"], v["helps"] = ratio, ratio[0] <= 0.6
            v["over_P_by_family"] = {f: band([value[a, n] / value["P", n] for n in of[f]]) for f in of}
            pairs = [(r["error"], next(x["error"] for x in rows if x["arm"] == "P" and x["game"] == r["game"] and x["seed"] == r["seed"])) for r in rows if r["arm"] == a]
            v["harmed_runs"] = sum(x > 2 * y for x, y in pairs)
            v["harm"] = v["harmed_runs"] > 1
            asked, base = (np.array([sum(r["asked"] for r in rows if r["arm"] == b and r["game"] == n) for n in games]) for b in (a, "P"))
            v["asked_over_P"], v["asked_less_in"] = float(asked.sum() / max(1, base.sum())), int((asked < base).sum())
            v["calm"] = bool(v["asked_over_P"] <= 0.5 and v["asked_less_in"] >= 7)
            share = lambda b: sum(pick(b, "sunk")) / max(1, sum(pick(b, "asked")))      # noqa: E731
            v["sunk_share"], v["sunk_share_P"] = share(a), share("P")
            v["shallow"] = v["sunk_share"] <= 0.5 * v["sunk_share_P"]
            v["way_back_by_family"] = {f: way_back({b: [(sum(r["back"] for r in rows if r["arm"] == b and r["game"] == n), sum(r["still"] for r in rows if r["arm"] == b and r["game"] == n)) for n in of[f]] for b in (a, "P")}, a) for f in of}
            said = {f: x["verdict"] for f, x in v["way_back_by_family"].items()}
            v["way_back"] = said["cards"] if said["cards"] == said["dice"] else said["dice"]      # dice decide, as in the gate
            if {"S1", "S2"} <= set(complete) and a not in ("S1", "S2"):
                better = {f: min(("S1", "S2"), key=lambda x: geometric([value[x, n] for n in of[f]])) for f in of}      # noqa: B023, by whole error
                v["better_pull"], v["better_pull_by_family"] = beside(a, better), {f: beside(a, {f: better[f]}) for f in of}
                if a[0] == "F":
                    v["preferred"] = bool(v["better_pull"]["level"] and v["better_pull"]["cheaper"])
            print(f"{a}: {json.dumps(v, default=float)}")
        out["could_have_shown_it"] = dict(asked_in_dice=out["arms"]["P"]["dice"]["asked"], enough=out["arms"]["P"]["dice"]["asked"] >= 10, a_strong_helps=any(out["arms"].get(x, {}).get("verdict", {}).get("helps") for x in ("S1", "S2")))
        print("could have shown it:", out["could_have_shown_it"])
    if "tP" in complete:                                                    # the tables' extra error: the second price of softness
        for a in [a for a in complete if a.startswith("t") and a != "tP"]:
            same = lambda b, n, seeds: np.mean([r["error"] for r in rows if r["arm"] == b and r["game"] == n and r["seed"] in seeds])      # noqa: E731
            seeds = {n: {r["seed"] for r in rows if r["arm"] == a and r["game"] == n} for n in games}
            pairs = {n: (same(a, n, seeds[n]), same("tP", n, seeds[n])) for n in games}
            out["arms"][a]["over_tP"] = {f: band([pairs[n][0] / pairs[n][1] for n in games if K.family_of(n) == f]) for f in ("dice", "cards")}
            out["arms"][a]["extra"] = {f: float(np.mean([pairs[n][0] - pairs[n][1] for n in games if K.family_of(n) == f])) for f in ("dice", "cards")}
            print(f"{a} over tP, same seeds: " + ", ".join(f"{f} {x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f}), extra error {out['arms'][a]['extra'][f]:+.4f}" for f, x in out["arms"][a]["over_tP"].items()))
    C.write(C.RESULTS / "t79-verdicts.json", json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = dict(check=check, tries=tries, gates=gates, main=main)
    if what not in stages:
        sys.exit(__doc__)
    K.begin(f"read {what}")
    with C.lock(15):                                                        # takes turns with the runner
        good = stages[what]()
    sys.exit(good is False)
