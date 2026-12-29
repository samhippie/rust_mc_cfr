"""Topic T4 of the theory branch, the follow-up its recount asked for: halving on three kinds of trees that T4 didn't use.
Plan: "Follow-up" in topics/theory/batch-01/T4.md in the docs repository.

    python experiments/th04_follow.py tests      known answers, and the lab's program against this engine (test seeds 935,060 to 935,089)
    python experiments/th04_follow.py look       test seeds: how alike neighbours are, and the passes of the FLAT arm alone, to set the sizes of the games
    python experiments/th04_follow.py trial      runs and reads the whole way on tiny games of the test seeds, to test this file
    python experiments/th04_follow.py run        the runs, once -> F:/claude-hdd-scratch/theory/T04/follow-KIND.npz, results/th04-follow.csv and -seconds.csv
    python experiments/th04_follow.py read       the lines. Written and committed before the runs

KINDS. Everything is zero-sum, payoffs are player 0's.
  second street   One-card poker, ten hands a player. Player 0 checks (showdown) or bets one of 64 sizes. Player 1 is told only that there is a bet, and folds or
                  calls. Then a public card moves the hands' worth up or down, player 0 checks or bets once more (a share of the pot), player 1 folds or calls.
  sealed bids     Two things sold one after the other to the highest sealed bid, 16 bids each, equal bids: not sold. No budget. Each player has one of two types
                  that say what the things are worth to it. Both learn who won the first thing, not the bids.
  hide and seek   Player 0 hides something in one of 32 boxes, each box with a worth of its own drawn by lot. Player 1 opens a box, and if it was empty, another.
"""
import csv
import os
import sys
import time

from th04_games import *
from th04_read import band, ends, verdict

HOME, RESULTS = "F:/claude-hdd-scratch/theory/T04", os.path.dirname(os.path.abspath(__file__)) + "/../results"
FORGET = replace(HALF, alpha=1.25)                                # T4's rival, with its setting
KINDS, DRAWS = ["second street", "sealed bids", "hide and seek"], 24
FIRST, TEST = 931600, 935060                                      # seeds: 931,600 + 100 x kind + draw. Tests: 935,060 + 10 x kind + draw
MOST, LINE, FINE = 5000, 1e-3, (1000, 1e-4)                      # most passes and the main line's error. The finer look has no line
TRIAL = False

# ------------------------------------------------------------------------------------------------ the three trees. Ends hold a number, `pay` says what it is worth


def street_tree(ranks, count):
    """Ends: 0 check, 1 fold, then for each card check, fold, call -> pay[a, b, size, 0 to 7]"""
    at = lambda *k: G.End(float(np.ravel_multi_index(k, (ranks, ranks, count, 8))))

    def dealt(a, b):
        def second(m, c):
            k = 2 + 3 * c
            return G.Decision(0, (a, m, c), {"check": at(a, b, m, k), "bet": G.Decision(1, (b, c), {"fold": at(a, b, m, k + 1), "call": at(a, b, m, k + 2)})})
        bet = lambda m: G.Decision(1, b, {"fold": at(a, b, m, 1), "call": G.Chance([(0.5, second(m, 0)), (0.5, second(m, 1))])})
        return G.Decision(0, a, {"check": at(a, b, 0, 0)} | {m: bet(m) for m in range(count)})
    return G.Chance([(ranks ** -2, dealt(a, b)) for a in range(ranks) for b in range(ranks)])


def street_pay(rng, ranks, count):
    hand, sizes, card, again = np.sort(rng.uniform(size=(2, ranks))), np.geomspace(rng.uniform(0.1, 0.5), rng.uniform(2, 8), count), rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5)
    worth = np.tanh(3 * np.subtract.outer(*hand)[..., None] + card * np.array([1, -1]))[:, :, None]      # a, b, -, card
    pot, out = 1 + sizes[:, None], np.zeros((ranks, ranks, count, 8))
    out[..., 0], out[..., 1] = worth.mean(-1), 1
    out[..., 2::3], out[..., 3::3], out[..., 4::3] = worth * pot, pot, worth * pot * (1 + again)
    return out


def bids_tree(types, n):
    at = lambda *k: G.End(float(np.ravel_multi_index(k, (types, types, n, n, n, n))))

    def dealt(s, t):
        def second(i, j):
            won = (i > j) - (i < j)
            return G.Decision(0, (s, i, won), {k: G.Decision(1, (t, j, won), {l: at(s, t, i, j, k, l) for l in range(n)}) for k in range(n)})
        return G.Decision(0, s, {i: G.Decision(1, t, {j: second(i, j) for j in range(n)}) for i in range(n)})
    return G.Chance([(types ** -2, dealt(s, t)) for s in range(types) for t in range(types)])


def bids_pay(rng, types, n):
    v, b = rng.uniform(0.3, 1.3, (2, types, 2)), np.arange(n) / (n - 1)
    mine, other = b[:, None], b[None]
    gain = [np.where(mine > other, v[0, :, None, None, None, k] - mine, np.where(other > mine, other - v[1, None, :, None, None, k], 0.0)) for k in (0, 1)]
    return gain[0][..., None, None] + gain[1][:, :, None, None]


def boxes_tree(n):
    """Ends: -worth if found at once, less if found by the second look, +worth if not found -> pay[box, 0 to 2]"""
    at = lambda i, k: G.End(float(3 * i + k))
    second = lambda i, j: G.Decision(1, ("second", j), {k: at(i, 1 if k == i else 2) for k in range(n) if k != j})
    return G.Decision(0, "hide", {i: G.Decision(1, "first", {j: at(i, 0) if i == j else second(i, j) for j in range(n)}) for i in range(n)})


def boxes_pay(rng, n):
    return rng.uniform(0.3, 1.3, n)[:, None] * np.array([-1, -rng.uniform(0, 1), 1])


SIZES = {"second street": (street_tree, street_pay, (10, 64)), "sealed bids": (bids_tree, bids_pay, (2, 16)), "hide and seek": (boxes_tree, boxes_pay, (32,))}
SMALL = {"second street": (3, 9), "sealed bids": (2, 5), "hide and seek": (9,)}


def draws(kind, seeds, size=None):
    """The games of one kind. The tree is built once, only the payoffs change"""
    tree, pay, usual = SIZES[kind]
    size = size or usual
    plain, out = G.Game.from_tree(tree(*size), kind), []
    label, end = plain.end_value.astype(int), plain.nodes["kind"] == 0
    for s in seeds:
        g = copy.copy(plain)
        g.end_value = pay(np.random.default_rng(s), *size).ravel()[label]
        g.nodes = plain.nodes.copy()
        g.nodes["value"][end] = g.end_value
        g.low, g.high = float(g.end_value.min()), float(g.end_value.max())
        g.range = g.high - g.low
        g.A = sp.csr_matrix((g.end_chance * g.end_value, tuple(g.end_seq)), shape=plain.A.shape)
        g.AT = g.A.T.tocsr()
        out.append(g)
    return out


def halved(game):
    return [{k: halving(range(n)) for k, n in enumerate(s.count) if n > 2} for s in game.side]


def alike(game, seed):
    """How far apart any two choices of a decision are over how far apart neighbours are, root mean squares, in values against 16 random opponents: 1 if the
    order means nothing. Geometric mean over a player's first decisions with more than two choices, for both players"""
    out = []
    for p, side in enumerate(game.side):
        V, r = table(game, p, seed), []
        for a, n, before in zip(side.start, side.count, side.parent):
            if n > 2 and before == 0:
                U = V[a:a + n]
                r.append((2 * ((U - U.mean(0)) ** 2).sum() / (n - 1) / (np.diff(U, axis=0) ** 2).sum(1).mean()) ** 0.5)
        out.append(np.exp(np.mean(np.log(r))) if r else np.nan)
    return out


# ------------------------------------------------------------------------------------------------ passes and seconds


def seconds(game, trees, aim=0.25, times=3):
    """Seconds of a bare pass in the lab's compiled program: no looks in between, the best of `times`"""
    path, n = f"{HOME}/{os.getpid()}.tree", 20
    write(path, game, trees)

    def go(n):
        rows = csv.DictReader(G.lab("run", "--games", "file:" + path, "--algos", HALF.lab, "--est", "full", "--steps", n, "--at", n, "--jobs", 1).split())
        return [float(r["seconds"]) for r in rows if int(r["steps"]) == n][-1]
    n = max(20, int(aim * n / max(go(n), 1e-5)))
    best = min(go(n) for _ in range(times)) / n
    os.remove(path)
    return best


place = lambda kind: f"{HOME}/{'trial-' * TRIAL}follow-{kind.replace(' ', '-')}.npz"


def run():
    for f, kind in enumerate(KINDS):
        if os.path.exists(place(kind)) and not TRIAL:
            continue
        begun, first = time.perf_counter(), (TEST + 10 * f if TRIAL else FIRST + 100 * f)
        games, out = draws(kind, first + np.arange(DRAWS), SMALL[kind] if TRIAL else None), {}
        steps = [halved(g) for g in games]
        for arm, trees, rule in (("flat", None, HALF), ("forget", None, FORGET), ("halving", steps, HALF)):
            many = Many(games, trees)
            at, e, plays = race(many, rule, MOST, LINE)
            out |= {f"{arm}|at": at, f"{arm}|errors": e.astype("f4")} | {f"{arm}|plays{p}": plays[p] for p in (0, 1)}
            at, e, _ = race(many, rule, *FINE)
            out |= {f"{arm}|fine at": at, f"{arm}|fine errors": e.astype("f4")}
        out["alike"] = np.array([alike(g, FIRST + 100 * f + 50) for g in games])
        out["seconds"] = np.array([[seconds(g, trees) for trees in ([{}, {}], step)] for g, step in zip(games[:3], steps)])      # flat, halved, in turn
        np.savez_compressed(place(kind), **out)
        print(f"{kind}: {time.perf_counter() - begun:.0f} s", flush=True)
    rows, clock = [], []
    for f, kind in enumerate(KINDS):
        z = np.load(place(kind))
        clock += [[kind, d, *map("{:.4g}".format, pair)] for d, pair in enumerate(z["seconds"])]
        for arm in ("flat", "forget", "halving"):
            for line, fine in ((1e-2, ""), (LINE, ""), (FINE[1], "fine ")):
                at = z[f"{arm}|{fine}at"]
                rows += [[kind, d, arm, line, *first, at[-1]] for d, first in enumerate(first_below(at, z[f"{arm}|{fine}errors"], line))]
    for name, head, table in (("", ["kind", "draw", "arm", "line", "better", "average", "last", "end"], rows), ("-seconds", ["kind", "draw", "flat pass", "halved pass"], clock)):
        with open(csv_at(name), "w", newline="") as f:
            csv.writer(f).writerows([head] + table)


csv_at = lambda name: f"{HOME if TRIAL else RESULTS}/{'trial-' * TRIAL}th04-follow{name}.csv"


def read():
    P, S = {}, {}
    for r in csv.DictReader(open(csv_at(""))):
        P.setdefault((r["kind"], r["arm"], float(r["line"])), []).append(np.log(min(float(r["better"]), float(r["end"]))))
    for r in csv.DictReader(open(csv_at("-seconds"))):
        S.setdefault(r["kind"], []).append(np.log(float(r["halved pass"]) / float(r["flat pass"])))
    P, slow = {k: np.array(v) for k, v in P.items()}, {k: np.mean(v) for k, v in S.items()}
    for k in KINDS:
        print(f"{k}: medians to 0.1%", {a: float(np.median(np.exp(P[k, a, LINE]))) for a in ("flat", "forget", "halving")}, f"| a halved pass takes {np.exp(slow[k]):.2f} flat ones, by game {np.exp(S[k]).round(2).tolist()}")

    def over(kinds, line=LINE):
        """The better of flat and forgetting (one choice for all games) over halving, in logarithms: passes, seconds"""
        arm = min(("flat", "forget"), key=lambda a: sum(P[k, a, line].sum() for k in kinds))
        return arm, np.concatenate([P[k, arm, line] - P[k, "halving", line] for k in kinds]), np.concatenate([P[k, arm, line] - P[k, "halving", line] - slow[k] for k in kinds])
    pays = KINDS[:2]
    arm, passes, secs = over(pays)
    print(f"\nMAIN   {pays}, {arm} over halving in seconds: {band(secs)}  ->  {verdict(secs, 1.25, 1, 1.25)}")
    print(f"line 2 the same in passes: {band(passes)}  ->  {verdict(passes, 1.25, 1, 1.25)}")
    harm = P[KINDS[2], "flat", LINE] - P[KINDS[2], "halving", LINE]
    print(f"line 3 {KINDS[2]}, flat over halving in passes: {band(harm)}  ->  {'yes' if ends(harm)[2] < 0 else 'no' if ends(harm)[1] > 0 else 'undecided'}")
    print("\nWithout a line")
    for k in KINDS:
        for line in (LINE, 1e-2, FINE[1]):
            arm, passes, secs = over([k], line)
            print(f"  {k:14} to {line:.2%}: flat over halving {band(P[k, 'flat', line] - P[k, 'halving', line])}; {arm} over halving {band(passes)}, in seconds {band(secs)}")
    Z = {k: np.load(place(k)) for k in KINDS}
    print("  any two choices apart over neighbours apart, medians, players 0 and 1:", {k: np.median(Z[k]["alike"], 0).round(1).tolist() for k in KINDS})
    for line, fine in ((LINE, ""), (FINE[1], "fine ")):
        print(f"  runs that didn't get to {line:.2%}:", {f"{k}, {a}": int((Z[k][f"{a}|{fine}errors"].min(-1).min(0) >= line).sum()) for k in KINDS for a in ("flat", "forget", "halving")})


# ------------------------------------------------------------------------------------------------ before the runs


def tests():
    ok = lambda what, good, note="": print("ok  " if good else "FAIL", what, note, flush=True)
    # 1. Payoffs against sums by hand, both players playing at random by shares of their own, on small sizes
    rng = np.random.default_rng(TEST + 29)
    g = draws("second street", [TEST + 29], (2, 3))[0]
    r = np.random.default_rng(TEST + 29)
    hand, size, card, again = np.sort(r.uniform(size=(2, 2))), np.geomspace(r.uniform(0.1, 0.5), r.uniform(2, 8), 3), r.uniform(0.5, 1.5), r.uniform(0.5, 1.5)
    shares = [{k: q / q.sum() for k, q in ((k, rng.exponential(size=n)) for k, n in zip(s.keys, s.count))} for s in g.side]
    value = 0.0
    for a in (0, 1):
        for b in (0, 1):
            w = [np.tanh(3 * (hand[0, a] - hand[1, b]) + c) for c in (card, -card)]
            v = shares[0][a][0] * sum(w) / 2
            for m, s in enumerate(size):
                rest = 0.0
                for c in (0, 1):
                    x, y = shares[0][a, m, c], shares[1][b, c]
                    rest += 0.5 * (x[0] * w[c] * (1 + s) + x[1] * (y[0] * (1 + s) + y[1] * w[c] * (1 + s) * (1 + again)))
                v += shares[0][a][1 + m] * (shares[1][b][0] + shares[1][b][1] * rest)
            value += v / 4
    mine = lambda g, shares: g.value([side.plan(np.r_[1.0, np.concatenate([sh[k] for k in side.keys])]) for side, sh in zip(g.side, shares)])
    ok("second street, value of random play by hand", abs(mine(g, shares) - value) < 1e-12)
    g = draws("sealed bids", [TEST + 28], (2, 3))[0]
    v, bid = np.random.default_rng(TEST + 28).uniform(0.3, 1.3, (2, 2, 2)), [0, 0.5, 1]
    shares = [{k: q / q.sum() for k, q in ((k, rng.exponential(size=n)) for k, n in zip(s.keys, s.count))} for s in g.side]
    sale = lambda s, t, thing, i, j: v[0, s, thing] - bid[i] if i > j else bid[j] - v[1, t, thing] if j > i else 0.0
    value = 0.0
    for s, t, i, j in np.ndindex(2, 2, 3, 3):
        won = (i > j) - (i < j)
        later = sum(shares[0][s, i, won][k] * shares[1][t, j, won][l] * sale(s, t, 1, k, l) for k in range(3) for l in range(3))
        value += shares[0][s][i] * shares[1][t][j] / 4 * (sale(s, t, 0, i, j) + later)
    ok("sealed bids, value of random play by hand", abs(mine(g, shares) - value) < 1e-12)
    # 2. Hide and seek with equal boxes: hiding evenly gives 1 - 2/n - (1 + d)/n, whatever two boxes the seeker opens, and opening evenly allows no more
    pay = np.tile([-1.0, -0.4, 1.0], (6, 1)).ravel()
    plain = G.Game.from_tree(boxes_tree(6), "x")
    plain.end_value = pay[plain.end_value.astype(int)]
    plain.A = sp.csr_matrix((plain.end_chance * plain.end_value, tuple(plain.end_seq)), shape=plain.A.shape)
    plain.AT = plain.A.T.tocsr()
    even = [side.plan(side.uniform) for side in plain.side]
    ok("hide and seek with equal boxes, solved by hand", abs(plain.value(even) - (1 - 2 / 6 - 1.4 / 6)) < 1e-12 and plain.nash_conv(even) < 1e-12)
    # 3. The lab's program on the halved trees, against this engine
    for f, kind in enumerate(KINDS):
        g, path = draws(kind, [TEST + 10 * f], SMALL[kind])[0], f"{HOME}/{os.getpid()}.tree"
        write(path, g, halved(g))
        for rule in (HALF, FORGET):
            at, e, _ = race(Many([g], [halved(g)]), rule, 200, 0)
            own = G.lab_run([f"file:{path}"], rule, 200, at.tolist())[f"file:{path}"]
            off = np.abs(own[:, 1:3] / g.range - e[:, 0]).max(1)      # in sealed bids rounding grows by itself after about 45 passes, flat, too
            ok(f"{kind}, halved, in the lab's program", off[at <= 32].max() < 1e-9, f"largest difference {off[at <= 32].max():.1e} of the range in 32 passes, {off.max():.1e} in 200")
        os.remove(path)


def look():
    for f, kind in enumerate(KINDS):
        begun = time.perf_counter()
        games = draws(kind, TEST + 10 * f + np.arange(4))
        built = time.perf_counter() - begun
        at, e, _ = race(Many(games), HALF, MOST, LINE)
        took = time.perf_counter() - begun - built
        print(f"{kind}: {len(games[0].nodes)} nodes, built in {built:.1f} s, flat alone: passes to 1% {first_below(at, e, 1e-2)[:, 0]}, to 0.1% {first_below(at, e, LINE)[:, 0]} ({took:.1f} s, {at[-1]} passes); "
              f"any two choices apart over neighbours apart {np.round([alike(g, TEST + 25) for g in games], 2).tolist()}; a flat pass in the lab's program {seconds(games[0], [{}, {}]) * 1e3:.2f} ms", flush=True)


def trial():
    global TRIAL, DRAWS
    TRIAL, DRAWS = True, 5
    run(), read()


if __name__ == "__main__":
    {"tests": tests, "look": look, "trial": trial, "run": run, "read": read}[sys.argv[1]]()
