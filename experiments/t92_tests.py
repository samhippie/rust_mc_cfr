"""Topic 92: what must hold before a run counts, and what must be true of the finished values            (C:/Users/Sam/.venvs/cfr-lab; called by t92_runs.py under its lock)

  hole      the stored players' share of the hole under 0.5% where their guess gives the good move no lead: 0.89 (S) and 0.95 (KS)
  worths    exact worths against vlib.py's `exact`
  both      the mean over the foe's cards against a slow second calculation; the chance to beat an even hand, by hand
  odd       the corrected aim's mean against the exact worth of own play, by sums over all ends; the same for topic 81's rule to the letter; the lessons as they are drawn
  start     `on` with 0 updates is the player; `held` with size 0 is `on`
  draws     the ends drawn against their exact chances
  settings  every value's settings against the list written by hand below
  steps     the teaching against the pinned trainer's own pieces; the ordinary loss against single decisions
  after     (not before the runs) every value that is there
Of a newly taught value nothing is printed but whether it is there, finite and taught as it should be.
"""

import csv
import json
import math
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import t92_core as K
import t92_games as G

A, N, C, M = K.MOVES, K.PLACES, K.CARDS, K.M
OK, LOG, KEPT = [], [], {}


def say(name, good, text):
    OK.append(bool(good))
    LOG.append(f"{'ok  ' if good else 'FAIL'} {name}: {text}")
    print(LOG[-1], flush=True)


def game(bet):
    if bet not in KEPT:
        KEPT.clear()
        KEPT[bet] = G.Game(bet)
    return KEPT[bet]


def probe(*args):
    p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(K.HOME / "bin/t92_probe.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE)
    if p.returncode:
        raise SystemExit(p.stderr[-3000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def vlib():
    import vlib as V                                                        # the analysis session's, pinned
    return V


def hole():
    V, got, off, runs = vlib(), {"S": [], "KS": []}, 0.0, {"S": [], "KS": []}
    for bet in K.BETS:
        g, h = game(bet), V.Game(K.game(bet))
        for p in (p for p in K.PLAYERS if p["bet"] == bet):
            _, r = K.rows(K.HOME / "own" / p["name"])
            x = G.hole(g, G.play(p), r["latest"])
            got[p["arm"]].append(x)
            runs[p["arm"]].append(x[1] / x[0])
            # the same by lost_moves.py's own lines
            X, w, _ = V.part(bet.replace("-", "_"), f"{p['arm']}-l0")
            q = np.array(X["net", p["seed"], 1000]); v = V.net(h.x, w["weights"], p["seed"] - 1)[1]; vis, U, Q, cf = h.exact(q); T = h.credit(q, v); R = np.arange(h.n)
            top = np.where(h.ok, Q, -9).argmax(1); lead = Q[R, top] - U; seen = T[R, top] - (T * np.where(h.ok, q, 0)).sum(1); m = (lead > .08) & (h.ok.sum(1) > 1) & (q[R, top] < .005); W = vis * lead
            off = max(off, abs(W[m].sum() - x[0]) / x[0], abs(W[m & (seen <= 0)].sum() - x[1]) / x[0])
    share = {a: sum(y for _, y in x) / sum(y for y, _ in x) for a, x in got.items()}
    say("1 hole", abs(share["S"] - 0.89) < 0.005 and abs(share["KS"] - 0.95) < 0.005 and off < 1e-3, f"the twelve runs of an arm added up: S {share['S']:.4f} (0.89 known), KS {share['KS']:.4f} (0.95 known); mean over runs {np.mean(runs['S']):.2f} and {np.mean(runs['KS']):.2f}; "
        f"seed 1 alone, added up, S {sum(y for _, y in got['S'][::2]) / sum(y for y, _ in got['S'][::2]):.3f}, KS {sum(y for _, y in got['KS'][::2]) / sum(y for y, _ in got['KS'][::2]):.3f}; off lost_moves.py's own lines by {off:.0e} of a run's hole at most")
    print("     runs, bets as in K.BETS, seeds 1 and 2 of each: " + "; ".join(f"{a} " + " ".join(f"{y:.2f}" for y in x) for a, x in runs.items()), flush=True)


def worths():
    V = vlib()
    for p in (K.player("thin-1_1-S-s1"), K.player("thin-3_3-KS-s2")):
        g, h, q = game(p["bet"]), V.Game(K.game(p["bet"])), G.play(p)
        a, b, t = g.worths(q), h.exact(q), np.load(K.HOME / "truth" / f"{p['name']}.npz")
        off = [np.abs(x - y).max() for x, y in zip(a[:3], b[:3])]
        kept = max(np.abs(t[k] - x).max() for k, x in zip(("visits", "worth", "move_worth", "reach"), a))
        say(f"2 worths, {p['name']}", max(off) < 1e-10 and kept == 0, f"visits, worth of places, worth of moves off vlib's by {off[0]:.0e}, {off[1]:.0e}, {off[2]:.0e} at most; the stored file holds the same")


def both():
    p = K.PLAYERS[0]
    g, q = game(p["bet"]), G.play(p)
    raw = json.loads(K.game(p["bet"]).read_text())
    said = probe("both", K.HOME / "tests/both")
    mean, cards = K.rows(K.HOME / "tests/both")[1]["mean"], K.rows(K.HOME / "tests/both-cards")[1]["cards"].reshape(N, C)
    # slow: every end, every own decision, the foe's moves up to there one by one, by the moment of each move
    some = set(np.random.default_rng(1).choice(K.REAL, 150, replace=False).tolist() + np.random.default_rng(2).choice(np.arange(K.REAL, N), 150, replace=False).tolist())
    seen, off = {i: {} for i in some}, 0.0
    for chance, own in zip(raw["chance"], raw["own"]):
        for me in (0, 1):
            for slot in own[me]:
                i = slot // A
                if i not in some:
                    continue
                x, w, line = raw["inputs"][i], chance, []
                now = sum(x[43:55]) if i < K.REAL else 99                    # moves made before this place
                for z in own[1 - me]:
                    j = z // A
                    if j < K.REAL and sum(raw["inputs"][j][43:55]) < now:
                        w *= q[j, z % A]
                        line.append(z)
                card = raw["inputs"][own[1 - me][0] // A][3:23].index(1)
                seen[i].setdefault((card, *line), w)                         # one public past, one card: the same chance at every end below. No place can be reached by the foe in two ways with one card
    weight = np.load(K.HOME / "truth" / f"{p['name']}.npz")["foe"]
    single = all(len({k[0] for k in d}) == len(d) == C for d in seen.values())
    for i, d in seen.items():
        total = math.fsum(d.values())
        for k, w in d.items():
            off = max(off, abs(w / total - weight[i, k[0]]))
    slow = max(abs(math.fsum(w * cards[i, k[0]] for k, w in d.items()) / math.fsum(d.values()) - mean[i]) for i, d in seen.items())
    w, v = g.foe(q)
    U = g.worths(q)[1]
    say("3 mean over the foe's cards", single and off < 1e-12 and slow < 1e-12 and np.abs((w * v).sum(1) - U).max() < 1e-10, f"at {len(some)} places, 20 cards each, chances off by {off:.0e}, a random value's mean by {slow:.0e}; at all {N} places the exact worth told both cards, "
        f"averaged so, is the exact worth of the place to {np.abs((w * v).sum(1) - U).max():.0e}")
    say("3 the foe's card as input", said["shape"] == [N * C, 78] and said["place"] and said["card"] == [0.0] * 7 + [1.0] + [0.0] * 12 + [np.float32(7 / 19).item()], "the place's 57 numbers, then card 7 as 20 noughts and ones and 7/19")
    x = g.facts()
    for i in [int(np.flatnonzero((g.own == a) & (g.open == b))[0]) for a, b in ((4, 4), (12, 7), (3, 15))]:      # a pair, a card over the public one, one under it
        a, b = int(g.own[i]), int(g.open[i])
        beats, ties, loses = [], [], []
        for f in range(C):
            if a == f:
                ties.append(f)
            elif a == b or (f != b and f < a):
                beats.append(f)
            else:
                loses.append(f)
        say(f"3 by hand, place {i}", x[i, 0] == (a == b) and abs(x[i, 1] - (len(beats) + len(ties) / 2) / C) < 1e-15, f"own card {a}, public {b}: beats {len(beats)} cards, ties {len(ties)}, loses to {loses} -> {(len(beats) + len(ties) / 2) / C}; the input says pair {x[i, 0]:.0f}, chance {x[i, 1]:.3f}")
    # everywhere: by the payoffs of the showdowns in the file
    fold = np.array([any(z % A == 0 and z // A < K.REAL for o in own for z in o) for own in raw["own"]])
    e = np.flatnonzero(~fold)
    table = np.full((C, C, C), np.nan)
    for k in e:
        a, b, s = g.card[0, k], g.card[1, k], g.open[g.at[0, k][g.on[0, k]][-1]]
        table[a, b, s] = np.sign(g.pay[k])
    late = g.open >= 0
    want = ((table + 1) / 2).mean(1)[g.own[late], g.open[late]]
    say("3 by the payoffs", not np.isnan(table).any() and np.abs(want - x[late, 1]).max() < 1e-15 and (x[~late] == 0).all(), f"the same chance from the signs of the {len(e)} showdowns' payoffs at all {late.sum()} places after the public card; 0 at the {(~late).sum()} before it")


def sums(g, ends, flag, up, counts, U=0):
    """-> weight and mean aim of each place's lessons, over all ends; the mean of (weight x (result - U))^2 and of its square a game. counts: seats x ends x decisions x seats x decisions: which moves have to be the player's own"""
    top, low, square, fourth, U = np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1), np.append(np.zeros(N) + U, 0)
    for p in (0, 1):
        for k in range(g.D):
            w = ends * np.where(counts[p][k], 1 - flag, 1.0).prod((0, 2)) * up[p, :, k]
            top += np.bincount(g.at[p, :, k], w * G.SIGN[p] * g.pay, N + 1)
            low += np.bincount(g.at[p, :, k], w, N + 1)
            d = (G.SIGN[p] * g.pay - U[g.at[p, :, k]]) ** 2 * up[p, :, k]
            square += np.bincount(g.at[p, :, k], w * d, N + 1)
            fourth += np.bincount(g.at[p, :, k], w * d * d * up[p, :, k], N + 1)
    return low[:N], top[:N] / low[:N], square[:N], fourth[:N]


def odd():
    for p in (K.PLAYERS[0], K.player("thin-2_4-KS-s1")):
        g, q = game(p["bet"]), G.play(p)
        ends, flag, up = g.odd(q)
        vis, U, _, reach = g.worths(q)
        k = np.arange(g.D)
        mine = [[np.stack([np.broadcast_to((k >= j) if s == p_ else np.ones(g.D, bool), (g.E, g.D)) for s in (0, 1)]) for j in k] for p_ in (0, 1)]
        low, mean, square, fourth = sums(g, ends, flag, up, mine, U)
        off = np.abs(mean - U).max()
        # topic 81 to the letter: only moves made after the place (and at it) have to be own ones
        when = np.append(g.when, 99)[g.at] * 2 + np.array([0, 1])[:, None, None] * (g.at >= K.REAL)
        letter = [[(when >= when[p_, :, j][None, :, None]) & g.on for j in k] for p_ in (0, 1)]
        up81 = np.stack([np.stack([(1 - K.ODD) ** -(letter[p_][j] & g.real).sum((0, 2)).astype(float) for j in k], 1) for p_ in (0, 1)]) * g.on
        low81, mean81, _, _ = sums(g, ends, flag, up81, letter)
        d = mean81 - U
        say(f"4 odd, exact sums, {p['name']}", abs(ends.sum() - 1) < 1e-12 and off < 1e-10, f"over all {g.E} ends the corrected aim's mean is the exact worth at all {N} places, off by {off:.0e} at most. Topic 81's rule to the letter would aim up to {np.abs(d).max():.3f} beside it, "
            f"{math.sqrt((low81 * d * d).sum() / low81.sum()):.4f} root mean square by its lessons, {math.sqrt((d[:K.REAL] ** 2).mean()):.3f} over real places alike")
        if p is K.PLAYERS[0]:
            probe("odd", K.HOME / "tests/odd")
            x = K.rows(K.HOME / "tests/odd")[1]
            n = 800_000
            much = low * n > 200
            z1 = (x["weight"] - n * low)[much] / np.sqrt(x["weight squared"][much])
            z2 = (x["sum"] - U * x["weight"])[much] / np.sqrt(n * square[much])      # the exact spread: what 200 lessons show of a rare result is too little
            fair = (n * square ** 2 / np.maximum(fourth, 1e-300))[much] > 10    # the spread there comes from 10 games or more. Elsewhere one game with a result expected 0.01 times is already 6 standard errors off
            say("4 odd, as drawn", abs((z1 ** 2).mean() - 1) < 0.25 and (np.abs(z1) < 5).all() and np.abs(z2[fair]).max() < 5 and abs((z2 ** 2).mean() - 1) < 0.25 and abs(x["weight"].sum() / (n * low.sum()) - 1) < 0.01, f"800,000 games drawn: at the {much.sum()} places with over 200 lessons expected, weights off by {math.sqrt((z1 ** 2).mean()):.2f} standard errors "
                f"(root mean square, {np.abs(z1).max():.1f} at most), mean results less the exact worth by {math.sqrt((z2 ** 2).mean()):.2f} ({np.abs(z2[fair]).max():.1f} at most at the {fair.sum()} places whose spread doesn't hang on a few rare results, {np.abs(z2).max():.1f} at the others); all weights {x['weight'].sum() / n:.4f} a game, {low.sum():.4f} exact")


def start():
    x = probe("start")
    say("5 `on` with 0 updates", all(y["weights"] and y["updates"] == 0 and y["trainer"] for y in x["players"].values()), "weights and guess are the stored player's, bit for bit, by the trainer's own module, too, for " + ", ".join(x["players"]) + f" (largest difference {max(y['trainer_off'] for y in x['players'].values()):.0e})")
    say("5 the still play", max(y["play_off"] for y in x["players"].values()) < 1e-6, f"the stored play of pass 1,000 is that of these weights to {max(y['play_off'] for y in x['players'].values()):.0e}")
    say("5 `held` with size 0", x["zero"] and x["held_differs"] and x["moves_still"] and x["on_moved"] > 0, f"is `on` bit for bit after {x['updates']} updates, latest and averaged weights; with its real size it differs; `on` leaves the moves' own weights untouched, bit for bit")


def draws():
    from scipy import stats
    x, V = probe("draws", K.HOME / "tests/draws"), vlib()
    p = K.PLAYERS[0]
    n = K.rows(K.HOME / "tests/draws")[1]["count"]
    exact = V.Game(K.game(p["bet"])).games(G.play(p))
    want = exact / exact.sum() * n.sum()
    big = want >= 5
    chi = ((n[big] - want[big]) ** 2 / want[big]).sum() + (n[~big].sum() - want[~big].sum()) ** 2 / want[~big].sum()
    say("6 the games drawn", n.sum() == 800_000 and abs(exact.sum() - 1) < 1e-9 and 0.001 < stats.chi2.sf(chi, big.sum()) < 0.999, f"800,000 games as a teaching draws them: {big.sum()} ends with 5 or more expected, the others ({want[~big].sum():.0f} games) as one: chi-square {chi:.0f} at {big.sum()} degrees, p {stats.chi2.sf(chi, big.sum()):.2f}")
    say("6 one set of games", all(y == (b != "odd") for b, y in x["alike"].items()), "all builds of a player get the same games in the same order, only `odd` its own")


#        build  inputs width kl    odd   begins with      what the network has in numbers
HAND = """on     57     64    0     0     the player       8132
          held   57     64    pull  0     the player       8132
          apart  57     64    0     0     its own start    8132
          odd    57     64    0     0.05  its own start    8132
          facts  59     64    0     0     its own start    8260
          wide   57     256   0     0     its own start    81668
          both   78     64    0     0     its own start    9476"""
ALIKE = dict(end=0.1, passes=400, games=2000, minibatches=16, rounds=2, value=0.5, norm=1.0, avg=0.99, avg_from=80)
ORDER = [f"thin-{b}-{a}-s{s}" for s in (1, 2) for b in ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2") for a in ("S", "KS")]


def spreads():
    """The trainer's column by position, not by name: line's 13th entry, seed the 4th, pass the 5th"""
    out = {}
    for name in ORDER:
        _, bet, arm, seed = name.split("-")
        with open(K.F18 / "parts" / f"thin-{bet}-{arm}-l0.csv", encoding="utf-8") as f:
            x = [float(y[12]) for y in list(csv.reader(f))[1:] if y[3] == seed[1:] and 900 < int(y[4]) <= 1000]
        out[name] = sum(x) / len(x)
    return out


def wanted(name, build, rate):
    """What a value's settings have to be, from the table above"""
    row = next(x for x in map(lambda y: y.split(None, 5), HAND.splitlines()) if x[0] == build)
    i = ORDER.index(name)
    return ALIKE | dict(player=name, build=build, rate=rate, inputs=int(row[1]), width=int(row[2]), kl=0.1 / SPREADS[name] if row[3] == "pull" else 0.0, odd=float(row[4]), begin="player" if row[5].startswith("the player") else 922_000 + i,
                        draws=(921_000 if build == "odd" else 920_000) + i)


def equal(a, b):
    return set(a) == set(b) and all(abs(a[k] - b[k]) < 1e-12 if k == "kl" else a[k] == b[k] for k in a)


def settings():
    x = probe("settings")
    names = [f"{n}-{b}" for n in ORDER for b in (y.split()[0] for y in HAND.splitlines())]
    say("7 settings", list(x["values"]) == names and all(equal(x["values"][f"{n}-{b}"], wanted(n, b, 0.123)) for n in ORDER for b in K.BUILDS), f"all {len(names)} values, {len(x['values'][names[0]])} settings each, are the list's; KL's size {min(0.1 / v for v in SPREADS.values()):.3f} to {max(0.1 / v for v in SPREADS.values()):.3f}")
    say("7 networks", all(x["shapes"][y.split()[0]]["numbers"] == int(y.split()[-1]) and x["shapes"][y.split()[0]]["inputs"] == int(y.split()[1]) for y in HAND.splitlines()) and x["apart_as_odd"], "weights: " + ", ".join(f"{b} {y['numbers']}" for b, y in x["shapes"].items()) + "; `apart` and `odd` begin with the same ones")


def steps():
    x = probe("steps")
    say("8 the trainer's steps", all(y["updates"] == [128, 128] and y["weights_off"] < 2e-3 and y["guess_off"] < 0.01 * y["guess_moved"] for y in x.values()), "; ".join(f"{k}: after {y['updates'][0]} updates weights off by {y['weights_off']:.0e}, averages {y['average_off']:.0e}, guess {y['guess_off']:.0e} (it had moved by {y['guess_moved']:.1f})" for k, y in x.items()))
    y = probe("loss")
    say("8 the ordinary loss", y["off"] < 1e-10, f"from counts against {y['decisions']} single decisions of 5,000 games, {y['real']} of them real choices, told the card and not: off by {y['off']:.0e}")


def after(count):
    """The values of the first `count` players"""
    rate = json.loads((K.HOME / "rate.json").read_text())["rate"]
    good, n = {}, 0
    for name in ORDER[:count]:
        for b in K.BUILDS:
            stem = K.HOME / "values" / f"{name}-{b}"
            h, x = K.rows(stem)
            v = np.stack(list(x.values()))
            some = h["lessons"] / 800_000
            y = dict(settings=equal(h["settings"], wanted(name, b, rate)), finite=h["finite"] and h["weights_finite"] and bool(np.isfinite(v).all()) and all(math.isfinite(z) for w in h["loss"].values() for z in w.values()), shape=v.shape == (2, N), updates=h["updates"] == 12_800,
                     weights=stem.with_name(stem.name + ".pt").exists(), lessons=(5.5 < some < 8.5) if b != "odd" else (3 < some < 8), sizes=bool(np.abs(v).max() < 5))
            if b == "both":
                w, c = np.load(K.HOME / "truth" / f"{name}.npz")["foe"], K.rows(stem.with_name(stem.name + "-cards"))[1]
                y["mean"] = all(np.abs((w * c[k].reshape(N, C)).sum(1) - x[k]).max() < 1e-12 for k in x)
            for k, z in y.items():
                good.setdefault(k, []).append(z)
                if not z:
                    print(f"     {name}-{b}: {k}")
            n += 1
    say("after", n == 7 * count and all(all(x) for x in good.values()), f"{n} values of {count} players: " + ", ".join(f"{k} {sum(x)} of {len(x)}" for k, x in good.items()))


SPREADS = spreads()
BEFORE = dict(hole=hole, worths=worths, both=both, odd=odd, start=start, draws=draws, settings=settings, steps=steps)
