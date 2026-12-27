"""Topic 89, part 2: tests of the training (C:/Users/Sam/.venvs/t29-torch). Started by t89_part2_runs.py, one section at a time. Prints no error of a player but for `shares`

    python t89_part2_tests.py errors BET ...   the trainer's NashConv of even, exact and drawn play in game T without and with empty moves: the largest difference
    python t89_part2_tests.py repeat           equal lambdas through the wrapper: F18's S-l0 (0, 0) and the stored S of the plain game (0.95, 0.95) on 1-4 up to pass 100, bit for bit
    python t89_part2_tests.py mixture          B's credit and aim on drawn games of T, game by game, against plain Python, against A's credit and D's aim; and what B's first training pass is given
    python t89_part2_tests.py settings [BET ...]   the arms' settings against a list written by hand; with bets, whole parts of the look
    python t89_part2_tests.py after FOLDER PART ...   what parts hold: settings, sizes, finite numbers, 2,000 games a pass, saved weights against kept play, empty moves
    python t89_part2_tests.py shares           the look alone: A's and D's error on 2-2-3 as a share of even play's, latest weights, passes 300 and 1,000
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/part2/bin"
sys.path.insert(0, BIN)
import t89_part2_core as K                                                  # the pinned copies, from here on
import t89_part2_learn as T

F, R, N, L, V, torch = K.F, T.R, T.N, T.L, T.V, T.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (K, F, T, R, N, L, V))
FAILED = []
#            arm, pull, rate, clip, brake, lambda of the credit, of the value's target. Written by hand from the plan
PLAN = """P-short 0.045 0.001 0.2 0 0    0
          P-long  0.045 0.001 0.2 0 0.95 0.95
          A       0.1   0.003 0   4 0    0
          D       0.1   0.003 0   4 0.95 0.95
          B       0.1   0.003 0   4 0    0.95"""
FIXED = dict(kind="net", end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=2000, scale="each", norm=1.0, ref="own", decay=0.99, window=50, double=0, every=100, share=0.05, share_end=0.05, fall=0, avg=0.99,
             avg_from=200, last_copy=0, width=64, odd=0.0, touch=1, turned=0.0)
KEPT = [0, 100, 200, 280, 290, 300, 400, 500, 600, 700, 800, 900, 960, 980, 1000]
PLACES, REAL, SEEDS = 5_300, 4_820, [1, 2]


def plan():
    """arm -> settings, both lambdas"""
    return {a: (FIXED | dict(alpha=float(p), alpha_end=float(p), rate=float(r), clip=float(c), brake=float(b)), float(x), float(y)) for a, p, r, c, b, x, y in map(str.split, PLAN.splitlines())}


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


class Stop(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies' one: ends the training after pass 100"""

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == 100:
            raise Stop


def meta(stem):
    return json.load(open(f"{stem}.json"))


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == 1]
    return kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])


def plain_file(bet):
    return next((K.HOME / "plain/games").glob(f"*bets_{bet.replace('-', '_')}.json"))


def errors(*bets):
    off, count = 0.0, 0
    draw = torch.Generator().manual_seed(1389)
    for bet in bets:
        old, new = L.Game(str(plain_file(bet))), L.Game(str(K.game(bet)))
        assert (old.NI, new.NI) == (REAL, PLACES)
        even = old.legal.double()
        for q in [even, V.read_exact(str(K.exact(bet)), K.file(bet))[0][1000]] + [torch.where(old.legal, torch.rand(REAL, 3, dtype=torch.float64, generator=draw) ** k, 0) for k in (1, 3, 10, 30)]:
            q = q / q.sum(1, keepdim=True)
            off, count = max(off, abs(old.nash_conv(q) - new.nash_conv(torch.cat([q, new.legal[REAL:].double()])))), count + 1
    say("errors, the trainer's own", off < 1e-12, f"{count} policies (even, exact and drawn ones) of {len(bets)} game(s): NashConv with empty moves off by at most {off:.0e} of the range")


def upto(job):
    keep, seen = {}, Until()
    try:
        T.learn(job, keep, {}, seen, {}, {})
    except Stop:
        return keep, seen
    raise AssertionError("it didn't stop")


def repeat():
    usual = F.PLACES, F.EMPTY
    F.PLACES, F.EMPTY = 4_880, 7_200                                        # F18's game
    exact = str(F.F14 / "exact/thin_1_4.pt")
    for stem, file, lam in ((K.F18 / "parts/thin-1_4-S-l0", K.F18 / "games/thin_1_4.json", 0.0), (F.F14 / "parts/thin-1_4-S", F.F14 / "games/thin_1_4.json", 0.95)):
        m, old = meta(stem), V.policies(str(stem))
        keep, seen = upto({"game": str(file), "exact": exact, "variant": m["variant"], "lambda": lam, "lambda_value": lam, "seeds": SEEDS, "passes": 1000, "keep": [0, 100], "save": [1000]})
        same = [torch.equal(keep[100][r], old["net", s, 100]) for r, s in enumerate(SEEDS)]
        kept, x = visits(stem, m)
        counts = torch.equal(seen[100], x[kept.index(100)])
        say(f"repeat {stem.parent.parent.name}/parts/{stem.name}", all(same) and counts and m.get("lambda", 0.95) == lam and not torch.equal(keep[100], keep[0]),
            f"both lambdas {lam:g} through the wrapper, pass 100 of 1,000: policies of seeds 1 and 2 {'bit for bit' if all(same) else 'NOT the same'}, visits {'the same' if counts else 'NOT the same'}")
    F.PLACES, F.EMPTY = usual


def slow(raw, leaves, v, lam):
    """Game after game: places on the way, credit and aim of each. A choice aims at (1 - lambda) x next own guess + lambda x that place's own aim, the last one at the result"""
    places, credit, aims, kinds = [], [], [], dict(next_guess=0, result=0, empty=0, fold=0)
    for seat in (0, 1):
        for z in leaves:
            own, aim, back = [s // raw["actions"] for s in raw["own"][z][seat]], raw["value"][z] * (1 - 2 * seat), []
            folded = any(s % raw["actions"] == 0 for o in raw["own"][z] for s in o)
            for k in reversed(range(len(own))):
                if k + 1 < len(own):
                    aim = (1 - lam) * v[own[k + 1]] + lam * aim
                back.append((own[k], aim - v[own[k]], aim))
                kinds["empty" if own[k] >= REAL else "next_guess" if k + 1 < len(own) else "fold" if folded else "result"] += 1
                if k + 1 == len(own):
                    assert own[k] < REAL and aim == raw["value"][z] * (1 - 2 * seat)      # the last own place is always a choice, and gets the result, after a fold at once
            for p, a, x in reversed(back):
                places.append(p); credit.append(a); aims.append(x)
    return places, torch.tensor(credit, dtype=torch.float64), torch.tensor(aims, dtype=torch.float64), kinds


def mixture():
    path = str(K.game(K.LOOK))
    game, raw = L.Game(path), json.load(open(path))
    draw = torch.Generator().manual_seed(8913)
    values = 0.4 * torch.randn(PLACES, generator=draw)
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    leaves = torch.multinomial(game.reach(game.plan(even)), 2000, replacement=True, generator=draw)
    drawn, v = N.Drawn(game, leaves), values.double().tolist()
    (credit, aim), short, long = (T.twice(x, y)(drawn, values) for x, y in ((0.0, 0.95), (0.0, 0.0), (0.95, 0.95)))
    places, slow_credit, _, kinds = slow(raw, leaves.tolist(), v, 0.0)
    _, _, slow_aim, _ = slow(raw, leaves.tolist(), v, 0.95)
    off = max((credit - slow_credit).abs().max().item(), (aim - slow_aim).abs().max().item())
    say("mixture, game by game", drawn.place.tolist() == places and off < 1e-6 and torch.equal(credit, short[0]) and torch.equal(aim, long[1]) and not torch.equal(aim, short[1]) and min(kinds.values()) > 100,
        f"2,000 drawn games of T, {len(places)} places: B's credit is that of lambda 0 and its aim that of 0.95, off by at most {off:.0e} from plain Python (single precision), and bit for bit A's credit and D's aim. "
        f"{kinds['next_guess']} choices are credited by the next own guess, {kinds['result']} last ones by the showdown, {kinds['fold']} by a fold at once; {kinds['empty']} empty moves")
    given, usual, asked = [], N.touched, []

    def touched(g, played, *rest):
        given.append(played)
        return usual(g, played, *rest)
    N.touched, once = touched, T.once

    def watched(g, x):
        asked.append((g, x.clone()))
        return once(g, x)
    T.once = watched
    try:
        T.learn(K.job(K.LOOK, "B") | dict(passes=2, keep=[0, 2], save=[2]), {}, {}, {}, {}, {})
    finally:
        N.touched, T.once = usual, once
    worst, runs = 0.0, 0
    for (dr, adv, ret, spread, _), (g, x) in zip(given[2], asked[4::2]):    # the second pass, when the network has moved: two runs, two calls for each. `touched` is called twice a pass
        assert g is dr
        back, y, final = [], x.double().tolist(), dr.final.tolist()
        for i, own in enumerate(torch.where(dr.valid, dr.infosets, -1).tolist()):
            own, z = [p for p in own if p >= 0], final[i]
            aims, short_ = [], []
            for k in reversed(range(len(own))):
                z = z if k + 1 == len(own) else 0.05 * y[own[k + 1]] + 0.95 * z
                aims.append(z)
                short_.append((final[i] if k + 1 == len(own) else y[own[k + 1]]) - y[own[k]])
            back += list(zip(reversed(short_), reversed(aims)))
        a, b = (torch.tensor(c, dtype=torch.float64) for c in zip(*back))
        worst, runs = max(worst, (adv - a).abs().max().item(), (ret - b).abs().max().item(), abs(((a - a.mean()) ** 2).mean().sqrt().item() - spread.item())), runs + 1
    say("mixture, in training", runs == 2 and worst < 1e-5, f"what B's second pass is given, both seeds: credit of lambda 0, the value's aim of 0.95, the spread that of the credit, off by at most {worst:.0e}")


def settings():
    want = plan()
    bad = []
    for arm, (o, lam, aim) in want.items():
        for bet in (*K.ORDER, *K.SPARE, K.LOOK):
            j = K.job(bet, arm)
            label, got = N.options(j["variant"])
            if (label, got, j["lambda"], j["lambda_value"], j["seeds"], j["passes"], j["keep"], j["save"]) != ("net", o, lam, aim, [1, 2], 1000, KEPT, [300, 1000]) or not j["game"].endswith(f"t89/part2/games/T_{bet.replace('-', '_')}.json") \
                    or not j["exact"].endswith(f"t89/part2/exact/T_{bet.replace('-', '_')}.pt"):
                bad.append(K.name(bet, arm))
    stored = {"P-short": F.F14 / "parts/thin-1_4-P", "A": F.F14 / "parts/thin-1_4-KS"}
    like = all(meta(s)["variant"] == K.ARMS[a][0] and meta(s)["settings"] == want[a][0] for a, s in stored.items())
    order = K.ORDER == ("1-1-1", "1-2-4", "2-2-2", "2-1-2", "1-2-2", "1-3-3", "2-3-4", "1-1-2") and K.SPARE == ("1-1-3",) and K.LOOK == "2-2-3" and list(K.ARMS) == list(want)
    say("settings", not bad and like and order, f"5 arms on {len(K.ORDER)} bets, the spare and the look's as in the list, both lambdas, kept and saved passes included; P's and A's strings are those of the stored P and KS" + "".join(f"; NOT {x}" for x in bad))
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "in the pinned files lambda is 0.95, value weight 0.5, 16 minibatches")


def network(weights, x):
    for k in range(3):
        x = torch.matmul(x, weights[k]) + weights[3 + k]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return x[..., :-1]


def after(folder, *names):
    want, bad, off, starts, apart, games = plan(), {}, 0.0, {}, 0.0, {}
    for name in names:
        _, bet, arm = name.split("-", 2)
        o, lam, aim = want[arm]
        stem, no, file = f"{folder}/{name}", [], str(K.game(bet)).replace("\\", "/")
        games = games if bet in games else {bet: L.Game(file)}
        m, w, game, plays = meta(stem), torch.load(f"{stem}.pt"), games[bet], V.policies(stem)
        index = [["net", s, t] for t in KEPT for s in SEEDS] + [["avg", s, t] for t in KEPT if t >= 200 for s in SEEDS]
        if (m["settings"], m["lambda"], m["lambda_value"], m["passes"], m["index"], m["game"], m["file"], m["infosets"], m["actions"]) != (o, lam, aim, 1000, index, f"T_{bet}", file, PLACES, 3):
            no.append("settings or index")
        if os.path.getsize(f"{stem}.f64") != 8 * len(index) * PLACES * 3 or os.path.getsize(f"{stem}-seen.i64") != 8 * len(KEPT) * 2 * PLACES:
            no.append("size")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for a in w["at"].values() for k in ("weights", "avg", "m", "v") for x in a[k]] + list(plays.values())
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        cells = [(x, c, int(r[4])) for r in rows[1:] for x, c in zip(r[3:], rows[0][3:])]
        if not all(torch.isfinite(x).all() for x in tensors) or not all(math.isfinite(float(x)) if x else c == "average" and t < 200 for x, c, t in cells) or len(rows) != 1 + 2 * 151:
            no.append("not finite")
        if {t: a["steps"] for t, a in w["at"].items()} != {300: 9_600, 1000: 32_000} or not all(torch.equal(a, b) for k in ("weights", "avg") for a, b in zip(w[k], w["at"][1000][k])):
            no.append("saved weights")
        kept, seen = visits(stem, m)
        first = game.before == game.A * game.NI
        for seat in (0, 1):
            begins = seen[:, :, first & (game.player == seat)].sum(2)
            if not torch.equal(begins, 2000 * torch.tensor(KEPT)[:, None].expand_as(begins)):
                no.append("games a pass")
        if not torch.equal(*(seen[:, :, REAL:][:, :, game.player[REAL:] == seat].sum(2) for seat in (0, 1))):
            no.append("empty places of the two seats")
        for t, a in w["at"].items():
            for who, key in (("net", "weights"), ("avg", "avg")):
                x = torch.log_softmax(torch.where(game.legal, network(a[key], game.inputs), L.MASKED), 2).double().exp()
                off = max(off, *((x[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate(SEEDS)))
        if any((p[~game.legal] != 0).any() or (p.sum(1) - 1).abs().max() > 1e-5 or not (p[REAL:, 1] == 1).all() for p in plays.values()):
            no.append("policies or empty moves")
        for s in SEEDS:
            apart = max(apart, (plays["net", s, 0] - starts.setdefault((bet, s), plays["net", s, 0])).abs().max().item())
        if no:
            bad[name] = no
    say("parts", not bad, f"{len(names) - len(bad)} of {len(names)} have the list's settings, both lambdas, game file, kept passes and sizes, finite numbers everywhere (policies, weights, Adam's memories, readings), 2,000 games a pass for both seats, "
        "as many empty moves for one seat as for the other, and chance exactly 1 there" + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("saved weights", off < 1e-6, f"those of passes 300 and 1,000, latest and averaged, give the policies kept then, off by at most {off:.0e}")
    say("the same start", apart < 1e-6, f"the arms of a game begin with the same play for each seed, off by at most {apart:.0e}")


def shares():
    game = L.Game(str(K.game(K.LOOK)))
    even = game.nash_conv(game.legal.double() / game.legal.sum(1, keepdim=True))
    for arm in ("A", "D"):
        plays = V.policies(str(K.HOME / "look" / K.name(K.LOOK, arm)))
        print(f"{arm} on {K.LOOK}, error as a share of even play's, latest weights, seeds 1 and 2: " + "; ".join(f"pass {t} " + " and ".join(f"{game.nash_conv(plays['net', s, t]) / even:.3f}" for s in SEEDS) for t in (300, 1000)))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(errors=errors, repeat=repeat, mixture=mixture, settings=settings, after=after, shares=shares)[what](*rest)
    sys.exit(bool(FAILED))
