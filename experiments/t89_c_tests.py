"""Topic 89, part 2, arm C: tests (C:/Users/Sam/.venvs/t29-torch). Started by t89_c_runs.py, one section at a time. Prints no error of a player

    python t89_c_tests.py settings            C's settings against a list written by hand, and against A's stored parts: 1,200 games a pass and both lambdas are the only differences
    python t89_c_tests.py half                credit and aim at lambda 0.5 on drawn games of T against plain Python; what C's second training pass is given, and how its games are dealt over the minibatches
    python t89_c_tests.py after FOLDER PART ...   what C's parts hold
"""

import math
import os
import sys

sys.dont_write_bytecode = True
import t89_part2_tests as P                                                 # puts the pinned files of the 40 parts first and makes sure of them

K, T, N, L, V, torch, say = P.K, P.T, P.N, P.L, P.V, P.torch, P.say
GAMES, HALF = 1_200, 0.5
WANT = P.FIXED | dict(games=1200, alpha=0.1, alpha_end=0.1, rate=0.003, clip=0.0, brake=4.0)      # by hand, from the coordinator's order
VARIANT = "net=alpha:0.1,share:0.05,games:1200,avg:0.99,avg_from:200,touch:1,rate:0.003,clip:0,brake:4"      # by hand as well
K.ARMS["C"] = (K.ARMS["A"][0].replace("games:2000", "games:1200"), HALF, HALF)      # as t89_c_runs.py has it


def settings():
    bad = []
    for bet in ("1-1-1", "1-2-4", "2-2-2", "2-1-2", "1-2-2", "1-3-3", "2-3-4", "1-1-2"):
        j, file = K.job(bet, "C"), f"T_{bet.replace('-', '_')}"
        if (j["variant"], *N.options(j["variant"]), j["lambda"], j["lambda_value"], j["seeds"], j["passes"], j["keep"], j["save"]) != (VARIANT, "net", WANT, 0.5, 0.5, [1, 2], 1000, P.KEPT, [300, 1000]) \
                or not j["game"].endswith(f"t89/part2/games/{file}.json") or not j["exact"].endswith(f"t89/part2/exact/{file}.pt"):
            bad.append(bet)
        a = P.meta(K.PARTS / K.name(bet, "A"))
        if {k for k in a["settings"] if a["settings"][k] != WANT[k]} != {"games"} or a["settings"].keys() != WANT.keys() or (a["lambda"], a["lambda_value"], a["file"]) != (0.0, 0.0, j["game"]):
            bad.append(f"A's {bet}")
    say("settings", not bad and list(K.bets()) == ["1-1-1", "1-2-4", "2-2-2", "2-1-2", "1-2-2", "1-3-3", "2-3-4", "1-1-2"],
        "C on the eight bets as in the list; against A's stored parts the games a pass (1,200 for 2,000) and the lambdas (0.5 for 0) are the only differences" + "".join(f"; NOT {x}" for x in bad))


def half():
    path = str(K.game(K.LOOK))
    game, raw = L.Game(path), P.json.load(open(path))
    draw = torch.Generator().manual_seed(8950)
    values = 0.4 * torch.randn(P.PLACES, generator=draw)
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    leaves = torch.multinomial(game.reach(game.plan(even)), GAMES, replacement=True, generator=draw)
    drawn = N.Drawn(game, leaves)
    credit, aim = T.twice(HALF, HALF)(drawn, values)
    others = [T.twice(x, x)(drawn, values)[0] for x in (0.0, 0.95)]
    places, slow_credit, slow_aim, kinds = P.slow(raw, leaves.tolist(), values.double().tolist(), HALF)
    off = max((credit - slow_credit).abs().max().item(), (aim - slow_aim).abs().max().item())
    say("lambda 0.5, game by game", drawn.place.tolist() == places and off < 1e-6 and min(kinds.values()) > 100 and all((credit - x).abs().max() > 0.1 for x in others),
        f"{GAMES} drawn games of T, {len(places)} places: credit and aim off by at most {off:.0e} from plain Python (single precision); neither lambda 0's nor 0.95's")
    given, usual, asked, once = [], N.touched, [], T.once

    def touched(g, played, orders, part, real):
        given.append((played, orders, part))
        return usual(g, played, orders, part, real)

    def watched(g, x):
        asked.append((g, x.clone()))
        return once(g, x)
    N.touched, T.once, saved = touched, watched, {}
    try:
        T.learn(K.job(K.LOOK, "C") | dict(passes=2, keep=[0, 2], save=[2]), {}, {}, {}, {}, saved)
    finally:
        N.touched, T.once = usual, once
    worst, whole = 0.0, len(given) == 4 and saved[2]["steps"] == 64
    for (dr, adv, ret, spread, _), (g, x), order in zip(given[2][0], asked[4::2], given[2][1], strict=True):      # the second pass, when the network has moved
        whole = whole and g is dr and len(dr.valid) == 2 * GAMES and sorted(order.tolist()) == list(range(GAMES))
        back, y, final = [], x.double().tolist(), dr.final.tolist()
        for i, own in enumerate(torch.where(dr.valid, dr.infosets, -1).tolist()):
            own, z, aims = [p for p in own if p >= 0], final[i], []
            for k in reversed(range(len(own))):
                z = z if k + 1 == len(own) else HALF * y[own[k + 1]] + HALF * z
                aims.append((z - y[own[k]], z))
            back += reversed(aims)
        a, b = (torch.tensor(c, dtype=torch.float64) for c in zip(*back))
        worst = max(worst, (adv - a).abs().max().item(), (ret - b).abs().max().item(), abs(((a - a.mean()) ** 2).mean().sqrt().item() - spread.item()))
    dealt = torch.bincount(given[2][2]).tolist()
    say("lambda 0.5, in training", whole and worst < 1e-5 and dealt == [75] * 16, f"what C's second pass is given, both seeds: {GAMES} games, credit and aim of lambda 0.5 and the credit's spread off by at most {worst:.0e}; "
        f"minibatches are cut by games, {min(dealt)} to {max(dealt)} games in each of {len(dealt)}, two rounds, {saved[2]['steps'] // 2} steps a pass as with 2,000")


def after(folder, *names):
    """As t89_part2_tests.after, for 1,200 games a pass; the start against A's part"""
    bad, off, apart = {}, 0.0, 0.0
    index = [["net", s, t] for t in P.KEPT for s in P.SEEDS] + [["avg", s, t] for t in P.KEPT if t >= 200 for s in P.SEEDS]
    for name in names:
        bet, stem, no = name.split("-")[1], f"{folder}/{name}", []
        file = str(K.game(bet)).replace("\\", "/")
        m, w, game, plays = P.meta(stem), torch.load(f"{stem}.pt"), L.Game(file), V.policies(stem)
        if (m["variant"], m["settings"], m["lambda"], m["lambda_value"], m["passes"], m["index"], m["game"], m["file"], m["infosets"], m["actions"]) != (VARIANT, WANT, 0.5, 0.5, 1000, index, f"T_{bet}", file, P.PLACES, 3):
            no.append("settings or index")
        if os.path.getsize(f"{stem}.f64") != 8 * len(index) * P.PLACES * 3 or os.path.getsize(f"{stem}-seen.i64") != 8 * len(P.KEPT) * 2 * P.PLACES:
            no.append("size")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for a in w["at"].values() for k in ("weights", "avg", "m", "v") for x in a[k]] + list(plays.values())
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        cells = [(x, c, int(r[4])) for r in rows[1:] for x, c in zip(r[3:], rows[0][3:])]
        if not all(torch.isfinite(x).all() for x in tensors) or not all(math.isfinite(float(x)) if x else c == "average" and t < 200 for x, c, t in cells) or len(rows) != 1 + 2 * 151:
            no.append("not finite")
        if {t: a["steps"] for t, a in w["at"].items()} != {300: 9_600, 1000: 32_000}:
            no.append("steps")
        _, seen = P.visits(stem, m)
        first = game.before == game.A * game.NI
        for seat in (0, 1):
            begins = seen[:, :, first & (game.player == seat)].sum(2)
            if not torch.equal(begins, GAMES * torch.tensor(P.KEPT)[:, None].expand_as(begins)):
                no.append("games a pass")
        for t, a in w["at"].items():
            for who, key in (("net", "weights"), ("avg", "avg")):
                x = torch.log_softmax(torch.where(game.legal, P.network(a[key], game.inputs), L.MASKED), 2).double().exp()
                off = max(off, *((x[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate(P.SEEDS)))
        if any((p[~game.legal] != 0).any() or (p.sum(1) - 1).abs().max() > 1e-5 or not (p[P.REAL:, 1] == 1).all() for p in plays.values()):
            no.append("policies or empty moves")
        theirs = V.policies(str(K.PARTS / K.name(bet, "A")))
        apart = max(apart, *((plays["net", s, 0] - theirs["net", s, 0]).abs().max().item() for s in P.SEEDS))
        if no:
            bad[name] = no
    say("parts", not bad, f"{len(names) - len(bad)} of {len(names)} have the list's settings, both lambdas, game file, kept passes and sizes, finite numbers everywhere, {GAMES} games a pass for both seats, 32 steps a pass, and chance exactly 1 at the empty moves"
        + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("saved weights", off < 1e-6, f"those of passes 300 and 1,000, latest and averaged, give the policies kept then, off by at most {off:.0e}")
    say("the same start", apart < 1e-6, f"C begins with A's play for each seed, off by at most {apart:.0e}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, half=half, after=after)[what](*rest)
    sys.exit(bool(P.FAILED))
