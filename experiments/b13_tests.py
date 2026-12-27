"""Follow-ups F21 and F22 of batch 13: tests (C:/Users/Sam/.venvs/t29-torch). Started by b13_runs.py, one section at a time. Prints no error of a player

    python b13_tests.py b13-f21 settings     the arms' settings against a list written by hand, and against topic 89's stored parts
    python b13_tests.py b13-f21 branch       follow-up F17's stored branch thin-3_2-from1000 up to pass 100, through this path with its start: bit for bit
    python b13_tests.py b13-f21 start        all eight bets: pass 0 against the play A kept at pass 1,000; and that a wrong pass is refused
    python b13_tests.py b13-f22 settings
    python b13_tests.py b13-f22 same         A350 and D350 on 1-1-1 up to pass 100, before any renewal: topic 89's A and D bit for bit
    python b13_tests.py WHICH after PART ... what parts hold: settings, sizes, finite numbers, games a pass, saved weights against kept play, empty moves, the start
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True
WHICH = sys.argv[1]
BIN = f"F:/claude-hdd-scratch/rust_mc_cfr-lab/{WHICH}/bin"
sys.path.insert(0, BIN)
import b13_learn as B                                                       # the pinned copies, from here on

C, K, F, T, R, N, L, V, torch = B.C, B.C.K, B.C.F, B.T, B.R, B.N, B.L, B.V, B.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (B, C, K, F, T, R, N, L, V)) and C.WHICH == WHICH
FAILED, PLACES, REAL, SEEDS = [], 5_300, 4_820, [1, 2]
BETS = ("1-1-1", "1-2-4", "2-2-2", "2-1-2", "1-2-2", "1-3-3", "2-3-4", "1-1-2")
# by hand from the coordinator's order: everything A has, and what differs
ALL = dict(kind="net", alpha=0.1, alpha_end=0.1, share=0.05, share_end=0.05, fall=0, rate=0.003, end=0.1, clip=0.0, brake=4.0, noise=1, noisy="all", value="shared", layers="shared", games=2000, scale="each", norm=1.0, ref="own", decay=0.99,
           window=50, double=0, every=100, avg=0.99, avg_from=200, last_copy=0, width=64, odd=0.0, touch=1, turned=0.0)
PLAN = {"b13-f21": {"A-then-A": (dict(avg_from=100), 0.0, 0.0), "A-then-C": (dict(avg_from=100, games=1200), 0.5, 0.5), "A-then-D": (dict(avg_from=100), 0.95, 0.95)},
        "b13-f22": {"A350": (dict(every=350), 0.0, 0.0), "D350": (dict(every=350), 0.95, 0.95)}}[WHICH]
PASSES, KEPT, SAVED = {"b13-f21": (500, [0, 100, 200, 260, 280, 300, 360, 380, 400, 460, 480, 500], [0, 300, 500]),
                       "b13-f22": (1000, [0, 100, 200, 280, 290, 300, 350, 400, 500, 600, 700, 800, 900, 960, 980, 1000], [300, 350, 700, 1000])}[WHICH]
NEAR = {"A-then-A": "A", "A-then-C": "C", "A-then-D": "D", "A350": "A", "D350": "D"}      # topic 89's arm with the same credit


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == 1]
    return kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])


class Stop(Exception):
    pass


class Until(dict):
    """The visits' dict, the last to be filled: ends the training after pass `last`"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Stop


def upto(job, last):
    keep, seen = {}, Until(last)
    try:
        B.learn(job, keep, {}, seen, {}, {})
    except Stop:
        return keep, seen
    raise AssertionError("it didn't stop")


def settings():
    bad = []
    for bet in BETS:
        file = f"T_{bet.replace('-', '_')}"
        for arm, (other, lam, aim) in PLAN.items():
            j, near = C.job(bet, arm), meta(K.PARTS / f"T-{bet.replace('-', '_')}-{NEAR[arm]}")
            start = f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/parts2/T-{bet.replace('-', '_')}-A" if WHICH == "b13-f21" else None
            if (*N.options(j["variant"]), j["lambda"], j["lambda_value"], j["seeds"], j["passes"], j["keep"], j["save"], j["start"], j["start_pass"]) != ("net", ALL | other, lam, aim, [1, 2], PASSES, KEPT, SAVED, start, 1000 if start else None) \
                    or j["game"] != near["file"] or not j["exact"].endswith(f"t89/part2/exact/{file}.pt"):
                bad.append(f"{bet} {arm}")
            if near["settings"] | {k: v for k, v in other.items() if k != "games"} != ALL | other or (near["lambda"], near["lambda_value"]) != (lam, aim):
                bad.append(f"{bet} {arm} against topic 89's {NEAR[arm]}")
    say("settings", not bad and C.BETS == BETS == tuple(K.bets()) and list(C.ARMS[WHICH]) == list(PLAN) and len(C.parts()) == 8 * len(PLAN),
        f"{len(C.parts())} parts as in the list (both lambdas, passes, kept and saved passes, start and files included); against topic 89's stored {', '.join(NEAR[a] for a in PLAN)} only "
        + ("the average's first pass (100 for 200), the number of passes and the start differ" if WHICH == "b13-f21" else "`every` differs (350 for 100)") + "".join(f"; NOT {x}" for x in bad))
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "in the pinned files lambda is 0.95, value weight 0.5, 16 minibatches")


def branch():
    f17 = F.DATA / "b12-f17"
    stem = f17 / "parts/thin-3_2-from1000"
    m, old = meta(stem), V.policies(str(stem))
    keep, seen = upto({"game": str(f17 / "games/thin_3_2.json"), "exact": str(f17 / "exact/thin_3_2.pt"), "variant": m["variant"], "lambda": 0.95, "lambda_value": 0.95, "seeds": SEEDS, "passes": 1000, "keep": [0, 100], "save": [1000],
                       "start": m["start"], "start_pass": m["start_pass"]}, 100)
    same = [torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate(SEEDS)]
    kept, x = visits(stem, m)
    counts = torch.equal(seen[100], x[kept.index(100)])
    say("F17's branch again", all(same) and counts and m["start_pass"] == 1000 and not torch.equal(keep[0], keep[100]), f"{stem.name}, started from its trunk's pass 1,000, up to pass 100 of 1,000: policies of passes 0 and 100, seeds 1 and 2, "
        f"{'bit for bit' if all(same) else 'NOT the same'}, visits {'the same' if counts else 'NOT the same'}")


def start():
    off, moved = 0.0, 1.0
    for bet in BETS:
        job = C.job(bet, "A-then-C")
        first = upto(job, 0)[0][0]
        off, theirs = max(off, B.start_off(first, job)), V.policies(job["start"])
        moved = min(moved, (first[0] - theirs["net", 1, 300]).abs().max().item(), (first[0] - theirs["net", 2, 1000]).abs().max().item())
    refused = False
    try:
        B.start_off(first, job | dict(start_pass=300))
    except ValueError:
        refused = True
    say("start", off == 0 and refused and moved > 0.1, f"eight bets, two seeds: play at pass 0 is the one A kept at pass 1,000, off by at most {off:.0e}; pass 300 in its place is refused; other passes and seeds are at least {moved:.1f} away")


def same():
    off = []
    for arm in PLAN:
        stem = K.PARTS / f"T-1_1_1-{NEAR[arm]}"
        m, old = meta(stem), V.policies(str(stem))
        keep, seen = upto(C.job("1-1-1", arm) | dict(keep=[0, 100]), 100)
        kept, x = visits(stem, m)
        off += [torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate(SEEDS)] + [torch.equal(seen[100], x[kept.index(100)])]
    say("the same before a renewal", all(off), f"A350 and D350 on 1-1-1 up to pass 100 of 1,000: policies and visits {'bit for bit' if all(off) else 'NOT'} those of topic 89's A and D, seeds 1 and 2")


def network(weights, x):
    for k in range(3):
        x = torch.matmul(x, weights[k]) + weights[3 + k]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return x[..., :-1]


def after(*names):
    bad, off, apart, games = {}, 0.0, 0.0, {}
    for name in names:
        _, bet, arm = name.split("-", 2)
        other, lam, aim = PLAN[arm]
        o, stem, no, file = ALL | other, f"{C.HOME}/parts/{name}", [], str(K.game(bet)).replace("\\", "/")
        games = games if bet in games else {bet: L.Game(file)}
        m, w, game, plays = meta(stem), torch.load(f"{stem}.pt"), games[bet], V.policies(stem)
        index = [["net", s, t] for t in KEPT for s in SEEDS] + [["avg", s, t] for t in KEPT if t >= o["avg_from"] for s in SEEDS]
        if (m["settings"], m["lambda"], m["lambda_value"], m["passes"], m["index"], m["game"], m["file"], m["infosets"], m["actions"]) != (o, lam, aim, PASSES, index, f"T_{bet}", file, PLACES, 3):
            no.append("settings or index")
        a_stem = str(K.PARTS / f"T-{bet}-A").replace("\\", "/")
        if (m["start"], m["start_pass"], m["start_off"]) != ((a_stem, 1000, 0.0) if WHICH == "b13-f21" else (None, None, None)):
            no.append("start")
        if os.path.getsize(f"{stem}.f64") != 8 * len(index) * PLACES * 3 or os.path.getsize(f"{stem}-seen.i64") != 8 * len(KEPT) * 2 * PLACES:
            no.append("size")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for a in w["at"].values() for k in ("weights", "avg", "m", "v") for x in a[k] or ()] + list(plays.values())
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        cells = [(x, c, int(r[4])) for r in rows[1:] for x, c in zip(r[3:], rows[0][3:])]
        if not all(torch.isfinite(x).all() for x in tensors) or not all(math.isfinite(float(x)) if x else c == "average" and t < o["avg_from"] for x, c, t in cells) or len(rows) != 1 + 2 * len({t for t in range(1, PASSES + 1) if t % 7 == 0 or t % 100 == 0}):
            no.append("not finite")
        if {t: a["steps"] for t, a in w["at"].items()} != {t: 32 * t for t in SAVED} or not all(torch.equal(a, b) for k in ("weights", "avg") for a, b in zip(w[k], w["at"][PASSES][k])):
            no.append("saved weights")
        _, seen = visits(stem, m)
        first = game.before == game.A * game.NI
        for seat in (0, 1):
            begins = seen[:, :, first & (game.player == seat)].sum(2)
            if not torch.equal(begins, o["games"] * torch.tensor(KEPT)[:, None].expand_as(begins)):
                no.append("games a pass")
        if not torch.equal(*(seen[:, :, REAL:][:, :, game.player[REAL:] == seat].sum(2) for seat in (0, 1))):
            no.append("empty places of the two seats")
        for t, a in w["at"].items():
            for who, key in (("net", "weights"), ("avg", "avg")):
                if a[key] is not None:
                    x = torch.log_softmax(torch.where(game.legal, network(a[key], game.inputs), L.MASKED), 2).double().exp()
                    off = max(off, *((x[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate(SEEDS)))
        if any((p[~game.legal] != 0).any() or (p.sum(1) - 1).abs().max() > 1e-5 or not (p[REAL:, 1] == 1).all() for p in plays.values()):
            no.append("policies or empty moves")
        theirs, then = V.policies(a_stem), 1000 if WHICH == "b13-f21" else 0
        apart = max(apart, *((plays["net", s, 0] - theirs["net", s, then]).abs().max().item() for s in SEEDS))
        if WHICH == "b13-f22":                                              # nothing differs from topic 89's part until the first renewal at 100
            near = V.policies(str(K.PARTS / f"T-{bet}-{NEAR[arm]}"))
            if not all(torch.equal(plays["net", s, 100], near["net", s, 100]) for s in SEEDS) or any(torch.equal(plays["net", s, 200], near["net", s, 200]) for s in SEEDS):
                no.append("topic 89's play at 100 and not at 200")
        if no:
            bad[name] = no
    say("parts", not bad, f"{len(names) - len(bad)} of {len(names)} have the list's settings, both lambdas, game file, kept and saved passes and sizes, finite numbers everywhere (policies, weights, Adam's memories, readings), the right number of games a pass for both seats, "
        "32 steps a pass, as many empty moves for one seat as for the other, and chance exactly 1 there" + ("; at pass 100 all play as topic 89's part, at 200 none" if WHICH == "b13-f22" else "") + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("saved weights", off < 1e-6, f"those of passes {', '.join(map(str, SAVED))}, latest and averaged, give the policies kept then, off by at most {off:.0e}")
    say("the start", apart < 1e-12, f"play at pass 0 is that of topic 89's A at pass {then}, off by at most {apart:.0e}")


if __name__ == "__main__":
    what, *rest = sys.argv[2:]
    dict(settings=settings, branch=branch, start=start, same=same, after=after)[what](*rest)
    sys.exit(bool(FAILED))
