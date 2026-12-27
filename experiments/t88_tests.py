"""Topics 88 (step A) and 89 (part 1): tests of the training (C:/Users/Sam/.venvs/t29-torch). Started by t88_runs.py and t89_runs.py, one section at a time. Prints no error of a player

    python t88_tests.py TOPIC settings     every part's settings, lambda, passes and kept passes against a list written by hand here, and against the stored parts of the plain game
    python t88_tests.py TOPIC repeat       a stored part on 1-4 again up to pass 100 of 1,000, bit for bit. t88: F18's S-l0, with P's job but for the pull. t89: F14's S at lambda 0.95, with S-l0's job but for lambda
    python t88_tests.py TOPIC after        once all parts are there: settings, sizes, finite numbers, 2,000 games a pass, saved weights against kept policies, the start's play
"""

import importlib
import json
import math
import os
import sys

sys.dont_write_bytecode = True
TOPIC = sys.argv[1]
assert TOPIC in ("t88", "t89")
BIN = f"F:/claude-hdd-scratch/rust_mc_cfr-lab/{TOPIC}/bin"
sys.path.insert(0, BIN)
K = importlib.import_module(f"{TOPIC}_core")                                # the pinned copies, from here on
import b12_f18_learn as R

F, N, L, V, torch = K.F, R.N, R.L, R.V, R.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (K, F, R, N, L, V))
FAILED, BET = [], "1-4"

#         game, arm, pull, rate, clip, brake, lambda. Written by hand from the plans; seeds 1 and 2 everywhere
PLAN = {"t88": """1-1 P-l0  0.045 0.001 0.2 0 0
                  1-2 P-l0  0.045 0.001 0.2 0 0
                  2-4 P-l0  0.045 0.001 0.2 0 0
                  1-4 P-l0  0.045 0.001 0.2 0 0
                  3-3 P-l0  0.045 0.001 0.2 0 0
                  2-2 P-l0  0.045 0.001 0.2 0 0""",
        "t89": """1-1 S-l0  0.1 0.001 0.2 0 0
                  1-1 KS-l0 0.1 0.003 0   4 0
                  1-2 S-l0  0.1 0.001 0.2 0 0
                  1-2 KS-l0 0.1 0.003 0   4 0
                  2-4 S-l0  0.1 0.001 0.2 0 0
                  2-4 KS-l0 0.1 0.003 0   4 0
                  1-4 S-l0  0.1 0.001 0.2 0 0
                  1-4 KS-l0 0.1 0.003 0   4 0
                  3-3 S-l0  0.1 0.001 0.2 0 0
                  3-3 KS-l0 0.1 0.003 0   4 0
                  2-2 S-l0  0.1 0.001 0.2 0 0
                  2-2 KS-l0 0.1 0.003 0   4 0"""}[TOPIC]
FIXED = dict(kind="net", end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=2000, scale="each", norm=1.0, ref="own", decay=0.99, window=50, double=0, every=100, share=0.05, share_end=0.05, fall=0, avg=0.99,
             avg_from=200, last_copy=0, width=64, odd=0.0, touch=1, turned=0.0)
KEPT = [0, 100, 200, 300, 400, 460, 480, 500, 600, 700, 800, 900, 960, 980, 1000]
PLACES, SEEDS = {"t88": 12_080, "t89": 4_880}[TOPIC], [1, 2]
FOLDER = {"t88": ["b12-f18"] * 6, "t89": ["t64"] * 3 + ["b11-f14"] * 3}[TOPIC]      # where the game files lie, by the bets' order


def plan():
    """(game, arm) -> (settings, lambda, game file)"""
    out = {}
    for line in PLAN.splitlines():
        bet, arm, pull, rate, clip, brake, lam = line.split()
        where = FOLDER[["1-1", "1-2", "2-4", "1-4", "3-3", "2-2"].index(bet)]
        out[bet, arm] = FIXED | dict(alpha=float(pull), alpha_end=float(pull), rate=float(rate), clip=float(clip), brake=float(brake)), float(lam), f"F:/claude-hdd-scratch/rust_mc_cfr-lab/{where}/games/thin_{bet.replace('-', '_')}.json"
    return out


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


def settings():
    want, bad = plan(), []
    for (bet, arm), (o, lam, file) in want.items():
        j, there = K.job(bet, arm), meta(K.stored(bet, arm.split("-")[0]))
        label, got = N.options(j["variant"])
        ok = (got, j["lambda"], j["seeds"], j["passes"], j["keep"], j["save"], j["game"], label) == (o, lam, SEEDS, 1000, KEPT, [300, 1000], file, "net") and j["exact"].endswith(f"exact/thin_{bet.replace('-', '_')}.pt")
        ok = ok and there["variant"] == j["variant"] and set(there["settings"]) <= set(o) and all(there["settings"].get(k, 0) == v for k, v in o.items()) and there["passes"] == 1000 and there["game"] == f"thin_{bet.replace('-', '_')}"      # topic 64's parts are older than `turned` and `brake`
        bad += [] if ok else [F.name(bet, arm)]
    say("settings", not bad and list(want) == K.PARTS, f"{len(want) - len(bad)} of {len(want)} parts as in the list (lambda, seeds, passes, kept and saved passes and game file included), and in every setting as the stored part of the plain game" + "".join(f"; NOT {x}" for x in bad))
    if TOPIC == "t88":
        good = []
        for bet, arm in want:
            o, lam, file = want[bet, arm]
            m = meta(K.F18 / "parts" / F.name(bet, "S-l0"))
            good.append({k for k in o if o[k] != m["settings"][k]} == {"alpha", "alpha_end"} and set(o) == set(m["settings"]) and (m["lambda"], m["passes"], m["file"], m["infosets"]) == (lam, 1000, file, PLACES) and m["index"][:2] == [["net", 1, 0], ["net", 2, 0]])
        say("against F18's S-l0", all(good) and len(good) == 6, "in all six games the pull (alpha, and alpha_end, which follows it) is the only difference")
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "in the pinned files lambda is 0.95, value weight 0.5, 16 minibatches")


def repeat():
    stem, change = (K.F18 / "parts" / F.name(BET, "S-l0"), dict(variant=F.SETTINGS["S"])) if TOPIC == "t88" else (K.stored(BET, "S"), {"lambda": 0.95})
    keep, seen = {}, Until()
    try:
        R.learn(K.job(BET, "P-l0" if TOPIC == "t88" else "S-l0") | change, keep, {}, seen, {}, {})
    except Stop:
        pass
    m, old = meta(stem), V.policies(str(stem))
    same = [torch.equal(keep[100][r], old["net", s, 100]) for r, s in enumerate(SEEDS)]
    kept, x = visits(stem, m)
    counts = torch.equal(seen[100], x[kept.index(100)])
    say(f"repeat {stem.parent.parent.name}/parts/{stem.name}", all(same) and counts and L.LAMBDA == m.get("lambda", 0.95) and m["infosets"] == PLACES and not torch.equal(keep[100], keep[0]),
        f"lambda {L.LAMBDA:g}, pass 100 of 1,000: policies of seeds 1 and 2 {'bit for bit' if all(same) else 'NOT the same'}, visits {'the same' if counts else 'NOT the same'}")


def network(weights, x):
    """The network written out: two layers of GELUs, then moves and value -> logits"""
    for k in range(3):
        x = torch.matmul(x, weights[k]) + weights[3 + k]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return x[..., :-1]


def after():
    want, bad, off, apart = plan(), {}, 0.0, 0.0
    for (bet, arm), (o, lam, file) in want.items():
        stem, no = str(K.HOME / "parts" / F.name(bet, arm)), []
        m, w, game, plays = meta(stem), torch.load(f"{stem}.pt"), L.Game(file), V.policies(stem)
        index = [["net", s, t] for t in KEPT for s in SEEDS] + [["avg", s, t] for t in KEPT if t >= 200 for s in SEEDS]
        if (m["settings"], m["lambda"], m["passes"], m["index"], m["game"], m["file"], m["infosets"], m["actions"]) != (o, lam, 1000, index, f"thin_{bet.replace('-', '_')}", file, PLACES, 3) or game.NI != PLACES:
            no.append("settings or index")
        if os.path.getsize(f"{stem}.f64") != 8 * len(index) * PLACES * 3 or os.path.getsize(f"{stem}-seen.i64") != 8 * len(KEPT) * 2 * PLACES:
            no.append("size")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for a in w["at"].values() for k in ("weights", "avg", "m", "v") for x in a[k]] + list(plays.values())
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        cells = [(x, name, int(r[4])) for r in rows[1:] for x, name in zip(r[3:], rows[0][3:])]
        if not all(torch.isfinite(x).all() for x in tensors) or not all(math.isfinite(float(x)) if x else name == "average" and t < 200 for x, name, t in cells) or len(rows) != 1 + 2 * 151:
            no.append("not finite")
        if {t: a["steps"] for t, a in w["at"].items()} != {300: 9_600, 1000: 32_000} or not all(torch.equal(a, b) for k in ("weights", "avg") for a, b in zip(w[k], w["at"][1000][k])):
            no.append("saved weights")
        kept, seen = visits(stem, m)
        first = game.before == game.A * game.NI
        for seat in (0, 1):
            begins = seen[:, :, first & (game.player == seat)].sum(2)
            if not torch.equal(begins, 2000 * torch.tensor(KEPT)[:, None].expand_as(begins)):
                no.append("games a pass")
        for t, a in w["at"].items():
            for who, key in (("net", "weights"), ("avg", "avg")):
                x = torch.log_softmax(torch.where(game.legal, network(a[key], game.inputs), L.MASKED), 2).double().exp()
                off = max(off, *((x[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate(SEEDS)))
        if any((p[~game.legal] != 0).any() or (p.sum(1) - 1).abs().max() > 1e-5 for p in plays.values()):
            no.append("policies")
        if PLACES > F.PLACES and not all((p[F.PLACES:, 1] == 1).all() for p in plays.values()):
            no.append("empty moves")
        begin = V.policies(str(K.F18 / "parts" / F.name(bet, "S-l0")))
        apart = max(apart, *((plays["net", s, 0] - begin["net", s, 0][:PLACES]).abs().max().item() for s in SEEDS))
        if no:
            bad[F.name(bet, arm)] = no
    say("parts", not bad, f"{len(want) - len(bad)} of {len(want)} have the list's settings, lambda, game file, kept passes and sizes, finite numbers everywhere (policies, weights, Adam's memories, readings), 2,000 games a pass for both seats"
        + (", and chance exactly 1 at every empty move" if PLACES > F.PLACES else "") + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("saved weights", off < 1e-6, f"those of passes 300 and 1,000, latest and averaged, give the policies kept then, off by at most {off:.0e}")
    say("the same start", apart < 1e-6, "play at pass 0 is that of F18's S-l0 for both seeds" + ("" if PLACES > F.PLACES else " at the 4,880 real places") + f", off by at most {apart:.0e}")


if __name__ == "__main__":
    dict(settings=settings, repeat=repeat, after=after)[sys.argv[2]]()
    sys.exit(bool(FAILED))
