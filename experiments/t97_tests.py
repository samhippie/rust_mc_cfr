"""Topic 97: tests of the training (C:/Users/Sam/.venvs/t29-torch). Started by t97_runs.py, one section at a time. Prints no error of a player

    python t97_tests.py settings     what every part is given, against the stored part with seeds 1 and 2: every field but the seeds; and against a list written by hand
    python t97_tests.py repeat       on 1-2, both arms: seeds 1 and 2 up to pass 100 of 1,000 bit for bit the stored parts; seeds 3 and 4 have other weights and other games than those
    python t97_tests.py after        once all parts are there: the stored part's settings, sizes, finite numbers, 2,000 games a pass, saved weights against kept policies, the start's play
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t97/bin"
sys.path.insert(0, BIN)
import t97_core as K                                                        # the pinned copies, from here on
import b12_f18_learn as R

F, N, L, V, torch = K.F, R.N, R.L, R.V, R.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (K, K.T88, F, R, N, L, V))
FAILED, PLACES, REAL, SEEDS, OLD = [], 12_080, 4_880, [3, 4], [1, 2]
KEPT = [0, 100, 200, 300, 400, 460, 480, 500, 600, 700, 800, 900, 960, 980, 1000]
ARMS = {"P-s34": (0.045, [300, 1000], "t88/parts/thin-{}-P-l0"), "S-s34": (0.1, [1000], "b12-f18/parts/thin-{}-S-l0")}      # pull, saved passes, the stored part
PLAN = [(b, a) for b in ("1-2", "1-1", "1-4", "2-2", "2-4", "3-3") for a in ARMS]
TOP = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def stored(bet, arm):
    return TOP + ARMS[arm][2].format(bet.replace("-", "_"))


def meta(stem):
    return json.load(open(f"{stem}.json"))


def visits(stem, m):
    kept = list(dict.fromkeys(t for w, s, t in m["index"] if w == "net"))
    return kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])


class Stop(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies' one: ends the training there"""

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
        R.learn(job, keep, {}, seen, {}, {})
    except Stop:
        return keep, seen
    raise AssertionError("it didn't stop")


def other_play(a, b, real):
    """Share of the real choices where two plays differ. The output layer starts at a hundredth of its size, so at pass 0 all seeds play nearly evenly and the gaps are small, under 0.001"""
    return (a != b).any(1)[real].double().mean().item()


def settings():
    bad = []
    for bet, arm in PLAN:
        j, m, (pull, save, _) = K.job(bet, arm), meta(stored(bet, arm)), ARMS[arm]
        label, o = N.options(j["variant"])
        theirs = {k: m[k] for k in m if k not in ("infosets", "actions", "seconds")}
        ours = {"game": R.H.name_of(j["game"]), "file": j["game"], "variant": j["variant"], "settings": o, "lambda": j["lambda"], "passes": j["passes"], "index": [[w, s - 2, t] for w, from_ in (("net", 0), ("avg", 200)) for t in j["keep"] if t >= from_ for s in j["seeds"]]}
        hand = dict(alpha=pull, alpha_end=pull, share=0.05, games=2000, avg=0.99, avg_from=200, touch=1, rate=0.001, clip=0.2, brake=0.0)
        if ours != theirs or j["seeds"] != SEEDS or j["keep"] != KEPT or j["save"] != save or sorted(torch.load(stored(bet, arm) + ".pt")["at"]) != save or (j["lambda"], j["passes"]) != (0.0, 1000) or any(o[k] != v for k, v in hand.items()) \
                or str(K.stored(bet, arm)).replace("\\", "/") != stored(bet, arm) or not j["exact"].endswith(f"exact/thin_{bet.replace('-', '_')}.pt") or set(j) != {"game", "exact", "variant", "lambda", "seeds", "passes", "keep", "save"}:
            bad.append(F.name(bet, arm))
    say("settings", not bad and PLAN == K.PARTS, f"{len(PLAN) - len(bad)} of {len(PLAN)} parts have every field of the stored part of the same bet and arm (game file, variant, all settings, lambda, passes, kept and saved passes), seeds 3 and 4 in place of 1 and 2" + "".join(f"; NOT {x}" for x in bad))
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "in the pinned files lambda is 0.95 before the job sets it, value weight 0.5, 16 minibatches")


def repeat():
    first = {}
    for arm in ARMS:
        stem = stored("1-2", arm)
        m, plays = meta(stem), V.policies(stem)
        kept, x = visits(stem, m)
        keep, seen = upto(K.job("1-2", arm, OLD) | dict(keep=[0, 1, *KEPT[1:]]), 100)
        same = [torch.equal(keep[t][r], plays["net", s, t]) for t in (0, 100) for r, s in enumerate(OLD)] + [torch.equal(seen[100], x[kept.index(100)]), not torch.equal(keep[0], keep[100])]
        say(f"seeds 1 and 2 again, {arm[0]}", all(same), f"1-2 up to pass 100 of 1,000: policies and visits {'bit for bit' if all(same) else 'NOT'} those of {stem.removeprefix(TOP)}")
        keep_, seen_ = upto(K.job("1-2", arm) | dict(keep=[0, 1]), 1)
        first[arm] = torch.cat([keep[0], keep_[0]]), torch.cat([seen[1], seen_[1]])
        play, games = first[arm]
        pairs = [(a, b) for a in range(4) for b in range(a)]
        game = L.Game(m["file"])
        net, real = L.Network(game, OLD + SEEDS), game.legal.sum(1) > 1
        off = (torch.log_softmax(torch.where(game.legal, net()[0], L.MASKED), 2).double().exp() - play).abs().max().item()
        weights = torch.cat([p.detach().flatten(1) for p in net.parameters()], 1)
        same = max((weights[a] == weights[b]).double().mean().item() for a, b in pairs)
        apart = min(other_play(play[a], play[b], real) for a, b in pairs)
        other = min((games[a] != games[b]).sum().item() for a, b in pairs)
        say(f"seeds 3 and 4, {arm[0]}", off < 1e-6 and same < 0.01 and apart > 0.99 and other > 1000, f"any two of the four seeds start with other weights ({100 * same:.1f}% of the values equal at most; they give the play at pass 0, off by at most {off:.0e}), so with other play at {100 * apart:.1f}% of the real choices or more, "
            f"and pass 1 visits {other:,} places or more another number of times")
    say("the same luck", all(torch.equal(a, b) for a, b in zip(*first.values())), "P and S have the same start and the same games in pass 1, seed by seed, as the stored ones have")


def network(weights, x):
    """The network written out: two layers of GELUs, then moves and value -> logits"""
    for k in range(3):
        x = torch.matmul(x, weights[k]) + weights[3 + k]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return x[..., :-1]


def after():
    bad, off, start, new = {}, 0.0, {}, True
    for bet, arm in PLAN:
        stem, old, no = f"{TOP}t97/parts/{F.name(bet, arm)}", meta(stored(bet, arm)), []
        m, w, game, plays = meta(stem), torch.load(f"{stem}.pt"), L.Game(old["file"]), V.policies(stem)
        index = [["net", s, t] for t in KEPT for s in SEEDS] + [["avg", s, t] for t in KEPT if t >= 200 for s in SEEDS]
        if set(m) != set(old) or any(m[k] != old[k] for k in m if k not in ("index", "seconds")) or m["index"] != index or [[a, s - 2, t] for a, s, t in index] != old["index"] or game.NI != PLACES:
            no.append("settings or index")
        if any(os.path.getsize(stem + e) != os.path.getsize(stored(bet, arm) + e) for e in (".f64", "-seen.i64")) or os.path.getsize(f"{stem}.f64") != 8 * len(index) * PLACES * 3:
            no.append("size")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for a in w["at"].values() for k in ("weights", "avg", "m", "v") for x in a[k]] + list(plays.values())
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        cells = [(x, name, int(r[4])) for r in rows[1:] for x, name in zip(r[3:], rows[0][3:])]
        if not all(torch.isfinite(x).all() for x in tensors) or not all(math.isfinite(float(x)) if x else name == "average" and t < 200 for x, name, t in cells) or len(rows) != 1 + 2 * 151:
            no.append("not finite")
        if {t: a["steps"] for t, a in w["at"].items()} != {t: 32 * t for t in ARMS[arm][1]} or not all(torch.equal(a, b) for k in ("weights", "avg") for a, b in zip(w[k], w["at"][1000][k])):
            no.append("saved weights")
        _, seen = visits(stem, m)
        first = game.before == game.A * game.NI
        for seat in (0, 1):
            begins = seen[:, :, first & (game.player == seat)].sum(2)
            if not torch.equal(begins, 2000 * torch.tensor(KEPT)[:, None].expand_as(begins)):
                no.append("games a pass")
        for t, a in w["at"].items():
            for who, key in (("net", "weights"), ("avg", "avg")):
                x = torch.log_softmax(torch.where(game.legal, network(a[key], game.inputs), L.MASKED), 2).double().exp()
                off = max(off, *((x[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate(SEEDS)))
        if any((p[~game.legal] != 0).any() or (p.sum(1) - 1).abs().max() > 1e-5 or not (p[REAL:, 1] == 1).all() for p in plays.values()):
            no.append("policies or empty moves")
        start.setdefault(bet, []).append([plays["net", s, 0] for s in SEEDS])
        theirs = V.policies(stored(bet, arm))
        new = new and all(other_play(plays[who, s, t], theirs[who, z, t], game.legal.sum(1) > 1) > 0.99 for who, t in (("net", 0), ("net", 1000), ("avg", 1000)) for s in SEEDS for z in OLD) and other_play(plays["net", 3, 1000], plays["net", 4, 1000], game.legal.sum(1) > 1) > 0.99
        if no:
            bad[F.name(bet, arm)] = no
    say("parts", not bad, f"{len(PLAN) - len(bad)} of {len(PLAN)} have every field of the stored part but the seeds, its sizes, finite numbers everywhere (policies, weights, Adam's memories, readings), 2,000 games a pass for both seats, and chance exactly 1 at every empty move" + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("saved weights", off < 1e-6, f"those of passes 300 (P) and 1,000 (both), latest and averaged, give the policies kept then, off by at most {off:.0e}")
    say("the start", new and all(torch.equal(a, b) for x in start.values() for a, b in zip(*x)), "play at pass 0 is the same in P and S for seeds 3 and 4 in every bet; at passes 0 and 1,000 it is another than the stored ones' nearly everywhere")


if __name__ == "__main__":
    dict(settings=settings, repeat=repeat, after=after)[sys.argv[1]]()
    sys.exit(bool(FAILED))
