"""Topic 51: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Started by t51_runs.py, which says what they are for

    python t51_learn.py exact STEM GAME.json                              the exact update (pull 0.1, a copy every 100 passes, 1,000 passes) -> STEM.csv, STEM.pt,
                                                                          and STEM.f64, its policy after pass 1,000
    python t51_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS       one arm on one game (t45_learn.py) -> STEM.csv, STEM.f64, STEM.json
    python t51_learn.py holes OUT.csv GAME.json EXACT.pt GAMES STEM ...   hole factors of one arm on one game; the STEMs are its parts, GAMES what it plays in a pass
    python t51_learn.py many LIST.json                                    `holes` for each list of its arguments in the file

None of them prints a result. STEM.f64 holds the kept policies as plain doubles, in the order of the list in STEM.json: [who, seed, pass], who is `net` (the network or
table itself) or `avg` (its averaged weights), each infosets x actions. STEM.csv is written last, so that it marks a finished part.
"""

import ctypes
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import torch
import t45_learn as N                                                       # sets idle priority and one thread
import t46_learn as H                                                       # rare places as in topic 46

L = N.L
if "T51_CORE" in os.environ:                                                # one logical processor: Windows puts two idle processes on one core's two halves otherwise
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << int(os.environ["T51_CORE"])))
PASSES, KEPT, JUDGED = 1000, range(100, 1001, 100), (800, 900, 1000)
MARKS = [t for t in range(1, PASSES + 1) if t % 7 == 0 or t % 100 == 0]


def write(path, x):
    """A tensor of doubles as plain bytes"""
    x = x.contiguous()
    with open(path, "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))


def exact(stem, path):
    game = L.Game(path)
    _, _, levels, kept = N.run(game, alpha=0.1, every=100, passes=PASSES, keep=set(MARKS))
    mixed = N.mixed_infosets(game, kept[PASSES])
    torch.save(dict(game=H.name_of(path), marks=MARKS, policies=torch.stack([kept[t] for t in MARKS]), mixed=mixed), stem + ".pt.tmp")
    os.replace(stem + ".pt.tmp", stem + ".pt")
    write(stem + ".f64", kept[PASSES])
    with open(stem + ".tmp", "w") as f:
        f.write("t,level\n" + "".join(f"{t},{x:.17g}\n" for t, x in sorted(levels.items())))
    os.replace(stem + ".tmp", stem + ".csv")


def read_exact(path, name):
    d = torch.load(path)
    assert d["game"] == name and d["marks"] == MARKS
    return dict(zip(MARKS, d["policies"])), d["mixed"]


def train(stem, path, exact_path, seeds, passes, variant):
    seeds, passes = [int(s) for s in seeds.split(",")], int(passes)
    game, (policies, mixed) = L.Game(path), read_exact(exact_path, H.name_of(path))
    label, o = N.options(variant)
    keep, kept_avg, start = {}, {}, time.process_time()
    rows, _ = N.learn(game, seeds, passes, o, policies, mixed, keep, kept_avg)
    sec = (time.process_time() - start) / len(seeds)
    index, data = [], []
    for who, x in (("net", keep), ("avg", kept_avg)):
        for t, p in x.items():
            for r, s in enumerate(seeds):
                index.append([who, s, t]); data.append(p[r])
    if data:                                                                # none if only a few passes are timed
        write(stem + ".f64", torch.stack(data))
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=H.name_of(path), variant=variant, settings=o, passes=passes, infosets=game.NI, actions=game.A, index=index), f)
    with open(stem + ".tmp", "w") as f:
        f.write(N.COLUMNS.replace(",seconds", ",average,seconds") + "\n")
        for r in rows:
            f.write(f"{H.name_of(path)},{label},{passes}," + ",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + f",{sec:.2f}\n")
    os.replace(stem + ".tmp", stem + ".csv")


def policies(stem):
    """{(who, seed, pass): policy} of one part"""
    m = json.load(open(stem + ".json"))
    x = torch.frombuffer(bytearray(open(stem + ".f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {(w, s, t): p for (w, s, t), p in zip(m["index"], x)}


def visits(game, policy, games):
    """Expected visits of every infoset in a pass of `games` games if both players play `policy`"""
    return games / H.BATCH * H.visits(game, policy)


def holes(out, path, exact_path, games, *stems):
    """Amendment 13. Rare: the median of the visits over all the arm's runs on this game and passes 800, 900 and 1,000 is under 1. Then every run's policy after pass
    1,000 as it is, and with the exact update's at the rare places; beside it the averaged policy with its own list"""
    game, games = L.Game(path), int(games)
    exact, _ = read_exact(exact_path, H.name_of(path))
    d = {k: p for stem in stems for k, p in policies(stem).items()}
    seeds = sorted({s for _, s, _ in d})
    with open(out + ".tmp", "w") as f:
        f.write("who,seed,as_is,exact,rare,rare_now\n")
        for who in ("net", "avg"):
            seen = {(s, t): visits(game, d[who, s, t], games) for s in seeds for t in JUDGED}
            rare = H.rare_places([{t: (None, seen[s, t]) for t in JUDGED} for s in seeds])
            for s in seeds:
                p = d[who, s, 1000]
                f.write(f"{who},{s},{game.nash_conv(p):.17g},{game.nash_conv(torch.where(rare[:, None], exact[1000], p)):.17g},{int(rare.sum())},{int((seen[s, 1000] < 1).sum())}\n")
    os.replace(out + ".tmp", out)


def many(path):
    for x in json.load(open(path)):
        holes(*x)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=exact, train=train, holes=holes, many=many)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
