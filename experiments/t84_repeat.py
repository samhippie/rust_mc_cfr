"""Topic 84, amendment 2: does a branch of 1,000 passes repeat its branch of 300 up to pass 300, bit for bit? (C:/Users/Sam/.venvs/t29-torch). Started by t84_runs.py long after every part. Prints no error of a player

    python t84_repeat.py LONG SHORT        two stems, t84/long/NAME and t84/parts/NAME

Compared: all policies of SHORT, latest and averaged; visits; step lengths; readings but for the columns `passes` and `seconds`; weights, averaged weights and Adam's memories after pass 300. Also that LONG has the same settings and
start, the passes amendment 2 asks for, and its memories after 1,000 passes.
"""

import json
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t84/bin"
sys.path.insert(0, BIN)
import t84_core as K
import t84_learn as R

V, torch = R.V, R.torch
KEPT = sorted({0, *range(100, 1001, 100), 260, 280, 290, 960, 980, 990})


def visits(stem, m):
    """{(seed, pass): visits by place}"""
    t = list(dict.fromkeys(k[2] for k in m["index"]))
    x = torch.frombuffer(bytearray(open(stem + "-seen.i64", "rb").read()), dtype=torch.int64).view(len(t), 2, m["infosets"])
    return {(s, p): x[i, r] for i, p in enumerate(t) for r, s in enumerate(K.SEEDS)}


def lines(path, most, column, drop=()):
    """The lines up to pass `most`, without some columns"""
    rows = [x.split(",") for x in open(path).read().splitlines()]
    return [[y for k, y in enumerate(x) if k not in drop and k - len(x) not in drop] for n, x in enumerate(rows) if n == 0 or int(x[column]) <= most]


def main(long, short):
    a, b = (json.load(open(f"{x}.json")) for x in (long, short))
    p, q, n, o = V.policies(long), V.policies(short), visits(long, a), visits(short, b)
    x, y = torch.load(long + ".pt"), torch.load(short + ".pt")
    equal = lambda u, v: len(u) == len(v) and all(torch.equal(s, t) for s, t in zip(u, v))      # noqa: E731
    steps, readings = ([lines(f"{s}{end}", K.LONG, column, drop) for s in (long, short)] for end, column, drop in ((".steps.csv", 0, ()), (".csv", 4, (2, -1))))
    checks = {
        f"{len(q)} policies": len(q) == 2 * 2 * len(K.KEPT_BRANCH) and all(torch.equal(p[k], q[k]) for k in q),
        "visits": len(o) == 2 * len(K.KEPT_BRANCH) and all(torch.equal(n[k], o[k]) for k in o),
        f"{len(steps[1]) - 1} step lengths": len(steps[1]) == 1 + 2 * K.LONG and steps[0] == steps[1],
        f"{len(readings[1]) - 1} readings": len(readings[1]) == 1 + 2 * 45 and readings[0] == readings[1],
        "weights and memories at 300": all(equal(x["at"][K.LONG][k], y["at"][K.LONG][k]) for k in ("weights", "avg", "m", "v")) and x["at"][K.LONG]["steps"] == y["at"][K.LONG]["steps"] == 32 * K.LONG,
        "settings and start": all(a[k] == b[k] for k in ("game", "variant", "settings", "start", "start_off", "infosets", "actions")) and (a["passes"], b["passes"]) == (K.FULL, K.LONG),
        "passes kept": a["index"] == [[w, s, t] for w in ("net", "avg") for t in KEPT for s in K.SEEDS] and sorted(x["at"]) == [K.LONG, K.FULL],
        "memories at 1,000": x["at"][K.FULL]["steps"] == 32 * K.FULL and all(equal(x[k], x["at"][K.FULL][k]) for k in ("weights", "avg")) and len(x["at"][K.FULL]["m"]) == len(x["at"][K.FULL]["v"]) == len(x["weights"]),
    }
    bad = [k for k, ok in checks.items() if not ok]
    print("FAIL, not the same: " + ", ".join(bad) if bad else "bit for bit: " + ", ".join(checks))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
