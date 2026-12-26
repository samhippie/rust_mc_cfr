"""Topic 74: the tests of t74_runs.py, on used draws 101 to 140 only                  (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t74_tests.py               all six; if they pass, HOME/TESTED is written, without which no fresh draw is touched

1 stakes-open is 5/3 of nothing with full passes. 2 nothing is the chain without a card. 3 the tree's size, memory and what a place tells its player. 4 payoffs from the finished tree by a second way. 5 mean size and root mean square
from the finished tree. 6 runs that are killed or stopped and begun again give the same tables, byte for byte. Beside: the coordinator's prototype writes the same games.
"""

import csv
import importlib.util
import math
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import t74_runs as T
import t71_core as C
import t70_core

import numpy as np

W = T.Where("tests:101-140")
FEW = (101, 107, 118, 126, 133, 140)
PROTOTYPE = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/p74/card.py"


def csv_rows(text):
    return list(csv.DictReader(x for x in text.splitlines() if x and not x.startswith("#")))


def errors(files, rule):
    """{file: {passes: error}} after 10 and 30 full passes"""
    text = C.program("run", "--games", ",".join(f"file:{f.as_posix()}" for f in files), "--algos", rule, "--est", "full", "--steps", 30, "--first", 30, "--at", 10, "--points", 1, "--jobs", 1)
    out = {f: {} for f in files}
    for r in csv_rows(text):
        out[next(f for f in files if r["game"] == f"file:{f.as_posix()}")][int(r["steps"])] = float(r["nash_conv"])
    return out


def walk(path):
    """Every node with its history, read off the finished file: (kind, value, place, chance of getting there by even play, (types, choices, card))"""
    rec, ch, pr, players = t70_core.tree(path)
    first, out, todo = np.concatenate([[0], np.cumsum(rec["e"])[:-1]]).astype(int), [], [(0, 1.0, (None, (), None))]
    while todo:
        n, reach, (types, past, card) = todo.pop()
        k, e = int(rec["k"][n]), int(rec["e"][n])
        out.append((k, float(rec["v"][n]), int(rec["i"][n]), reach, (types, past, card)))
        for j in range(e):
            p = float(pr[first[n] + j]) if k == 1 else 1 / e
            h = ((j // 2, j % 2), past, card) if k == 1 and types is None else (types, past, j) if k == 1 else (types, past + (j,), card)
            todo.append((int(ch[first[n] + j]), reach * p, h))
    return out, players


def one_and_two():
    worst, same, n = 0.0, 0.0, 0
    for d in range(101, 113):
        f = {v: W.tree(d, v) for v in ("nothing", "stakes-open")}
        f["plain"] = W.home / "trees" / f"plain-{d}.tree"
        T.pilot().write(f["plain"], T.pilot().moves(d), T.STAGES)
        for rule in ("cfr", "pdcfr+/guess:cur:1:0.5", C.RULE):
            e = errors(list(f.values()), rule)
            for k in (10, 30):
                worst = max(worst, abs(e[f["stakes-open"]][k] / e[f["nothing"]][k] * 3 / 5 - 1))
                same = max(same, abs(e[f["plain"]][k] / e[f["nothing"]][k] - 1))
                n += 1
    print(f"1. stakes-open over nothing is 5/3, off by at most {worst:.1e} of itself in {n} comparisons (12 draws, 3 rules, 10 and 30 passes)")
    print(f"2. nothing over the chain without a card is 1, off by at most {same:.1e} in {n}")
    return worst < 1e-9 and same < 1e-9


def three_four_five():
    import f9_runs                                                          # for its check of memory, which looks at the file alone
    ok, off, sizes = True, 0.0, 0.0
    for d in FEW:
        rng = np.random.default_rng([44000, d])
        g, own = rng.normal(size=(2, 2)), rng.normal(size=(2, 2, 2, 2))
        for v in T.VERSIONS:
            nodes, players = walk(W.tree(d, v))
            counts = f9_runs.shape(W.tree(d, v))
            ok &= counts[0] == len(nodes) == 6_077 and counts[1] == len(players) == 980 and counts[3] and abs(counts[2] - T.span(d, v)) < 1e-15
            views = {}
            for k, _, place, _, (types, past, card) in nodes:
                if k >= 2:
                    me = k - 2                                              # own type, own and other's finished choices, the card; player 2 is not told the choice player 1 has just made
                    seen = (me, types[me], past[:len(past) // 2 * 2], card)
                    views.setdefault(place, set()).add(seen)
                    ok &= int(players[place]) == me and (card is None) == (len(past) // 2 < 2)
            all_ = [x for s in views.values() for x in s]
            ok &= len(views) == 980 and all(len(s) == 1 for s in views.values()) and len(set(all_)) == 980
            cards = {}
            for x in all_:
                if x[3] is not None:
                    cards.setdefault(x[:3], set()).add(x[3])
            ok &= len(cards) == 2 * 2 * (16 + 64) and all(c == {0, 1, 2} for c in cards.values())
            ends = [(value, reach, h) for k, value, _, reach, h in nodes if k == 0]
            mean = square = total = 0.0
            for value, reach, ((t1, t2), past, card) in ends:
                x = 0.0
                for a, b in zip(past[0::2], past[1::2]):
                    x += 0.8 * math.tanh((g[a, b] + 0.5 * (t1 - t2) + own[t1, t2, a, b]) / 2)
                x = math.erf(x / (0.85 * math.sqrt(8)))
                happens = {"nothing": False, "turn-open": card == 2, "stakes-open": card == 2}.get(v, card != 0 and t1 != t2)
                x = x if not happens else -x if v[0] == "t" else x + x + x
                off = max(off, abs(x - value))
                mean, square, total = mean + reach * abs(value), square + reach * value ** 2, total + reach
            p = T.payoffs(d, v)
            sizes = max(sizes, abs(mean / np.abs(p).mean() - 1), abs(math.sqrt(square) / math.sqrt((p ** 2).mean()) - 1), abs(total - 1))
            ok &= len(ends) == 3_072
    print(f"3. {len(FEW)} draws, 5 versions: 6,077 nodes, 980 places, memory whole, a place is one view and a view one place, each view after the card exists once for each of the three cards: {'yes' if ok else 'NO'}")
    print(f"4. payoffs rebuilt from the histories in the files: off by at most {off:.1e}")
    print(f"5. mean size and root mean square from the files with their chances: off by at most {sizes:.1e} of themselves")
    return ok and off < 1e-14 and sizes < 1e-12


def prototype():
    spec = importlib.util.spec_from_file_location("card", PROTOTYPE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ok = True
    with tempfile.TemporaryDirectory(dir=C.HOME) as d:
        for draw in FEW:
            for v in T.VERSIONS:
                m.write(f"{d}/x.tree", T.pilot().moves(draw), ver=v)
                a, b = t70_core.tree(f"{d}/x.tree"), t70_core.tree(W.tree(draw, v))
                ok &= all((a[0][c] == b[0][c]).all() for c in ("k", "e", "v")) and (a[1] == b[1]).all() and (a[2] == b[2]).all()
                dec = a[0]["k"] >= 2
                pairs = set(zip(a[0]["i"][dec].tolist(), b[0]["i"][dec].tolist()))
                ok &= len(pairs) == 980 and all(a[3][i] == b[3][j] for i, j in pairs)
    print(f"beside: the coordinator's prototype writes the same games but for the numbering of the places: {'yes' if ok else 'NO'}")
    return ok


def six():
    """The same four draws in one go, and killed three times and stopped once"""
    me = [sys.executable, str(C.ROOT / "experiments/t74_runs.py"), "run"]
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=C.IDLE)
    for f in ("whole", "broken"):
        shutil.rmtree(C.HOME / f, ignore_errors=True)                       # only this test writes there
    p = subprocess.run([*me, "whole:101-104"], **quiet)
    assert p.returncode == 0, p.stderr[-600:]
    seen, stopped = [], None
    for wait in (5, 7, 6):
        p = subprocess.Popen([*me, "broken:101-104"], **quiet)
        time.sleep(wait)
        assert p.poll() is None, "it was done before it could be killed"
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)       # this test's own process and the program it started
        p.wait()
        seen.append(len(list((C.HOME / "broken/runs").glob("*.csv"))))
    p = subprocess.Popen([*me, "broken:101-104"], **quiet)
    time.sleep(3)
    (C.HOME / "STOP").touch()
    try:
        p.communicate(timeout=120)
        stopped = p.returncode
    finally:
        (C.HOME / "STOP").unlink()
    seen.append(len(list((C.HOME / "broken/runs").glob("*.csv"))))
    p = subprocess.run([*me, "broken:101-104"], **quiet)
    assert p.returncode == 0, p.stderr[-600:]
    names = ("t74-games.csv", "t74-readings.csv", "t74-uc.csv")
    same = [(C.HOME / "whole" / n).read_bytes() == (C.HOME / "broken" / n).read_bytes() for n in names]
    rows = [len(C.rows_of(C.HOME / "broken" / n)) for n in names]
    print(f"6. killed with {seen[:3]} of 12 files done, stopped with {seen[3]} (exit {stopped}), begun again: the three tables are byte for byte those of an unbroken run: {same}, rows {rows}")
    return all(same) and rows == [20, 80, 20] and stopped == 3 and seen == sorted(seen) and 0 < seen[0] and seen[3] < 12


if __name__ == "__main__":
    T.begin("tests")
    with C.lock(60):
        ok = [one_and_two(), three_four_five(), prototype()]
    C.leave_if_quiet(300)
    ok.append(six())
    if all(ok):
        C.write(C.HOME / "TESTED", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    print("ALL TESTS PASS" if all(ok) else f"FAILED: {ok}")
    sys.exit(not all(ok))
