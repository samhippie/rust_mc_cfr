"""Topic 60, part C: the new numbers on topic 53's 60 games. Sampled runs of the recommended rule, and G

    python experiments/t60_runs.py price      G checked against stored values on four old games; then the smallest and the largest game of each family: seconds and a price for the rest. Prints no result
    python experiments/t60_runs.py main       the rest. Refuses if the price is over 0.2 core-hours
    python experiments/t60_runs.py again      two sampled runs once more, into another folder, compared bit for bit

SAMPLED. `dcfr:2:0.5:1` with `os:0.6+even:all/predict`, batch 1000/hold:10, 10^7 nodes, seeds 1 to 4 (README of the lab), by the program topic 35 confirmed the rule with. Error: the averaged policy's NashConv at the end.
G. Topic 11's code (t11_traits.measure, which topic 38 used, too): what a player gains by seeing everything hidden (a best answer that knows the exact node, less one that knows its place only), both against the average of
plain CFR after 100 passes, over the payoff range, summed over both players. The same call gives that average's own error over the range (`cfr`) and EVPI.

One process at a time on logical processor 22, idle, under the lock (t60_core.py). What is there isn't made again.
"""

import ctypes
import hashlib
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import t60_core as C

import numpy as np
import pandas as pd

RULE, EST, BATCH, NODES, SEEDS, MOST = "dcfr:2:0.5:1", "os:0.6+even:all/predict", "1000/hold:10", 10_000_000, (1, 2, 3, 4), 0.2 * 3600
OLD = {"signal:seed=5291": "t38-traits.csv", "leduc:bets=1-3+noise:0.03:9086": "t38-traits.csv", "duel:seed=1": "t11-traits.csv.gz", "duel:seed=183+noise:0.3:63": "t11-traits.csv.gz"}      # used games with a stored G


def games():
    d = pd.read_csv(C.RESULTS / "t53-games.csv")
    assert len(d) == 60 and not C.HELD & set(d.game)
    return d


def program(*args):
    """Runs the lab's program and returns its core-seconds"""
    p = subprocess.Popen([str(C.LAB), *map(str, args)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=C.IDLE)
    text = p.communicate()[1]
    if p.returncode:
        raise SystemExit(f"{args}: {text.decode(errors='replace')[-800:]}")
    t = [ctypes.c_ulonglong() for _ in range(4)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    assert k.GetProcessTimes(int(p._handle), *map(ctypes.byref, t))
    return (t[2].value + t[3].value) / 1e7


def sampled(number, game, seed, folder="runs"):
    """One run, one file; returns its core-seconds (0 if it was there)"""
    out = C.HOME / folder / f"{number:02d}-{seed}.csv"
    if out.exists():
        return 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    part.unlink(missing_ok=True)
    took = program("run", "--games", game, "--algos", RULE, "--est", EST, "--batch", BATCH, "--touches", NODES, "--first", NODES, "--seeds", seed, "--jobs", 1, "--out", part)
    part.replace(out)
    return took


_t11 = None


def traits(name):
    """Topic 11's measure of one game, with the tree's hash as topic 53 has it"""
    global _t11
    if _t11 is None:
        import t11_traits
        _t11 = t11_traits
        _t11.lower_priority = lambda: None                                  # it would raise this process above idle
        _t11.t08.LAB = str(C.LAB)
        (C.HOME / "tmp").mkdir(parents=True, exist_ok=True)
        tempfile.tempdir = str(C.HOME / "tmp")
        load = _t11.t08.export

        def export(name, tmp):
            raw = load(name, tmp)
            nodes, ch, pr, pl = raw
            export.tree = hashlib.sha256(np.array([x[:4] for x in nodes], np.int64).tobytes() + np.array([x[4] for x in nodes]).tobytes() + np.array(ch, np.int64).tobytes() + np.array(pr).tobytes()).hexdigest()[:16]
            return raw

        _t11.t08.export = export
    assert name not in C.HELD
    row = _t11.measure(name)
    return dict(game=name, tree=_t11.t08.export.tree, nodes=row["nodes"], range=row["range"], G_p1=row["G_p1"], G_p2=row["G_p2"], G=row["G"], cfr=row["nash_conv"], evpi=row["evpi"], seconds=row["seconds"])


def stored():
    f = C.HOME / "traits.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["game"])


def work(todo):
    """Games one after the other, in turns of under a minute; returns {game: (core-seconds sampled, core-seconds traits)}"""
    took, todo = {}, list(todo.itertuples())
    while todo:
        with C.turn():
            begun = time.time()
            while todo and time.time() - begun < 45:
                r = todo.pop(0)
                a = sum(sampled(r.number, r.game, s) for s in SEEDS)
                d, b = stored(), 0.0
                if r.game not in set(d.game):
                    t = C.cpu()
                    x = traits(r.game)
                    b = C.cpu() - t
                    assert x["tree"] == r.tree and x["nodes"] == r.nodes and abs(x["range"] / r.range - 1) < 1e-12, (r.game, x, r.tree)
                    pd.concat([d, pd.DataFrame([x])]).to_csv(C.HOME / "traits.csv", index=False)
                took[r.game] = (a, b)
                if a + b:
                    C.note(f"game {r.number}", a + b)
    return took


def check():
    """G and CFR's error against the stored ones"""
    worst = 0.0
    with C.turn():
        for g, file in OLD.items():
            s, x = pd.read_csv(C.RESULTS / file).set_index("game").loc[g], traits(g)
            off = max(abs(x[k] - s[c]) for k, c in (("G_p1", "G_p1"), ("G_p2", "G_p2"), ("G", "G"), ("cfr", "nash_conv"), ("evpi", "evpi")))
            worst = max(worst, off)
            print(f"  {g}: G {x['G']:.10f}, stored in {file} {s.G:.10f}; CFR's error {x['cfr']:.10f}, stored {s.nash_conv:.10f}; largest difference of five numbers {off:.1e}")
    if worst > 1e-12:
        raise SystemExit("G isn't the stored one")


def price():
    C.HOME.mkdir(parents=True, exist_ok=True)
    check()
    d = games()
    ends = pd.concat([x.loc[[x.nodes.idxmin(), x.nodes.idxmax()]] for _, x in d.groupby("family")])
    took = work(ends)
    rest = 0.0
    for r in ends.itertuples():
        print(f"  {r.family} {r.nodes:.0f} nodes: four sampled runs {took[r.game][0]:.2f}, G {took[r.game][1]:.2f} core-seconds")
    for f, x in d.groupby("family"):
        e = ends[ends.family == f]
        rest += (len(x) - 2) * max(sum(took[g]) for g in e.game)
    print(f"the other 54 at each family's dearer price: {rest:.0f} core-seconds; in all {(C.spent() + rest) / 3600:.4f} core-hours with the {C.spent():.0f} s that are counted")
    (C.HOME / "price.txt").write_text(f"{C.spent() + rest}\n")


def main():
    p = float((C.HOME / "price.txt").read_text())
    if p > MOST:
        raise SystemExit(f"{p / 3600:.2f} core-hours is over the line: stop and tell")
    d = games()
    work(d)
    x = stored()
    n = len(list((C.HOME / "runs").glob("*.csv")))
    print(f"{n} of 240 sampled runs, G of {x.game.isin(d.game).sum()} of 60 games, {C.spent():.0f} core-seconds in all")


def again():
    d = games().set_index("number")
    for number, seed in ((8, 3), (37, 2)):                                  # the largest signal game, and a duel
        with C.turn():
            C.note("again", sampled(number, d.game[number], seed, "again"))
        a, b = (pd.read_csv(C.HOME / f / f"{number:02d}-{seed}.csv", dtype=str, comment="#").drop(columns="seconds") for f in ("runs", "again"))
        print(f"{d.game[number]} seed {seed}: {len(a)} line(s), {'the same bit for bit' if a.equals(b) else 'NOT the same'} but for the time ({', '.join(a.columns)})")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("price", "main", "again"):
        sys.exit(__doc__)
    C.settle()
    t = C.cpu()
    dict(price=price, main=main, again=again)[what]()
    print(f"{time.strftime('%H:%M:%S')}, this process {C.cpu():.1f} core-seconds")
