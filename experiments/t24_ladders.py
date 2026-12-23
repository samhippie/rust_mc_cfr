"""Topic 24, P5: on topic 05's ladders, does the difficulty end where one player's local value of information is zero?

    python experiments/t24_ladders.py      -> results/t24-ladders.csv.gz

The equilibrium at each level is PDCFR+'s last iterate after 5,000 iterations (experiments/t24_quad.cpp, double precision)
instead of topic 05's linear programs. Per player: the largest local value of information (as a share of the range) over the
infosets with positive reach, and over all those the opponent and chance reach. evpi_rw should match topic 05's stored column.
"""
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t01_profiles as t01  # noqa: E402
import t24_runs as T  # noqa: E402

sys.path.insert(0, str(T.ROOT / "analysis"))
import equilibria  # noqa: E402


def level(job):
    k, game = job
    path, dump = T.TREES / f"ladder_{k}.tree", T.HOME / f"ladder_{k}.bin"
    T.call([T.LAB, "export", game, path])
    run = pd.read_csv(io.StringIO(T.call([T.QUAD, "run", "d", path, 5000, 5000, dump])))
    slots_at, n = T.slots(path)
    tree = t01.Tree(equilibria.load(path))
    _, _, _, who, key = T.load(path)
    row = {"game": game, "nodes": tree.n}
    for j, which in enumerate(("avg", "last")):
        x = np.fromfile(dump)[j * n:][:n]
        sigma = {i: x[a:a + c] for i, (a, c) in enumerate(slots_at[int(w), int(q)] for w, q in zip(who, key))}
        _, per = t01.traits(tree, sigma)
        w = ev = 0.0
        top, off, count = [0.0, 0.0], [0.0, 0.0], [0, 0]
        for inf, (r, _, _, evpi, probs) in per.items():
            p = int(tree.player[inf])
            if len(probs) < 2:
                continue
            off[p] = max(off[p], evpi)
            if r <= t01.ON_PATH:
                continue
            w, ev, count[p] = w + r, ev + r * evpi, count[p] + 1
            top[p] = max(top[p], evpi)
        row |= {f"nash_{which}": run.nash.iloc[j] / tree.range, f"evpi_rw_{which}": ev / w if w else 0.0, f"p1_{which}": top[0], f"p2_{which}": top[1],
                f"p1_off_{which}": off[0], f"p2_off_{which}": off[1]}
    path.unlink()
    dump.unlink()
    return row


if __name__ == "__main__":
    lv = pd.read_csv(T.ROOT / "results" / "t05-levels.csv.gz")
    with ProcessPoolExecutor(T.JOBS) as pool:
        rows = list(pool.map(level, enumerate(lv.game)))
    out = lv[["family", "instance", "primary", "level", "game", "evpi_rw", "pdcfr_best", "cfr_last", "degenerate"]].merge(pd.DataFrame(rows), on="game")
    T.save(out, "ladders")
    pd.set_option("display.width", 220)
    print(out.drop(columns=["family", "game"]).to_string(float_format=lambda v: f"{v:.3g}"))
