"""Topic T2 of the theory branch: the runs. Plan: topics/theory/batch-01/T2.md in the docs repository. What to run stands in results/th02-told-HALF.csv.gz
(th02_tell.py). Read by th02_read.py.

    python experiments/th02_run.py look|test list             what is done, and what is left
    python experiments/th02_run.py look|test 0 2 [PARTS]      every second job (1 2: the others), for the two slots of th_slot.py. What is done is skipped.
                                                              PARTS: only these, for example BC
    python experiments/th02_run.py look|test collect          results/th02-found-HALF.csv.gz: a row for each run and look at it

`test` ends at once as long as the coordinator hasn't written OPEN.md. A job is one tree in one part, a few seconds. Its rows go to HOME/runs-HALF-*.jsonl.
COLUMNS: part, id, way, call as foretold. seed. nodes: visited by then. T: traversals a player. error: NashConv of the average strategy, in payoffs. seconds
"""
import io
import sys
import time
from pathlib import Path

import pandas as pd

import th02_games as W
import th02_tell as F
import th_games as G
import th_pool as P

COLUMNS = ["part", "id", "way", "call", "seed", "nodes", "T", "error", "seconds"]
FIRST = dict(look=938_011, test=938_501)                         # first seed of the sampled runs. Part B begins 20 further on, C 30, D 40
SEEDS = dict(look=dict(A=8, C=2, D=2), test=dict(A=8, B=4, C=4, D=4))                    # A: twice as many for the tree as it is, half as many for the other two calls
LOOKS = dict(A=1, B=1, C=2, D=2)                                 # how many powers of ten before the end the error is taken, too


def seeds(half, part, way, call, large):
    n = SEEDS[half][part]
    if part == "A":
        n = n * (2 if way == "as it is" else 1) // (1 if call == "plain" else 2)
    first = FIRST[half] + dict(A=0, B=20, C=30, D=40)[part]
    return f"{first}-{first + (n // 2 if large and part == 'D' else n) - 1}"


def do(part, i, rows, half, path):
    """All runs of one tree in one part"""
    game, s = P.load(i)
    trees, out = W.ways(game, s.sigma, F.lot(i)) if part == "A" else {}, []
    for way, same in rows.groupby("way", sort=False):
        new = trees[way][0] if part == "A" else game if way == "as it is" else F.bets(game, s.sigma, i, float(way.split()[1]))
        new.save(path)
        for r in same.itertuples():
            rule, est, batch = F.CALLS[r.call]
            text = G.lab("run", "--games", f"file:{path}", "--algos", rule, "--est", est, "--batch", batch, "--touches", r.nodes, "--first", int(r.nodes / 10 ** LOOKS[part]),
                         "--points", 1, "--seeds", seeds(half, part, way, r.call, len(game.nodes) > P.SMALL[1]), "--jobs", 1)
            for x in pd.read_csv(io.StringIO(text), comment="#").itertuples():
                out.append([part, i, way, r.call, x.seed, x.touches, x.steps / 2, x.nash_conv, x.seconds])
    return out


def main(half, what, pieces=None, parts="ABCD"):
    table = {f"{part} {i}": d for (part, i), d in pd.read_csv(F.OUT / f"th02-told-{half}.csv.gz").groupby(["part", "id"], sort=False)}
    P.check_open([key.split()[1] for key in table])              # ends the program if a tree is closed
    done = {k: v for f in sorted(Path(F.HOME).glob(f"runs-{half}-*.jsonl")) for k, v in P.Lines(f).items()}
    if what == "list":
        for part in parts:
            keys = [k for k in table if k[0] == part]
            took = [sum({(r[2], r[3], r[4]): r[8] for r in done[k]}.values()) for k in keys if k in done]
            print(f"{part}: {len(took)} of {len(keys)} jobs done, {sum(took):.0f} s of sampling, {sum(len(table[k]) for k in keys)} rows")
    elif what == "collect":
        P.write(F.OUT / f"th02-found-{half}.csv.gz", pd.DataFrame([r for k in table for r in done.get(k, [])], columns=COLUMNS))
    else:
        mine, path = P.Lines(f"{F.HOME}/runs-{half}-{what}of{pieces}.jsonl"), f"{F.HOME}/now-{half}-{what}.tree"
        for k in [k for k in table if k[0] in parts][int(what)::int(pieces)]:
            if k not in done:
                begun = time.time()
                mine.add(k, do(*k.split(), table[k], half, path))
                print(f"{k}: {time.time() - begun:.1f} s", flush=True)
        Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
