"""Topic T53: does my sampler give the lab's numbers? Three games with a signal of 16 values, both calls. Same seeds, looks by nodes as the lab's runner takes them.
apart: the tree as it is. merged: the same tree with the signal's places made one. joined+own: my arm for that on the full tree, which must play the same.

    python experiments/th53_match.py
"""
import io
import subprocess

import numpy as np
import pandas as pd

import th53_games as D
import th_games as G

EXE = str(D.HOME / "bin/sampler.exe")
CALLS = dict(plain=("cfr", "es", "1"), today=("dcfr:2:0.5:1", "es+even:opp/predict", "1000/hold:10"))
NODES, SEEDS = 1_000_000, 8


def merged(g, joint):
    nodes = g.nodes.copy()
    at = nodes["kind"] >= 2
    nodes["info"][at] = joint[nodes["info"][at]]
    owner = np.zeros(joint.max() + 1, "u1")
    owner[joint] = g.owner
    return G.Game(nodes, g.child, g.prob, owner, None, g.name + " merged")


def mine(path, call, arm):
    out = subprocess.run([EXE, str(path), f"{path}.map", call, arm, f"n:{NODES // 10},{NODES}", "1", str(SEEDS)], capture_output=True, text=True, check=True).stdout
    return np.array([x.split()[1:] for x in out.splitlines()], float)


if __name__ == "__main__":
    bases = [D.table(1_039_000, 3, 2), G.Game.lab("leduc:rounds=1:ranks=3:cap=1:suits=2"), G.Game.lab("signal:seed=1039001")]
    for j, base in enumerate(bases):
        g, twins = D.signalled(base, j % 2, 16, D.shifts(base, j % 2, 16, 0.1, 1_039_000 + j), f"match-{j}")
        path = D.save(g, twins, D.HOME / f"trees/match-{j}.tree")
        joint = merged(g, twins[0])
        alone = D.save(joint, (np.arange(len(joint.owner)), np.arange(len(g.nodes))), D.HOME / "trees/match-merged.tree")
        for call, (rule, est, batch) in CALLS.items():
            for text_of, tree in (("apart", path), ("merged", alone)):
                text = G.lab("run", "--games", f"file:{tree}", "--algos", rule, "--est", est, "--batch", batch, "--touches", NODES, "--first", NODES // 10, "--points", 1, "--seeds", f"1-{SEEDS}", "--jobs", 1)
                lab = pd.read_csv(io.StringIO(text), comment="#").sort_values(["seed", "touches"])
                me = mine(tree, call, "apart")
                err = me[:, 3] + me[:, 4]
                print(f"{base.name} ({len(g.nodes)} nodes), {call}, {text_of}: nodes the same in {(me[:, 2] == lab.touches.to_numpy()).sum()} of {len(me)} looks, NashConv {err.mean():.6f}, lab {lab.nash_conv.mean():.6f}, "
                      f"largest difference {abs(err / lab.nash_conv.to_numpy() - 1).max():.0e} of it", flush=True)
            both = mine(path, call, "joined+own")                                                 # judged in the full game, so only the other player's best answer can be the same as in the merged one
            print(f"    joined+own on the full tree against the merged tree: the other's best answer differs by {abs(both[:, 4 - j % 2] - me[:, 4 - j % 2]).max():.0e} at most, NashConv {(both[:, 3] + both[:, 4]).mean():.4f} against {err.mean():.4f}")
