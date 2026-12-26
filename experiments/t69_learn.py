"""Topic 69: the parts that train (C:/Users/Sam/.venvs/t29-torch). Started by t69_runs.py from HOME/bin, beside topic 61's own t45_learn.py and t29_learn.py

    python t69_learn.py STEM GAME.json SEEDS PASSES NAME=SETTINGS STOP

One arm on one game -> STEM.f64 (kept policies as plain doubles), STEM.json (their index [who, seed, pass], who is `net` for the last weights and `avg` for the averaged ones, and how many inputs the network really had),
STEM.pt (the last and the averaged weights) and STEM.csv (level = NashConv over the range, of the averaged weights too; written last). STOP > 0 ends the run after that pass, with the rates of a run of PASSES, and
writes only the kept policies. It prints nothing but its processor time.

The trainer is topic 61's, unchanged: t45_learn.learn. Two things are done here that topic 61's caller didn't do:
  own     t45_learn.learn takes no notice of kind:own; only its `main` set the inputs. Here `prepared` sets them, one for each place. As the product of these inputs with the first layer's weights is the weights themselves, the network `Own`
          takes them directly (t69_tests.py product: the same bit for bit)
  exact play   isn't needed: the columns that compare with it are left out, and the trainer gets even play in its place. Training never saw it
"""

import ctypes
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import torch
import t45_learn as N                                                       # sets idle priority and one thread

L = N.L
for m in (N, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.dirname(os.path.abspath(__file__))), m.__file__
if "T51_CORE" in os.environ:
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << int(os.environ["T51_CORE"])))


class Own(L.Network):
    """One input for each place"""

    def __init__(self, game, seeds):
        super().__init__(game, seeds)
        assert torch.equal(self.x, torch.eye(game.NI)) and self.weights[0].shape == (len(seeds), game.NI, L.WIDTH)

    def forward(self):
        h = torch.nn.functional.gelu(self.weights[0] + self.biases[0])
        h = torch.nn.functional.gelu(torch.matmul(h, self.weights[1]) + self.biases[1])
        h = torch.matmul(h, self.weights[2]) + self.biases[2]
        return h[..., :-1], h[..., -1]


class Stop(Exception):
    pass


def prepared(path, o):
    game = L.Game(path)
    if o["kind"] == "own":
        game.inputs = torch.eye(game.NI)
    return game


def run(path, seeds, passes, variant, stop=0, direct=True, **more):
    """-> the game, its settings, rows, kept policies, those of the averaged weights, the end's weights. direct=False: `own` by the product"""
    label, o = N.options(variant)
    game, keep, kept_avg, end = prepared(path, o), {}, {}, {}
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    marks = {t: even for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0}
    network, eased = L.Network, N.eased

    def between(o, t):                                                      # the trainer calls it once at the beginning of every pass
        if stop and t > stop:
            raise Stop
        return eased(o, t)

    N.eased = between
    if o["kind"] == "own" and direct:
        L.Network = Own
    try:
        rows, _ = N.learn(game, seeds, passes, o, marks, torch.zeros(game.NI, dtype=torch.bool), keep, kept_avg, end=end, **more)
    except Stop:
        rows = None
    finally:
        L.Network, N.eased = network, eased
    return game, o, rows, keep, kept_avg, end


def train(stem, path, seeds, passes, variant, stop):
    seeds, passes, stop, begun = [int(s) for s in seeds.split(",")], int(passes), int(stop), time.process_time()
    game, o, rows, keep, kept_avg, end = run(path, seeds, passes, variant, stop)
    index, data = [], []
    for who, x in (("net", keep), ("avg", kept_avg)):
        for t, p in x.items():
            for r, s in enumerate(seeds):
                index.append([who, s, t])
                data.append(p[r])
    if data:
        x = torch.stack(data).contiguous()
        with open(stem + ".f64", "wb") as f:
            f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    inputs = None
    if end:
        torch.save(end, stem + ".pt")
        inputs = None if o["kind"] == "table" else end["weights"][0].shape[1]
        assert inputs == dict(own=game.NI, net=game.inputs.shape[1], table=None)[o["kind"]]
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=json.load(open(path))["game"], variant=variant, settings=o, passes=passes, stop=stop, infosets=game.NI, actions=game.A, inputs=inputs, index=index), f)
    with open(stem + ".tmp", "w") as f:
        f.write("seed,t,level,norm_bites,moved20,spread,average\n")
        for s, t, level, _, _, _, _, bites, moved, spread, _, *average in rows or ():
            f.write(f"{s},{t}," + ",".join("" if x is None else f"{x:.17g}" for x in (level, bites, moved, spread, *average)) + "\n")
    os.replace(stem + ".tmp", stem + ".csv")


if __name__ == "__main__":
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
