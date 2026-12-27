"""Topic 81: everything that needs PyTorch            (C:/Users/Sam/.venvs/t29-torch, which has no numpy; t81_run.py packs what goes in and reads what comes out)

    python t81_value.py teach JOB       a value that is told both hands, taught by a network's games (or by exact worths, in two ways) -> the job's `out`
    python t81_value.py own JOB         what stored networks say themselves: the value of each place and the play, by the averaged weights -> the job's `out`
    python t81_value.py drawn JOB       for t81_tests.py: the weight of each state's lessons in 100 passes' games, and the weighted sum of the results; twice, with other seeds
    python t81_value.py train           the fresh Goofspiels' networks (the only command that takes the lock itself; the others run under t81_run.py's) -> HOME/parts/GAME-P and GAME-S2
    python t81_value.py train-test      the same on the used Goofspiel 11055: up to pass 100, has to go as topic 72 and follow-up F8 stored it

THE TAUGHT VALUE. Two hidden layers of 64, GELU, one output: the result as seat 1 or 2 sees it, whoever moves next (both at once: seat 1), in payoffs of range 2. Inputs: t81_core.Game.pictures. Squared error, half of it as the loss.
  by games     each pass 4,000 games of N against itself, 5% of the moves even. Every state in which both have moved learns the game's result, but only if no even move came after it: so that its aim is what it is worth when N plays on.
               (States before an even move are left out, those after it stay, which is what the even moves are for.) A lesson counts 1/0.95 for every move after it, or else short games would count too much.
  by exact     the same network taught the exact worth of every state, each state alike: every round takes all states once
  by met       exact worths, too, but each state weighs as much as N's games (5% even) meet it: the games without their luck. Every step takes all states with these weights, as if its games were endless; so it has neither the luck of
               the results nor that of which states come up. As many steps as by games
200 passes of two rounds of 16 minibatches, Adam, the rate falls in a straight line to a tenth, gradient limit 1, weights averaged with 0.99 a pass from pass 40 on: the lab's trainer in small (there 1,000 passes, average from 200).
The averaged weights count. Runs of one call are trained side by side and share nothing but the inputs; each has a seed for its start and one for its games.
"""

import ctypes
import json
import os
import sys
import time

sys.dont_write_bytecode = True
os.environ |= dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch

torch.set_num_threads(1)
import t81_core as K
from t81_core import C

WIDTH, GAMES, PASSES, ROUNDS, BATCHES, AVERAGE, FROM, LIMIT = 64, 4000, 200, 2, 16, 0.99, 40, 1.0


def unpack(path):
    header, where, body = K.opened(path)
    out = {}
    for k, (kind, shape, at) in where.items():
        n = 1
        for x in shape:
            n *= x
        out[k] = torch.frombuffer(bytearray(body[at:at + 8 * n]), dtype=torch.int64 if kind == "i" else torch.float64).view(*shape) if n else torch.zeros(*shape)
    return header, out


def write(path, header, x):
    """Plain doubles beside a JSON file with their shape, as t81_core.keep"""
    x = x.double().contiguous()
    with open(f"{path}.f64.tmp", "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    os.replace(f"{path}.f64.tmp", f"{path}.f64")
    C.write(f"{path}.json", json.dumps(dict(header, shape=list(x.shape[1:]))))


# ---------------------------------------------------------------- the taught value


def start(inputs, seeds):
    """Weights as torch.nn.Linear starts them, the run as the first dimension: three matrices, three offsets"""
    layers = []
    for s in seeds:
        torch.manual_seed(s)
        layers.append([torch.nn.Linear(a, b) for a, b in ((inputs, WIDTH), (WIDTH, WIDTH), (WIDTH, 1))])
    with torch.no_grad():
        return [torch.stack([x[k].weight.T for x in layers]).clone().requires_grad_() for k in range(3)] + [torch.stack([x[k].bias[None] for x in layers]).clone().requires_grad_() for k in range(3)]


def says(w, x):
    """x: runs x states x inputs, or states x inputs for all runs"""
    for k in range(3):
        x = torch.matmul(x, w[k]) + w[3 + k]
        if k < 2:
            x = torch.nn.functional.gelu(x)
    return x[..., 0]


def played(state, flag, up, value, ends, draw):
    """One pass's games -> (number of the game, its state, its result, its weight) for every state that learns"""
    leaves = torch.searchsorted(ends, torch.rand(GAMES, dtype=torch.float64, generator=draw) * ends[-1], right=True).clamp_max(len(ends) - 1)
    own = (torch.rand(GAMES, flag.shape[1], dtype=torch.float64, generator=draw) >= flag[leaves]).long()
    clean = torch.cat([own.flip(1).cumprod(1).flip(1), torch.ones(GAMES, 1, dtype=torch.int64)], 1)      # no even move from step t on
    z = state[leaves]
    game, t = ((z >= 0) & (clean > 0)).nonzero(as_tuple=True)
    return game, z[game, t], value[leaves][game], up[leaves][game, t]


def dealt(which, state, aim, weight, states):
    """Per minibatch its states, the weight of each one's lessons and their mean aim"""
    key, back = torch.unique(which * states + state, return_inverse=True)
    n = torch.bincount(back, weights=weight, minlength=len(key))
    m = torch.bincount(back, weights=weight * aim, minlength=len(key)) / n
    sizes = torch.bincount(key // states, minlength=BATCHES).tolist()
    return list(zip((key % states).split(sizes), n.float().split(sizes), m.float().split(sizes)))


def teach(job):
    h, a = unpack(job)
    runs, passes, begun = h["runs"], h.get("passes", PASSES), time.process_time()
    x, sign, state, value = a["inputs"].float(), a["sign"].double(), a["state"], a["value"]
    S, R = len(x), len(runs)
    w = start(x.shape[1], [r["start"] for r in runs])
    draws = [torch.Generator().manual_seed(r["games"]) for r in runs]
    rate = torch.tensor([r["rate"] for r in runs]).view(-1, 1, 1)
    first, second, steps, mean = [torch.zeros_like(p) for p in w], [torch.zeros_like(p) for p in w], 0, None
    part, pad = torch.arange(GAMES) * BATCHES // GAMES, torch.nn.utils.rnn.pad_sequence
    for t in range(1, passes + 1):
        now = rate * (1 - 0.9 * (t - 1) / max(1, passes - 1))
        games = [played(state, a["flag"][r], a["up"], value, a["ends"][r], draws[r]) if runs[r]["by"] == "games" else None for r in range(R)]
        for _ in range(ROUNDS):
            parts = []
            for r in range(R):
                if games[r]:
                    g, z, v, u = games[r]
                    place = torch.empty(GAMES, dtype=torch.int64)
                    place[torch.randperm(GAMES, generator=draws[r])] = part
                    parts.append(dealt(place[g], z, v * sign[z], u, S))
                elif runs[r]["by"] == "met":
                    parts.append([(torch.arange(S), a["often"][r].float(), (a["exact"][r] * sign).float())] * BATCHES)
                else:
                    place = torch.empty(S, dtype=torch.int64)
                    place[torch.randperm(S, generator=draws[r])] = torch.arange(S) * BATCHES // S
                    parts.append(dealt(place, torch.arange(S), a["exact"][r] * sign, torch.ones(S, dtype=torch.float64), S))
            for b in range(BATCHES):
                z, n, m = (pad([p[b][k] for p in parts], batch_first=True) for k in range(3))      # a padded state counts 0 times
                loss = (0.5 * n * (says(w, x[z]) - m) ** 2).sum(1) / n.sum(1)
                grads = torch.autograd.grad(loss.sum(), w)
                shrink = (LIMIT / (sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt() + 1e-6)).clamp_max(1.0).view(-1, 1, 1)
                steps += 1
                with torch.no_grad():
                    for p, g, u, v in zip(w, grads, first, second):
                        g = g * shrink
                        u.mul_(0.9).add_(g, alpha=0.1)
                        v.mul_(0.999).addcmul_(g, g, value=0.001)
                        p.sub_(now * (u / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8))
        with torch.no_grad():
            if t >= FROM * passes / PASSES:
                if mean is None:
                    mean = [p.detach().clone() for p in w]
                else:
                    for m, p in zip(mean, w):
                        m.mul_(AVERAGE).add_(p, alpha=1 - AVERAGE)
    with torch.no_grad():
        out = torch.cat([says(mean, x) * sign, says(w, x) * sign])          # as seat 1 sees it
    write(h["out"], dict(h["about"], index=[r["name"] for r in runs] + [r["name"] + " last weights" for r in runs], runs=runs, passes=passes, seconds=time.process_time() - begun), out)
    torch.save(dict(runs=runs, avg=mean, weights=[p.detach() for p in w]), h["out"] + ".pt")


def drawn(job):
    h, a = unpack(job)
    out = []
    for seed in (1, 2):
        n, total, draw = torch.zeros(len(a["inputs"]), dtype=torch.float64), torch.zeros(len(a["inputs"]), dtype=torch.float64), torch.Generator().manual_seed(seed)
        for _ in range(100):
            _, z, v, u = played(a["state"], a["flag"][0], a["up"], a["value"], a["ends"][0], draw)
            n += torch.bincount(z, weights=u, minlength=len(n))
            total += torch.bincount(z, weights=u * v, minlength=len(n))
        out += [n, total]
    write(h["out"], dict(index=["weight 1", "sum 1", "weight 2", "sum 2"]), torch.stack(out))


# ---------------------------------------------------------------- what stored networks say


def own(job):
    h, a = unpack(job)
    x, ok = a["inputs"].float(), a["ok"].bool()
    names, value, play = [], [], []
    for p in h["parts"]:
        w = torch.load(p["pt"])["avg"]
        for k in range(3):
            assert w[k].shape[0] == len(p["seeds"]) and w[3 + k].shape[1] == 1
        with torch.no_grad():
            y = x
            for k in range(3):
                y = torch.matmul(y, w[k]) + w[3 + k]
                if k < 2:
                    y = torch.nn.functional.gelu(y)
        for r, s in enumerate(p["seeds"]):
            names.append(f"{p['name']}-{s}")
            value.append(y[r, :, -1])
            play.append(torch.softmax(torch.where(ok, y[r, :, :-1], -1e9).double(), 1))
    write(h["out"], dict(h["about"], index=names), torch.stack(value))
    write(h["out"] + "-play", dict(h["about"], index=names), torch.stack(play))


# ---------------------------------------------------------------- the fresh Goofspiels' networks


def train_test():
    """`train` itself on a used game, laid out for 1,000 passes and ended after 100: the settings and both seeds' play at pass 100 have to be the stored ones, byte by byte"""
    game, part, good = "goofspiel:4:info=winners+noise:0.2:11055", K.part, True
    K.fresh, K.part = lambda family: [game], lambda g, arm: K.TESTS / "parts" / f"{C.file_of(g)}-{arm}-100"
    train("train-test", 100)
    for arm, old in (("P", "used:P"), ("S2", "used:S")):
        got = []
        for f in (K.part(game, arm), part(game, old)):
            h = json.loads(open(f"{f}.json").read())
            size = 8 * h["infosets"] * h["actions"]
            body = open(f"{f}.f64", "rb").read()
            assert len(body) == size * len(h["index"])
            got.append(({k: h[k] for k in ("game", "settings", "passes", "infosets", "actions")}, [body[size * i:size * (i + 1)] for i in (h["index"].index(["net", s, 100]) for s in (1, 2))]))
        same = got[0] == got[1] and got[0][1][0] != got[0][1][1]
        good &= same
        print(f"{'ok  ' if same else 'FAIL'} {arm} as {part(game, old).parent.parent.name} stored it: settings and both seeds' play at pass 100")
    sys.exit(not good)


def train(what="train", stop=0):
    """As topic 72 (pull 0.045) and follow-up F8 (0.25), by the same pinned trainer"""
    K.begin(what)
    import t71_learn as L
    C.use("t81")
    same = "share:0.05,games:49880,avg:0.99,avg_from:200"
    arms = {"P": f"alpha:0.045,{same}", "S2": f"alpha:0.25,{same}"}
    assert L.BOT == arms["P"] and L.SEEDS == "1,2" and L.PASSES == 1000
    for game in K.fresh("goofspiel"):
        for arm, setting in arms.items():
            out = K.part(game, arm)
            if out.with_name(out.name + ".csv").exists():                   # written last
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            L.TURN.piece(60)
            L.STAMPS.clear()
            begun = time.process_time()
            L.T.train(str(out), str(K.file(game)), L.SEEDS, L.PASSES, f"net={setting}", stop)
            C.note(f"parts/{out.name}")
            print(f"  {time.strftime('%H:%M:%S')} {out.name}: {time.process_time() - begun:.0f} core-seconds", flush=True)
    L.TURN.end()


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    if what not in ("teach", "own", "drawn", "train", "train-test") or len(rest) != (not what.startswith("train")):
        sys.exit(__doc__)
    if what == "train" and not (K.HOME / "GO").exists():
        sys.exit("the coordinator hasn't said go")
    {"teach": teach, "own": own, "drawn": drawn, "train": train, "train-test": train_test}[what](*rest)
