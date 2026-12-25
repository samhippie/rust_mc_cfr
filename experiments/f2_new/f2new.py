"""F2: the training of the small network, written a second time from f2-description.md
and questions.md, without having seen the first program. NumPy, own gradients.

    f2new.py replay FOLDER [--single]
    f2new.py train --out FOLDER [--games all] [--arms a,b,d] [--seeds 1,2] [--double]

Words: a place is an information set, a slot is place * A + action, an end is an end of
the game, a decision is one place on the way to one end (so the list of decisions below
is fixed for a game file and every played game is only a count for its end).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ctypes
import glob
import json
import math
import sys
import time

import numpy as np
from scipy.special import ndtr

GAMES = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t55/games"
HIDDEN = 64
ROUNDS = 2
PARTS = 16            # minibatches a round
LAMBDA = 0.95
CLIP = 0.2
VALUE_WEIGHT = 0.5
MAX_NORM = 1.0
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
SPREAD_GUARD = 1e-8
NORM_GUARD = 1e-6
ARMS = {  # alpha, share of uniform play in the copy, odd opponents
    "a": (0.045, 0.05, False),
    "b": (0.1, 0.05, False),
    "c": (0.1, 0.0, False),
    "d": (0.045, 0.05, True),
}
KEPT = sorted(set(range(100, 1001, 100)) | {460, 480, 960, 980})


# ---------------------------------------------------------------- the game

class Game:
    def __init__(self, path):
        g = json.load(open(path))
        self.name = g["game"]
        self.A = A = g["actions"]
        self.player = np.array(g["player"])
        self.places = P = len(self.player)
        self.legal = np.zeros((P, A), bool)
        for i, kinds in enumerate(g["legal"]):
            self.legal[i, kinds] = True
        self.uniform = self.legal / self.legal.sum(1, keepdims=True)
        self.inputs = np.array(g["inputs"], float)
        self.chance = np.array(g["chance"], float)
        self.value = np.array(g["value"], float)
        self.own = g["own"]
        self.ends = E = len(self.chance)

        # The decisions, in groups by their distance from the player's last decision,
        # so that the advantages can be worked out from the back, one group at a time.
        longest = max(len(w) for o in self.own for w in o)
        where = {}
        end, player, slot, following, bounds = [], [], [], [], [0]
        for back in range(longest):
            for e, ways in enumerate(self.own):
                for p, way in enumerate(ways):
                    if len(way) > back:
                        where[e, p, back] = len(end)
                        end.append(e)
                        player.append(p)
                        slot.append(way[len(way) - 1 - back])
                        following.append(where[e, p, back - 1] if back else -1)
            bounds.append(len(end))
        self.d_end = np.array(end)
        self.d_player = np.array(player)
        self.d_slot = np.array(slot)
        self.d_place = self.d_slot // A
        self.d_next = np.array(following)
        self.bounds = bounds
        self.d_payoff = np.where(self.d_player == 0, 1.0, -1.0) * self.value[self.d_end]
        # Where a decision reads its game's count: player * ends + end.
        self.d_count = self.d_player * E + self.d_end

        # Each player's slots on the way to an end, filled up with a slot of chance 1.
        self.ways = np.full((2, E, longest), P * A)
        for e, ways in enumerate(self.own):
            for p, way in enumerate(ways):
                self.ways[p, e, :len(way)] = way


# ---------------------------------------------------------------- the network

def shapes(inputs, A):
    return [("W1", (inputs, HIDDEN)), ("b1", (HIDDEN,)),
            ("W2", (HIDDEN, HIDDEN)), ("b2", (HIDDEN,)),
            ("W3", (HIDDEN, A + 1)), ("b3", (A + 1,))]


def views(flat, layout):
    out, at = {}, 0
    for name, shape in layout:
        n = math.prod(shape)
        out[name] = flat[at:at + n].reshape(shape)
        at += n
    assert at == flat.size
    return out


# The normal distribution function in single precision: its lower tail is
# exp(-a*a/2) * Q(1 / (1 + 0.3 a)) for a = |x|, with a polynomial Q fitted here.
def _fit_tail(degree=9, top=14.0):
    from scipy.special import erfcx
    lo = 1 / (1 + 0.3 * top)
    t = lo + (1 - lo) * (0.5 + 0.5 * np.cos(np.pi * (np.arange(400) + 0.5) / 400))
    a = (1 / t - 1) / 0.3
    c = np.polynomial.Chebyshev.fit(t, 0.5 * erfcx(a / math.sqrt(2)), degree)
    return c.convert(kind=np.polynomial.Polynomial).coef


_TAIL = _fit_tail()
_ROOT = 1 / math.sqrt(2 * math.pi)


def gelu(x):
    """GELU (the exact one, x * Phi(x)) and its slope."""
    density = np.exp(-0.5 * x * x)
    if x.dtype == np.float64:
        below = ndtr(x)
    else:
        t = np.abs(x)
        t *= 0.3
        t += 1
        np.divide(1, t, out=t)
        q = np.full_like(x, _TAIL[-1])
        for c in _TAIL[-2::-1]:
            q *= t
            q += float(c)
        q *= density
        below = np.where(x < 0, q, 1 - q)
    density *= _ROOT
    density *= x
    density += below
    return x * below, density


def forward(w, X):
    h1, s1 = gelu(X @ w["W1"] + w["b1"])
    h2, s2 = gelu(h1 @ w["W2"] + w["b2"])
    return h2 @ w["W3"] + w["b3"], (h1, s1, h2, s2)


def backward(w, g, X, kept, d3):
    """Fills g from d3, the slope of the loss in every output of every place."""
    h1, s1, h2, s2 = kept
    np.matmul(h2.T, d3, out=g["W3"])
    np.sum(d3, axis=0, out=g["b3"])
    d2 = (d3 @ w["W3"].T) * s2
    np.matmul(h1.T, d2, out=g["W2"])
    np.sum(d2, axis=0, out=g["b2"])
    d1 = (d2 @ w["W2"].T) * s1
    np.matmul(X.T, d1, out=g["W1"])
    np.sum(d1, axis=0, out=g["b1"])


def policy(out, legal):
    """Policy, its logarithm (0 at illegal actions) and the value from the outputs."""
    A = legal.shape[1]
    z = np.where(legal, out[:, :A], -np.inf)
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    total = e.sum(1, keepdims=True)
    z -= np.log(total)
    z[~legal] = 0
    return e / total, z, out[:, A]


# ---------------------------------------------------------------- playing

def end_chances(game, pi, odd):
    """Exact chance of every end; odd: 0 nobody, 1 player 1, 2 player 2."""
    chance = game.chance.copy()
    for p in (0, 1):
        play = 0.5 * pi + 0.5 * game.uniform if odd == p + 1 else pi
        chance *= np.append(play.ravel(), 1.0)[game.ways[p]].prod(1)
    return chance


def kinds_of_games(games, odd_opponents):
    if not odd_opponents:
        return [(0, games)]
    if games % 8:
        raise SystemExit("odd games: the number of games must be a multiple of 8")
    return [(0, games - 2 * (games // 8)), (1, games // 8), (2, games // 8)]


def draw(game, pi, kinds, rng):
    """The end and the odd player of each game, kind after kind."""
    pi = np.asarray(pi, float)
    ends = []
    for odd, n in kinds:
        c = np.cumsum(end_chances(game, pi, odd))
        i = np.searchsorted(c, rng.random(n) * c[-1], side="right")
        ends.append(np.minimum(i, game.ends - 1))
    return np.concatenate(ends), np.repeat([k for k, _ in kinds], [n for _, n in kinds])


def split(kinds, rng):
    """The minibatch of each game: every kind falls into parts that differ by at most one
    game, and so do the whole minibatches."""
    at, out = 0, []
    for _, n in kinds:
        out.append(rng.permutation(np.arange(at, at + n) % PARTS))
        at += n
    return np.concatenate(out)


# ---------------------------------------------------------------- what is learned from

def advantages(game, V):
    """For every decision, from the values V of the places."""
    adv = np.empty(len(game.d_end), V.dtype)
    here = V[game.d_place]
    for back in range(len(game.bounds) - 1):
        s = slice(game.bounds[back], game.bounds[back + 1])
        if back == 0:
            adv[s] = game.d_payoff[s].astype(V.dtype) - here[s]
        else:
            nxt = game.d_next[s]
            adv[s] = here[nxt] - here[s] + LAMBDA * adv[nxt]
    return adv


def counts(game, ends, odd, part):
    """How often each decision is learned from, for every minibatch. The odd player's
    decisions aren't."""
    cell = part.astype(np.int64) * game.ends + ends
    size = PARTS * game.ends
    everyone = np.bincount(cell, minlength=size)
    c = []
    for p in (0, 1):
        left_out = odd == p + 1
        c.append(everyone - np.bincount(cell[left_out], minlength=size) if left_out.any() else everyone)
    c = np.stack(c).reshape(2, PARTS, game.ends).transpose(1, 0, 2).reshape(PARTS, 2 * game.ends)
    return c[:, game.d_count].astype(float)


def spread_of(adv, weight):
    adv = adv.astype(float)
    n = weight.sum()
    mean = (weight @ adv) / n
    return math.sqrt(weight @ (adv - mean) ** 2 / n)


class Sums:
    """One minibatch, summed up by place and action. The inputs depend only on the place,
    and with the clip a term depends on the advantage only through its size and sign."""
    def __init__(self, game, adv, up, weight, squares):
        T = adv.dtype
        P, A = game.places, game.A
        wa = weight * adv
        self.up = np.bincount(game.d_slot, wa * up, P * A).reshape(P, A)
        self.down = np.bincount(game.d_slot, wa * ~up, P * A).reshape(P, A)
        self.adv = (self.up.sum(1) + self.down.sum(1)).astype(T)
        self.up, self.down = self.up.astype(T), self.down.astype(T)
        self.n = np.bincount(game.d_place, weight, P).astype(T)
        self.total = float(weight.sum())
        self.squares = float(wa @ adv) if squares else math.nan


# ---------------------------------------------------------------- the loss

def loss_and_slopes(out, legal, b, spread, logp0, v0, logmix, alpha):
    """The three terms as they enter the loss, and the slope of the loss in the outputs.
    b: the Sums of the minibatch; logp0, v0: policy and values at the start of the pass;
    logmix: logarithm of the mixed copy (0 at illegal actions)."""
    A = legal.shape[1]
    pi, logp, v = policy(out, legal)
    ratio = np.exp(logp - logp0)
    scale = 1 / (b.total * spread)

    # min(ratio * adv, clipped ratio * adv): for a positive advantage the ratio counts
    # up to 1.2, for a negative one down to 0.8.
    gain = -scale * float((b.up * np.minimum(ratio, 1 + CLIP)).sum()
                          + (b.down * np.maximum(ratio, 1 - CLIP)).sum())
    r_slope = b.up * (ratio < 1 + CLIP) + b.down * (ratio > 1 - CLIP)
    r_slope *= ratio
    r_slope *= -scale
    d = np.empty_like(out)
    d[:, :A] = r_slope - pi * r_slope.sum(1, keepdims=True)

    gap = logp - logmix
    kl = (pi * gap).sum(1, keepdims=True)
    pull = alpha * scale * float(b.n @ kl[:, 0])
    d[:, :A] += (alpha * scale) * b.n[:, None] * (pi * (gap - kl))

    # (V - target)^2 with target = v0 + adv
    move = v - v0
    value = VALUE_WEIGHT / b.total * (float((b.n * move * move).sum())
                                      - 2 * float((move * b.adv).sum()) + b.squares)
    d[:, A] = (2 * VALUE_WEIGHT / b.total) * (b.n * move - b.adv)
    return (gain, pull, value), d


# ---------------------------------------------------------------- learning

class Learner:
    def __init__(self, game, start, alpha, share, every, passes, rate, end, single, record=False):
        self.game = game
        self.T = np.float32 if single else np.float64
        self.X = game.inputs.astype(self.T)
        self.layout = shapes(self.X.shape[1], game.A)
        self.flat = np.array(start, self.T)
        self.w = views(self.flat, self.layout)
        self.grad = np.zeros_like(self.flat)
        self.g = views(self.grad, self.layout)
        self.m = np.zeros_like(self.flat)
        self.s = np.zeros_like(self.flat)
        self.steps = 0
        self.alpha, self.share, self.every = alpha, share, every
        self.passes, self.rate, self.end = passes, rate, end
        self.done = 0
        self.set_copy(game.uniform.astype(self.T), None)
        self.record = record
        self.log = {"loss": [], "gain": [], "pull": [], "value": [], "norm": [], "spread": []}

    def now(self):
        return policy(forward(self.w, self.X)[0], self.game.legal)

    def set_copy(self, pi, logp):
        legal = self.game.legal
        if self.share == 0 and logp is not None:
            self.logmix = logp.copy()
            return
        mix = (1 - self.share) * pi + self.share * self.game.uniform.astype(self.T)
        self.logmix = np.where(legal, np.log(np.where(legal, mix, 1)), 0).astype(self.T)

    def step(self, b, spread, logp0, v0, rate):
        out, kept = forward(self.w, self.X)
        terms, d = loss_and_slopes(out, self.game.legal, b, spread, logp0, v0, self.logmix, self.alpha)
        backward(self.w, self.g, self.X, kept, d)
        norm = math.sqrt(float(self.grad @ self.grad))
        self.grad *= min(1.0, MAX_NORM / (norm + NORM_GUARD))
        self.steps += 1
        self.m *= BETA1
        self.m += (1 - BETA1) * self.grad
        self.s *= BETA2
        self.s += (1 - BETA2) * (self.grad * self.grad)
        root = np.sqrt(self.s / (1 - BETA2 ** self.steps))
        root += EPS
        self.flat -= (rate / (1 - BETA1 ** self.steps)) * self.m / root
        if self.record:
            for key, x in zip(("gain", "pull", "value"), terms):
                self.log[key].append(x)
            self.log["loss"].append(sum(terms))
            self.log["norm"].append(norm)

    def learn(self, ends, odd, parts, start=None):
        """One pass. ends, odd: for each round, for each game; parts: the minibatches.
        start: policy, its logarithm and values if they're already known."""
        _, logp0, v0 = start or self.now()
        v0 = v0.copy()
        adv = advantages(self.game, v0)
        up = adv > 0
        k = self.done + 1
        rate = self.rate
        if self.passes > 1:
            rate *= 1 - (1 - self.end) * (k - 1) / (self.passes - 1)
        for r in range(ROUNDS):
            weight = counts(self.game, ends[r], odd[r], parts[r])
            if r == 0:
                plain = spread_of(adv, weight.sum(0))
                spread = plain + SPREAD_GUARD
                if self.record:
                    self.log["spread"].append(plain)
            for m in range(PARTS):
                b = Sums(self.game, adv, up, weight[m], self.record)
                self.step(b, spread, logp0, v0, rate)
        self.done = k
        if k % self.every == 0:
            pi, logp, _ = self.now()
            self.set_copy(pi, logp)


# ---------------------------------------------------------------- the two commands

def replay(folder, single=False):
    task = json.load(open(os.path.join(folder, "task.json")))
    game = Game(task["game"])
    layout = shapes(game.inputs.shape[1], game.A)
    told = [(n, tuple(s)) for n, s in ((w["name"], w["shape"]) if isinstance(w, dict) else w
                                       for w in task["weights"])]
    if told != layout:
        raise SystemExit(f"weights in task.json: {told}, expected {layout}")
    start = np.fromfile(os.path.join(folder, "start.f64"), "<f8")
    if start.size != sum(math.prod(s) for _, s in layout):
        raise SystemExit(f"start.f64 holds {start.size} numbers")
    P, n = task["passes"], task["games"]
    games = np.fromfile(os.path.join(folder, "games.i32"), "<i4").reshape(P, ROUNDS, n, 3)
    ends, odd, parts = games[..., 0], games[..., 1], games[..., 2]
    if ends.min() < 0 or ends.max() >= game.ends or odd.min() < 0 or odd.max() > 2 \
            or parts.min() < 0 or parts.max() >= PARTS:
        raise SystemExit("games.i32: a number is out of its range")
    for p in range(P):
        both = [np.sort(ends[p, r] * 3 + odd[p, r]) for r in range(ROUNDS)]
        if not np.array_equal(*both):
            raise SystemExit(f"pass {p + 1}: the two rounds don't hold the same games")
    learner = Learner(game, start, task["alpha"], task["share"], task["every"], P,
                      task["rate"], task["end"], single, record=True)
    after = np.empty((P, start.size), "<f8")
    for p in range(P):
        learner.learn(ends[p], odd[p], parts[p])
        after[p] = learner.flat
    after.tofile(os.path.join(folder, "new-weights.f64"))
    with open(os.path.join(folder, "new-steps.json"), "w") as f:
        json.dump(learner.log, f)
    return after, learner.log


def start_weights(layout, A, rng):
    """Uniform within 1 / sqrt(inputs of the layer), weights and biases; the part that
    makes the policy a hundredth of that."""
    flat = np.empty(sum(math.prod(s) for _, s in layout))
    w = views(flat, layout)
    for i in "123":
        size = 1 / math.sqrt(w["W" + i].shape[0])
        for name in ("W" + i, "b" + i):
            w[name][...] = rng.uniform(-size, size, w[name].shape)
    w["W3"][:, :A] *= 0.01
    w["b3"][:A] *= 0.01
    return flat


def number_of(name):
    return name.split("seed=")[1].split(":")[0]


def run(game, arm, seed, single=True, passes=1000, games=49880, every=100, kept=KEPT, first=None):
    """One whole run; with `first` only its first passes. Returns the kept policies."""
    alpha, share, odd_opponents = ARMS[arm]
    rng = np.random.default_rng([int(number_of(game.name)), ord(arm), seed])
    layout = shapes(game.inputs.shape[1], game.A)
    learner = Learner(game, start_weights(layout, game.A, rng), alpha, share, every, passes,
                      0.001, 0.1, single)
    kinds = kinds_of_games(games, odd_opponents)
    out = []
    for k in range(1, (first or passes) + 1):
        start = learner.now()
        ends, odd = draw(game, start[0], kinds, rng)
        parts = [split(kinds, rng) for _ in range(ROUNDS)]
        learner.learn([ends] * ROUNDS, [odd] * ROUNDS, parts, start)
        if k in kept:
            pi = learner.now()[0].astype("<f8")
            out.append((k, pi / pi.sum(1, keepdims=True)))
    return out, learner


def train(a):
    paths = sorted(glob.glob(GAMES + "/*.json"))
    if a.games != "all":
        paths = [p for p in paths if any(f"_{g}_" in os.path.basename(p) for g in a.games.split(","))]
    seeds = sorted(int(s) for s in a.seeds.split(","))
    os.makedirs(a.out, exist_ok=True)
    for path in paths:
        game = Game(path)
        for arm in a.arms.split(","):
            stem = os.path.join(a.out, f"{number_of(game.name)}-{arm}")
            if os.path.exists(stem + ".json") and not a.first:
                print("there already:", stem, flush=True)
                continue
            policies, index = [], []
            for seed in seeds:
                if a.until and time.strftime("%H:%M") >= a.until:
                    print("stopped by the clock before", stem, "seed", seed, flush=True)
                    return
                t = time.perf_counter()
                out, _ = run(game, arm, seed, not a.double, first=a.first)
                t = time.perf_counter() - t
                print(f"{time.strftime('%H:%M:%S')} {stem} seed {seed}: {t:.1f} s", flush=True)
                for k, pi in out:
                    policies.append(pi)
                    index.append(["net", seed, k])
            if a.first:
                continue
            np.stack(policies).tofile(stem + ".f64")
            with open(stem + ".json", "w") as f:   # last, so that it marks a finished pair
                json.dump({"game": game.name, "infosets": game.places, "actions": game.A,
                           "index": index}, f)


def behave(processor):
    """Idle priority and one logical processor."""
    if sys.platform != "win32":
        return
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    me = ctypes.c_void_p(k.GetCurrentProcess())
    if not k.SetPriorityClass(me, 0x40):
        raise SystemExit("can't set the priority")
    if not k.SetProcessAffinityMask(me, ctypes.c_size_t(1 << processor)):
        raise SystemExit("can't set the processor")


def main():
    top = argparse.ArgumentParser()
    top.add_argument("--processor", type=int, default=22)
    sub = top.add_subparsers(dest="command", required=True)
    r = sub.add_parser("replay")
    r.add_argument("folder")
    r.add_argument("--single", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--games", default="all", help="numbers after signal:seed=, with commas")
    t.add_argument("--arms", default="a,b,d")
    t.add_argument("--seeds", default="1,2")
    t.add_argument("--double", action="store_true")
    t.add_argument("--until", help="HH:MM: start no run from then on")
    t.add_argument("--first", type=int, help="only so many passes, nothing written (for timing)")
    a = top.parse_args()
    behave(a.processor)
    if a.command == "replay":
        t = time.perf_counter()
        _, log = replay(a.folder, a.single)
        print(f"{len(log['spread'])} passes, {len(log['loss'])} steps, {time.perf_counter() - t:.1f} s")
    else:
        train(a)


if __name__ == "__main__":
    main()
