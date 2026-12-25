"""Topic 51: tests of what t45_learn.py has learned, and of t51_learn.py            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t51_tests.py [PART ...]        parts: off, games, share, average, start, holes; all of them without a name

What a run does is seen from outside, as in t45_tests.py: every minibatch calls t29_learn.loss_of, and Watch notes what it is given and what the model is then.
"""
import contextlib, io, math, os, subprocess, sys, time, types
sys.dont_write_bytecode = True
import torch
import t45_learn as new
import t45_tests as T
from t45_tests import DUEL, SHARP, far, load, reference_run, say

L = new.L
WORK = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t51/v2/tests/"
T.WORK = WORK


def committed(version="3f36e4e"):
    """The trainer as topic 46 left it"""
    text = subprocess.run(["git", "show", f"{version}:experiments/t45_learn.py"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), capture_output=True, check=True).stdout.decode()
    m = types.ModuleType("committed"); m.__file__ = new.__file__
    exec(compile(text, "committed t45_learn", "exec"), m.__dict__)
    return m


class Watch:
    """For every pass (index k: pass k + 1) the reference and pull the loss got, the games in each minibatch, and the model's weights and policy at the start"""

    def __enter__(self):
        self.real, self.kinds, self.calls = L.loss_of, (L.Table, L.Network), 0
        self.reference, self.alpha, self.games, self.weights, self.policy = [], [], [], [], []
        def loss_of(game, model, old, reference, spread, alpha, up, down, visits, returns):
            if self.calls % T.STEPS == 0:
                self.reference.append(reference.double().exp() * game.legal); self.alpha.append(alpha.tolist()); self.games.append([])
                self.weights.append([p.detach().double().clone() for p in self.model.parameters()])
                with torch.no_grad(): self.policy.append(torch.softmax(torch.where(game.legal, model()[0].double(), -math.inf), 2))
            first = (game.before == game.A * game.NI) & (game.player == 0)  # every game goes through one of player 1's first infosets
            self.games[-1].append(visits[:, first].sum(1).tolist()); self.calls += 1
            return self.real(game, model, old, reference, spread, alpha, up, down, visits, returns)
        def kind(make):
            def made(game, seeds):
                self.model = make(game, seeds)
                return self.model
            return made
        L.loss_of = loss_of; L.Table, L.Network = map(kind, self.kinds)
        return self

    def __exit__(self, *_):
        L.loss_of = self.real; L.Table, L.Network = self.kinds


def go(name, text, passes, exact, mixed, module=new, seeds=T.SEEDS, **more):
    _, o = new.options("x=" + text)
    return module.learn(load(name, o), list(seeds), passes, o, exact, mixed, **more)


def test_off():
    """With the new settings off: every setting topics 29, 45 and 46 used, against the committed trainer; and a longer run"""
    old = committed()
    texts = dict(T.OLD, ema="ref:ema", weights="ref:weights,window:3", tableema="kind:table,rate:0.03,ref:ema", mixednoise="noisy:mixed,kind:own,noise:2")
    exact, mixed = reference_run(SHARP, 14, 5); bad = []
    for k, text in texts.items():
        text = ",".join(filter(None, [text, "every:5"]))
        a, b = (go(SHARP, text, 14, exact, mixed, m) for m in (old, new))
        if a[0] != b[0] or not torch.equal(a[1], b[1]) or not a[0]: bad.append(k)
    say("off, 14 passes", not bad, f"{len(texts) - len(bad)} of {len(texts)} settings as the committed trainer, bit for bit{'; not: ' + ', '.join(bad) if bad else ''}")
    for name, text in ((SHARP, ""), (DUEL, ""), (DUEL, "kind:table")):
        exact, mixed = reference_run(name, 205); k1, k2 = {}, {}
        a, b = go(name, text, 205, exact, mixed, old, keep=k1), go(name, text, 205, exact, mixed, keep=k2)
        same = a[0] == b[0] and torch.equal(a[1], b[1]) and list(k1) == list(k2) == [100, 200] and all(torch.equal(k1[t], k2[t]) for t in k1)
        say(f"off, 205 passes, {name}, {text or 'net'}", same and len(a[0][0]) == 11, "rows, last and kept policies the same bit for bit")
        c = go(name, ",".join(filter(None, [text, "games:50000,share:0,avg:0"])), 205, exact, mixed)
        say("the same said aloud", a[0] == c[0] and torch.equal(a[1], c[1]), "games:50000, share:0 and avg:0 change nothing")


def test_games():
    exact, mixed = reference_run(SHARP, 7); levels = []
    for n in (3612, 11180, 15480, 49880, 50000, 5160, 13760, 22704, 61920):
        with Watch() as w: rows, _ = go(SHARP, f"games:{n}", 7, exact, mixed)
        each = torch.tensor(w.games)                                        # pass, minibatch, run
        whole = (each[:, :16].sum(1) == n).all() and (each[:, 16:].sum(1) == n).all() and each.shape == (7, 32, 2)
        levels.append(rows[0][2])
        say(f"{n} games a pass", whole and each.min() >= n // 16 and each.max() <= -(-n // 16), f"both rounds over the batch have exactly {n} games, minibatches of {int(each.min())} to {int(each.max())}")
    say("games change the run", len(set(levels)) == 9, "nine different levels after 7 passes")


def test_share():
    """The reference the loss gets, against the copy taken from the model's own policy after passes 5, 10, ... and mixed here"""
    for name, text, end, fall in ((SHARP, "share:0.05", None, 0), (DUEL, "share:0.05", None, 0), (SHARP, "share:0.05,share_end:0.005,alpha_end:0.02,fall:12", 0.005, 12), (SHARP, "kind:table,rate:0.03,share:0.05,share_end:0.005,fall:12", 0.005, 12), (SHARP, "alpha:0.027,share:0.05", None, 0)):
        passes = 21; exact, mixed = reference_run(name, passes, 5); _, o = new.options("x=" + text)
        with Watch() as w: go(name, text + ",every:5", passes, exact, mixed)
        game = load(name, o); uniform = game.legal.double() / game.legal.sum(1, keepdim=True); off = raw = pull = 0.0
        for k in range(passes):                                             # pass k + 1; the last copy is the policy after pass 5 * (k // 5)
            copy = w.policy[5 * (k // 5)] if k >= 5 else uniform.expand_as(w.policy[0])
            s = 0.05 if not fall else 0.005 if k + 1 >= fall else 0.05 * (0.005 / 0.05) ** (k / (fall - 1))
            a = o["alpha"] if not fall or o["alpha_end"] == o["alpha"] else 0.02 if k + 1 >= fall else 0.1 + (0.02 - 0.1) * k / (fall - 1)
            off = max(off, far(w.reference[k], (1 - s) * copy + s * uniform)); raw = max(raw, far(w.reference[k], copy)); pull = max(pull, *(abs(x - a) for x in w.alpha[k]))
        moved = far(w.reference[6], w.reference[8])                         # passes 7 and 9, the same copy
        say(f"share, {name}, {text}", off < 1e-6 and raw > 1e-3 and pull < 1e-7 and (moved > 1e-4) == bool(fall), f"the reference is off (1 - share) * copy + share * uniform by at most {off:.0e} (off the raw copy by {raw:.0e}), the pull off by {pull:.0e}; between two copies it {'moves by ' + format(moved, '.0e') if fall else 'stays'}")
    _, o = new.options("x=alpha:0.1,alpha_end:0.02,share:0.05,share_end:0.005,fall:200"); f = [new.eased(o, t) for t in (1, 2, 100, 200, 201, 300)]
    want = [(0.1, 0.05), (0.1 - 0.08 / 199, 0.05 * 0.1 ** (1 / 199)), (0.1 - 0.08 * 99 / 199, 0.05 * 0.1 ** (99 / 199)), (0.02, 0.005), (0.02, 0.005), (0.02, 0.005)]
    say("falls by hand", max(abs(a - b) for x, y in zip(f, want) for a, b in zip(x, y)) < 1e-15, "passes 1, 2, 100, 200, 201 and 300")
    game = load(SHARP, o); none = new.with_share(game, torch.log_softmax(torch.where(game.legal, torch.randn(1, game.NI, game.A), L.MASKED), 2), 0.05)
    say("illegal actions", bool(torch.isfinite(none).all()) and (none.exp() * ~game.legal).sum() == 0, "stay out of the mixture, and nothing is infinite")
    bad = 0
    for text in ("alpha_end:0.02", "share:0.05,share_end:0.1,fall:5", "share_end:0.01,fall:5"):
        try: new.options("x=" + text)
        except ValueError: bad += 1
    say("nonsense is refused", bad == 3, "an end without a fall, a rising share")


def test_average():
    """The averaged weights against the sum written out, and the training with and without them"""
    for name, text, first in ((SHARP, "", 200), (DUEL, "", 200), (DUEL, "kind:table", 200), (SHARP, "share:0.05,alpha:0.027", 200), (SHARP, "games:3612", 0)):
        n = 301; exact, mixed = reference_run(name, n); _, o = new.options("x=" + text); k1, k2, ka, end = {}, {}, {}, {}
        a = go(name, text, n, exact, mixed, keep=k1)
        with Watch() as w: b = go(name, ",".join(filter(None, [text, f"avg:0.99,avg_from:{first}"])), n, exact, mixed, keep=k2, kept_avg=ka, end=end)
        same = a[0] == [r[:-1] for r in b[0]] and torch.equal(a[1], b[1]) and all(torch.equal(k1[t], k2[t]) for t in k1)
        game, off, lev = load(name, o), 0.0, 0.0
        level = {(r[0], r[1]): r[-1] for r in b[0]}
        for t in (200, 300) if first else (100, 200, 300):
            x = [0.99 ** (t - first) * p for p in w.weights[first]]         # weights[k]: after pass k
            for s in range(first + 1, t + 1): x = [p + 0.01 * 0.99 ** (t - s) * q for p, q in zip(x, w.weights[s])]
            logits = x[0] if o["kind"] == "table" else T.forward(x, game.inputs.double())
            p = torch.softmax(torch.where(game.legal, logits, -math.inf), 2); off = max(off, far(p, ka[t]))
            lev = max(lev, *(abs(game.nash_conv(p[r]) / level[s, t] - 1) for r, s in enumerate(T.SEEDS)))
        before = [r[-1] for r in b[0] if r[1] < max(1, first)]
        last = far(ka[300], k2[300]); at = far(ka[200], k2[200])
        say(f"average, {name}, {text or 'net'}, from {first}", same and off < 1e-5 and lev < 1e-2 and last > 30 * off and (at == 0) == bool(first) and all(x is None for x in before) and list(ka) == ([200, 300] if first else [100, 200, 300]),
            f"training and its rows the same bit for bit; the averaged policy is off the separate sum by {off:.0e} (the last policy is {last:.0e} away), its level by {lev:.0e}; {'none before pass 200, at 200 the network itself' if first else 'there from the start'}")


def test_start():
    exact, mixed = reference_run(SHARP, 30, 10); end = {}
    trunk = go(SHARP, "every:10,avg:0.9,avg_from:5", 30, exact, mixed, end=end)
    with Watch() as w: branch = go(SHARP, "every:10,avg:0.9,avg_from:0", 20, exact, mixed, start=end["avg"], end=(e2 := {}))
    game = L.Game(T.GAMES + SHARP + ".json"); p = torch.softmax(torch.where(game.legal, T.forward([x.double() for x in end["avg"]], game.inputs.double()), -math.inf), 2)
    say("start: policy and first copy", far(w.policy[0], p) < 1e-6 and max(far(x, p) for x in w.reference[:10]) < 1e-6 and far(w.reference[10], w.policy[10]) < 1e-6 and far(p, trunk[1]) > 1e-4,
        f"the branch begins at the averaged policy (off by {far(w.policy[0], p):.0e}; the trunk's last one is {far(p, trunk[1]):.0e} away), pulls towards it for 10 passes and then towards its own policy after pass 10")
    x = [0.9 ** 20 * a.double() for a in end["avg"]]
    for s in range(1, 20): x = [a + 0.1 * 0.9 ** (20 - s) * b for a, b in zip(x, w.weights[s])]
    x = [a + 0.1 * b.double() for a, b in zip(x, e2["weights"])]
    say("start: fresh average", max(far(a, b.double()) for a, b in zip(x, e2["avg"])) < 1e-6, "it begins as the starting weights")
    # with nothing to pull towards, or a start that is the usual one, a start changes nothing: so the optimizer is fresh, and the games are the seeds'
    for what, name, text, weights in (("a table from zeros", DUEL, "kind:table,every:10", lambda g: [torch.zeros(2, g.NI, g.A), torch.zeros(2, g.NI)]), ("a network from the seeds' own weights, no pull", SHARP, "alpha:0,every:10", lambda g: [p.detach().clone() for p in L.Network(g, T.SEEDS).parameters()])):
        exact, mixed = reference_run(name, 20, 10); _, o = new.options("x=" + text); g = load(name, o)
        a, b = go(name, text, 20, exact, mixed), go(name, text, 20, exact, mixed, start=weights(g))
        say(f"start: {what}", a[0] == b[0] and torch.equal(a[1], b[1]), "the same as without, bit for bit")
    again = go(SHARP, "every:10,avg:0.9,avg_from:0", 20, *reference_run(SHARP, 30, 10), start=end["avg"])
    say("start: twice the same", again[0] == branch[0] and torch.equal(again[1], branch[1]), "and the starting weights aren't changed by a run")
    try: go(SHARP, "", 1, exact, mixed, start=[x[:1] for x in end["avg"]]); good = False
    except (ValueError, KeyError) as e: good = isinstance(e, ValueError)
    say("start: wrong shape is refused", good, "")


def test_holes():
    """t51_learn's hole factors on topic 46's stored policies of 25286, whose answers are in results/t46-stage1-holes.csv.gz"""
    import csv, gzip, json
    import t46_learn as H
    import t51_learn as M
    path, stem = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t45/games/signal_seed_25286.json", WORK + "stored"
    with contextlib.redirect_stdout(io.StringIO()): M.exact(stem + "-exact", path)
    d = H.read_policies("F:/claude-hdd-scratch/rust_mc_cfr-lab/t46/stage1/A/signal_seed_25286-policies.csv.gz"); g = L.Game(path)
    e, _ = M.read_exact(stem + "-exact.pt", "signal_seed_25286")
    say("exact update as topic 46 stored it", max(far(e[t], d["25286", "exact", 0, t][0][:, :g.A]) for t in M.KEPT) == 0, "the kept passes, bit for bit")
    keys = [(s, t) for t in M.KEPT for s in H.SEEDS]
    x = torch.stack([d["25286", "net", s, t][0][:, :g.A] for s, t in keys])
    import ctypes
    with open(stem + ".f64", "wb") as f: f.write(2 * ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    json.dump(dict(infosets=g.NI, actions=g.A, index=[[w, s, t] for w in ("net", "avg") for s, t in keys]), open(stem + ".json", "w"))
    M.holes(stem + "-holes.csv", path, stem + "-exact.pt", 50_000, stem)
    mine = {int(r["seed"]): r for r in csv.DictReader(open(stem + "-holes.csv")) if r["who"] == "net"}
    want = {int(r["seed"]): r for r in csv.DictReader(gzip.open(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/results/t46-stage1-holes.csv.gz", "rt")) if r["game"] == "25286" and r["rare"] == "game" and r["at"] == "1000"}
    off = max(abs(float(mine[s][k]) / float(want[s][k]) - 1) for s in want for k in ("as_is", "exact"))
    say("hole factors as topic 46 stored them", len(want) == 4 and off < 1e-11 and all(mine[s]["rare"] == want[s]["places"] for s in want), f"four seeds, off by at most {off:.0e}; {mine[1]['rare']} rare places")
    v = M.visits(g, x[-1], 5000); say("visits go with the games a pass", far(v * 10, H.visits(g, x[-1])) < 1e-6, "5,000 games give a tenth of topic 46's")


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    for part in sys.argv[1:] or ["off", "games", "share", "average", "start", "holes"]: globals()["test_" + part]()
    print(f"{sum(T.RESULTS)} of {len(T.RESULTS)} hold"); print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(T.RESULTS))
