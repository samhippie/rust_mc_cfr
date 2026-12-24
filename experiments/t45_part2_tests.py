"""Topic 45, part 2: tests of `ref:weights` in t45_learn.py before use            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t45_part2_tests.py [PART ...]        parts: weights, one, committed, stored; all of them without a name. Started by `t45_part2.py test`

On used games. `Watch` stands outside the trainer: part 1's Spy (t45_tests.py) records the weights and the reference at the start of every pass, and a hook on the
model records the weights of every call that isn't the loss's, so also those the reference is made with.
"""
import os, subprocess, sys, time, types
sys.dont_write_bytecode = True
import torch
import t45_tests as T
from t45_tests import DUEL, SEEDS, SHARP, Spy, far, forward, load, reference_run, say, train
new, L = T.new, T.L
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMIT, HOME = "659127d", "F:/claude-hdd-scratch/rust_mc_cfr-lab/t45/"
WORK = HOME + "part2/tests/"
STORED = ("signal_seed_37633", "net", "1,2")                                # a part of part 1 to run once more


class Watch(Spy):
    def __enter__(self):
        super().__enter__()
        self.asked, self.inside, spied = [], False, L.loss_of
        def loss_of(*a):
            self.inside = True
            try: return spied(*a)
            finally: self.inside = False
        def hook(model, _):
            if not self.inside: self.asked.append([p.detach().double().clone() for p in model.parameters()])
        def kind(make):
            def made(game, seeds):
                model = make(game, seeds); model.register_forward_pre_hook(hook)
                return model
            return made
        L.loss_of = loss_of; L.Table, L.Network = kind(L.Table), kind(L.Network)
        return self


def test_weights():
    """The mean weights equal a separate sum over the recorded ones, the reference a separately written network with them, and the second period starts anew"""
    for name, text, passes in ((SHARP, "ref:weights,window:50", 201), (DUEL, "ref:weights", 201), (SHARP, "kind:own,ref:weights", 201), (SHARP, "kind:table,rate:0.03,ref:weights", 201), (DUEL, "ref:weights,every:10,window:4", 21)):
        exact, mixed = reference_run(name, passes)
        _, o = new.options("x=" + text); game = load(name, o); every, window = o["every"], o["window"]
        with Watch() as w: train(new, name, text, passes, exact, mixed)
        assert len(w.asked) == passes + 1 + passes // every                  # the start, every pass, every copy
        mean = lambda a, b: [torch.stack([w.weights[s][k] for s in range(a, b + 1)]).mean(0) for k in range(len(w.weights[0]))]
        policy = lambda x: torch.softmax(torch.where(game.legal, x[0] if o["kind"] == "table" else forward(x, game.inputs.double()), -torch.inf), 2)
        apart = lambda x, y: max(far(a, b) for a, b in zip(x, y))
        sums, refs, held = [], [], []
        for k in (1, 2):
            n = k * every; right = mean(n - window + 1, n)
            sums.append(apart(w.asked[n + k], right)); refs.append(far(w.reference[n], policy(right)))
            held.append(max(far(x, w.reference[n]) for x in w.reference[n:min(n + every, passes)]))
        n = 2 * every; right = mean(n - window + 1, n)
        both = [(a + b) / 2 for a, b in zip(mean(every - window + 1, every), right)]
        early = apart(mean(n - window, n - 1), right); wrong = dict(last=far(policy(w.weights[n]), w.reference[n]), both=far(policy(both), w.reference[n]))
        policies = far(torch.stack(w.policy[n - window + 1:n + 1]).mean(0), w.reference[n])
        say(f"mean weights, {name}, {text}", max(sums) < 1e-5 and max(refs) < 1e-5 and max(held) == 0 and early > 20 * max(sums) and min(wrong.values()) > 100 * max(refs),
            f"weights off the separate sum by at most {max(sums):.1e} (one pass too early: {early:.1e}), reference off the separate network's policy by at most {max(refs):.1e}, copies after passes {every} and {n}; "
            f"with both windows added up it would be {wrong['both']:.1e} off, the last policy is {wrong['last']:.1e} away, the mean of the policies {policies:.1e}")


def test_one():
    """A window of one pass is the last network, so `net`"""
    for name, text in ((SHARP, ""), (DUEL, ""), (SHARP, "kind:own"), (SHARP, "kind:table,rate:0.03")):
        exact, mixed = reference_run(name, 21, 5)
        run = lambda x: train(new, name, ",".join(filter(None, [text, "every:5", x])), 21, exact, mixed)
        a, b, c = run(""), run("ref:weights,window:1"), run("ref:weights,window:3")
        say(f"window 1, {name}, {text or 'net'}", a[0] == b[0] and torch.equal(a[1], b[1]) and a[0] != c[0], "the same as without, bit for bit (4 copies); a window of 3 isn't")


def test_committed():
    """Every variant of part 1, and the rest of the old settings, against the committed t45_learn.py"""
    text = subprocess.run(["git", "show", f"{COMMIT}:experiments/t45_learn.py"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    old = types.ModuleType("t45_learn_committed"); old.__file__ = new.__file__
    exec(compile(text, "t45_learn " + COMMIT, "exec"), old.__dict__)
    variants = {**T.OLD, "netema": "ref:ema", "ownema": "kind:own,ref:ema,decay:0.9"}
    exact, mixed = reference_run(SHARP, 14, 5)
    bad = []
    for k, x in variants.items():
        x = ",".join(filter(None, [x, "every:5"]))
        (a, p), (b, q) = (train(m, SHARP, x, 14, exact, mixed) for m in (old, new))
        if a != b or not a or not torch.equal(p, q): bad.append(k)
    game = L.Game(T.GAMES + DUEL + ".json")
    same = all(x[2] == y[2] and torch.equal(x[0], y[0]) for ref in ("last", "mean", "logs", "probs") for x, y in [(old.run(game, passes=110, ref=ref), new.run(game, passes=110, ref=ref))])
    say(f"old variants against {COMMIT}", not bad and same and "window" not in old.DEFAULTS, f"{len(variants) - len(bad)} of {len(variants)} the same bit for bit (14 passes, a copy every 5), and the exact update with its four references{'; not: ' + ', '.join(bad) if bad else ''}")


def test_stored():
    """One stored part of part 1 again: the same lines but for the seconds. Its levels aren't shown"""
    game, variant, seeds = STORED
    name = f"{game}-{variant}-{seeds.replace(',', '-')}.csv"; out = WORK + name
    if os.path.exists(out): os.remove(out)
    subprocess.run([sys.executable, "-B", "-W", "ignore", new.__file__, out, f"{HOME}games/{game}.json", seeds, "1000", f"{variant}="], check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
    a, b = ([x.rsplit(",", 1)[0] for x in open(f)] for f in (out, f"{HOME}parts/{name}"))
    say("a stored part again", a == b and len(a) == 303, f"{name}: {len(a) - 1} rows the same bit for bit without the column `seconds`")


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    for part in sys.argv[1:] or ["weights", "one", "committed", "stored"]: globals()["test_" + part]()
    print(f"{sum(T.RESULTS)} of {len(T.RESULTS)} hold"); print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(T.RESULTS))
