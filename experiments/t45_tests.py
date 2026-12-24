"""Topic 45, amendment 7: tests of t45_learn.py before use            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t45_tests.py [PART ...]        parts: old, line, mean, ema, own, guard, exact; all of them without a name. Started by `t45_runs.py test`

On two games topic 29 has used, few passes. What a run really does is recorded from outside: `Spy` stands in for t29_learn.loss_of, which every minibatch
calls with the model and the reference, and computes the policies itself from the model's outputs in double precision.
"""
import contextlib, io, math, os, subprocess, sys, time
sys.dont_write_bytecode = True
import torch
import t45_learn as new
L = new.L
ANALYSIS = "C:/Users/Sam/repos/claude-scratch/research_notes/network-lag"          # read only
sys.path.append(ANALYSIS)
import learn as old
import exact as old_exact
GAMES = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t29/games/"
WORK = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t45/tests/"
SHARP, DUEL = "signal_seed_10", "duel_seed_57"
SEEDS, STEPS = [1, 2], 2 * L.MINIBATCHES
OLD = dict(net="", own="kind:own", table="kind:table", net0="noise:0", own0="kind:own,noise:0", own2="kind:own,noise:2", own2x16="kind:own,noise:2,games:800000", ownval="kind:own,value:table",
           ownend="kind:own,end:0.001", ownslow="kind:own,rate:0.0003", netslow="rate:0.0003", ownapart="kind:own,layers:apart", ownplayers="kind:own,layers:players", noisymixed="kind:own,noisy:mixed",
           noisyothers="kind:own,noisy:others", ownref="kind:own,ref:exact", ownmean="kind:own,ref:mean", netmean="ref:mean", tablemean="kind:table,ref:mean", ownmeanend="kind:own,ref:mean,end:0.001",
           table01="kind:table,rate:0.01", table03="kind:table,rate:0.03", table03mean="kind:table,rate:0.03,ref:mean", tablecommon="kind:table,scale:common", ownfree="kind:own,norm:0,clip:0", netdouble="double:1")
RESULTS = []


def say(name, ok, text):
    RESULTS.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def load(name, o):
    game = L.Game(GAMES + name + ".json")
    if o["kind"] == "own": game.inputs = torch.eye(game.NI)
    return game


def reference_run(name, passes, every=100):
    game = L.Game(GAMES + name + ".json")
    _, _, _, kept = new.run(game, every=every, passes=passes, keep=set(range(1, passes + 1)))
    return kept, new.mixed_infosets(game, kept[passes])


def train(module, name, text, passes, exact, mixed, seeds=SEEDS):
    _, o = new.options("x=" + text)
    return module.learn(load(name, o), seeds, passes, o, exact, mixed)


class Spy:
    """At the first minibatch of every pass: the policy and weights the model has, the old policy and the reference the loss is given"""

    def __enter__(self):
        self.real, self.kinds, self.calls = L.loss_of, (L.Table, L.Network), 0
        self.policy, self.old, self.reference, self.weights = [], [], [], []       # index k: at the start of pass k + 1, so the policy after pass k
        def loss_of(game, model, old, reference, *rest):
            if self.calls % STEPS == 0:
                with torch.no_grad():
                    self.policy.append(torch.softmax(torch.where(game.legal, model()[0].double(), -math.inf), 2))
                self.old.append(old.double().exp() * game.legal); self.reference.append(reference.double().exp() * game.legal)
                self.weights.append([p.detach().double().clone() for p in self.model.parameters()])
            self.calls += 1
            return self.real(game, model, old, reference, *rest)
        def kind(make):
            def made(game, seeds):
                self.model = make(game, seeds)
                return self.model
            return made
        L.loss_of = loss_of; L.Table, L.Network = map(kind, self.kinds)
        return self

    def __exit__(self, *_):
        L.loss_of = self.real; L.Table, L.Network = self.kinds


def far(a, b):
    return (a - b).abs().max().item()


def test_old():
    """Every old variant: the same rows and last policies from learn.py and t45_learn.py, bit for bit. A copy every 5 passes, so that references count"""
    for name, passes, variants in ((SHARP, 14, OLD), (DUEL, 14, {k: OLD[k] for k in ("net", "own", "table", "table03", "table03mean", "ownmean", "netmean")})):
        exact, mixed = reference_run(name, passes, 5)
        bad = []
        for k, text in variants.items():
            text = ",".join(filter(None, [text, "every:5"]))
            (a, p), (b, q) = (train(m, name, text, passes, exact, mixed) for m in (old, new))
            if a != b or not torch.equal(p, q) or not a: bad.append(k)
        say(f"old variants, {name}", not bad, f"{len(variants) - len(bad)} of {len(variants)} the same bit for bit ({passes} passes, {len(a)} rows each){'; not: ' + ', '.join(bad) if bad else ''}")


def test_line():
    """The two command lines: the same file but for the seconds"""
    texts = []
    for k, script in enumerate((ANALYSIS + "/learn.py", new.__file__)):
        out = f"{WORK}line-{k}.csv"
        if os.path.exists(out): os.remove(out)
        subprocess.run([sys.executable, "-B", "-W", "ignore", script, out, GAMES + SHARP + ".json", "1,2", "21", "net", "own=kind:own", "table03mean=kind:table,rate:0.03,ref:mean", "own2=kind:own,noise:2"], check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
        texts.append([x.rsplit(",", 1)[0] for x in open(out)])
    say("command line", texts[0] == texts[1] and len(texts[0]) == 25, f"{len(texts[0]) - 1} rows and the header are the same without the column `seconds`")


def test_mean():
    """ref:mean copies the mean of the policies after passes 51 to 100, then 151 to 200"""
    for name, text in ((SHARP, "kind:own,ref:mean"), (SHARP, "ref:mean"), (DUEL, "kind:table,rate:0.03,ref:mean")):
        exact, mixed = reference_run(name, 201)
        with Spy() as spy: train(new, name, text, 201, exact, mixed)
        uniform = max(far(x, spy.policy[0] * 0 + (x > 0) / (x > 0).sum(2, keepdim=True)) for x in spy.reference[:100])
        off = [far(spy.reference[n], torch.stack(spy.policy[n - 49:n + 1]).mean(0)) for n in (100, 200)]
        shifted = far(spy.reference[100], torch.stack(spy.policy[50:100]).mean(0)); last = far(spy.reference[100], spy.policy[100])
        held = max(far(x, spy.reference[100]) for x in spy.reference[100:200]); seen = max(far(a, b) for a, b in zip(spy.policy, spy.old))
        say(f"mean reference, {name}, {text}", max(off) < 1e-5 and uniform < 1e-6 and held == 0 and shifted > 3 * max(off) and seen < 1e-6,
            f"off by at most {max(off):.1e}; one pass too early would be off by {shifted:.1e}, the last policy by {last:.1e}; uniform before (off {uniform:.1e}), unchanged for 100 passes")


def forward(weights, x):
    """The network written out again: weights 0 to 2, then biases 0 to 2"""
    for k in range(3):
        x = x @ weights[k] + weights[k + 3]
        if k < 2: x = x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    return x[..., :-1]


def test_ema():
    """ref:ema with decay 0 is ref:own; with 0.99 the reference is the policy of 0.99^n w_0 + 0.01 * sum of 0.99^(n - s) w_s"""
    for name, text in ((SHARP, ""), (SHARP, "kind:own"), (DUEL, "kind:table,rate:0.03")):
        exact, mixed = reference_run(name, 21, 5)
        a, b = (train(new, name, ",".join(filter(None, [text, "every:5", x])), 21, exact, mixed) for x in ("", "ref:ema,decay:0"))
        c = train(new, name, ",".join(filter(None, [text, "every:5", "ref:ema"])), 21, exact, mixed)
        say(f"ema, decay 0, {name}, {text or 'net'}", a[0] == b[0] and torch.equal(a[1], b[1]) and a[0] != c[0], "the same as without, bit for bit; decay 0.99 isn't")
    for name, text in ((SHARP, "ref:ema"), (DUEL, "ref:ema"), (SHARP, "kind:own,ref:ema"), (SHARP, "kind:table,rate:0.03,ref:ema"), (SHARP, "ref:ema,decay:0.9")):
        exact, mixed = reference_run(name, 201)
        _, o = new.options("x=" + text); game = load(name, o); d = o["decay"]
        with Spy() as spy: train(new, name, text, 201, exact, mixed)
        off = []
        for n in (100, 200):
            w = [d ** n * a for a in spy.weights[0]]
            for s in range(1, n + 1): w = [a + (1 - d) * d ** (n - s) * b for a, b in zip(w, spy.weights[s])]
            logits = w[0] if o["kind"] == "table" else forward(w, game.inputs.double())
            off.append(far(spy.reference[n], torch.softmax(torch.where(game.legal, logits, -math.inf), 2)))
        last = far(spy.reference[100], spy.policy[100])
        say(f"ema, {name}, {text}", max(off) < 1e-5 and last > 100 * max(off), f"reference off the separate sum by at most {max(off):.1e} (copies after passes 100 and 200); the last policy is {last:.1e} away")


def test_own():
    """`own` is the lab's rung 4 on a file with one input per infoset, and `table` its rung 3"""
    import json
    for name, kind in ((SHARP, "own"), (DUEL, "own"), (SHARP, "table")):
        g = json.load(open(GAMES + name + ".json")); n = len(g["player"])
        g["inputs"] = [[int(i == j) for j in range(n)] for i in range(n)]
        path = f"{WORK}{name}-one-hot.json"; json.dump(g, open(path, "w"))
        exact, mixed = reference_run(name, 7)
        with Spy() as mine: rows, p = train(new, name, f"kind:{kind}", 7, exact, mixed)
        def labs(shift):
            real = L.Network.__init__, L.Table.__init__
            def moved(init):
                def f(self, game, seeds):
                    init(self, game, seeds)
                    with torch.no_grad():
                        for x in self.parameters(): x += shift * torch.randn_like(x)
                return f
            if shift: L.Network.__init__, L.Table.__init__ = map(moved, real)
            text = io.StringIO()
            try:
                with Spy() as spy, contextlib.redirect_stdout(text):
                    L.learn(path, 4 if kind == "own" else 3, 0.001 if kind == "own" else 0.003333, 2, 50_000, [(0.1, 100, s) for s in SEEDS], passes=7, marks=(7,))
            finally: L.Network.__init__, L.Table.__init__ = real
            return spy, [float(x.split(",")[7]) for x in text.getvalue().split() if ",last," in x]
        L.CLIP = 0.2
        spy, at = labs(0); other, at2 = labs(1e-7)
        off = [far(a, b) for a, b in zip(mine.policy, spy.policy)]; self_off = [far(a, b) for a, b in zip(other.policy, spy.policy)]
        mine_at = [r[2] for r in rows if r[1] == 7]
        rel = max(abs(a / b - 1) for a, b in zip(mine_at, at)); rel2 = max(abs(a / b - 1) for a, b in zip(at2, at))
        say(f"{kind} against the lab's program, {name}", off[0] < 1e-7 and off[1] < 1e-4 and rel < max(1e-3, 10 * rel2),
            f"policies after passes 0 to 6 off by {' '.join(f'{x:.0e}' for x in off)}; the lab's program against itself with its start moved by 1e-7: {' '.join(f'{x:.0e}' for x in self_off)}; level after 7 passes off by {rel:.0e} (itself {rel2:.0e})")
        if kind == "own":
            _, o = new.options("x"); q = new.learn(L.Game(path), SEEDS, 7, o, exact, mixed)
            say(f"own is net on that file, {name}", q[0] == rows and torch.equal(q[1], p), "bit for bit")


def test_guard():
    """No mixed infoset, or only mixed ones: those columns stay empty, everything else is the same"""
    exact, mixed = reference_run(SHARP, 14)
    a, p = train(new, SHARP, "kind:own", 14, exact, mixed)
    for what, m, empty in (("none", mixed & False, (3, 5, 10)), ("all", mixed | True, (6,))):
        b, q = train(new, SHARP, "kind:own", 14, exact, m)
        same = all(x[k] == y[k] for x, y in zip(a, b) for k in (0, 1, 2, 7, 8, 9)) and torch.equal(p, q)
        say(f"guard, mixed infosets: {what}", same and all((x[k] is None) == (k in empty) for x in b for k in range(11)), f"training and the other columns the same bit for bit; empty: {', '.join(new.COLUMNS.split(',')[3:][k] for k in empty)}")
    real, out = new.mixed_infosets, WORK + "guard.csv"
    if os.path.exists(out): os.remove(out)
    new.mixed_infosets = lambda game, policy: real(game, policy) & False
    try:
        with contextlib.redirect_stdout(io.StringIO()): new.main(out, GAMES + SHARP + ".json", "1", "7", "net")
    finally: new.mixed_infosets = real
    head, row = (x.strip().split(",") for x in open(out)); row = dict(zip(head, row))
    say("guard, file", len(row) == len(head) == 15 and [k for k, v in row.items() if v == ""] == ["exact_at_mixed", "off_mixed", "step_mixed"], "the three cells are empty in the file")


def test_exact():
    """The exact update is exact.py's; the slow references are the separate sums"""
    for name in (SHARP, DUEL):
        game = L.Game(GAMES + name + ".json")
        a, b = old_exact.run(game, passes=250, keep=(200,)), new.run(game, passes=250, keep=(200,))
        say(f"exact update, {name}", torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2], "the same as exact.py's, bit for bit")
        uniform = game.legal.double() / game.legal.sum(1, keepdim=True); log = lambda x: x.clamp_min(1e-300).log()
        for ref in ("logs", "probs"):
            zero = new.run(game, passes=250, ref=ref, decay=0.0)
            seen = []; new.run(game, passes=250, ref=ref, seen=seen)
            off = []
            for n in (100, 200):
                f = log if ref == "logs" else (lambda x: x)
                s = 0.99 ** n * f(uniform) + sum(0.01 * 0.99 ** (n - t) * f(p) for t, p, _ in seen[:n])
                if ref == "logs": s = s.exp() * game.legal; s = s / s.sum(1, keepdim=True)
                off.append(far(seen[n - 1][2], s))
            last = far(seen[99][2], seen[99][1]); rel = max(abs(zero[2][t] / a[2][t] - 1) for t in a[2])
            say(f"exact update, averaged {ref}, {name}", max(off) < 1e-12 and rel < 1e-6 and last > 1e-4, f"off the separate sum by {max(off):.0e} (the last policy is {last:.1e} away); with decay 0 the levels are the usual ones within {rel:.0e}")
        lev = {k: new.run(game, ref=k)[2] for k in ("last", "mean")}
        f = lambda x: math.exp(sum(math.log(v) for t, v in x.items() if t > 800 and t % 7 == 0) / sum(t > 800 and t % 7 == 0 for t in x))
        stored = {x.split(",")[1]: x.strip().split(",")[3] for x in open(ANALYSIS + "/exact-mean.csv") if x.startswith(name + ",")}
        say(f"levels at 1,000, {name}", all(f"{f(lev[k]):.5e}" == stored[k] for k in lev), "last and mean reference as in exact-mean.csv, six digits")


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    for part in sys.argv[1:] or ["old", "line", "mean", "ema", "own", "guard", "exact"]: globals()["test_" + part]()
    print(f"{sum(RESULTS)} of {len(RESULTS)} hold"); print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(RESULTS))
