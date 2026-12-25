"""Topic 54: tests of what t45_learn.py has learned (`last_copy`, `keep_at`, `width`, `odd`), and of the games            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t54_tests.py [PART ...]        parts: off, last, keep, width, odd, often, games; all of them without a name

`odd` is the test topic 55 rests on. It notes every random number a run draws and every loss it computes, then plays the same games one by one from the game file, without the trainer's
tables: who sits where, who is odd, which leaf, the advantages decision by decision, and the loss of every minibatch as a mean over single decisions.
"""
import collections, json, math, os, struct, sys, time
sys.dont_write_bytecode = True
import torch
import t45_learn as new
import t45_tests as T
import t51_tests as V
from t45_tests import DUEL, SHARP, far, forward, load, reference_run, say
from t51_tests import Watch, go

L, M = new.L, new.M
COMMIT, GUARD = "c03aba3", "F:/claude-hdd-scratch/rust_mc_cfr-lab/t54/games/"


def test_off():
    """With the new settings off: against the trainer as topic 52 left it, bit for bit"""
    old = V.committed(COMMIT)
    texts = dict(T.OLD, ema="ref:ema", weights="ref:weights,window:3", tableema="kind:table,rate:0.03,ref:ema", mixednoise="noisy:mixed,kind:own,noise:2", games="games:3612", share="share:0.05,alpha:0.027",
                 fall="share:0.05,share_end:0.005,alpha_end:0.02,fall:12", avg="avg:0.9,avg_from:5", avg0="avg:0.9,avg_from:0,games:3612")
    exact, mixed = reference_run(SHARP, 14, 5); bad = []
    for k, text in texts.items():
        text = ",".join(filter(None, [text, "every:5"])); e1, e2 = {}, {}
        a, b, c = go(SHARP, text, 14, exact, mixed, old, end=e1), go(SHARP, text, 14, exact, mixed, end=e2), go(SHARP, text + ",last_copy:0,width:64,odd:0", 14, exact, mixed)
        if a[0] != b[0] or not torch.equal(a[1], b[1]) or not a[0] or a[0] != c[0] or not torch.equal(a[1], c[1]) or not all(map(torch.equal, e1["weights"], e2["weights"])): bad.append(k)
    say("off, 14 passes", not bad and "odd" not in old.DEFAULTS, f"{len(texts) - len(bad)} of {len(texts)} settings as the committed trainer, rows, policies and weights bit for bit, also with the three settings written out{'; not: ' + ', '.join(bad) if bad else ''}")
    for name, text in ((SHARP, "share:0.05,avg:0.99"), (DUEL, "kind:table,avg:0.99")):
        exact, mixed = reference_run(name, 301); k1, k2, a1, a2 = {}, {}, {}, {}
        a, b = go(name, text, 301, exact, mixed, old, keep=k1, kept_avg=a1), go(name, text, 301, exact, mixed, keep=k2, kept_avg=a2)
        same = a[0] == b[0] and torch.equal(a[1], b[1]) and list(k1) == list(k2) == [100, 200, 300] and list(a1) == list(a2) == [200, 300] and all(torch.equal(x[t], y[t]) for x, y in ((k1, k2), (a1, a2)) for t in x)
        say(f"off, 301 passes, {name}, {text}", same, "rows and both kinds of kept policies the same bit for bit")
    exact, mixed = reference_run(SHARP, 20, 10); g = L.Game(T.GAMES + SHARP + ".json"); start = [p.detach().clone() + 0.01 for p in L.Network(g, T.SEEDS).parameters()]
    a, b = (go(SHARP, "every:10", 20, exact, mixed, m, start=start) for m in (old, new))
    say("off, from given weights", a[0] == b[0] and torch.equal(a[1], b[1]), "bit for bit")


def test_last():
    """The reference the loss gets, pass by pass"""
    for text, share in (("", 0), ("share:0.05", 0.05), ("kind:table,rate:0.03", 0), ("ref:ema,decay:0.9", 0), ("ref:mean", 0)):
        exact, mixed = reference_run(SHARP, 26, 5); text = ",".join(filter(None, [text, "every:5"]))
        with Watch() as w: a = go(SHARP, text + ",last_copy:10", 26, exact, mixed)
        with Watch() as v: b = go(SHARP, text, 26, exact, mixed)
        g = L.Game(T.GAMES + SHARP + ".json"); uniform = g.legal.double() / g.legal.sum(1, keepdim=True)
        held = max(far(x, w.reference[10]) for x in w.reference[10:]); before = all(torch.equal(x, y) for x, y in zip(w.reference[:15], v.reference[:15]))
        other = min(far(w.reference[k], v.reference[k]) for k in range(15, 26)); early = [far(w.reference[k], w.reference[k - 1]) for k in (5, 10)]
        own = far(w.reference[10], (1 - share) * w.policy[10] + share * uniform) if "ref" not in text else 0
        rows = [x == y for x, y in zip(a[0], b[0]) if x[1] <= 14]
        say(f"last copy, {text}", held == 0 and before and min(early) > 1e-4 and other > 1e-4 and own < 1e-6 and all(rows) and len(rows) == 4 and a[0] != b[0],
            f"copies after passes 5 and 10{'' if 'ref' in text else ' (the second is the policy after pass 10' + (', with the share' if share else '') + ')'}, none after that; until pass 15 the run is the one without a limit")


def test_keep():
    exact, mixed = reference_run(SHARP, 110); k, ka = {}, {}; at = list(range(1, 111))
    with Watch() as w: a = go(SHARP, "avg:0.9,avg_from:20", 110, exact, mixed, keep=k, kept_avg=ka, keep_at=at)
    b = go(SHARP, "avg:0.9,avg_from:20", 110, exact, mixed, keep=(k2 := {}), kept_avg=(ka2 := {})); g = L.Game(T.GAMES + SHARP + ".json")
    level = {(s, t): x for s, t, x, *_ in a[0]}; average = {(x[0], x[1]): x[-1] for x in a[0]}
    levels = all(g.nash_conv(k[t][r]) == x for (s, t), x in level.items() for r in [T.SEEDS.index(s)]) and all(x is None or g.nash_conv(ka[t][T.SEEDS.index(s)]) == x for (s, t), x in average.items())
    off = 0.0
    for t in (20, 21, 33, 64, 109):                                         # passes that are no readings
        x = [0.9 ** (t - 20) * p for p in w.weights[20]]
        for s in range(21, t + 1): x = [p + 0.1 * 0.9 ** (t - s) * q for p, q in zip(x, w.weights[s])]
        off = max(off, far(ka[t], torch.softmax(torch.where(g.legal, forward(x, g.inputs.double()), -math.inf), 2)))
    say("keeping", a[0] == b[0] and torch.equal(a[1], b[1]) and list(k) == at and list(ka) == at[19:] and list(k2) == [100] and torch.equal(k[100], k2[100]) and torch.equal(ka[100], ka2[100]) and levels
        and max(far(k[t], w.policy[t]) for t in range(1, 110)) < 1e-6 and off < 1e-6, f"every pass kept, the run the same bit for bit; the kept policies have the readings' levels, are the network's after each pass, and the averaged ones are the separate sum (off {off:.0e})")
    go(SHARP, "avg:0.9,avg_from:20", 30, *reference_run(SHARP, 30), keep=(k3 := {}), kept_avg=(ka3 := {}), keep_at=[3, 21, 30]); say("keeping, a list", list(k3) == [3, 21, 30] and list(ka3) == [21, 30], "only the passes asked for")


def test_width():
    exact, mixed = reference_run(SHARP, 14); g = L.Game(T.GAMES + SHARP + ".json"); levels = []
    for width in (16, 64, 128):
        end = {}
        with Watch() as w: rows, last = go(SHARP, f"width:{width}", 14, exact, mixed, end=end)
        shapes = [tuple(x.shape[1:]) for x in end["weights"]]; n, i = g.A + 1, g.inputs.shape[1]
        torch.manual_seed(2); first = torch.nn.Linear(i, width).weight.T
        good = shapes == [(i, width), (width, width), (width, n), (1, width), (1, width), (1, n)] and torch.equal(w.weights[0][0][1], first.double()) and L.WIDTH == 64
        off = far(last, torch.softmax(torch.where(g.legal, forward([x.double() for x in end["weights"]], g.inputs.double()), -math.inf), 2)); levels.append(rows[-1][2])
        say(f"width {width}", good and off < 1e-6, f"two hidden layers of {width}, started as torch starts them, and the policy is theirs (off {off:.0e}); the constant is 64 again")
    say("width changes the run", len(set(levels)) == 3 and levels[1] == go(SHARP, "", 14, exact, mixed)[0][-1][2], "three levels, the one at 64 is the usual one")


# ---------------------------------------------------------------- odd opponents


class Notes:
    """Every number of torch.rand and torch.randperm that comes from a run's own generator, and every loss with what it was computed from"""

    def __enter__(self):
        self.real, self.random, self.losses = (torch.rand, torch.randperm, L.loss_of), collections.defaultdict(list), []
        def note(f, what):
            def g(*a, **k):
                x = f(*a, **k); self.random[what, id(k["generator"])].append(x.clone())
                return x
            return g
        def loss_of(game, model, old, reference, spread, alpha, *counts):
            loss = self.real[2](game, model, old, reference, spread, alpha, *counts)
            with torch.no_grad(): logits, values = model()
            self.losses.append(dict(policy=torch.softmax(torch.where(game.legal, logits, -math.inf), 2), values=values.clone(), reference=reference.exp() * game.legal, spread=spread.clone(), loss=loss.detach().clone(), counts=[x.clone() for x in counts]))
            return loss
        torch.rand, torch.randperm, L.loss_of = note(torch.rand, "rand"), note(torch.randperm, "perm"), loss_of
        return self

    def __exit__(self, *_):
        torch.rand, torch.randperm, L.loss_of = self.real


def single(x):
    """The trainer holds payoffs in single precision, also with double:1"""
    return struct.unpack("f", struct.pack("f", x))[0]


def one_by_one(g, policy, values, random, orders, sizes):
    """A pass from the game file: [(minibatch in round 1, in round 2, [(infoset, action, advantage, return)])] of every game, learners' decisions only"""
    A, n = g["actions"], len(g["player"])
    even = [[1 / len(g["legal"][i]) if a in g["legal"][i] else 0.0 for a in range(A)] for i in range(n)]
    def chances(odd):
        out = []
        for c, own in zip(g["chance"], g["own"]):
            for seat in (0, 1):
                for slot in own[seat]:
                    i, a = divmod(slot, A); c *= (policy[i][a] + even[i][a]) / 2 if seat == odd else policy[i][a]
            out.append(c)
        return out
    games, begin = [], 0
    for odd, size in zip((None, 0, 1), sizes):
        c = chances(odd); total = sum(c); where = [[0] * size for _ in orders]
        for round_, perms in enumerate(orders):
            for place, game in enumerate(perms[odd]): where[round_][game] = place * M // size
        for k in range(size):
            x, leaf = random[begin + k] * total, 0
            while leaf < len(c) - 1 and x >= c[leaf]: x -= c[leaf]; leaf += 1
            decisions = []
            for seat in (0, 1):
                if seat == odd: continue
                end = single(g["value"][leaf]) * (1 if seat == 0 else -1); later = 0.0; after = end; mine = []
                for slot in reversed(g["own"][leaf][seat]):
                    i, a = divmod(slot, A); later = after - values[i] + 0.95 * later; after = values[i]; mine.append((i, a, later, later + values[i]))
                decisions += mine
            games.append(([w[k] for w in where], decisions, odd, leaf))
        begin += size
    return games


def by_decision(minibatch, new_policy, old_policy, reference, values, spread, alpha):
    """PPO's loss with the pull as a plain mean over decisions; the value error without its constant, as in the trainer"""
    total = 0.0
    for i, a, adv, ret in minibatch:
        ratio = new_policy[i][a] / old_policy[i][a]
        gain = min(ratio * adv, min(max(ratio, 0.8), 1.2) * adv)
        pull = sum(p * math.log(p / q) for p, q in zip(new_policy[i], reference[i]) if p > 0)
        total += (alpha * pull - gain) / spread + 0.5 * ((values[i] - ret) ** 2 - ret ** 2)
    return total / len(minibatch)


def test_odd():
    for name, games, share, text in ((SHARP, 803, 0.25, "alpha:0.2,share:0.05"), (DUEL, 600, 0.5, "alpha:0.1"), (SHARP, 400, 1.0, "kind:table,rate:0.03"), ("h020-v", 640, 0.25, "")):
        path = (GUARD if name.startswith("h0") else T.GAMES) + name + ".json"; g = json.load(open(path)); game = L.Game(path); passes = 3
        _, o = new.options("x=" + ",".join(filter(None, [text, f"games:{games},odd:{share},double:1,every:1"]))); start = None
        if o["kind"] == "net":                                              # answers that differ from uniform play, or the odd half would hardly show
            start = [p.detach().double().clone() for p in L.Network(game, T.SEEDS).parameters()]; torch.manual_seed(3); start[2][:, :, :game.A] += 0.3 * torch.randn_like(start[2][:, :, :game.A])
        nothing = collections.defaultdict(lambda: game.legal.double() / game.legal.sum(1, keepdim=True))
        with Notes() as x: new.learn(game, T.SEEDS, passes, o, nothing, torch.zeros(game.NI, dtype=torch.bool), start=start)
        half = round(share * games / 2); sizes = [games - 2 * half, half, half]; generators = list(dict.fromkeys(k[1] for k in x.random)); off = spreads = counts = wrong = 0.0; even, clipped, learners, oddly = set(), 0, 0, 0
        for r, who in enumerate(generators):
            for t in range(passes):
                first = x.losses[32 * t]; old, v = first["policy"][r].tolist(), first["values"][r].tolist()
                perms = x.random["perm", who][6 * t:6 * t + 6]; assert [len(p) for p in perms] == 2 * sizes
                orders = [{odd: perms[3 * k + j].tolist() for j, odd in enumerate((None, 0, 1))} for k in (0, 1)]
                played = one_by_one(g, old, v, x.random["rand", who][t].tolist(), orders, sizes)
                every = [d for _, ds, _, _ in played for d in ds]; mean = sum(d[2] for d in every) / len(every)
                spread = math.sqrt(sum((d[2] - mean) ** 2 for d in every) / len(every)) + 1e-8; spreads = max(spreads, abs(first["spread"][r].item() / spread - 1)); learners += len(every)
                for k in range(32):
                    note = x.losses[32 * t + k]; mine = [d for where, ds, _, _ in played if where[k // 16] == k % 16 for d in ds]
                    p, ref = note["policy"][r].tolist(), note["reference"][r].tolist()
                    loss = by_decision(mine, p, old, ref, note["values"][r].tolist(), spread, o["alpha"]); off = max(off, abs(loss - note["loss"][r].item()))
                    clipped += sum(abs(p[i][a] / old[i][a] - 1) > 0.2 for i, a, _, _ in mine)
                    visits = [0] * game.NI
                    for i, *_ in mine: visits[i] += 1
                    counts = max(counts, max(abs(a - b) for a, b in zip(visits, note["counts"][2][r].tolist())))
                    for j, odd in enumerate((None, 0, 1)): even.add((j, sum(w[k // 16] == k % 16 and z == odd for w, _, z, _ in played)))
        shares = [sorted(n for j, n in even if j == i) for i in range(3)]
        good = off < 1e-12 and spreads < 1e-12 and counts == 0 and all(s[-1] - s[0] <= 1 for s in shares) and len(generators) == 2 and [sum(z == q for *_, z, _ in played) for q in (None, 0, 1)] == sizes
        say(f"odd, {name}, {share} of {games}, {text or 'net'}", good, f"{2 * passes * 32} minibatches played game by game: losses off by at most {off:.0e}, spreads by {spreads:.0e}, visits the same; {sizes} games of the three kinds, "
            f"{'/'.join('-'.join(map(str, sorted({s[0], s[-1]}))) for s in shares)} of them in a minibatch; {learners} learners' decisions, {clipped} clipped")
    bad = 0
    for text in ("odd:1.1", "odd:-0.1", "odd:0.25,noise:0", "odd:0.25,noise:2", "odd:0.25,noisy:mixed", "width:0", "last_copy:-1"):
        try: new.options("x=" + text)
        except ValueError: bad += 1
    say("nonsense is refused", bad == 7, "a share outside 0 to 1, odd seats without sampled games, no width, a pass before the first")


def test_often():
    """Many games: visits by place, against each place's reach written out from the tree, with the odd seats' half of uniform play and without"""
    game = L.Game(T.GAMES + SHARP + ".json"); g = json.load(open(T.GAMES + SHARP + ".json")); A, seeds = game.A, list(range(1, 21)); torch.manual_seed(3)
    start = [p.detach().clone() for p in L.Network(game, seeds).parameters()]; start[2][:, :, :A] += torch.randn_like(start[2][:1, :, :A]); [x.copy_(x[:1].clone()) for x in start]          # all runs play the same policy
    exact, mixed = reference_run(SHARP, 1); _, o = new.options("x=odd:0.25")
    with Notes() as x: new.learn(game, seeds, 1, o, exact, mixed, start=start)
    p = x.losses[0]["policy"][0].tolist(); seen = sum(n["counts"][2] for n in x.losses[:16]).double(); even = (game.legal.double() / game.legal.sum(1, keepdim=True)).tolist(); expected = {k: [0.0] * game.NI for k in ("right", "without the odd half", "odd decisions counted")}
    for odd, size in ((None, 37500), (0, 6250), (1, 6250)):
        for c, own in zip(g["chance"], g["own"]):
            a = b = c
            for seat in (0, 1):
                for slot in own[seat]: q = p[slot // A][slot % A]; b *= q; a *= (q + even[slot // A][slot % A]) / 2 if seat == odd else q
            for seat in (0, 1):
                for slot in own[seat]:
                    if seat != odd: expected["right"][slot // A] += size * a; expected["without the odd half"][slot // A] += size * b
                    expected["odd decisions counted"][slot // A] += size * a
    z = {k: ((seen.mean(0) - torch.tensor(e, dtype=torch.float64)) / (seen.std(0) / 20 ** 0.5)).abs().max().item() for k, e in expected.items()}
    say("odd, 50,000 games in 20 runs", z["right"] < 4 and min(z["without the odd half"], z["odd decisions counted"]) > 8, "visits by place: off the calculation by at most " + ", ".join(f"{v:.1f} standard errors ({k})" for k, v in z.items()))
    first = (game.before == A * game.NI) & (game.player == 0); mine = torch.stack([n["counts"][2][:, first].sum(1) for n in x.losses])
    say("odd, who learns", (mine[:16].sum(0) == 43750).all() and (mine[16:].sum(0) == 43750).all() and mine.min() >= 2733 and mine.max() <= 2736, f"player 1 learns from 43,750 of the 50,000 games in both rounds, {int(mine.min())} to {int(mine.max())} in a minibatch")
    exact, mixed = reference_run(SHARP, 205); t = time.process_time(); a = go(SHARP, "odd:0.25,share:0.05,last_copy:100,width:32,avg:0.99,avg_from:100", 205, exact, mixed); t = time.process_time() - t
    u = time.process_time(); b = go(SHARP, "share:0.05,last_copy:100,width:32,avg:0.99,avg_from:100", 205, exact, mixed); u = time.process_time() - u
    c = go(SHARP, "odd:0.25,share:0.05,last_copy:100,width:32,avg:0.99,avg_from:100", 205, exact, mixed)
    say("odd with everything else", a[0] == c[0] and torch.equal(a[1], c[1]) and a[0] != b[0] and all(map(math.isfinite, (x for r in a[0] for x in r if x is not None))), f"205 passes twice, the same bit for bit; {t / u:.2f} times the seconds of a run without odd seats")


def test_games():
    """NashConv and visits on the two-door game, by hand"""
    for name, h, v in (("h020", 0.2, 0), ("h-020", -0.2, 0), ("h070", 0.7, 0), ("h020-v", 0.2, 1e-5)):
        game = L.Game(GUARD + name + ".json"); worst = 0.0
        for a, x, y in ((1, 1, 0), (0.5, 0.5, 0.5), (0.9, 0.2, 0.7), (1, 1, 0.65), (0.3, 0, 1), (1, 1, 0.6)):          # goes to A, opens A, opens B
            p = torch.tensor([[0, 0, a, 1 - a], [x, 1 - x, 0, 0], [y, 1 - y, 0, 0]], dtype=torch.float64)
            to_a, to_b = 0.2 + h * (1 - x), 2 * y - 1                       # what the visitor gets at each door
            best_visitor = (1 - v) * max(to_a, to_b) + v * to_b; best_guard = (1 - v) * (a * min(0.2, 0.2 + h) - (1 - a)) - v
            worst = max(worst, abs(2 * game.nash_conv(p) - (best_visitor - best_guard)))
        say(f"NashConv by hand, {name}", worst < 1e-12, f"six policies, off by at most {worst:.0e} payoffs; at the solution with B open 65% of the time it is 0.1 for v = 0" if name == "h020" else f"six policies, off by at most {worst:.0e}")
    game = L.Game(GUARD + "h020.json"); say("one of them in full", abs(2 * game.nash_conv(torch.tensor([[0, 0, 1, 0], [1, 0, 0, 0], [0.65, 0.35, 0, 0]], dtype=torch.float64)) - 0.1) < 1e-12, "open A, B open 65%: the visitor could get 0.3 instead of 0.2")
    # v: with v = 0.02 the guard's visits at B that chance made, when the visitor never goes there
    g = json.load(open(GUARD + "h020-v.json")); assert g["chance"] == [0.99999] * 4 + [1e-5] * 2
    big = L.Game(GUARD + "h020-v.json"); big.chance = torch.tensor([0.98] * 4 + [0.02] * 2, dtype=torch.float64)
    start = [torch.zeros(20, 3, 4), torch.zeros(20, 3)]; start[0][:, 0, 2] = 40.0; _, o = new.options("x=kind:table")
    even = collections.defaultdict(lambda: big.legal.double() / big.legal.sum(1, keepdim=True))
    with Notes() as x: new.learn(big, list(range(1, 21)), 1, o, even, torch.zeros(3, dtype=torch.bool), start=start)
    n = sum(k["counts"][2] for k in x.losses[:16]); b = n[:, 2].double()
    say("chance sends visitors", (n[:, 0] + b == 50000).all() and (n[:, 1] == n[:, 0]).all() and abs(b.mean().item() - 1000) < 4 * math.sqrt(980 / 20) and 15 < b.std().item() < 50, f"at v = 0.02 the guard stands at B {b.mean():.0f} times a pass (1,000 expected, spread {b.std():.0f}, 31 expected), and the visitor decides nothing in those games")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["off", "last", "keep", "width", "odd", "often", "games"]: globals()["test_" + part]()
    print(f"{sum(T.RESULTS)} of {len(T.RESULTS)} hold"); print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(T.RESULTS))
