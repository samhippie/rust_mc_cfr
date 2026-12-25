"""Topic 52: tests of t52_learn.py before use            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t52_tests.py [PART ...]        parts: tree, play, rows, gradient, run, disguises, nash, folds, schedule, gauge, average, merged; all of them without a name. Started by `t52_runs.py test`

On the first check's two games, few rounds. What a run does is seen from outside, by wrapping the learner's methods.
"""
import collections, json, math, os, subprocess, sys, time
sys.dont_write_bytecode = True
import torch
import t52_learn as T
import t45_learn as N

L = T.L
HOME = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t52/"
KUHN, LEDUC = HOME + "games/kuhn_3.json", HOME + "games/leduc_ranks_4_cap_1.json"
LAB = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
RESULTS = []


def say(name, ok, text):
    RESULTS.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def far(a, b):
    return (a - b).abs().max().item()


def learner(path, text, seed=1, rough=0.0):
    """A learner and weights; `rough` moves them off the start, so that the policy depends on place and disguise"""
    l = T.Learner(T.Game(path), T.options(text), seed)
    w = l.net.start(seed)
    if rough:
        w = w + rough * torch.randn(len(w), generator=T.stream("rough", seed)).to(w)
    return l, w


def forward(l, w, x):
    """The network written out again"""
    at, p = 0, []
    d, h = l.x.shape[1] + T.DIM, l.o["width"]
    for a, b in ((d, h), (h, h), (h, l.game.A + 1), (1, h), (1, h), (1, l.game.A + 1)):
        p.append(w[at:at + a * b].double().reshape(a, b)); at += a * b
    assert at == len(w)
    x = x.double()
    for k in range(3):
        x = x @ p[k] + p[k + 3]
        if k < 2: x = x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    return x[:, :-1], x[:, -1]


def policy(l, w, infoset, disguise):
    """Probabilities and values at some places under one disguise each, by the code above"""
    logits, v = forward(l, w, torch.cat([l.x[infoset], disguise], 1))
    return torch.softmax(torch.where(l.game.legal[infoset], logits, -math.inf), 1), v


class Plain:
    """One game from its file, in plain Python: best answers by recursion"""

    def __init__(self, path):
        g = json.load(open(path))
        self.A, self.who, self.chance, self.pay, self.own, self.legal, self.before = (g[k] for k in ("actions", "player", "chance", "value", "own", "legal", "before"))
        self.next = collections.defaultdict(list)
        for i, b in enumerate(self.before): self.next[self.who[i], b].append(i)

    def nash_conv(self, q):
        x, total = [p for row in q.tolist() for p in row], 0.0
        for p in (0, 1):
            ends = collections.defaultdict(float)
            for c, v, own in zip(self.chance, self.pay, self.own):
                w = c * (v if p == 0 else -v)
                for s in own[1 - p]: w *= x[s]
                ends[own[p][-1] if own[p] else -1] += w
            worth = lambda slot: ends[slot] + sum(max(worth(i * self.A + a) for a in self.legal[i]) for i in self.next[p, slot])
            total += worth(-1)
        return total / 2


def test_tree():
    for path in (KUHN, LEDUC):
        g, raw = T.Game(path), json.load(open(path)); t, bad = raw["tree"], 0
        todo, seen = [(0, 1.0, ((), ()))], 0
        while todo:
            u, c, own = todo.pop(); i = t["infoset"][u]
            if i == -2:
                z = int(g.leaf[u]); seen += 1
                bad += abs(raw["chance"][z] / c - 1) > 1e-12 or [list(o) for o in own] != raw["own"][z]
                continue
            for k, v in enumerate(t["kids"][u]):
                if i == -1: todo.append((v, c * t["odds"][u][k], own))
                else:
                    a = raw["legal"][i][k]; p = raw["player"][i]; bad += int(g.child[u, a]) != v
                    todo.append((v, c, tuple(o + (i * g.A + a,) if q == p else o for q, o in enumerate(own))))
        say(f"tree, {g.name}", bad == 0 and seen == g.L, f"{seen} leaves with the chances and both players' actions of the old file, depth {g.depth}")


def test_play():
    """How often each leaf is reached, against each game's own chances under its disguise"""
    for path, n in ((KUHN, 60_000), (LEDUC, 30_000)):
        for one in (0, 1):
            l, w = learner(path, f"one:{one}", rough=0.3); g = l.game
            b = l.play(w, n, l.draws, l.masks)
            if one: want = n * g.reach(g.plan(policy(l, w, torch.arange(g.NI), l.only.expand(g.NI, -1))[0])); spread = 0.0
            else:
                want, one_reach = torch.zeros(g.L, dtype=torch.float64), []
                for k in range(0, n, 500):
                    d = b.disguise[k:k + 500]
                    q = policy(l, w, torch.arange(g.NI).repeat(len(d)), d.repeat_interleave(g.NI, 0))[0].view(len(d), g.NI, g.A); x = g.plans(q)
                    r = g.chance * x[:, g.last[0]] * x[:, g.last[1]]; want += r.sum(0); one_reach.append(r[:4])
                spread = far(one_reach[0][0], one_reach[0][1]) / one_reach[0][0].max().item()
            have = torch.bincount(b.leaf, minlength=g.L).double(); order = want.argsort(); cells = torch.zeros(g.L, dtype=torch.long)
            cells[order] = (want[order].cumsum(0) / max(20.0, n / 200)).long()                       # cells of at least 20 expected games
            m = int(cells.max()) + 1; e = torch.zeros(m, dtype=torch.float64).index_add_(0, cells, want); h = torch.zeros(m, dtype=torch.float64).index_add_(0, cells, have); ok = e > 5
            z = ((((h - e) ** 2 / e)[ok]).sum().item() - int(ok.sum())) / math.sqrt(2 * int(ok.sum()))
            say(f"play, {g.name}, one:{one}", abs(z) < 3.5 and abs(want.sum().item() / n - 1) < 1e-6 and (one or spread > 0.05), f"{n} games in {int(ok.sum())} cells of leaves: chi-square {z:+.1f} standard deviations from what chance gives" + ("" if one else f"; two disguises change a leaf's chance by up to {spread:.0%} of the largest"))


def test_rows():
    """Old probabilities, values, advantages and returns of every decision, by hand for 300 games"""
    for path in (KUHN, LEDUC):
        for one in (0, 1):
            l, w = learner(path, f"one:{one}", rough=0.3); g = l.game; b = l.play(w, 300, l.draws, l.masks); off = 0.0; at = 0
            find = {(int(x), int(s)): k for k, (x, s) in enumerate(zip(b.g + b.games * g.player[b.infoset], b.infoset))}
            for x in range(300):
                z = int(b.leaf[x])
                for p in (0, 1):
                    slots = [int(s) for s in g.slots[z + p * g.L] if s < g.A * g.NI]; pay = g.value[z].item() * (1 - 2 * p)
                    if not slots: continue
                    i = torch.tensor([s // g.A for s in slots]); q, v = policy(l, w, i, (l.only if one else b.disguise[x:x + 1]).expand(len(i), -1)); v = v.tolist() + [pay]
                    for k, s in enumerate(slots):
                        a = sum(0.95 ** (j - k) * ((v[j + 1]) - v[j]) for j in range(k, len(slots)))
                        r = find[x + p * 300, s // g.A]; at += 1
                        off = max(off, abs(b.adv[r].item() - a), abs(b.ret[r].item() - a - v[k]), abs(b.value[r].item() - v[k]), abs(b.old[r].exp()[s % g.A].item() - q[k, s % g.A].item()), abs(int(b.action[r]) - s % g.A))
            say(f"rows, {g.name}, one:{one}", off < 1e-5 and at == len(b.adv), f"{at} decisions: action, probability, value, advantage and return off by at most {off:.0e}")


def old_model(l, w):
    """t29_learn's network with the one disguise as inputs and these weights"""
    game = L.Game(PATH[l.game.name]); game.inputs = l.places.clone(); game.final = game.final.to(l.real); L.WIDTH = l.o["width"]
    m = L.Network(game, [1]); L.WIDTH = 64
    if l.real == torch.float64: m.double()
    m.x = l.places
    with torch.no_grad():
        for p, x in zip(m.parameters(), w.split([p.numel() for p in m.parameters()]), strict=True): p.copy_(x.view(p.shape))
    return game, m


PATH = {"kuhn:3": KUHN, "leduc:ranks=4:cap=1": LEDUC}


def test_gradient():
    """One disguise and the same games: the old trainer's loss and gradient, minibatch by minibatch. Then the new loss against itself written out by decision, with new disguises, too"""
    for path in (KUHN, LEDUC):
        for width in (64, 256):
            for real, line in (("double:1", 1e-12), ("double:0", 2e-5)):
                l, w = learner(path, f"one:1,old:1,width:{width},{real}", rough=0.2); b = l.play(w, 700, l.draws, l.masks)
                copy, now = (w + 0.1 * torch.randn(len(w), generator=T.stream(k)).to(w) for k in "ab"); toward = l.reference(copy, 0.05, b); game, m = old_model(l, now); worst = 0.0; clipped = 0
                _, copied = old_model(l, copy); logits, _ = copied(); reference = N.with_share(game, torch.log_softmax(torch.where(game.legal, logits.detach(), L.MASKED), 2), 0.05)
                old, v = l.table(w)
                adv, ret = (L.advantages if real == "double:0" else advantages64)(game, v.detach())
                for rows in l.minibatches(b):
                    leaves = b.leaf[b.g[rows].unique()]; weight = torch.bincount(leaves, minlength=game.L)[:, None].to(l.real)
                    parts = [x[None, 0] for x in N.sums(game, adv, ret, weight, l.real)]
                    a = L.loss_of(game, m, old.detach()[None], reference, b.spread[None], torch.tensor([0.1], dtype=l.real), *parts); ga = torch.cat([x.flatten() for x in torch.autograd.grad(a.sum(), list(m.parameters()))])
                    y = now.clone().requires_grad_(True); gb, = torch.autograd.grad(l.loss(y, b, rows, toward, 0.1), y); worst = max(worst, ((ga - gb).norm() / ga.norm()).item())
                    r = (l.on(now, b, rows)[0] - b.old[rows]).gather(1, b.action[rows, None]).exp(); clipped += ((r - 1).abs() > 0.2).double().mean().item() / 16
                say(f"gradient as the old trainer's, {l.game.name}, width {width}, {real}", worst < line, f"16 minibatches off by at most {worst:.0e} of the gradient; {clipped:.0%} of the ratios are clipped")
        for one in (0, 1):
            l, w = learner(path, f"one:{one},double:1", rough=0.2); b = l.play(w, 400, l.draws, l.masks); copy, now = (w + 0.1 * torch.randn(len(w), generator=T.stream(k)).to(w) for k in "ab"); toward = l.reference(copy, 0.05, b); worst = 0.0
            for rows in l.minibatches(b)[:4]:
                y = now.clone().requires_grad_(True); a = l.loss(y, b, rows, toward, 0.03); z = now.clone().requires_grad_(True); total = 0.0
                x = torch.stack([l.only[0] if one else b.disguise[b.g[r]] for r in rows]); logits, v = forward(l, z, torch.cat([l.x[b.infoset[rows]], x], 1)); kept, _ = policy(l, copy, b.infoset[rows], x); before, _ = policy(l, w, b.infoset[rows], x)
                for k, r in enumerate(rows):
                    legal = g_legal(l, b.infoset[r]); p = torch.softmax(logits[k, legal], 0); c = 0.95 * kept[k, legal] + 0.05 / len(legal); at = legal.index(int(b.action[r]))
                    ratio = p[at] / before[k, int(b.action[r])]; ad = b.adv[r]; gain = ratio * ad if ad * (ratio - 1) < 0.2 * ad.abs() else (1 + 0.2 * ad.sign()) * ad
                    total = total + (0.03 * (p * (p / c).log()).sum() - gain / b.spread + 0.5 * (v[k] - b.ret[r]) ** 2) / len(rows)
                ga, gb = torch.autograd.grad(a, y)[0], torch.autograd.grad(total, z)[0]; worst = max(worst, abs(a.item() / total.item() - 1), ((ga - gb).norm() / gb.norm()).item())
            say(f"new loss by hand, {l.game.name}, one:{one}", worst < 1e-11, f"pull not divided by the spread, share 5%: loss and gradient off by at most {worst:.0e}")


def g_legal(l, i):
    return l.game.legal[i].nonzero()[:, 0].tolist()


def advantages64(game, values):
    """t29_learn.advantages in double precision (its padding is single)"""
    v = torch.cat([values, torch.zeros(1, dtype=values.dtype)])[game.infosets]; adv, after, later = torch.zeros_like(v), torch.zeros(len(v), dtype=v.dtype), game.final
    for k in reversed(range(v.shape[1])):
        ok = game.valid[:, k]; a = later - v[:, k] + 0.95 * after; adv[:, k] = torch.where(ok, a, 0.0); after, later = torch.where(ok, a, after), torch.where(ok, v[:, k], later)
    return adv[game.valid], (adv + v)[game.valid]


def test_run():
    """Whole runs of 24 rounds against t45_learn.py, which gets the disguise as inputs: the same games (drawn its way), old loss, two passes, a share, a copy every 5 rounds, averaged weights"""
    for path, games in ((KUHN, 1000), (LEDUC, 1000)):
        l, w = learner(path, f"one:1,old:1,passes:2,double:1,games:{games},every:5,avg:0.9,avg_from:6"); rounds = 24
        def play(w, n, draws, masks):
            logp, v = l.table(w); ends = l.game.reach(l.game.plan(logp.double().exp())).cumsum(0)
            leaf = torch.searchsorted(ends, torch.rand(n, dtype=torch.float64, generator=draws) * ends[-1], right=True).clamp_max(l.game.L - 1); rows = torch.cat([leaf, leaf + l.game.L]); i = l.game.infosets[rows]
            return l.batch(leaf, None, torch.cat([logp, logp[:1]])[i], torch.cat([v, v[:1]])[i])
        l.play = play
        last, average, spreads, _ = l.train(w, rounds, lambda t: (0.1, 0.05), lambda t: 0.001 * (1 - 0.9 * (t - 1) / (rounds - 1)), avg_from=6)
        game = L.Game(path); game.inputs = l.places.float(); keep = torch.zeros(l.game.NI, dtype=torch.bool); keep[0] = True
        real_x = L.Network.forward; L.WIDTH = 64
        swap = L.advantages; L.advantages = advantages64
        _, o = N.options(f"x=games:{games},double:1,share:0.05,every:5,avg:0.9,avg_from:6"); end = {}
        try: rows, policies = N.learn(game, [1], rounds, o, collections.defaultdict(lambda: game.legal.double()), keep, end=end)
        finally: L.advantages = swap
        a, b = (torch.cat([p.flatten() for p in end[k]]) for k in ("weights", "avg")); start = l.net.start(1)
        say(f"whole run as the old trainer's, {l.game.name}", far(last, a) < 1e-6 and far(average, b) < 1e-6 and far(last, start) > 1e-2, f"{rounds} rounds, {rounds * 32} steps: the last weights differ by at most {far(last, a):.0e}, the averaged ones by {far(average, b):.0e}; the run moved them by up to {far(last, start):.2f}")


def test_disguises():
    for path in (KUHN,):
        for one in (0, 1):
            l, w = learner(path, f"one:{one},games:500,passes:1,gauge:1"); seen, rows, real, call = [], [], l.play, l.answer
            def play(*x):
                b = real(*x); seen.append(b); return b
            def answer(w, x, i):
                rows.append((x[:, -T.DIM:].clone(), i.clone())); return call(w, x, i)
            l.play, l.answer = play, answer
            l.train(w, 60, lambda t: (0.1, 0.05), lambda t: 1e-3, gauge=(10, 60))
            if one:
                say("one disguise", all((x == l.only).all() for x, _ in rows) and all(b.disguise is None for b in seen), f"every one of {sum(len(x) for x, _ in rows)} rows the network was asked about wears it")
                other = T.Learner(l.game, l.o, 2).only; say("one disguise, other seed", far(other, l.only) > 0.1, "another one")
                continue
            d = torch.cat([b.disguise for b in seen]); n = len(d); u = len({tuple(x) for x in d.tolist()}); hidden = {tuple(x) for x in l.unseen.tolist()}
            say("new disguises never repeat", u == n == 500 * 60 + 2 * 20 * 500, f"{u} different ones in {n} games, the gauge's among them")
            worn = {tuple(x) for y, _ in rows for x in y.tolist()}
            say("unseen disguises", len(hidden) == 64 and not hidden & worn and worn <= {tuple(x) for x in d.tolist()}, f"none of the 64 among the {len(worn)} the network has met"); say("their size", abs(d.mean().item()) < 0.01 and abs(d.std().item() - 1) < 0.01, f"mean {d.mean():.3f}, spread {d.std():.3f}")
            b = seen[0]; both = [set(l.game.player[b.infoset[b.g == g]].tolist()) for g in range(500)]
            by = {}
            for y, i in rows[:8]:
                for q, k in zip(y.tolist(), i.tolist()): by.setdefault(tuple(q), set()).add(int(l.game.player[k]))
            say("both players see the same one", sum(len(v) == 2 for v in by.values()) >= 400, f"in the first round's play {sum(len(v) == 2 for v in by.values())} of 500 disguises were met at decisions of both players (in {sum(len(v) == 2 for v in both)} games both decide)")
            a = T.Learner(l.game, T.options("one:0"), 1).masks.get_state(); b2 = T.Learner(l.game, T.options("one:0"), 2).masks.get_state(); say("seeds have their own", not torch.equal(a, b2), "streams")


def test_nash():
    """The score against best answers written out in plain Python, under every disguise"""
    for path, many in ((KUHN, 64), (LEDUC, 3)):
        for one in (0, 1):
            l, w = learner(path, f"one:{one}", rough=0.3); g, plain = l.game, Plain(path); q = l.policies(w); have = g.nash_convs(q); worst, own = 0.0, []
            for k in range(min(many, len(q))):
                p, _ = policy(l, w, torch.arange(g.NI), l.unseen[k:k + 1].expand(g.NI, -1)); own.append(plain.nash_conv(p)); worst = max(worst, abs(own[-1] / have[k].item() - 1))
            say(f"score, {g.name}, one:{one}", worst < 1e-5 and len(q) == (1 if one else 64), f"NashConv under {len(own)} disguise(s) off by at most {worst:.0e} of itself, from {min(own):.3f} to {max(own):.3f}")
    n = T.Notes(l, l.o); n.read("trunk", "", 1, "last", w, True); say("the mean goes into the table", abs(n.rows[0][5] / have.mean().item() - 1) < 1e-12 and abs(n.rows[0][6] / g.nash_convs(g.unfolded(q)).mean().item() - 1) < 1e-12, "plain and without the folds that can't be right")


def test_folds():
    """Amendment 17: the places against t51_unbeatable.py on six of topic 51's games, and what is taken out"""
    root = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t51/"; files = [root + f + "games/" + x for f in ("", "v2/") for x in sorted(x for x in os.listdir(root + f + "games") if "ranks_5_cap_3" in x)[:3]]
    code = ("import sys, json; src = open(sys.argv[1], encoding='utf-8').read(); assert src.rstrip().endswith('\\nmain()'); d = {'__file__': sys.argv[1], '__name__': 'x'}; exec(src.rstrip()[:-6], d); "
            "print(json.dumps([d['Game'](f).unbeatable(5).tolist() for f in sys.argv[2:]]))")
    theirs = json.loads(subprocess.run([LAB, "-B", "-c", code, os.path.dirname(os.path.abspath(__file__)) + "/t51_unbeatable.py", *files], check=True, capture_output=True, text=True, creationflags=0x40).stdout)
    mine = [T.sure_places(json.load(open(f))) for f in files]
    say("unbeatable hands", mine == theirs and all(sum(x) for x in mine), f"the same places as t51_unbeatable.py in {len(files)} of topic 51's games, {', '.join(str(sum(x)) for x in mine)} of {len(mine[0])} and {len(mine[-1])}")
    g, raw = T.Game(KUHN), json.load(open(KUHN)); x = raw["inputs"]; want = [x[i][2 + 2] == 1 and 0 in raw["legal"][i] for i in range(g.NI)]
    say("Kuhn: the king facing a bet", g.sure.tolist() == want and sum(want) == 2, "and nothing else")
    q = torch.softmax(torch.where(g.legal, torch.randn(3, g.NI, g.A, dtype=torch.float64), -math.inf), 2); h = g.unfolded(q); s = g.sure
    say("taken out", bool((h[:, s, 0] == 0).all()) and far(h.sum(2), torch.ones(3, g.NI, dtype=torch.float64)) < 1e-12 and torch.equal(h[:, ~s], q[:, ~s]) and bool((g.nash_convs(h) <= g.nash_convs(q)).all()), "the others scaled to 1, all other places untouched, NashConv no higher")


def test_schedule():
    """Branches against topic 49's text and code, for both branches and both parts"""
    l, w = learner(KUHN, "games:64,passes:1"); rounds = 30; w, average, _, _ = l.train(w, rounds, lambda t: (0.1, 0.05), lambda t: 1e-3, avg_from=5)
    state = dict(last=w, average=average, draws=l.draws.get_state(), masks=l.masks.get_state()); logs = {}
    for name in T.BRANCHES:
        b = logs[name] = dict(alpha=[], reference=[], play=[], luck=[], after=[], avg=[], rate=[]); loss, play, reference, train = T.Learner.loss, T.Learner.play, T.Learner.reference, T.Learner.train
        x = T.Learner(l.game, l.o, 1)
        def spy_loss(self, w, bb, rows, toward, alpha): b["alpha"].append(alpha); b["toward"] = toward; return loss(self, w, bb, rows, toward, alpha)
        def spy_play(self, w, n, draws, masks): b["play"].append(w.clone()); b["luck"].append((draws.get_state(), masks.get_state())); return play(self, w, n, draws, masks)
        def spy_reference(self, copy, share, bb):
            r = reference(self, copy, share, bb); p, _ = policy(self, copy, bb.infoset, bb.disguise[bb.g]); legal = self.game.legal[bb.infoset]; b["reference"].append((copy.clone(), far(r.double().exp() * legal, 0.95 * 0 + (1 - share) * p + share * legal / legal.sum(1, keepdim=True)), share)); return r
        def spy_train(self, w, rounds, schedule, rate, **k): b["rate"] += [rate(t) for t in range(1, rounds + 1)]; b.setdefault("start", []).append(w.clone()); r = train(self, w, rounds, schedule, rate, **k); b.setdefault("end", []).append((r[0].clone(), r[1].clone())); return r
        T.Learner.loss, T.Learner.play, T.Learner.reference, T.Learner.train = spy_loss, spy_play, spy_reference, spy_train
        try: T.branch(x, name, state, lambda part, t, w, a, s: (b["after"].append(w.clone()), b["avg"].append(a.clone())))
        finally: T.Learner.loss, T.Learner.play, T.Learner.reference, T.Learner.train = loss, play, reference, train
        ease = name == "pull+share"; want = [((0.1 + (0.02 - 0.1) * (t - 1) / 199, 0.05 * 0.1 ** ((t - 1) / 199)) if t < 200 else (0.02, 0.005)) if ease else (0.1, 0.05) for t in range(1, 201)] + [(0.02, 0.005) if ease else (0.1, 0.05)] * 100
        a, s = [b["alpha"][k] for k in range(0, 4800, 16)], [r[2] for r in b["reference"]]
        off = max(max(abs(p - q[0]) for p, q in zip(a, want)), max(abs(p - q[1]) for p, q in zip(s, want))); same = all(len(set(b["alpha"][k:k + 16])) == 1 for k in range(0, 4800, 16))
        say(f"{name}: pull and share", len(a) == len(s) == 300 and same and off < 1e-15 and max(r[1] for r in b["reference"]) < 1e-6, f"300 rounds off topic 49's by {off:.0e}; the reference is the copy with the share, off by {max(r[1] for r in b['reference']):.0e}")
        copies = [r[0] for r in b["reference"]]; first = b["start"][0]; second = b["start"][1]
        run = first.double().clone()
        for x in b["after"][:200]: run = 0.99 * run + 0.01 * x.double()
        run2 = second.double().clone()
        for x in b["after"][200:]: run2 = 0.99 * run2 + 0.01 * x.double()
        good = [torch.equal(first, average), all(torch.equal(c, average) for c in copies[:100]), all(torch.equal(c, b["after"][99]) for c in copies[100:200]), far(second.double(), run) < 1e-6, all(torch.equal(c, second) for c in copies[200:]), torch.equal(b["play"][0], average), torch.equal(b["play"][200], second), far(b["avg"][-1].double(), run2) < 1e-6]
        say(f"{name}: restarts and copies", all(good), f"begins at the trunk's average (also the first copy), copies its own policy after round 100, begins again at its own average (off a separate sum by {far(second.double(), run):.0e}), also the copy: {good.count(True)} of 8")
        say(f"{name}: the rate", set(b["rate"]) == {1e-3 * 0.1} and len(b["rate"]) == 300, "stays at the trunk's last, 0.0001")
        step = (b["after"][0] - first).abs().max().item(), (b["after"][200] - second).abs().max().item()
        say(f"{name}: Adam begins anew", all(0.5e-4 < s < 17 * 1.05e-4 for s in step), f"in the first round of each part no weight moves by more than {max(step):.1e} (16 steps)")
    same = all(torch.equal(x, y) for p, q in zip(logs["keep"]["luck"], logs["pull+share"]["luck"]) for x, y in zip(p, q)); say("both branches see the same random numbers", same and torch.equal(logs["keep"]["luck"][0][0], state["draws"]) and torch.equal(logs["keep"]["luck"][0][1], state["masks"]), "in all 300 rounds, going on from the trunk's")
    say("and part ways only by the easing", torch.equal(logs["keep"]["after"][0], logs["pull+share"]["after"][0]) and far(logs["keep"]["after"][150], logs["pull+share"]["after"][150]) > 1e-4, "the first round, with nothing eased yet, is the same bit for bit")


def test_gauge():
    for one in (0, 1):
        for path in (KUHN, LEDUC):
            l, w = learner(path, f"one:{one},games:200,passes:4"); a = l.train(w, 12, lambda t: (0.1, 0.05), lambda t: 1e-3); kept = {}
            m, w2 = learner(path, f"one:{one},games:200,passes:4"); real, plays = m.measure, []
            def measure(old, new, b, t): kept[t] = (old.clone(), new.clone(), b); return real(old, new, b, t)
            play = m.play; m.play = lambda *x: plays.append((x[0].clone(), play(*x))) or plays[-1][1]
            m.measure = measure; b = m.train(w2, 12, lambda t: (0.1, 0.05), lambda t: 1e-3, gauge=(12,)); same = torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]
            (t, own, other, n, k), = b[3]; old, new, batch = kept[12]; others = [x for _, x in plays[12:]]; good = all(torch.equal(p, old) for p, _ in plays[12:]) and sum(x.games for x in others) == 4000
            def by_hand(parts):
                adv = torch.cat([x.adv for x in parts]).double(); i = torch.cat([x.infoset for x in parts]); act = torch.cat([x.action for x in parts])[:, None]; d = torch.cat([m.only.expand(len(x.adv), -1) if one else x.disguise[x.g] for x in parts])
                p, q = policy(m, old, i, d)[0].gather(1, act)[:, 0], policy(m, new, i, d)[0].gather(1, act)[:, 0]; return ((q / p - 1) * (adv - adv.mean()) / adv.std(correction=0)).mean().item()
            x, y = by_hand([batch]), by_hand(others)
            say(f"gauge, {m.game.name}, one:{one}", same and good and abs(own / x - 1) < 1e-3 and abs(other / y - 1) < 2e-2 and n == len(batch.adv) and k == sum(len(z.adv) for z in others), f"own {own:.4f} (by hand {x:.4f}), other {other:.4f} ({y:.4f}) on 200 and 4,000 games; the run is the same bit for bit without it")


def test_average():
    l, w = learner(KUHN, "games:100,passes:1"); seen = []; last, average, _, _ = l.train(w, 40, lambda t: (0.1, 0.05), lambda t: 1e-3, avg_from=10, reading=lambda t, w, a, s: seen.append((w.double().clone(), None if a is None else a.clone())))
    x = seen[9][0].clone()
    for t in range(10, 40): x = 0.99 * x + 0.01 * seen[t][0]
    say("averaged weights", far(x, average.double()) < 1e-6 and all(a is None for _, a in seen[:9]) and torch.equal(seen[9][1].double(), seen[9][0]) and far(average, last) > 1e-3, f"from round 10 on, 0.99 a round: off the separate sum by {far(x, average.double()):.0e}")
    seen.clear(); _, average, _, _ = l.train(w, 40, lambda t: (0.1, 0.05), lambda t: 1e-3, copy=w, reading=lambda t, w, a, s: seen.append(w.double().clone())); fresh = (average.double() - 0.99 ** 40 * w.double()) / (1 - 0.99 ** 40); x = sum(0.99 ** (39 - t) * seen[t] for t in range(40)) / sum(0.99 ** k for k in range(40))
    say("`fresh`", far(x, fresh) < 1e-5, f"the average without the starting weights, off by {far(x, fresh):.0e}")
    a, b = (learner(LEDUC, "games:200,passes:1", seed=3) for _ in "ab"); x, y = (l.train(w, 15, lambda t: (0.1, 0.05), lambda t: 1e-3) for l, w in (a, b)); say("twice the same", torch.equal(x[0], y[0]), "bit for bit")


def test_merged():
    for path in (KUHN, LEDUC):
        g = T.Game(path); q = [torch.softmax(torch.where(g.legal, 2 * torch.randn(2, g.NI, g.A, dtype=torch.float64, generator=T.stream(k)), -math.inf), 2) for k in "ab"]; mix = T.mixture(g, q); off = 0.0
        for d in range(2):
            for i in range(g.NI):
                reach = []
                for x in q:
                    r, b = 1.0, int(g.before[i])
                    while b < g.A * g.NI: r *= x[d, b // g.A, b % g.A].item(); b = int(g.before[b // g.A])
                    reach.append(r)
                off = max(off, far(mix[d, i], sum(r * x[d, i] for r, x in zip(reach, q)) / sum(reach)))
        ev = g.plans(mix) - (g.plans(q[0]) + g.plans(q[1])) / 2
        say(f"both seeds' policies averaged, {g.name}", off < 1e-12 and ev.abs().max() < 1e-12, f"weighted by the player's own reach, off by {off:.0e}; every plan is the mean of the two; under each disguise by itself")
        one = torch.stack([torch.tensor(g.nash_conv(x), dtype=torch.float64) for x in mix]); say("many at once", far(one, g.nash_convs(mix)) < 1e-14, "NashConv as one by one")


if __name__ == "__main__":
    begun = time.time()
    for part in sys.argv[1:] or ["tree", "play", "rows", "gradient", "run", "disguises", "nash", "folds", "schedule", "gauge", "average", "merged"]: globals()["test_" + part]()
    print(f"{sum(RESULTS)} of {len(RESULTS)} hold, {time.time() - begun:.0f} s"); print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(RESULTS))
