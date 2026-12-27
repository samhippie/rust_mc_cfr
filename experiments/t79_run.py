"""Topic 79: tests and trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t79_run.py pin                 this folder's t79_learn.py -> t79/bin beside the older trainers' pinned files, with their hashes. Refused once a try, gate or part is there
    python t79_run.py test [bits] [company] [losses] [tries]      the tests that must hold before anything counts (below); each is noted in HOME/tests/tested.json
    python t79_run.py swing               W's aim as a table on the gate's four dice games, exact worths: both seats at once, and in turn. Says whether W learns in turn -> HOME/swing.json
    python t79_run.py tries F|B|W         the tries on the two used games -> HOME/tries
    python t79_run.py gate F|B [ARM ...]  the gates -> HOME/gates; the arms with their chosen sizes, for example F-0.045 W-0.1 X-0.1 or B-0.003-4. B's has one seed (amendment 10)
    python t79_run.py main ARM ...        the main part with the arms named, dice games first, and in them the piece with P (topic 82 waits for it); `dice` or `cards` before them restricts it. S and tS stand for the pulls named in
                                          t79_core.py. Tables of S and F get one seed
    python t79_run.py left                core-seconds by kind of part

Every stage skips what is there and can be stopped at any time (or by HOME/STOP before the next piece). It prints no result but the tests' and the swing's; t79_read.py reads.
A PIECE is one game with the arms that can be trained side by side (TOGETHER): they cost a fifth less than one after the other and come out bit for bit the same (test 2). Every arm gets its own files. A stop loses one piece.

TESTS. (1) P, S1, S2 and the table bit for bit as earlier topics stored them, to pass 300 (tables 100). (2) F, W and W* at size 0 are P bit for bit; B and W alone the same as in company. (3) B's first gradient on the moves' network is P's without its value part, given the same values.
(4) The losses of F and B written out decision by decision, network and table, off the old play. (5) W: over many draws the mean of the tried worths is the exact worth at each place, to the expected noise; all moves of a decision have the
same number of tries. (6) First steps of F, W and W* by place and move -> HOME/tests/push-*.json, which t79_push.py compares with the analysis session's push.py.
"""

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t79_core as K
from t79_core import C

BITS_WITH = "t79_learn-97fb1e83.py"                                         # in HOME/tests; one line has changed since, for arms with different rates side by side
TOOK = K.HOME / "took.jsonl"
SIZES = {"F": ["F-0.0225", "F-0.045", "F-0.09"], "B": ["B-0.003-1", "B-0.003-4", "B-0.01-4"], "W": ["W-0.03", "W-0.1", "W-0.3"]}
PRICE = {"net": 90, "B": 160, "W": 120, "table": 45}                        # core-seconds of a part of 1,000 passes with two seeds: guesses, replaced by measured ones


def together(arm):
    """Arms with the same letter can share a piece"""
    return "table" if arm.startswith("t") else "B" if arm.startswith("B") else "W" if arm[0] in "WX" else "net"


def SEEDS_OF(game, arm):                                                    # noqa: N802
    return (1,) if arm.startswith("t") and arm != "tP" else K.SEEDS         # amendment 10


def learner():
    """The pinned trainer"""
    for line in (K.BIN / "sha256.txt").read_text().splitlines():
        h, name = line.split(" *")
        assert C.sha(K.BIN / name) == h, name
    sys.path.insert(0, str(K.BIN))
    import t79_learn as T
    assert Path(T.__file__).resolve().parent == K.BIN.resolve()
    return T


TURN = C.Turn()


def pause(t):
    """At the beginning of every pass: the lock is let go for a moment about every minute"""
    if TURN.held and time.time() - TURN.begun > 55:
        TURN.end()
        TURN.piece(50)


def price(kind, runs, passes):
    have = [r for r in map(json.loads, TOOK.read_text().splitlines()) if r["kind"] == kind and r["runs"] == runs] if TOOK.exists() else []
    return (have[-1]["cpu"] / have[-1]["passes"] if have else PRICE[kind] / 1000 * (0.4 + 0.3 * runs)) * passes


def train(T, folder, game, arms, passes=K.PASSES, more="", start=None, seeds=None, tag=""):
    """The arms of one game that aren't there yet, in pieces. more: settings beside the arms' own; start: the stem whose last weights all begin with; tag: behind the files' names"""
    assert game not in C.HELD
    for kind in dict.fromkeys(map(together, arms)):
        todo = [a for a in arms if together(a) == kind and not K.there(K.stem(folder, game, a + tag))]
        if not todo:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        runs = [list(seeds(game, a) if seeds else K.SEEDS) for a in todo]
        TURN.piece(price(kind, sum(map(len, runs)), passes))
        begun, wall = time.process_time(), time.time()
        T.train([str(K.stem(folder, game, a + tag)) for a in todo], str(K.file(game)), runs, passes, [",".join(filter(None, [K.setting(a), more])) for a in todo], None if start is None else T.torch.load(f"{start}.pt")["weights"],
                str(K.tree(game)) if kind == "W" else None, 0, pause, [dict(arm=a, start=None if start is None else str(start)) for a in todo])
        took = time.process_time() - begun
        what = f"{folder.name}/{C.file_of(game)}: {' '.join(a + tag for a in todo)}"
        C.note(what)
        with open(TOOK, "a") as f:
            f.write(json.dumps(dict(kind=kind, family=K.family_of(game), runs=sum(map(len, runs)), passes=passes, cpu=round(took, 1), part=what)) + "\n")
        print(f"  {time.strftime('%H:%M:%S')} {what}: {took:.0f} core-seconds, {time.time() - wall:.0f} s; {C.spent():.0f} in all", flush=True)


def kept(s):
    """{(who, seed, pass): the policy's bytes}"""
    j, b = json.loads(Path(f"{s}.json").read_text()), Path(f"{s}.f64").read_bytes()
    n = 8 * j["infosets"] * j["actions"]
    assert len(b) == n * len(j["index"])
    return {tuple(k): b[i * n:(i + 1) * n] for i, k in enumerate(j["index"])}


# ---------------------------------------------------------------- stages


def pin():
    if any(x.exists() for x in (K.TRIES, K.GATES, K.PARTS)):
        sys.exit("something has been trained with the pinned files; they stay")
    K.BIN.mkdir(parents=True, exist_ok=True)
    names = ("t29_learn.py", "t45_learn.py", "t76_learn.py", "t79_learn.py")
    for n in names[:3]:
        shutil.copyfile(C.DATA / "t76/bin" / n, K.BIN / n)
    shutil.copyfile(Path(__file__).resolve().parent / names[3], K.BIN / names[3])
    for n in names[:2]:
        assert C.sha(K.BIN / n) == C.sha(C.BIN / n), n                      # topic 72's, 69's and 61's trainers are these, too
    C.write(K.BIN / "sha256.txt", "".join(f"{C.sha(K.BIN / n)} *{n}\n" for n in names))
    print((K.BIN / "sha256.txt").read_text(), end="")


def tests(*which):
    T, ok, record = learner(), [], K.TESTS / "tested.json"
    torch, L, N, M = T.torch, T.L, T.N, T.M

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)
    for what, do in (("bits", test_bits), ("company", test_company), ("losses", test_losses), ("tries", test_tries)):
        if not which or what in which:
            n = len(ok)
            do(T, say, torch, L, N, M)
            TURN.end()
            have = json.loads(record.read_text()) if record.exists() else {}
            C.write(record, json.dumps(have | {what: dict(go=all(ok[n:]), tests=len(ok) - n, sha=C.sha(K.BIN / "t79_learn.py"))}, indent=1))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def test_company(T, say, torch, L, N, M):
    test_bits(T, say, torch, L, N, M, False)


def test_bits(T, say, torch, L, N, M, stored=True):
    """1 and the first half of 2; stored=False: the second half, and the pinned trainer against the version that `bits` was run with"""
    import ctypes
    import importlib.util

    def raw(p):
        p = p.contiguous()
        return ctypes.string_at(p.data_ptr(), 8 * p.numel())

    def run(game, texts, stop):
        g = L.Game(str(K.file(game)))
        TURN.piece(0.06 * stop * len(texts))
        begun = time.process_time()
        x = T.learn(g, [1, 2] * len(texts), 1000, [T.options(y) for y in texts for _ in (1, 2)], None, T.Tree(str(K.tree(game)), g) if "tries" in texts[0] else None, stop, pause)
        return x, 1000 * (time.process_time() - begun) / stop

    def same(x, k, old):
        """The policies of arm k that both have"""
        b, n, good = kept(old), 0, True
        for who in ("net", "avg"):
            for t, p in x[who].items():
                for r, s in enumerate((1, 2)):
                    if (who, s, t) in b:
                        n, good = n + 1, good and raw(p[2 * k + r]) == b[who, s, t]
        return good, n
    cards, dice, first = K.USED["cards"], K.USED["dice"], K.GATE["dice"][0]
    for game, arms, stop in ((cards, ("P", "S1", "turned:0"), 300), (dice, ("P", "turned:0"), 300), (first, ("P", "S2"), 300), (cards, ("tP", "tS1"), 100), (dice, ("tP",), 100), (first, ("tP", "tS2"), 100),
                             (cards, ("tries:0", "tries:0,exact:1"), 100), (dice, ("tries:0", "tries:0,exact:1"), 100), (cards, ("tries:0,turns:1",), 100)) if stored else ():
        x, ms = run(game, [a if ":" in a else K.setting(a) for a in arms], stop)
        for k, a in enumerate(arms):
            old = K.stored(game, "P" if ":" in a else a)
            good, n = same(x, k, old)
            say(f"{a}, {K.family_of(game)}", good and n == {300: 10, 100: 2}[stop], f"{n} policies to pass {stop}, last and averaged weights, {'bit for bit' if good else 'NOT the same'} as {old.relative_to(C.DATA).as_posix()}")
        print(f"     {ms:.0f} ms a pass for {2 * len(arms)} runs side by side", flush=True)
    if stored:
        return
    spec = importlib.util.spec_from_file_location("t79_before", K.TESTS / BITS_WITH)
    before = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(before)
    for arms in (("P", "S2", "F-0.045"), ("W-0.1", "X-0.1"), ("tP", "tS1", "tF-0.045")):
        TURN.piece(20)
        both = []
        for m in (before, T):
            g = L.Game(str(K.file(dice)))
            both.append(m.learn(g, [1, 2] * len(arms), 1000, [m.options(K.setting(a)) for a in arms for _ in (1, 2)], None, m.Tree(str(K.tree(dice)), g) if "W" in arms[0] else None, 15)["moved"])
        say(f"{', '.join(arms)}, dice", both[0] == both[1], f"15 passes, the pinned trainer as {BITS_WITH}, with which `bits` was run: every pass's KL the same to the last digit")
    for arms in (SIZES["B"], SIZES["W"]):
        x, ms = run(dice, [K.setting(a) for a in arms], 20)
        for k in (0, 2):
            y, alone = run(dice, [K.setting(arms[k])], 20)
            good = [m[3:] for m in x["moved"] if m[0] in (2 * k, 2 * k + 1)] == [m[3:] for m in y["moved"]]
            say(f"{arms[k]}, dice", good, f"20 passes in the company of the other two sizes and alone: every pass's KL {'the same to the last digit' if good else 'NOT the same'}; {ms:.0f} ms a pass for six runs, {alone:.0f} for two")


def test_losses(T, say, torch, L, N, M):
    cards, dice = K.USED["cards"], K.USED["dice"]
    # 3: B's first gradient without luck
    for game in (cards, dice):
        TURN.piece(10)
        g = L.Game(str(K.file(game)))
        g.final, model, alpha = g.final.float(), T.Two(g, [1, 2]), torch.full((2,), 0.045)
        with torch.no_grad():
            logits, v = model()
        old = torch.log_softmax(torch.where(g.legal, logits, L.MASKED), 2)
        toward = N.with_share(g, torch.log_softmax(torch.where(g.legal, 0.0, L.MASKED), 1).repeat(2, 1, 1), 0.05)
        batch, spread = [], []
        for r in range(2):
            b, s = M.counted(g, v[r], (g.reach(g.plan(old[r].double().exp())) * N.BATCH).float())
            batch.append(b)
            spread.append(s)
        batch, spread = [torch.stack(x, 1)[0] for x in zip(*batch)], torch.stack(spread)
        L.CLIP = 1e9
        b = torch.autograd.grad(T.loss_of(g, *model(), old, toward, spread, alpha, batch, None, torch.tensor([4.0, 4.0])).sum(), model.nets()[0], allow_unused=True)
        L.CLIP = 0.2
        plain = L.Network(g, [1, 2])
        start = all(torch.equal(p, q) for p, q in zip(plain.parameters(), model.nets()[0]))
        p = torch.autograd.grad(T.loss_of(g, plain()[0], v, old, toward, spread, alpha, batch).sum(), list(plain.parameters()))      # P's network, but the values are given: no value part reaches its weights
        flat = [torch.cat([x.flatten() for x in y]) for y in (b, p)]
        off = float((flat[0] - flat[1]).norm() / flat[1].norm())
        say(f"B's first gradient, {K.family_of(game)}", start and off < 1e-5, f"the moves' network starts as P's and its gradient differs from P's policy part by {off:.1e} of its size")
    # 4: decision by decision
    for game in (cards, dice):
        TURN.piece(10)
        g = L.Game(str(K.file(game)))
        g.final = g.final.float()
        for kind in (L.Table, L.Network, T.Two):
            for name, turned, brake in (("F", 0.07, None), ("B", None, 1.7)):
                if (kind is T.Two) != (name == "B"):
                    continue
                L.CLIP = 0.2 if brake is None else 1e9
                model = kind(g, [1, 2])
                torch.manual_seed(5)
                with torch.no_grad():
                    for p in model.parameters():
                        p += 0.3 * torch.randn_like(p)
                logits, values = (x.detach() for x in model())
                old = torch.log_softmax(torch.where(g.legal, logits + 0.4 * torch.randn_like(logits), L.MASKED), 2)
                reference = N.with_share(g, torch.log_softmax(torch.where(g.legal, torch.randn_like(logits), L.MASKED), 2), 0.05)
                spread, alpha, parts, plain = torch.tensor([0.37, 0.52]), torch.tensor([0.1, 0.4]), [], []
                logits, v = model()
                for r in range(2):
                    leaves = torch.multinomial(g.reach(g.plan(old[r].double().exp())), 700, replacement=True)
                    adv, ret = L.advantages(g, values[r])
                    parts.append(L.sums(g, adv, ret, torch.bincount(leaves, minlength=g.L).float()[:, None]))
                    total, count = torch.zeros(()), 0
                    LP = [torch.log_softmax(logits[r, i, g.legal[i]], 0) for i in range(g.NI)]      # over the legal moves alone, place by place
                    for z in leaves.tolist():
                        for d in (g.d_leaf == z).nonzero()[:, 0].tolist():
                            i, slot = int(g.d_infoset[d]), int(g.d_slot[d])
                            moves = g.legal[i].nonzero()[:, 0]
                            lp, ref, was = LP[i], reference[r, i, moves], old[r, i, moves]
                            k = int((moves == slot - i * g.A).nonzero())
                            ratio, a = (lp[k] - was[k]).exp(), adv[d]
                            gain = torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a) if brake is None else ratio * a
                            pull = alpha[r] * (lp.exp() * (lp - ref)).sum()
                            if turned:
                                pull = pull + turned * (ref.exp() * (ref - lp)).sum()
                            if brake:
                                pull = pull + brake * (lp.exp() * (lp - was)).sum()
                            total = total + (pull - gain) / spread[r] + 0.5 * ((v[r, i] - ret[d]) ** 2 - ret[d] ** 2)
                            count += 1
                    plain.append(total / count)
                found = [T.loss_of(g, logits, v, old, reference, spread, alpha, [torch.stack(x, 1)[0] for x in zip(*parts)], turned, brake), torch.stack(plain)]
                a, b = (torch.cat([y.flatten() for y in torch.autograd.grad(x.sum(), list(model.parameters()), retain_graph=True, allow_unused=True) if y is not None]) for x in found)
                off, apart = float((a - b).norm() / b.norm()), float((found[0] - found[1]).detach().abs().max())
                say(f"{name} by decisions, {kind.__name__}, {K.family_of(game)}", off < 1e-4 and apart < 1e-4 * float(found[1].detach().abs().max().clamp_min(1)), f"losses {[round(x, 5) for x in found[0].tolist()]} and {[round(x, 5) for x in found[1].tolist()]}, gradients differ by {off:.1e}")
        L.CLIP = 0.2


def tree_reach(tree, policy, torch):
    """How likely each state is"""
    each, x = torch.where(tree.slot >= 0, policy.reshape(-1)[tree.slot], tree.chance).tolist(), [0.0] * len(tree.kind)
    x[0], first, many, child = 1.0, tree.first.tolist(), tree.many.tolist(), tree.child.tolist()
    for u in range(len(x)):
        for e in range(first[u], first[u] + many[u]):
            x[child[e]] = x[u] * each[e]
    return x


def test_tries(T, say, torch, L, N, M):
    """5: the tries' worths; 6: first steps for t79_push.py"""
    cards, dice, first = K.USED["cards"], K.USED["dice"], K.GATE["dice"][0]
    for game, start in ((cards, K.stored(cards, "P")), (dice, K.stored(dice, "P")), (first, K.stored(first, "P"))):
        g = L.Game(str(K.file(game)))
        tree, model, draw = T.Tree(str(K.tree(game)), g), L.Network(g, [1, 2]), torch.Generator().manual_seed(5)
        with torch.no_grad():
            for p, w in zip(model.parameters(), torch.load(f"{start}.pt")["weights"]):
                p.copy_(w)
            logits, v = model()
        policy = torch.softmax(torch.where(g.legal, logits[0], L.MASKED).double(), 1)
        q = sum(N.values(g, policy, p)[0] * (g.player == p)[:, None] for p in (0, 1))
        exact = (policy * q).sum(1)
        n = (g.reach(g.plan(policy)) * 49880).float()
        # what a try should give, worked out state by state: mean, mean square and mean cube, a state by its visits
        reach, power = tree_reach(tree, policy, torch), [torch.zeros(g.NI * g.A, dtype=torch.float64) for _ in range(3)]
        came, each = torch.zeros(g.NI, dtype=torch.float64), torch.where(tree.slot >= 0, policy.reshape(-1)[tree.slot], tree.chance).tolist()
        first_, many, child, kind = tree.first.tolist(), tree.many.tolist(), tree.child.tolist(), tree.kind.tolist()
        for p in (0, 1):
            x = [[0.0] * len(kind) for _ in range(3)]                       # a try that stands at this state: its mean, mean square, mean cube
            for u in range(len(kind) - 1, -1, -1):                          # children come after their parents
                edges = range(first_[u], first_[u] + many[u])
                if kind[u] == 0:
                    known = float(g.value[tree.leaf[u]]) * (1 - 2 * p)
                elif kind[u] == 2 + p:
                    i, w = int(tree.infoset[u]), float(reach[u])
                    came[i] += w
                    for e in edges:
                        for k in range(3):
                            power[k][tree.slot[e]] += w * x[k][child[e]]
                    known = float(exact[i])
                else:
                    known = None
                for k in range(3):
                    x[k][u] = known ** (k + 1) if known is not None else sum(each[e] * x[k][child[e]] for e in edges)
        one, two, three = (x.view(g.NI, g.A) / came.clamp_min(1e-300)[:, None] for x in power)
        here = (n[g.d_leaf].new_zeros(g.NI).index_add_(0, g.d_infoset, n[g.d_leaf]) >= 1)[:, None] & g.legal
        off = float((one - q).abs()[here].max())
        say(f"a try's expected worth, {game[:30]}", off < 1e-6, f"worked out state by state it is the exact worth at all {int(here.sum())} moves of places with a visit a pass, off by {off:.0e} at most")
        ends = g.reach(g.plan(policy)).cumsum(0)
        total, count, rounds = torch.zeros(g.NI, g.A, dtype=torch.float64), torch.zeros(g.NI, dtype=torch.float64), 200
        guessed, tries = torch.zeros(g.NI, g.A, dtype=torch.float64), torch.zeros(g.NI, dtype=torch.float64)
        for _ in range(rounds):
            TURN.piece(1)                                                   # new games every time, as in training; the expected ones, rounded, would shift the shares of rare states
            played = torch.bincount(torch.searchsorted(ends, torch.rand(49880, dtype=torch.float64, generator=draw) * ends[-1], right=True).clamp_max(g.L - 1), minlength=g.L).float()
            m, c = tree.tried(policy, exact.float(), played, 0.1, draw)
            total += m * c[:, None]
            count += c
            m, c = tree.tried(policy, v[0], played, 0.1, draw)
            guessed += m * c[:, None]
            tries += c
        mean, spread1 = total / count.clamp_min(1)[:, None], (two - one ** 2).clamp_min(0)
        skew = (three - 3 * one * two + 2 * one ** 3).abs() / spread1.clamp_min(1e-300) ** 1.5 / count.clamp_min(1)[:, None].sqrt()      # of the mean: a rare big outcome makes it lopsided, and then the normal's lines say nothing
        rare = (count >= 50)[:, None] & g.legal & (spread1 > 1e-9)
        seen = rare & (skew < 0.2)
        z = (mean - q) / (spread1 / count.clamp_min(1)[:, None]).sqrt().clamp_min(1e-12)
        many_ = seen & (count >= 5000)[:, None]
        still = (count >= 50)[:, None] & g.legal & (spread1 <= 1e-9)
        want = torch.zeros(g.NI).index_add_(0, g.d_infoset, 0.1 * (g.reach(g.plan(policy)) * 49880).float()[g.d_leaf])
        right = float(((count - rounds * want) / (rounds * want * 0.9).clamp_min(1).sqrt())[want > 0].abs().max())
        gap = float((mean - q).abs()[still].max()) if bool(still.any()) else 0.0
        say(f"tried worths, {game[:30]}", abs(float(z[seen].mean())) < 0.15 and 0.85 < float(z[seen].std()) < 1.15 and float(z[many_].abs().max()) < 5 and gap < 1e-3,
            f"{int(count.sum()):,} tried decisions, {int(seen.sum())} of {int(rare.sum())} moves at places with 50 or more (the others hang on outcomes too rare for a normal line): (mean - exact worth) / expected noise has mean {float(z[seen].mean()):+.2f} and spread {float(z[seen].std()):.2f}; largest {float(z[many_].abs().max()):.1f} at the {int(many_.sum())} moves with 5,000 tries or more; {int(still.sum())} moves without luck off by {gap:.0e} at most")
        say("  a tenth of the decisions at each place", right < 5.5, f"largest difference {right:.1f} standard errors")
        # first steps from the stored last weights: each move's push, without luck and with the exact values as the learner's own, so that the advantages are exact
        ref = N.with_share(g, torch.log_softmax(torch.where(g.legal, logits[0], L.MASKED), 1), 0.05)
        old = torch.log_softmax(torch.where(g.legal, logits, L.MASKED), 2)[:1]
        b, s = M.counted(g, exact.float(), (g.reach(g.plan(policy)) * N.BATCH).float())
        push, x = {}, logits[:1].clone().requires_grad_()
        by = b[2][0].double() / b[2].sum()
        for name, turned in (("P", None), ("F", 0.045)):
            y = T.loss_of(g, x, exact.float()[None], old, ref[None], s[None], torch.tensor([0.045]), b, None if turned is None else torch.tensor([turned]))
            push[name] = -torch.autograd.grad(y.sum(), x)[0][0].double() * float(s) / by[:, None].clamp_min(1e-300)
        for name, worth, weight in (("X", q, by), ("W", guessed / tries.clamp_min(1)[:, None], by)):
            aim = T.aim_of(g, M.lift(g, policy, T.FLOOR), ref.double(), 0.045, worth).float()
            y = M.taught(g, x, aim[None], weight.float()[None], True)
            push[name] = -torch.autograd.grad(y.sum(), x)[0][0].double() * 1.045 / by[:, None].clamp_min(1e-300)
        C.write(K.TESTS / f"push-{C.file_of(game)}.json", json.dumps(dict(game=game, start=str(start), policy=policy.tolist(), reference=ref.exp().tolist(), values=v[0].tolist(), tried=tries.tolist(), visits=by.tolist(), **{k: x.tolist() for k, x in push.items()})))


def tested():
    x = json.loads((K.TESTS / "tested.json").read_text())
    now = C.sha(K.BIN / "t79_learn.py")
    assert all(x[k]["go"] and x[k]["sha"] == (now if k != "bits" else C.sha(K.TESTS / BITS_WITH)) for k in ("bits", "company", "losses", "tries")), "the tests come first"


def tries(arm):
    tested()
    T = learner()
    for game in K.USED.values():
        if arm == "W":
            train(T, K.TRIES, game, SIZES[arm], 200, f"end:1,turns:{turns()}", K.stored(game, "P"))
        else:
            train(T, K.TRIES, game, SIZES[arm])
    TURN.end()


def turns():
    return json.loads((K.HOME / "swing.json").read_text())["turns"]


def gate(arm, *arms):
    tested()
    T = learner()
    if arm == "B":
        for game in K.USED.values():                                        # P without luck on 68386 is topic 69's
            train(T, K.GATES, game, [*arms, *(["P"] if K.family_of(game) == "dice" else [])], more="noise:0", tag="-noluck", seeds=lambda g, a: (1,))
    else:
        for game in [g for x in zip(*K.GATE.values()) for g in x]:
            train(T, K.GATES, game, ["P", K.STRONG[K.family_of(game)], *(a for a in arms if a[0] not in "WX")], 200, "end:1", K.stored(game, "P"))
            train(T, K.GATES, game, [a for a in arms if a[0] in "WX"], 200, f"end:1,turns:{turns()}", K.stored(game, "P"))
    TURN.end()


def main(*arms):
    tested()
    assert (K.HOME / "GO").exists(), "the main part waits for the coordinator's word"
    T, family = learner(), None
    if arms[0] in K.USED:
        family, *arms = arms
    for f in ("dice", "cards") if family is None else (family,):
        names = [K.named(a, f) for a in arms]
        for kind in dict.fromkeys(map(together, names)):
            for game in K.fresh(f):
                train(T, K.PARTS, game, [a for a in names if together(a) == kind], seeds=SEEDS_OF)
    TURN.end()


def swing():
    """The play itself is set to the aim in every pass, from even play, with the learner's copies (every 100 passes) and 5% share. It SWINGS if in the last period (passes 901 to 1,000, one copy) the last 20 passes still move play by
    over 0.01 a pass: half the summed difference of a place's chances, by visits, mean of the seats. At rest under a copy that stays, that goes to 0"""
    T = learner()
    L, N, M, torch = T.L, T.N, T.M, T.torch
    out = []
    for game in K.GATE["dice"]:
        for way in ("at once", "in turn, a pass each", "in turn within a pass"):
            TURN.piece(15)
            g = L.Game(str(K.file(game)))
            play = g.legal.double() / g.legal.sum(1, keepdim=True)
            copy, moves, errors, mean = play.log().where(g.legal, torch.tensor(L.MASKED, dtype=torch.float64)), [], [], None
            for t in range(1, 1001):
                toward = N.with_share(g, copy, 0.05)
                aim = M.aims(g, M.lift(g, play, T.FLOOR), toward, 0.045, 1.0, in_turn=way.endswith("within a pass"))
                new = torch.where(g.legal, aim.exp(), 0.0)
                if "a pass each" in way:
                    new = torch.where((g.player == (t - 1) % 2)[:, None], new, play)
                by = M.visits(g, g.reach(g.plan(play)))
                moves.append(float((by * (new - play).abs().sum(1) / 2).sum() / by.sum()))
                play = new
                mean = play if mean is None or t <= 200 else 0.99 * mean + 0.01 * play
                if t % 100 == 0:
                    copy = play.clamp_min(1e-300).log().where(g.legal, torch.tensor(L.MASKED, dtype=torch.float64))
                    errors.append((2 * g.nash_conv(play), 2 * g.nash_conv(mean)))
            late = sum(moves[-20:]) / 20
            out.append(dict(game=game, way=way, late=late, by_period=[sum(moves[k + 80:k + 100]) / 20 for k in range(0, 1000, 100)], last=[e[0] for e in errors], averaged=[e[1] for e in errors], swings=late > 0.01))
            print(f"{game}, {way}: the last 20 passes under a copy move play by {late:.4f} a pass (periods: " + " ".join(f"{x:.3f}" for x in out[-1]["by_period"]) + f"); whole error of the last play at 800, 900, 1,000: " + ", ".join(f"{e[0]:.3f}" for e in errors[-3:]) + f" -> {'SWINGS' if late > 0.01 else 'rests'}", flush=True)
    both = int(any(x["swings"] for x in out if x["way"] == "at once"))
    C.write(K.HOME / "swing.json", json.dumps(dict(turns=both, runs=out), indent=1))
    print(f"W learns {'in turn' if both else 'both seats at once'}")
    TURN.end()


def left():
    by = {}
    for r in map(json.loads, (K.HOME / "cpu.jsonl").read_text().splitlines()):
        k = r["what"].split("/")[0].split(" ")[0]
        by[k] = by.get(k, 0) + r["cpu"]
    print({k: round(v) for k, v in by.items()}, f"{C.spent():.0f} of {C.MOST:.0f}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(pin=pin, test=tests, swing=swing, tries=tries, gate=gate, main=main, left=left)
    if what not in stages:
        sys.exit(__doc__)
    if what not in ("pin", "left"):
        K.begin(f"{what} {' '.join(rest)}".strip()[:100])
    good = stages[what](*rest)
    TURN.end()
    sys.exit(good is False)
