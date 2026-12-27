"""Topic 82: tests, timing and trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t82_run.py pin                 this folder's t82_net.py and t82_learn.py -> t82/bin, with the hashes of topic 79's pinned trainer. Refused once a fit or part is there
    python t82_run.py test [network] [loss] [bits] [seeds] [files]       the tests that must hold before anything counts (below); noted in HOME/tests/tested.json
    python t82_run.py time                used game: 20 passes of each build and of the plain network from the start, and 20 more from a play that has settled -> HOME/tests/time.json
    python t82_run.py tryfit              the fit on the used game, each seed to the averaged play of topic 72's table of that seed, both networks -> HOME/tests; a test of its code
    python t82_run.py build 2x16|1x20     which build the topic runs with, after the timing
    python t82_run.py fit                 the fit on the first fresh game by number, both networks, each seed to the averaged play of topic 79's table of that seed -> HOME/fits
    python t82_run.py main                the four parts at pull 0.045 -> HOME/parts/GAME-ATT
    python t82_run.py pull                pull 0.25 on the same four games, a look without a word (amendment 13) -> HOME/parts/GAME-ATT-0.25
    python t82_run.py left                core-seconds by kind of work

`fit` and `main` wait for the file HOME/GO, `pull` for HOME/GO-PULL: the coordinator's word. A part is one game with both seeds; what is there is skipped. HOME/STOP ends a run at the next release of the lock, about every minute; the
part in work is then lost.

TESTS, all on the used game. NETWORK: the number of weights; no two places with the same ten tokens, and the tokens' facts are the plain network's inputs, no more and no less; outputs and gradients against PyTorch's own modules, its encoder
layer with the norm first among them; gradients against differences; the start near even play; illegal bids without a chance. LOSS: the trainer's loss through our network against PPO's written out decision by decision with PyTorch's modules.
BITS: with the plain network put in, arm P as topic 72 stored it. SEEDS: two side by side as each alone, to the bit with all places worked out; leaving out unvisited places changes nothing but rounding. FILES: 100 passes the way the parts are made; the kept weights give the kept play.
"""

import json
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t82_core as X
from t82_core import C, K

TOOK, TURN = X.HOME / "took.jsonl", X.Turn()
PRICE = {"2x16": 0.35, "1x20": 0.25, "plain": 0.1}                          # core-seconds a pass with two seeds, until one is measured


def learner():
    """The pinned files"""
    for line in (X.BIN / "sha256.txt").read_text().splitlines():
        h, name = line.split(" *")
        assert C.sha((K.BIN if name.startswith("t79/") else X.BIN) / name.split("/")[-1]) == h, name
    sys.path.insert(0, str(X.BIN))
    import t82_learn as A
    import t82_net as W
    assert Path(A.__file__).resolve().parent == Path(W.__file__).resolve().parent == X.BIN.resolve()
    return A


def pause(t):
    """At the beginning of every pass: the lock is let go for a moment about every minute"""
    if TURN.held and time.time() - TURN.begun > 55:
        TURN.end()
        TURN.piece(50)


def price(build, passes):
    have = [r["cpu"] / r["passes"] for r in map(json.loads, TOOK.read_text().splitlines()) if r["build"] == build] if TOOK.exists() else []
    return (max(have) if have else PRICE[build]) * passes


def pin():
    if any(x.exists() for x in (X.FITS, X.PARTS)):
        sys.exit("something has been trained with the pinned files; they stay")
    X.BIN.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    names = ("t82_net.py", "t82_learn.py")
    for n in names:
        shutil.copyfile(here / n, X.BIN / n)
    C.write(X.BIN / "sha256.txt", "".join(f"{C.sha(X.BIN / n)} *{n}\n" for n in names) + "".join(f"{x.split(' *')[0]} *t79/{x.split(' *')[1]}\n" for x in (K.BIN / "sha256.txt").read_text().splitlines()))
    print((X.BIN / "sha256.txt").read_text(), end="")


# ---------------------------------------------------------------- tests


def tests(*which):
    A, ok, record = learner(), [], X.TESTS / "tested.json"

    def say(name, good, text=""):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)
    for what, do in (("network", test_network), ("loss", test_loss), ("bits", test_bits), ("seeds", test_seeds), ("files", test_files)):
        if not which or what in which:
            n = len(ok)
            do(A, say, A.torch, A.L)
            TURN.end()
            have = json.loads(record.read_text()) if record.exists() else {}
            C.write(record, json.dumps(have | {what: dict(go=all(ok[n:]), tests=len(ok) - n, sha=C.sha(X.BIN / "sha256.txt"))}, indent=1))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def moved(A, game, build, size=0.2):
    """A network for two runs, its weights shaken so that nothing is near 0"""
    model = A.network(build, game, [1, 2])
    draw = A.torch.Generator().manual_seed(5)
    with A.torch.no_grad():
        for p in model.parameters():
            p += size * A.torch.randn(p.shape, generator=draw)
    return model


def test_network(A, say, torch, L):
    game = L.Game(str(K.file(X.USED)))
    rows = {tuple(r) for r in game.inputs.tolist()}
    TURN.piece(40)
    for build in X.BUILDS:
        model = A.network(build, game, [1, 2])
        say(f"{build}, weights", A.W.count(model) == X.WEIGHTS[build], f"{A.W.count(model)}; the plain network has {A.W.count(L.Network(game, [1]))}")
        tokens = {tuple(r) for r in model.kind.tolist()}
        # back from the tokens to the plain network's inputs
        k = model.kind
        back = torch.cat([(k[:, 9:] - 20).float(), torch.nn.functional.one_hot(k[:, 8] - 16, 4).float(), (k[:, :8] >= 8).float()], 1)
        say(f"{build}, places", len(tokens) == game.NI == len(rows) and torch.equal(back, game.inputs), f"{len(tokens)} different sets of tokens for {game.NI} places; the plain network's inputs follow from them and they from those")
        with torch.no_grad():
            logits, v = model()
        play = torch.softmax(torch.where(game.legal, logits, L.MASKED), 2)
        even = game.legal / game.legal.sum(1, keepdim=True)
        plain = torch.softmax(torch.where(game.legal, L.Network(game, [1, 2])()[0], L.MASKED), 2)
        say(f"{build}, start", float((play - even).abs().max()) < 0.02, f"no move's chance is off even play by more than {float((play - even).abs().max()):.4f} (the plain network: {float((plain - even).abs().max()):.4f}); values from {float(v.min()):.2f} to {float(v.max()):.2f}")
        for name, model in (("start", model), ("shaken", moved(A, game, build))):
            c, e = torch.randn(game.NI, game.A, generator=torch.Generator().manual_seed(1)), torch.randn(game.NI, generator=torch.Generator().manual_seed(2))
            worst = [0.0, 0.0, 0.0]
            for r in (0, 1):
                run, own = A.W.by_torch(model, r)

                def goal(logits, v):
                    return (torch.where(game.legal, torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 1), 0.0) * c).sum() + (v * e).sum()      # noqa: B023
                logits, v = model()
                there, value = run()
                count = game.legal & (game.legal.sum(1) > 1)[:, None]
                worst[0] = max(worst[0], float((logits[r].double() - there)[count].abs().max()), float((v[r].double() - value).abs().max()))
                a = torch.autograd.grad(goal(logits[r], v[r]), list(model.parameters()))[0]
                other = torch.zeros_like(a[1 - r])
                assert torch.equal(a[1 - r], other)                         # nothing of the other run's
                goal(there, value).backward()
                b = torch.cat([(own[k].grad.T if k == "place" else own[k].grad).flatten() for k in model.shapes])
                worst[1] = max(worst[1], float((a[r].double() - b).norm() / b.norm()))
                if name == "shaken" and r == 0:                             # each named weight once and all together, by differences
                    draw, h = torch.Generator().manual_seed(3), 1e-5
                    gaps, first = [], 0
                    for k, s in model.shapes.items():
                        p, at = own[k], int(torch.randint(s.numel(), (1,), generator=draw))
                        mine, (row, column) = float(a[r][first + at]), divmod(at, s[1])
                        first += s.numel()
                        here, out = (column, row) if k == "place" else (row, column) if p.dim() == 2 else (row,), []
                        with torch.no_grad():
                            was = float(p[here])
                            for step in (h, -h):
                                p[here] = was + step
                                out.append(float(goal(*run())))
                            p[here] = was
                        gaps.append((abs((out[0] - out[1]) / (2 * h) - mine), k))
                    scale = float(a[r].abs().max())
                    worst[2] = max(gaps)[0] / scale
            say(f"{build}, {name}, against PyTorch's modules", worst[0] < 1e-5 and worst[1] < 1e-5, f"logits of all legal moves and all values off by {worst[0]:.0e} at most, the gradient by {worst[1]:.0e} of its size; nothing reaches the other run's weights")
            if name == "shaken":
                say(f"{build}, gradient by differences", worst[2] < 1e-5, f"one weight of each of the {len(model.shapes)} pieces: off by {worst[2]:.0e} of the largest entry at most")
        logits = moved(A, game, build)()[0]
        chance = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2).double().exp()
        say(f"{build}, illegal moves", float(chance[:, ~game.legal].max()) == 0.0 and float((chance.sum(2) - 1).abs().max()) < 1e-5, f"largest chance of an illegal move {float(chance[:, ~game.legal].max()):.0e}, all others sum to 1")


def test_loss(A, say, torch, L):
    """One minibatch as the trainer makes it, `sums` and `only` included, against every decision for itself with PyTorch's modules"""
    T, N = A.T, A.T.N
    for build in X.BUILDS:
        TURN.piece(20)
        game = L.Game(str(K.file(X.USED)))
        game.final = game.final.float()
        with A.ours(build) as made:
            L.Network(game, [1, 2])
            model = made[-1]
            draw = torch.Generator().manual_seed(5)
            with torch.no_grad():
                for p in model.parameters():
                    p += 0.2 * torch.randn(p.shape, generator=draw)
                logits, values = model()
            old = torch.log_softmax(torch.where(game.legal, logits + 0.4 * torch.randn(logits.shape, generator=draw), L.MASKED), 2)
            reference = N.with_share(game, torch.log_softmax(torch.where(game.legal, torch.randn(logits.shape, generator=draw), L.MASKED), 2), 0.05)
            spread, alpha, parts, plain, wanted, off = torch.tensor([0.37, 0.52]), torch.tensor([0.1, 0.4]), [], [], [], []
            for r in range(2):
                leaves = torch.multinomial(game.reach(game.plan(old[r].double().exp())), 700, replacement=True, generator=draw)
                adv, ret = L.advantages(game, values[r])
                parts.append(L.sums(game, adv, ret, torch.bincount(leaves, minlength=game.L).float()[:, None]))
                run, own = A.W.by_torch(model, r)
                logits, v = run()
                total, count, clipped = 0.0, 0, 0
                LP = {i: torch.log_softmax(logits[i, game.legal[i]], 0) for i in range(game.NI)}      # over the legal moves alone
                for z in leaves.tolist():
                    for d in (game.d_leaf == z).nonzero()[:, 0].tolist():
                        i, slot = int(game.d_infoset[d]), int(game.d_slot[d])
                        moves = game.legal[i].nonzero()[:, 0]
                        k = int((moves == slot - i * game.A).nonzero())
                        ratio, a = (LP[i][k] - old[r, i, moves[k]]).exp(), adv[d]
                        clipped += abs(float(ratio) - 1) > 0.2
                        total = total + (alpha[r] * (LP[i].exp() * (LP[i] - reference[r, i, moves])).sum() - torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a)) / spread[r] + 0.5 * ((v[i] - ret[d]) ** 2 - ret[d] ** 2)
                        count += 1
                (total / count).backward()
                plain.append(float(total / count))
                wanted.append(torch.cat([(own[k].grad.T if k == "place" else own[k].grad).flatten() for k in model.shapes]))
                off.append(clipped / count)
            assert len(model.steps) == 1
            places = model.steps[0]["n"]
            logits, v = model()                                             # only the places of this minibatch
            loss = T.loss_of(game, logits, v, old, reference, spread, alpha, [torch.stack(x, 1)[0] for x in zip(*parts)])
            grad = torch.autograd.grad(loss.sum(), list(model.parameters()))[0]
        apart = max(abs(a - b) for a, b in zip(loss.tolist(), plain))
        gap = max(float((g.double() - w).norm() / w.norm()) for g, w in zip(grad, wanted))
        say(f"{build}, loss by decisions", apart < 1e-5 and gap < 1e-4, f"700 games a run, {places} of {game.NI} places worked out: losses {[round(x, 6) for x in loss.tolist()]} and {[round(x, 6) for x in plain]}, gradients differ by {gap:.0e} of their size; {off[0]:.0%} and {off[1]:.0%} of the ratios clipped")


def test_bits(A, say, torch, L):
    """Arm P with our way in and the plain network: 300 passes are topic 72's to the bit"""
    old = K.stored(X.USED, "P")
    TURN.piece(45)
    game = L.Game(str(K.file(X.USED)))
    begun = time.process_time()
    with A.ours("plain"):
        x = A.T.learn(game, [1, 2], 1000, [A.T.options("")] * 2, None, None, 300, pause)
    took = time.process_time() - begun
    n, good = 0, True
    for who in ("net", "avg"):
        for t in (100, 200, 300):
            if t in x[who]:
                for r, s in enumerate((1, 2)):
                    n, good = n + 1, good and torch.equal(x[who][t][r], A.policies(str(old), who, s, t))
    say("plain network put in", good and n == 10, f"{n} policies to pass 300, last and averaged weights, {'bit for bit' if good else 'NOT'} those of {old.relative_to(C.DATA).as_posix()}; {1000 * took / 300:.0f} core-ms a pass")
    C.write(X.TESTS / "plain-300.json", json.dumps(dict(ms_a_pass=1000 * took / 300, moved=[m[:4] for m in x["moved"]])))


def test_seeds(A, say, torch, L):
    """Every pass's KL to the last play is compared. With all places a run is the same in company and alone, to the last digit. With visited places only, the two runs' places are worked out together, so sums are rounded in another order. That
    much (1e-7) grows a thousandfold within the second pass, and so does a nudge of 1e-7 to the starting weights: PPO's clip and Adam's first steps magnify it. So the first pass, 32 steps, is held against a line, and the later ones against the nudge"""
    Net = A.W.Attention
    only, start = Net.only, Net.start

    def run(build, seeds, passes, all_places=False, nudge=0.0):
        TURN.piece(20)
        game = L.Game(str(K.file(X.USED)))

        def nudged(self, seed):
            draw = torch.Generator().manual_seed(9)
            return {k: x * (1 + nudge * torch.randn(x.shape, generator=draw)) for k, x in start(self, seed).items()}
        if all_places:
            Net.only = lambda self, visits: None
        if nudge:
            Net.start = nudged
        try:
            with A.ours(build):
                x = A.T.learn(game, seeds, 1000, [A.T.options("")] * len(seeds), None, None, passes)
        finally:
            Net.only, Net.start = only, start
        return {(s, t): kl for _, s, t, kl, _ in x["moved"]}

    def gaps(a, b):
        return [max(abs(b[s, t] / a[s, t] - 1) for s, u in b if u == t) for t in sorted({t for _, t in b})]
    for build in X.BUILDS:
        full = run(build, [1, 2], 4, True)
        alone = {k: v for s in (1, 2) for k, v in run(build, [s], 4, True).items()}
        say(f"{build}, side by side and alone, all places", full == alone, "4 passes: every pass's KL to the last play the same to the last digit")
        both = run(build, [1, 2], 4)
        alone = {k: v for s in (1, 2) for k, v in run(build, [s], 4).items()}
        chaos = gaps(full, run(build, [1, 2], 4, True, 1e-7))
        for name, x in (("side by side and alone, visited places only", gaps(both, alone)), ("visited places only and all places", gaps(full, both))):
            say(f"{build}, {name}", x[0] < 1e-3 and max(x) < 10 * max(chaos), f"KL to the last play off by {', '.join(f'{y:.0e}' for y in x)} of itself in passes 1 to 4; after a nudge of 1e-7 to the starting weights, all places: {', '.join(f'{y:.0e}' for y in chaos)}")


def test_files(A, say, torch, L):
    stem, build = X.TESTS / "try-ATT", X.build()
    TURN.piece(50)
    begun = time.process_time()
    A.train(str(stem), str(K.file(X.USED)), list(X.SEEDS), X.PASSES, X.ARMS["ATT-0.25"], build, pause, 100, dict(arm="ATT-0.25"))
    took = time.process_time() - begun
    j, w = json.loads(Path(f"{stem}.json").read_text()), torch.load(f"{stem}.pt")
    game = L.Game(str(K.file(X.USED)))
    model = A.network(build, game, X.SEEDS)
    with torch.no_grad():
        for p, x in zip(model.parameters(), w["at"][100]["weights"], strict=True):
            p.copy_(x)
        play = torch.log_softmax(torch.where(game.legal, model()[0], L.MASKED), 2).double().exp()
    same = all(torch.equal(play[r], A.policies(str(stem), "net", s, 100)) for r, s in enumerate(X.SEEDS))
    moved, levels = C.rows_of(f"{stem}.moved.csv"), C.rows_of(f"{stem}.csv")
    off = max(abs(float(x["last"]) - 2 * game.nash_conv(play[r])) for r, x in enumerate(levels))
    say(f"{build}, a part's files", same and off < 1e-12 and len(moved) == 200 and j["build"] == build and j["settings"]["alpha"] == 0.25 and j["index"] == [["net", s, 100] for s in X.SEEDS],
        f"100 passes at pull 0.25: the kept weights give the kept play {'bit for bit' if same else 'NOT'}, its whole error is the one written down, KL to the last play for every pass; {1000 * took / 100:.0f} core-ms a pass over the first 100")


# ---------------------------------------------------------------- timing


def timing():
    """20 passes from the start, where nearly every place is visited, and 20 from the fit's weights, as an example of a play that has settled"""
    A, out = learner(), {}
    for build in ("2x16", "1x20", "plain"):
        for way in ("start", "settled"):
            f = X.TESTS / f"fit-{build}.pt"
            if way == "settled" and not f.exists():
                continue
            TURN.piece(25)
            game = A.L.Game(str(K.file(X.USED)))
            begun = time.process_time()
            with A.ours(build):
                x = A.T.learn(game, [1, 2], 1000, [A.T.options("")] * 2, None if way == "start" else A.torch.load(f)["weights"], None, 20)
            ms = 1000 * (time.process_time() - begun) / 20
            kl = [sum(m[3] for m in x["moved"] if m[2] == t) / 2 for t in range(1, 21)]
            out[f"{build} {way}"] = dict(ms_a_pass=ms, part_of_1000=ms, kl=kl)
            print(f"{build:5} {way:8} {ms:5.0f} core-ms a pass, so {ms:.0f} core-seconds for 1,000 passes with two seeds | KL to the last play, mean of the two seeds: passes 1 to 5 " + ", ".join(f"{v:.1e}" for v in kl[:5]) + f"; mean of 1 to 10 {sum(kl[:10]) / 10:.2e}, of 11 to 20 {sum(kl[10:]) / 10:.2e}", flush=True)
    TURN.end()
    for way in ("start", "settled"):
        if f"plain {way}" in out:
            for build in X.BUILDS:
                r = [sum(out[f"{b} {way}"]["kl"]) for b in (build, "plain")]
                print(f"{build} moves play {r[0] / r[1]:.2f} times as far a pass as the plain network, {way}, 20 passes")
    C.write(X.TESTS / "time.json", json.dumps(out, indent=1))


# ---------------------------------------------------------------- trainings


def one_fit(A, folder, game, table, build, name, **more):
    if (folder / f"{name}.csv").exists():
        return
    TURN.piece(45)
    folder.mkdir(parents=True, exist_ok=True)
    aim = A.torch.stack([A.policies(str(table), "avg", s, 1000) for s in X.SEEDS])      # each run its own table's
    begun = time.process_time()
    A.fit(str(folder / name), str(K.file(game)), list(X.SEEDS), aim, build, pause=pause, more=dict(table=str(table)), **more)
    C.note(f"fit {name}")
    print(f"  {time.strftime('%H:%M:%S')} fit {name}: {time.process_time() - begun:.0f} core-seconds", flush=True)


def tryfit():
    A = learner()
    for build in (X.build(), "plain"):
        one_fit(A, X.TESTS, X.USED, K.stored(X.USED, "tP"), build, f"fit-own-{build}")
        rows, aims = C.rows_of(X.TESTS / f"fit-own-{build}.csv"), json.loads((X.TESTS / f"fit-own-{build}.json").read_text())["aims_error"]
        for s in ("1", "2"):
            print(f"{build}, seed {s}: the aim's whole error {aims[int(s) - 1]:.4f}; the network's after 0, 1,000, 2,000, 3,000 steps " + ", ".join(f"{float(r['error']):.4f}" for r in rows if r["seed"] == s and int(r["step"]) % 1000 == 0) + "; KL from the aim at the end " + next(r["kl_from_the_aim"] for r in rows if r["seed"] == s and r["step"] == "3000"))
    TURN.end()


def tested():
    x = json.loads((X.TESTS / "tested.json").read_text())
    assert all(x[k]["go"] and x[k]["sha"] == C.sha(X.BIN / "sha256.txt") for k in ("network", "loss", "bits", "seeds", "files")), "the tests come first"


def word(name):
    if not (X.HOME / name).exists():
        sys.exit(f"{name} isn't there: this waits for the coordinator's word")
    tested()


def fits():
    word("GO")
    A, game = learner(), X.fresh()[0]
    table = K.stem(K.PARTS, game, "tP")
    assert K.there(table), "topic 79's table of this game comes first"
    for build in (X.build(), "plain"):
        one_fit(A, X.FITS, game, table, build, f"{C.file_of(game)}-{'plain' if build == 'plain' else 'ATT'}")
    TURN.end()


def parts(arm, games):
    A, build = learner(), X.build()
    for game in games:
        assert game not in C.HELD
        stem = K.stem(X.PARTS, game, arm)
        if K.there(stem):
            continue
        X.PARTS.mkdir(parents=True, exist_ok=True)
        TURN.piece(50)
        if C.spent() + C.JOB.seconds() - C.JOB.noted + price(build, X.PASSES) > C.MOST:
            TURN.end()
            sys.exit(f"STOP: {stem.name} would cross the budget")
        begun, wall = time.process_time(), time.time()
        A.train(str(stem), str(K.file(game)), list(X.SEEDS), X.PASSES, X.ARMS[arm], build, pause, more=dict(arm=arm))
        took = time.process_time() - begun
        C.note(f"parts/{stem.name}")
        with open(TOOK, "a") as f:
            f.write(json.dumps(dict(build=build, passes=X.PASSES, cpu=round(took, 1), part=stem.name)) + "\n")
        print(f"  {time.strftime('%H:%M:%S')} {stem.name}: {took:.0f} core-seconds, {time.time() - wall:.0f} s; {C.spent():.0f} in all", flush=True)
    TURN.end()


def main():
    word("GO")
    parts("ATT", X.fresh())


def pull():
    word("GO-PULL")
    parts("ATT-0.25", X.fresh())


def choose(name):
    assert name in X.BUILDS and not X.PARTS.exists()
    C.write(X.BUILT, name + "\n")


def left():
    by = {}
    for r in map(json.loads, (X.HOME / "cpu.jsonl").read_text().splitlines()):
        k = r["what"].split("/")[0].split(" ")[0]
        by[k] = by.get(k, 0) + r["cpu"]
    print({k: round(v) for k, v in by.items()}, f"{C.spent():.0f} of {C.MOST:.0f}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(pin=pin, test=tests, time=timing, tryfit=tryfit, build=choose, fit=fits, main=main, pull=pull, left=left)
    if what not in stages:
        sys.exit(__doc__)
    if what not in ("pin", "build", "left"):
        X.begin(f"{what} {' '.join(rest)}".strip())
    good = stages[what](*rest)
    TURN.end()
    sys.exit(good is False)
