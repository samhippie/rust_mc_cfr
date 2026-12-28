"""Topic 101: the tests, all on the used bet 1-2 and before any part. Started by t101_runs.py tests, one section at a time under the lock. Prints no error, lead or rise of a new player

    python t101_tests.py files       (cfr-lab) our way to the game files gives topic 96's, byte for byte; the draw's eight files against the pay added up again from the ways
    python t101_tests.py lot         (cfr-lab) the sets: sizes, shares, complements; the weights against visits counted another way; the digests by a second route; the lot against drawing one after the other
    python t101_tests.py gate        (cfr-lab) one small step from the turn: do raises go up and down in the four arms as in draft a's count (a10)? Signs only
    python t101_tests.py stored      (t29-torch, as the rest) with topic 96's pay our training is its stored One, Scattered and All, bit for bit
    python t101_tests.py loud        Loud once over is few random, bit for bit; its gradient against a formula written out by hand, and against the usual one; how often the cap on the gradient's length bites (a reading of the optimizer)
    python t101_tests.py seeds       two seeds side by side, each with its own pay, against runs in which both have the same
    python t101_tests.py settings    pull, share, reference and start in pass 1 of every arm; the reference after a renewal; STOP
    python t101_tests.py readers     (cfr-lab, after the short parts) the coordinator's readers, b12_lib and b13_lib, on phase 2's files; what t101_recount.py asks of a part
    python t101_tests.py drawn       (cfr-lab, after the draw) the six bets' sets and games, checked as 1-2's in `files` and `lot`
    python t101_tests.py check WHAT  what finished parts hold: t101-1 or t101-2
"""

import hashlib
import json
import math
import os
import pathlib
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
SECTION = sys.argv[1] if len(sys.argv) > 1 else ""
if SECTION in ("stored", "loud", "seeds", "settings"):
    sys.path.insert(0, f"{ROOT}t101/bin/96/bin")                            # the pinned copies come first, from here on
import t101_core as Q

FAILED, OLD = [], Q.OLD
K96, RAISE = Q.K96, Q.K96.RAISE


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def load(path):
    return json.loads(pathlib.Path(path).read_text())


# ---------------------------------------------------------------- files, the lot, one step


def files():
    import t96_games as G96
    import t101_games as G
    old = Q.T96 / "games"
    same = lambda a, b: a.read_bytes() == b.read_bytes()                    # noqa: E731
    plain = load(Q.plain(OLD))
    m = load(old / "thin_1_2-marks.json")
    tenth, made = set(m["tenth"]), []
    for name, fees in (("scattered", lambda i: 0.1 if i in tenth else -0.3), ("all", lambda i: 0.1)):
        to = Q.HOME / "tests" / f"thin_1_2-f0p3-{name}.json"
        G96.save(to, G96.changed(plain, fees))
        made.append(same(to, old / to.name))
    say("topic 96's files", all(made) and same(Q.plain(OLD), old / "thin_1_2.json") and same(Q.fee(OLD), old / "thin_1_2-f0p3-fee.json"), "the plain file, phase 1's and, with topic 96's pay, All's and Scattered's come out of our way byte for byte as topic 96 has them")
    pay(OLD)


def pay(bet):
    """The bet's eight files of phase 2"""
    import t101_games as G
    plain = load(Q.plain(bet))
    G.whole(Q.plain(bet), Q.fee(bet), Q.sets(bet), *(Q.game(bet, k, s) for k in Q.FOUR for s in Q.SEEDS))
    sets, off, wrong, raised, every = load(Q.sets(bet))[bet], 0.0, 0, 0, {i for i, x in enumerate(plain["legal"]) if RAISE in x}
    for s in Q.SEEDS:
        heavy, random = (set(sets[str(s)][k]) for k in ("heavy", "random"))
        for four, wins in dict(FewHeavy=heavy, FewRandom=random, ManyLight=every - heavy, ManyRandom=every - random).items():
            g = load(Q.game(bet, four, s))
            wrong += any(g[k] != plain[k] for k in plain if k != "value") or set(g) != set(plain)
            for old_, new, (one, two) in zip(plain["value"], g["value"], g["own"]):
                cents = sum(15 if s_ // 3 in wins else -45 for s_ in one if s_ % 3 == 2) - sum(15 if s_ // 3 in wins else -45 for s_ in two if s_ % 3 == 2)      # player 1's payoff: its own raises, and the other seat's the other way round
                off, raised = max(off, abs(new - old_ - cents / 100)), raised + any(s_ % 3 == 2 for s_ in one + two)
    say(f"the pay, {bet}", off < 1e-12 and wrong == 0 and raised > 100_000, f"eight files: every end is the plain game's plus 0.15 for each raise at a winning place and less 0.45 for each at another, the other seat's the other way round, off by at most {off:.0e}; {raised:,} ends with a raise; nothing but the payoffs differs from the plain file")


def drawn():
    """The six bets' sets and games, by the same second routes as 1-2's"""
    for bet in Q.BETS:
        pay(bet)
        chosen(bet)


def chosen(bet):
    """The bet's sets"""
    import numpy as np
    import t96_games as G96
    import t101_games as G
    d, g, raw = load(Q.sets(bet)), G96.reader(Q.fee(bet)), load(Q.fee(bet))
    raises = [i for i, x in enumerate(raw["legal"]) if RAISE in x]
    digest = lambda t: (int.from_bytes(hashlib.new("sha256", bytes(t, "ascii")).digest(), "big") + 0.5) / 2 ** 256      # noqa: E731
    ok, words, worst = dict(complements=True, sizes=True, heavy=True, random=True, weights=True), [], 0.0
    for s in Q.SEEDS:
        e = d[bet][str(s)]
        x = {a: set(Q.winning(e, a, raises)) for a in Q.FOUR}
        ok["complements"] &= x["FewHeavy"] | x["ManyLight"] == set(raises) == x["FewRandom"] | x["ManyRandom"] and not x["FewHeavy"] & x["ManyLight"] and not x["FewRandom"] & x["ManyRandom"] and x["FewHeavy"] == set(e["heavy"]) and x["FewRandom"] == set(e["random"])
        ok["sizes"] &= len(x["FewHeavy"]) == len(x["FewRandom"]) == len(e["heavy"]) == len(e["random"]) and all(e[k] == sorted(set(e[k])) for k in ("heavy", "random"))
        at, n, p = G.visits_and_chance(g, Q.first(bet), s, 300)
        # visits once more: how often a game of this play comes through each place, end by end
        m = load(str(Q.first(bet)) + ".json")
        q = np.fromfile(f"{Q.first(bet)}.f64", "<f8").reshape(len(m["index"]), -1)[m["index"].index(["net", s, 300])].tolist()
        come = [0.0] * len(raw["player"])
        for chance, own in zip(raw["chance"], raw["own"]):
            w = chance * math.prod(q[z] for o in own for z in o)
            for o in own:
                for z in o:
                    come[z // 3] += w
        weight = {i: 2000 * come[i] * q[3 * i + 2] * (1 - q[3 * i + 2]) for i in raises}
        w = dict(zip(at.tolist(), (n * p * (1 - p)).tolist()))
        off = max(abs(weight[i] - w[i]) / max(w.values()) for i in raises)
        worst = max(worst, off)
        ok["weights"] &= off < 1e-12
        whole, order = sum(weight.values()), sorted(raises, key=lambda i: -math.log(digest(f"t101 {bet} {s} heavy {i}")) / weight[i] ** 1.5)
        few = order[:len(x["FewHeavy"])]
        ok["heavy"] &= set(few) == x["FewHeavy"] and sum(weight[i] for i in few) >= 0.85 * whole > sum(weight[i] for i in few[:-1])
        ok["random"] &= set(sorted(raises, key=lambda i: digest(f"t101 {bet} {s} random {i}"), reverse=True)[:len(few)]) == x["FewRandom"]
        share = {k: (len(v) / len(raises), sum(weight[i] for i in v) / whole) for k, v in x.items()}
        ok["sizes"] &= all(abs(share[k][0] - e["share_of_places"][k]) < 1e-12 and abs(share[k][1] - e["share_of_weight"][k]) < 1e-9 for k in share)
        words.append(f"seed {s}: " + ", ".join(f"{k} {a:.3f} and {b:.3f}" for k, (a, b) in share.items()))
    say(f"the sets, {bet}", all(ok.values()), f"shares of the {len(raises):,} places and of the weight, {'; '.join(words)}. Few and many are complements, few heavy and few random equally large, the last place drawn takes the heavy ones over 85%; places, digests and weights by a second route give the same sets (weights off by at most {worst:.0e} of the largest)"
        + ("" if all(ok.values()) else f" NOT: {ok}"))


def lot():
    chosen(OLD)
    odds, tries = {0: 1.0, 1: 2.0, 2: 4.0, 3: 0.5}, 20_000
    seen = {}
    for k in range(tries):
        first = tuple(Q.in_order(f"t101 test {k}", odds)[:2])
        seen[first] = seen.get(first, 0) + 1
    whole = sum(odds.values())
    z = [(seen.get((a, b), 0) - tries * c) / math.sqrt(tries * c * (1 - c)) for a in odds for b in odds if a != b for c in [odds[a] / whole * odds[b] / (whole - odds[a])]]
    say("one after the other", max(map(abs, z)) < 4 and len(z) == 12, f"{tries:,} small lots of four with odds 1, 2, 4 and 0.5: the first two come out as often as if they were drawn one after the other, twelve pairs, at most {max(map(abs, z)):.1f} standard errors off")


def gate():
    import numpy as np
    import b13_lib as B
    import t96_games as G96
    raw = load(Q.plain(OLD))
    x0 = np.array(raw["inputs"], float)
    stem = str(Q.first(OLD))
    m, w_all = load(stem + ".json"), B.weights(stem, 300)
    play = np.fromfile(stem + ".f64", "<f8").reshape(len(m["index"]), -1, 3)
    norm = lambda z: 0.5 * (1 + B.ERF(z / 2 ** .5))                         # noqa: E731

    def way(w):
        """The network's layers: inputs, before and after each bend, logits and value"""
        z1 = x0 @ w[0] + w[3]
        h1 = z1 * norm(z1)
        z2 = h1 @ w[1] + w[4]
        h2 = z2 * norm(z2)
        return z1, h1, z2, h2, h2 @ w[2] + w[5]

    def back(w, layers, e):
        """The direction in the weights that pushes the logits by e"""
        z1, h1, z2, h2, _ = layers
        bend = lambda z: norm(z) + z * np.exp(-z * z / 2) / (2 * np.pi) ** .5      # noqa: E731
        e2 = (e @ w[2].T) * bend(z2)
        e1 = (e2 @ w[1].T) * bend(z1)
        return [x0.T @ e1, h1.T @ e2, h2.T @ e, e1.sum(0, keepdims=True), e2.sum(0, keepdims=True), e.sum(0, keepdims=True)]
    sets, signs, odd = load(Q.sets(OLD))[OLD], {}, 0.0
    for s in Q.SEEDS:
        w = [k[s - 1].astype(float).reshape(1, -1) if k.ndim == 3 and k.shape[1] == 1 else k[s - 1].astype(float) for k in w_all]
        layers, q = way(w), play[m["index"].index(["net", s, 300])]
        for four in Q.FOUR:
            g = G96.reader(Q.game(OLD, four, s))
            logits = np.where(g.ok, layers[-1][:, :3], -1e9)
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            odd = max(odd, np.abs(p - q).max())
            worth, visits = g.worths(q)
            reference = 0.95 * q + 0.05 * g.ok / g.ok.sum(1, keepdims=True)
            a = np.where(g.ok, worth + 0.1 * np.log(np.where(g.ok, reference, 1) / np.where(g.ok, np.maximum(q, 1e-300), 1)), 0)
            push = visits[:, None] * q * (a - (q * a).sum(1, keepdims=True))
            direction = back(w, layers, np.concatenate([push, np.zeros((len(push), 1))], 1))
            at = np.flatnonzero(g.ok[:, RAISE])
            loses = ~np.isin(at, Q.winning(sets[str(s)], four, at.tolist())) & (q[at, RAISE] < 0.02) & (2000 * visits[at] >= 0.5)
            odds = lambda y: y[at, RAISE] - y[at, 1]                        # noqa: E731
            for name, d in (("plain", direction), ("Adam's first", [np.sign(k) for k in direction])):
                small = 1e-5 / np.sqrt(np.mean(np.concatenate([k.ravel() for k in d]) ** 2))
                move = odds(way([k + small * j for k, j in zip(w, d)])[-1]) - odds(layers[-1])
                signs[four, s, name] = "up" if move[loses].mean() > 0 else "down"
    want = {"FewHeavy": "up", "ManyRandom": "up", "FewRandom": "down", "ManyLight": "down"}
    wrong = [f"{k} seed {s} ({n}): {v}" for (k, s, n), v in signs.items() if v != want[k]]
    say("one step", not wrong and odd < 1e-5, "exact pushes at the turn, one small plain step and one of Adam's first kind, two seeds: rare raises that lose go up where few heavy or many random win, down where few random or many light do, in all 16, as in draft a's count" if not wrong else f"NOT as in draft a's count: {'; '.join(wrong)}")


def readers():
    import numpy as np
    import b12_lib as L
    import b13_lib as B
    bad, names = [], []
    one = str(Q.first(OLD))
    for arm, (four, pull, share, loud) in Q.ARMS.items():
        for r, s in enumerate(Q.SEEDS):
            stem, f = f"{Q.K.text(Q.stem(OLD, arm, 'tests'))}-{s}", Q.K.text(Q.game(OLD, four, s))
            j, g = load(stem + ".json"), L.Game(f)
            o, x = L.plays(stem, g)
            start = L.plays(one, g)[1]["net", s, 300]
            w0, w1 = B.weights(stem, 0), [w[r:r + 1] for w in B.weights(one, 300)]
            few = np.isin(np.arange(g.n), load(Q.sets(OLD))[OLD][str(s)]["heavy" if four in ("FewHeavy", "ManyLight") else "random"])
            wins = (few if four.startswith("Few") else ~few) & g.ok[:, 2] & g.free
            fine = np.array_equal(x["net", s, 0], start) and len(w0) == 6 and all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(w0, w1)) and np.isfinite(B.net(g, np.array(load(f)["inputs"], float), B.weights(stem, 25), 0)[0]).all()
            fine = fine and j["arm"] == arm and set(j["winning"]) == set(np.flatnonzero(wins).tolist()) and j["loud"] == (9 if arm == "Loud" else 1) and j["file"] == f and (o["alpha"], o["share"], o["games"], o["rate"], o["end"], j["lambda"]) == (pull, share, 2000, .001, 1, .95) and set(x) == {("net", s, 0), ("net", s, 25)}
            bad += [] if fine else [stem]
            names.append(stem)
    say("your readers", not bad and len(names) == 14, "b12_lib and b13_lib read all fourteen short parts of phase 2, seed by seed: pass 0 is phase 1's last play and weights exactly; arm, winning places, loudness, file and settings are what t101_recount.py asks for" + (f" NOT: {bad}" if bad else ""))


# ---------------------------------------------------------------- with PyTorch


def pinned():
    global B, N, L, T, torch
    import t101_learn as B
    N, L, T, torch = B.N, B.L, B.T, B.torch
    assert all(m.__file__.replace("\\", "/").startswith(f"{ROOT}t101/bin/96/bin/") for m in (B, B.K, N, L, T, T.V, Q))


def alike(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return list(a) == list(b) and all(alike(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(alike(x, y) for x, y in zip(a, b))


def policies(stem, m=None):
    """{(who, seed, pass): play}"""
    m = m or load(f"{stem}.json")
    x = torch.frombuffer(bytearray(open(f"{stem}.f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {(a, s, t): p for (a, s, t), p in zip(m["index"], x)}


def visits(stem, m):
    kept = list(dict.fromkeys(t for _, _, t in m["index"]))
    return dict(zip(kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])))


def against(kept, stem, passes):
    """What isn't the stored part's, bit for bit"""
    m, out = load(f"{stem}.json"), []
    play, seen, saved = policies(stem, m), visits(stem, m), torch.load(f"{stem}.pt")["at"]
    for t in passes:
        out += [f"play at {t}"] if not all(torch.equal(kept["keep"][t][r], play["net", s, t]) for r, s in enumerate((1, 2))) else []
        out += [f"visits at {t}"] if not torch.equal(kept["kept_seen"][t], seen[t]) else []
        out += [f"weights at {t}"] if not alike(kept["kept_weights"][t], saved[t]["weights"]) else []
    return out


def stored():
    one = Q.job(OLD, "One")
    kept = B.learn(one | dict(passes=50, keep=[0, 50]))[2]
    off = {"One": against(kept, Q.first(OLD), (0, 50))}
    for arm, passes in (("Scattered", 100), ("All", 50)):
        f = Q.K.text(Q.HOME / "tests" / f"thin_1_2-f0p3-{arm.lower()}.json")
        job = Q.job(OLD, "FewRandom") | dict(game=f, games=[f, f], passes=passes, keep=list(range(0, passes + 1, 50)))
        off[arm] = against(B.learn(job)[2], Q.T96 / "parts" / f"thin-1_2-f0p3-{arm}", job["keep"])
        assert B.NOW["final"] is not None and B.LOG["on"] and len(B.LOG["steps"]) == passes
    say("topic 96's stored parts", not any(off.values()), "phase 1 up to pass 50, and through few random's job with topic 96's pay Scattered up to pass 100 and All up to pass 50, payoffs handed out by seed and the log on: play, visits and weights at every fiftieth pass and at the turn are " + ("bit for bit the stored ones" if not any(off.values()) else f"NOT the stored ones: {off}"))


def loud():
    few, job = Q.job(OLD, "FewRandom") | dict(passes=50, keep=[0, 50]), Q.job(OLD, "Loud") | dict(passes=50, keep=[0, 50])
    a, once = B.learn(few), B.learn(job | dict(loud=1))
    table = B.NOW["loud"]
    ran = N.loss_of is B.loss_of and table is not None and bool((table == 1).all())
    nine = B.learn(job)
    sets, table = load(job["sets"])[OLD], B.NOW["loud"]
    where = all(sorted((table[r] == 9).nonzero()[:, 0].tolist()) == sets[str(s)]["random"] and int((table[r] == 1).sum()) == Q.K96.PLACES - len(sets[str(s)]["random"]) for r, s in enumerate(Q.SEEDS))
    same = {k: alike(a[2][k], once[2][k]) for k in ("keep", "kept_seen", "kept_weights")}
    say("Loud once over", ran and all(same.values()) and a[3][0][-3:] == once[3][0][-3:] and not alike(a[2]["keep"], nine[2]["keep"]), "50 passes with factor 1, through Loud's own loss, are " + ("bit for bit few random's: play, visits, weights" if all(same.values()) else f"NOT few random's: {same}") + "; with factor 9 they aren't")
    bites = lambda x: [r[7] for r in x[3] if r[1] == 49]                    # noqa: E731
    say("where it is loud", where, f"9 at each seed's own few random places, 1 at all others. The cap on the gradient's length bit in {', '.join(f'{b:.1%}' for b in bites(nine))} of Loud's steps up to pass 49 (seeds 1 and 2), in {', '.join(f'{b:.1%}' for b in bites(a))} of few random's")

    worst, count = dict(hand=0.0, winners=0.0, value=0.0, number=0.0), dict(steps=0, winners=0, others=0, clipped=0)
    equal, inner, spreads = dict(others=True), N.loss_of, set()

    def loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
        with torch.no_grad():
            z, v = (x.clone() for x in model())

        def grads(f):
            l, u = z.clone().requires_grad_(), v.clone().requires_grad_()
            out = f(game, lambda: (l, u), old, toward, spread, alpha, batch, turned, brake)
            return out.detach(), *torch.autograd.grad(out.sum(), (l, u))
        (x1, l1, v1), (x2, l2, v2) = grads(inner), grads(B.usual_loss)
        up, down, n, ret = batch
        times = torch.stack([B.NOW["loud"][r, B.NOW["at"][r]] for r in (0, 1)])
        # by hand: with p the play now, c a move's credits that still count (not those the clip has stopped) x its ratio, d the log of play over reference:
        # slope of the loss at move a's logit = times / games' visits / spread x (pull x visits x p_a x (d_a - sum of p d) - (c_a - p_a x sum of c))
        logp = z.masked_fill(~game.legal, -math.inf).log_softmax(2)
        p, ratio = logp.exp(), torch.where(game.legal, (logp - old).exp(), 0.0)
        up, down = up.view_as(z), down.view_as(z)
        c = ratio * (up * (ratio < 1.2) + down * (ratio > 0.8))
        d = torch.where(game.legal, logp - toward, 0.0)
        whole = n.sum(1).view(2, 1, 1)
        hand = times[:, :, None] / whole / spread.view(2, 1, 1) * (alpha.view(2, 1, 1) * n[:, :, None] * p * (d - (p * d).sum(2, keepdim=True)) - (c - p * c.sum(2, keepdim=True)))
        size = l1.abs().max().item()
        seen = n > 0
        nine_, one = (times == 9) & seen, (times == 1) & seen
        worst["hand"] = max(worst["hand"], (hand - l1).abs().max().item() / size)
        worst["winners"] = max(worst["winners"], (l1 - 9 * l2)[nine_].abs().max().item() / size)
        worst["value"] = max(worst["value"], (v1 - v2).abs().max().item() / v2.abs().max().item(), ((n * v - ret) / n.sum(1, keepdim=True) - v2).abs().max().item() / v2.abs().max().item())
        equal["others"] &= bool(((l1 - l2)[one].abs() <= 1e-15 * size).all())
        spreads.add(tuple(spread.tolist()))
        count["steps"] += 1
        count["winners"] += int(nine_.sum())
        count["others"] += int(one.sum())
        count["clipped"] += int((((ratio >= 1.2) & (up != 0)) | ((ratio <= 0.8) & (down != 0))).sum())
        return inner(game, model, old, toward, spread, alpha, batch, turned, brake)
    N.loss_of = loss_of
    try:
        B.learn(job | dict(variant=job["variant"] + ",double:1", passes=2, keep=[0, 2]))
    finally:
        N.loss_of = inner
    good = worst["hand"] < 1e-11 and worst["winners"] < 1e-11 and worst["value"] < 1e-11 and equal["others"] and count["steps"] == 64 and min(count.values()) > 0
    say("Loud's gradient", good, f"at the logits and the values, {count['steps']} real minibatches of passes 1 and 2 in double precision, both seeds: the formula written out by hand, off by at most {worst['hand']:.0e} of the largest slope; at {count['winners']:,} visited winning places nine times few random's at the same weights ({worst['winners']:.0e}), at "
        f"{count['others']:,} others the same; the value's slope is the usual one ({worst['value']:.0e}), so the divisor by visits is, too; {count['clipped']} sums stopped by the clip were among them" + ("" if good else f" NOT: {worst} {equal} {count}"))


def seeds():
    job = Q.job(OLD, "FewRandom")
    job |= dict(variant=job["variant"] + ",double:1", passes=6, keep=[0, 1, 6])
    f1, f2 = job["games"]
    run = lambda *f: B.learn(job | dict(game=f[0], games=list(f)))[2]        # noqa: E731
    both, one, two = run(f1, f2), run(f1, f1), run(f2, f2)
    gap = lambda a, b, r, t: (a["keep"][t][r] - b["keep"][t][r]).abs().max().item()      # noqa: E731
    seen = torch.equal(both["kept_seen"][6][0], one["kept_seen"][6][0]) and torch.equal(both["kept_seen"][6][1], two["kept_seen"][6][1])
    near, far = max(gap(both, one, 0, 6), gap(both, two, 1, 6)), min(gap(both, two, 0, 6), gap(both, one, 1, 6))
    say("each seed has its own pay", seen and near < 1e-9 and far > 1e-4 and torch.equal(both["kept_seen"][1], one["kept_seen"][1]), f"six passes in double precision, side by side: seed 1 plays as where both seeds have seed 1's file, seed 2 as where both have seed 2's (chances off by at most {near:.0e}, the same visits); with the other's file each plays otherwise (by {far:.0e} or more)")
    with tempfile.TemporaryDirectory(dir=Q.HOME / "tests") as d:
        stem = Q.K.text(pathlib.Path(d) / "x")
        job["variant"] = job["variant"].replace(",double:1", "")            # in single precision, as the parts
        both = run(f1, f2)
        B.train(stem, json.dumps(job))
        names, bad, log = sorted(x.name for x in pathlib.Path(d).iterdir()), [], B.lengths()
        for r, s in enumerate(Q.SEEDS):
            m = load(f"{stem}-{s}.json")
            play, seen, saved = policies(f"{stem}-{s}", m), visits(f"{stem}-{s}", m), torch.load(f"{stem}-{s}.pt")["at"]
            bad += [f"seed {s}: {k}" for k in Q.differs(m, job, r)]
            bad += [f"seed {s} at {t}" for t in job["keep"] if not torch.equal(play["net", s, t], both["keep"][t][r]) or not torch.equal(seen[t], both["kept_seen"][t][r:r + 1]) or not alike(saved[t]["weights"], [w[r:r + 1] for w in both["kept_weights"][t]])]
            rows = open(f"{stem}-{s}-steps.csv").read().splitlines()
            bad += [f"seed {s}: steps"] if rows != ["t,seed,rms,longest", *(f"{t},{s},{log[t][r][0]:.6g},{log[t][r][1]:.6g}" for t in range(1, 7))] else []
            rows = open(f"{stem}-{s}.csv").read().splitlines()
            bad += [f"seed {s}: csv"] if rows[0] != N.COLUMNS or len(rows) != 1 + len({y.split(",")[4] for y in rows[1:]}) or any(y.split(",")[3] != str(s) or y.split(",")[0] != f"thin_1_2-FewRandom-{s}" for y in rows[1:]) else []
    say("taken apart", not bad and len(names) == 12 and all(x.startswith(("x-1", "x-2")) for x in names), f"the two seeds' files of the same six passes hold each its own half bit for bit, play, visits, weights and log: {', '.join(names)}" + (f" NOT: {bad}" if bad else ""))


def ends_with(f):
    try:
        f()
    except SystemExit as e:
        return e.code


def settings():
    want = {"FewHeavy": (0.1, 0.05, "FewHeavy"), "FewRandom": (0.1, 0.05, "FewRandom"), "ManyLight": (0.1, 0.05, "ManyLight"), "ManyRandom": (0.1, 0.05, "ManyRandom"), "Loud": (0.1, 0.05, "FewRandom"), "Pull": (0.2, 0.05, "FewRandom"), "PullNoShare": (0.2, 0.0, "FewRandom")}      # from the plan, by hand
    turn = policies(Q.first(OLD))
    turn = torch.stack([turn["net", s, 300] for s in (1, 2)])
    base = N.options(K96.NET)[1]
    inner, seen, bad, first, off = N.loss_of, [], [], None, 0.0

    def loss_of(game, model, old, toward, spread, alpha, *rest):
        seen.append((game, old, toward, alpha, B.NOW["at"], B.LOG["t"]))
        return inner(game, model, old, toward, spread, alpha, *rest)

    def mixed(play, share, at, legal):
        x = torch.stack([play[r][at[r]] for r in (0, 1)])
        return (1 - share) * x + share * legal.double() / legal.double().sum(2, keepdim=True)
    N.loss_of = loss_of
    try:
        for arm, (pull, share, four) in want.items():
            seen.clear()
            job = Q.job(OLD, arm)
            _, o, kept, _, _ = B.learn(job | dict(passes=1, keep=[0, 1]))
            game, old, toward, alpha, at, _ = seen[0]
            other = {k: v for k, v in o.items() if base[k] != v}
            gap = (torch.where(game.legal, toward.double().exp(), 0.0) - mixed(turn, share, at, game.legal)).abs().max().item()
            off = max(off, gap)
            fine = alpha.tolist() == torch.tensor([pull] * 2).tolist() and gap < 1e-6 and other == {k: v for k, v in dict(alpha=pull, share=share, share_end=share, alpha_end=pull).items() if base[k] != v} and torch.equal(kept["keep"][0], turn) and job["four"] == four
            fine = fine and [os.path.basename(f) for f in job["games"]] == [f"thin_1_2-{four}-{s}.json" for s in (1, 2)] and (B.NOW["loud"] is not None) == (arm == "Loud") and len(seen) == 32
            fine = fine and (job["passes"], job["keep"], job["seeds"], job["loud"]) == (200, [0, 25, 50, 100, 150, 200], [1, 2], 9 if arm == "Loud" else None)
            first = first if first is not None else kept["kept_seen"][1]
            bad += [arm] if not fine or not torch.equal(first, kept["kept_seen"][1]) else []
        seen.clear()
        kept = B.learn(Q.job(OLD, "Pull") | dict(variant=Q.job(OLD, "Pull")["variant"] + ",every:2", passes=3, keep=[0, 2, 3]))[2]
        late = [x for x in seen if x[5] == 3][0]
        again = (torch.where(late[0].legal, late[2].double().exp(), 0.0) - mixed(kept["keep"][2], 0.05, late[4], late[0].legal)).abs().max().item()
        early = [x for x in seen if x[5] == 2][0]
        before = (torch.where(early[0].legal, early[2].double().exp(), 0.0) - mixed(turn, 0.05, early[4], early[0].legal)).abs().max().item()
    finally:
        N.loss_of = inner
    one = Q.job(Q.BETS[0], "One")
    first_phase = N.options(one["variant"])[1] == base and (one["passes"], one["keep"], one["seeds"], one["start"], one["games"]) == (300, list(range(0, 301, 50)), [1, 2], None, None)
    say("pull and share", not bad and first_phase and again < 1e-6 and before < 1e-6, f"in pass 1 of all seven arms the loss gets the pull of the plan's table (0.2 in the two pull arms, 0.1 else) and as reference the play at the turn with its even share (5%, none in PullNoShare), off by at most {off:.0e}; all else is topic 96's setting, the start is the turn's play bit for bit, "
        f"the games of pass 1 are the same draws in every arm; the reference is renewed as ever (tried with every second pass: {again:.0e}). Phase 1 has topic 96's settings" + ("" if not bad else f" NOT in {bad}"))
    game = L.Game(Q.K.text(Q.plain(OLD)))
    home, eased = B.HOME, N.eased
    with tempfile.TemporaryDirectory(dir=Q.HOME / "tests") as d:
        passes = []

        def later(o, t):
            passes.append(t)
            (pathlib.Path(d) / "STOP").touch() if t == 3 else None
            return eased(o, t)
        real = home.resolve() == Q.HOME.resolve()
        B.HOME, N.eased = pathlib.Path(d), later
        try:
            code = ends_with(lambda: B.train(str(pathlib.Path(d) / "x"), json.dumps(Q.job(OLD, "Loud") | dict(passes=10, keep=[0, 10]))))
        finally:
            B.HOME, N.eased = home, eased
        left = sorted(x.name for x in pathlib.Path(d).iterdir())
    say("STOP, and no error", real and code == 3 and passes == [1, 2, 3] and left == ["STOP"] and math.isnan(game.nash_conv(None)), f"STOP made at the beginning of pass 3 of a part: ended there with code {code} and no file; the trainer's own look at a player's error gives nan")


# ---------------------------------------------------------------- finished parts


def faults(p):
    if not Q.there(p["stem"]):
        return ["missing"]
    j = p["job"]
    g, legal = load(j["game"]), torch.zeros(Q.K96.PLACES, 3, dtype=torch.bool)
    for i, moves in enumerate(g["legal"]):
        legal[i, moves] = True
    first = torch.tensor([b < 0 for b in g["before"]])
    before, w300 = (policies(j["start"]), torch.load(j["start"] + ".pt")["at"][300]["weights"]) if j["start"] else (None, None)
    out = []
    for r, one in enumerate(Q.by_seed(p["stem"])):
        stem, name = Q.K.text(one), one.name
        m = load(stem + ".json")
        out += [f"{name}: {k}" for k in Q.differs(m, j, r)]
        sizes = {".f64": 8 * len(m["index"]) * 3 * Q.K96.PLACES, "-seen.i64": 8 * len(m["index"]) * Q.K96.PLACES}
        if any(os.path.getsize(stem + e) != x for e, x in sizes.items()):
            out.append(f"{name}: size")
            continue
        new = policies(stem, m)
        x = torch.stack(list(new.values()))
        out += [f"{name}: not finite, or not chances that add up to 1"] if not x.isfinite().all() or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5 else []
        w = torch.load(stem + ".pt")["at"]
        out += [f"{name}: .pt"] if list(w) != j["keep"] or not all(y.isfinite().all() and len(y) == len(m["seeds"]) for v in w.values() for y in v["weights"]) else []
        if j["start"]:
            s = m["seeds"][0]
            at = [y[j["seeds"].index(s)][None] for y in w300]
            out += [f"{name}: the start isn't phase 1's end"] if not torch.equal(new["net", s, 0], before["net", s, 300]) or not alike(w[0]["weights"], at) else []
        seen = visits(stem, m)
        out += [f"{name}: games a pass"] if not all((seen[t][:, first].sum(1) == 2 * 2000 * t).all() for t in j["keep"]) else []
        try:
            rows = [y.split(",") for y in open(stem + "-steps.csv").read().splitlines()]
            fine = rows[0] == ["t", "seed", "rms", "longest"] and [(int(a), int(b)) for a, b, *_ in rows[1:]] == [(t, s) for t in range(1, j["passes"] + 1) for s in m["seeds"]] and all(0 < float(a) <= float(b) < math.inf for _, _, a, b in rows[1:])
        except (OSError, ValueError):
            fine = False
        out += [] if fine else [f"{name}: -steps.csv"]
        with open(stem + ".csv") as f:
            head = f.readline().strip().split(",")
            rows = [r.split(",") for r in f]
            out += [f"{name}: .csv"] if any(r[head.index("level")] != "nan" or r[0] != m["game"] or int(r[head.index("seed")]) not in m["seeds"] for r in rows) or not rows else []
    return out


def check(what):
    global torch
    import torch
    rows = Q.parts(what)
    bad = {p["stem"].name: x for p in rows if (x := faults(p))}
    if what == Q.TWO and not bad:                                           # arms of a bet that start alike have to be different runs
        for b in Q.BETS:
            plays = {a: torch.stack([policies(Q.K.text(Q.stem(b, a)) + f"-{s}")["net", s, 25] for s in Q.SEEDS]) for a in Q.ARMS}
            bad |= {f"{b}: {a} and {c}": ["the same play at pass 25"] for a in plays for c in plays if a < c and any(torch.equal(plays[a][r], plays[c][r]) for r in (0, 1))}
    say(what, not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole and finite, with the settings, kept passes and files asked for, 2,000 games a pass, chances that add up to 1, a whole log of steps and no error written anywhere" + ("; pass 0 is phase 1's pass 300 bit for bit, play and weights, and no two arms of a bet play alike at pass 25" if what == Q.TWO else "")
        + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    calls = dict(files=files, lot=lot, gate=gate, stored=stored, loud=loud, seeds=seeds, settings=settings, readers=readers, drawn=drawn, check=check)
    if SECTION in ("stored", "loud", "seeds", "settings"):
        pinned()
    calls[SECTION](*sys.argv[2:])
    sys.exit(bool(FAILED))
