"""Topic 68: tests of t68_learn.py before any result            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t68_tests.py [PART ...]        parts: sure, play, stored, many, pull, table, files; all without a name. Started by `t68_runs.py tests`, which uses the frozen trainer

  sure     t68_core.sure_places marks the same places as topic 52's rule, on all its games
  play     one round's play is topic 52's bit for bit, with one disguise and with new ones, on a game with a public card, too
  stored   with topic 52's settings, seeds and games: its stored runs bit for bit. signal 25080, seed 1, all 800 rounds with `one` and with `new`: the spread of every round, every reading they share, the kept policies and
           the last and averaged weights. duel 38928, seed 2, the first 100 of 800 rounds: spreads and readings
  many     64 disguises come back: only these 64 are ever worn, all about as often; both players of a game wear the same one; none is among the unseen; each seed has its own; the hidden cards are those of `one`, game by game
  pull     amendment 1, with a table, expected games and uniform play as the reference that never changes. In the loss itself, at a rough policy: the pull's gradient over the gain's at last decisions, in payoffs of range 2, is
           alpha with old:1 and alpha x the spread with old:0. At rest, one seat's last decisions learning: alpha x (ln p(a) - ln p(b)) is the difference of what the moves bring, slope 1 with old:1. With old:0 it is one over the spread, so the test can fail
           (The rest part was rewritten five times on 2026-12-26, limit 3%, in the second and third versions 2%: with both players learning there was nothing to come to rest at, moves that get a handful of games fall
           short of their point of rest because the push fades with their chance, one game alone has too few pairs, and 16,000 games were too coarse. The part on the loss was added. The trainer is the same)
  table    the table against t45_learn.py's (topic 55's), whole runs on the same games. Then it learns Kuhn poker with the topic's settings: its value and its error
  files    what a run writes: which policies, under which disguises, and that they are those of the weights it kept
"""

import collections
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import torch
import t68_core as K
sys.path.insert(0, str(K.BIN))                                              # the frozen trainer and what it imports
import t68_learn as X

assert X.HERE == os.path.normcase(str(K.BIN)), X.__file__
T, N, L = X.T, X.T.N, X.L
OLD = K.T52
KUHN, LEDUC = str(OLD / "games/kuhn_3.json"), str(OLD / "games/leduc_ranks_4_cap_1.json")
RESULTS = []


def say(name, ok, text):
    RESULTS.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def far(a, b):
    return (a - b).abs().max().item()


def learner(path, text, seed=1):
    l = X.Learner(T.Game(path), X.options(text), seed)
    return l, l.net.start(seed)


def test_sure():
    files = sorted((OLD / "games").glob("*.json"))
    both = [(T.sure_places(g), K.sure_places(g)) for g in (json.loads(f.read_text()) for f in files)]
    say("places where a fold can't be right", all(a == b for a, b in both) and sum(sum(a) for a, _ in both) > 20, f"the same in {len(files)} games, {sum(sum(a) for a, _ in both)} places")


def test_play():
    for path in (KUHN, LEDUC):
        for one in (0, 1):
            a = X.Learner(T.Game(path), X.options(f"one:{one}"), 1)
            b = T.Learner(T.Game(path), T.options(f"one:{one}"), 1)
            w = a.net.start(1) + 0.3 * torch.randn(len(a.net.start(1)), generator=T.stream("rough", 1))
            x, y = a.play(w, 3000, a.draws, a.masks), b.play(w, 3000, b.draws, b.masks)
            same = all(torch.equal(getattr(x, k), getattr(y, k)) for k in ("leaf", "g", "infoset", "action", "old", "value", "adv", "ret")) and (x.disguise is None if one else torch.equal(x.disguise, y.disguise))
            say(f"play as topic 52's, {a.game.name}, one:{one}", same and torch.equal(a.draws.get_state(), b.draws.get_state()), f"{len(x.adv)} decisions bit for bit")


def table_of(path):
    rows = [r.split(",") for r in open(path).read().splitlines()]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def test_stored():
    out = K.TESTS
    out.mkdir(parents=True, exist_ok=True)
    for name, seed, stop in (("signal_seed_25080", 1, 0), ("duel_seed_38928", 2, 100)):
        for wear, one in (("one", 1), ("new", 0)):
            old, new = str(OLD / f"parts/{name}-{wear}-g4000-w64-p1-trunk"), str(out / f"{name}-{wear}-old")
            text = f"games:4000,width:64,passes:1,one:{one}"
            want = json.load(open(old + ".json"))["settings"]
            same_settings = {k: v for k, v in X.options(text).items() if k in want} == want
            X.run(new, str(OLD / f"games/{name}.json"), str(seed), 800, text, stop)
            a, b = table_of(new + ".csv"), [r for r in table_of(old + ".csv") if int(r["seed"]) == seed]
            last = stop or 800
            s, z = ({int(r["t"]): r["value"] for r in d if r["what"] == "spread" and int(r["t"]) <= last} for d in (a, b))
            p = {(r["what"].split()[0], int(r["t"])): (r["value"], r["second"]) for r in a if r["what"].endswith(" own")}
            q = {(r["what"], int(r["t"])): (r["value"], r["second"]) for r in b if r["what"] in ("last", "avg") and int(r["t"]) <= last and int(r["t"]) % 100 == 0}
            say(f"topic 52's stored run, {name}, {wear}, seed {seed}", same_settings and len(s) == last and s == z and p == q, f"spread of rounds 1 to {last}: {sum(s[t] == z[t] for t in z)} the same to 17 digits; errors of {len(q)} readings, plain and without folds: "
                f"{sum(p[k] == q[k] for k in q)} the same")
            if not stop:
                kept, theirs = policies(new), T.policies(old)
                same = [torch.equal(kept["own", who, seed, 800], theirs["trunk", "", who, seed, 800]) for who in ("last", "avg")]
                x, y = torch.load(new + ".pt")[seed], torch.load(old + ".pt")[seed]
                same += [torch.equal(x[k], y[k]) for k in ("last", "average")]
                say(f"  its policies and weights at round 800, {wear}", all(same), f"last and averaged policy under {len(kept['own', 'avg', seed, 800])} disguise(s), {x['last'].numel()} weights each: {sum(same)} of 4 bit for bit")


def policies(stem):
    m = json.load(open(stem + ".json"))
    x = torch.frombuffer(bytearray(open(stem + ".f64", "rb").read()), dtype=torch.float64).view(m["shape"])
    return {tuple(k): q for k, q in zip(m["index"], x)}


def test_many():
    rounds, games = 25, 4000
    for path in (KUHN, LEDUC):
        g = T.Game(path)
        raw = json.load(open(path))["tree"]
        top = [-1] * len(raw["kids"])                                      # which child of the first chance move, the hidden cards, a node lies behind
        for u, kids in enumerate(raw["kids"]):
            for k, v in enumerate(kids):
                top[v] = k if u == 0 else top[u]
        cards = torch.zeros(g.L, dtype=torch.long)
        cards[g.leaf[g.leaf >= 0]] = torch.tensor(top)[g.leaf >= 0]
        assert raw["infoset"][0] == -1
        dealt = {}
        for name in ("one", "64", "new"):
            l, w = learner(path, K.settings(name, "045"))
            seen, asked, play, answer = [], [], l.play, l.answer

            def spy(*x, play=play, seen=seen):
                seen.append(play(*x))
                return seen[-1]

            def ask(w, x, i, answer=answer, asked=asked):
                if len(asked) < 60 or len(asked) % 50 == 0:
                    asked.append((x[:, -X.DIM:].clone(), i.clone()))
                else:
                    asked.append(None)
                return answer(w, x, i)
            l.play, l.answer = spy, ask
            l.train(w, rounds, lambda t: (0.045, 0.05), lambda t: 1e-3)
            dealt[name] = torch.stack([cards[b.leaf] for b in seen]), l.draws.get_state(), torch.stack([b.leaf for b in seen])
            if name != "64":
                continue
            own = {tuple(x): k for k, x in enumerate(l.own.tolist())}
            worn = torch.tensor([own.get(tuple(x), -1) for b in seen for x in b.disguise.tolist()])
            n = torch.bincount(worn.clamp_min(0), minlength=64)
            want = rounds * games / 64
            chi = ((n - want) ** 2 / want).sum().item()
            say(f"64 disguises, {g.name}", len(own) == 64 and int(worn.min()) == 0 and abs(chi - 63) < 4 * (2 * 63) ** 0.5, f"in {len(worn)} games only these 64 are worn, each {int(n.min())} to {int(n.max())} times ({want:.0f} expected; chi-square {chi:.0f} on 63)")
            rows = [x for x in asked if x]
            unseen = {tuple(x) for x in l.unseen.tolist()}
            say("  in training, too", all(tuple(x) in own for y, _ in rows for x in y.unique(dim=0).tolist()) and len(unseen) == 64 and not unseen & set(own), f"every one of {sum(len(y) for y, _ in rows)} rows looked at; none of the 64 unseen ones among them")
            rough = w + 0.3 * torch.randn(len(w), generator=T.stream("rough", 1))
            b = X.Learner.play(l, rough, 2000, l.draws, l.masks)
            again, wrong = (X.Learner.answer(l, rough, torch.cat([l.x[b.infoset], d], 1), b.infoset)[0] for d in (b.disguise[b.g], b.disguise[b.g.roll(1000)]))
            say("  a row's disguise is its game's", far(b.old, again) < 1e-4 and far(b.old, wrong) > 0.05, f"{len(b.g)} decisions of both players: the policy that played them comes out again from place and disguise (off by {far(b.old, again):.0e}, with other games' disguises by {far(b.old, wrong):.1f})")
            other, more = learner(path, K.settings("64", "045"), 2)[0].own, learner(path, K.settings("64", "100"), 1)[0].own
            say("  by game and seed", far(other, l.own) > 0.1 and torch.equal(more, l.own) and (path == KUHN or far(l.own, first) > 0.1), "seed 2 and the other game have others, the other pull the same")
            first = l.own
        say(f"the same deals, {g.name}", all(torch.equal(dealt["one"][0], dealt[k][0]) and torch.equal(dealt["one"][1], dealt[k][1]) for k in ("64", "new")),
            f"the hidden cards of all {rounds * games} games are the same with `one`, `64` and `new`, and so is the stream afterwards; their moves differ in {(dealt['one'][2] != dealt['64'][2]).double().mean():.0%} of the games")


def expected(l, n):
    """Play without luck: the leaves at even steps of the cumulated chances"""
    g = l.game

    def play(w, games, draws, masks):
        logp, v = l.table(w)
        ends = g.reach(g.plan(logp.double().exp())).cumsum(0)
        leaf = torch.searchsorted(ends, (torch.arange(n, dtype=torch.float64) + 0.5) / n * ends[-1], right=True).clamp_max(g.L - 1)
        i = g.infosets[torch.cat([leaf, leaf + g.L])]
        return l.batch(leaf, None, torch.cat([logp, logp[:1]])[i], torch.cat([v, v[:1]])[i])
    return play


def ends_there(g):
    """Places after which the player decides no more"""
    more = {b // g.A for b in g.before.tolist() if b < g.A * g.NI}
    return [i for i in range(g.NI) if i not in more]


def test_pull():
    # the loss's two parts at a rough policy, without any training: move by move, the pull's gradient over the gain's, each over what it is in payoffs
    for path in (KUHN, str(OLD / "games/signal_seed_53972.json"), LEDUC):
        for old, alpha in ((1, 0.045), (1, 0.1), (0, 0.1)):
            l, w = learner(path, f"one:1,kind:table,double:1,old:{old},alpha:{alpha}")
            g = l.game
            w = w + torch.randn(len(w), generator=T.stream("rough", 1), dtype=w.dtype)
            b = expected(l, 300_000)(w, 0, None, None)
            rows, toward, p = torch.arange(len(b.adv)), l.reference(None, 0, b), l.table(w)[0].exp()

            def slope(a, l=l, w=w, b=b, rows=rows, toward=toward, g=g):
                y = w.clone().requires_grad_(True)
                return torch.autograd.grad(l.loss(y, b, rows, toward, a), y)[0][:g.NI * g.A].view(g.NI, g.A)
            gain, pull, seen, r = slope(0.0), slope(alpha) - slope(0.0), torch.bincount(b.infoset, minlength=g.NI), []
            for i in ends_there(g):
                q, _ = N.values(g, p, int(g.player[i]))
                m = g.legal[i]
                e = p[i, m] * (q[i, m] - (p[i, m] * q[i, m]).sum())
                d = (p[i, m] * m.sum()).log()
                f = p[i, m] * (d - (p[i, m] * d).sum())
                big = (e.abs() > 0.02) & (f.abs() > 0.02) if seen[i] > 1000 else torch.zeros_like(e, dtype=torch.bool)
                r += ((pull[i, m] / f) / (-gain[i, m] / e))[big].tolist()
            r, want = torch.tensor(r), alpha if old else alpha * b.spread.item()
            say(f"pull in the loss, {g.name}, alpha {alpha}, old:{old}", len(r) >= 8 and abs(r.median().item() / want - 1) < 0.005 and (old or abs(want / alpha - 1) > 0.03), f"{len(r)} moves at last decisions: {r.median():.5f} in payoffs (middle 80% {r.quantile(.1):.5f} to {r.quantile(.9):.5f}), should be {want:.5f}")
    # where the training comes to rest. Only one seat's last decisions learn, everything else stays at uniform play, so what the moves bring is fixed and there is one point of rest
    # The pairs of moves are chosen by payoffs alone (each move in at least one of 320 games at rest) and taken together from three games.
    # 128,000 games a round, because expected() rounds: with 16,000 a Leduc place got 142 games, and what its moves brought in those was off by up to 0.03
    for old, alpha in ((1, 0.045), (1, 0.1), (0, 0.3)):
        x, y, units, by, n, rounds = [], [], [], [], 128_000, 60
        for name in ("signal_seed_53972", "signal_seed_39950", "leduc_ranks_4_cap_1"):
            before = len(x)
            for seat in (0, 1):
                l, w = learner(str(OLD / f"games/{name}.json"), f"one:1,kind:table,double:1,passes:1,every:1000000,games:{n},old:{old},alpha:{alpha}")
                g, real, last = l.game, l.net, torch.zeros(l.game.NI, 1, dtype=torch.bool)
                assert abs((g.value.max() - g.value.min()).item() - 2) < 1e-12
                last[[i for i in ends_there(g) if g.player[i] == seat]] = True

                def held(w, x, real=real, last=last):
                    logits, v = real(w, x)
                    return torch.where(last, logits, 0.0), v
                l.net, l.play = held, expected(l, n)
                w, _, spreads, _ = l.train(w, rounds, lambda t: (alpha, 0.0), lambda t: 0.01 * (1 - 0.999 * (t - 1) / (rounds - 1)))
                p, unit = l.table(w)[0].double().exp(), 1 if old else 1 / spreads[-1]      # unit: what the slope on payoffs should be
                units.append(unit)
                q, cf = N.values(g, p, seat)
                reach = g.plan(p)
                for i in last[:, 0].nonzero()[:, 0].tolist():
                    k = g.legal[i].nonzero()[:, 0].tolist()
                    rest = cf[i] * reach[g.before[i]] * torch.softmax(q[i, k] * unit / alpha, 0)
                    for m, a in enumerate(k[1:], 1):
                        if min(rest[m], rest[0]) >= 1 / 320:
                            x.append(unit * (q[i, a] - q[i, k[0]]).item())
                            y.append(alpha * (p[i, a] / p[i, k[0]]).log().item())
            by.append(len(x) - before)
        slope = sum(a * b for a, b in zip(x, y)) / max(sum(a * a for a in x), 1e-300)
        say(f"pull at rest, three games, alpha {alpha}, old:{old}", abs(slope - 1) < 0.03 and len(x) >= 8 and (old or min(units) > 1.3), f"{len(x)} pairs of moves ({by} by game): slope over what it should be {slope:.4f}, one over the spread {min(units):.3f} to {max(units):.3f}; "
            f"furthest from the line {max((abs(b - a) for a, b in zip(x, y)), default=0):.4f} at differences up to {max(map(abs, x), default=0):.3f}")


def advantages64(game, values):
    """t29_learn.advantages in double precision"""
    v = torch.cat([values, torch.zeros(1, dtype=values.dtype)])[game.infosets]
    adv, after, later = torch.zeros_like(v), torch.zeros(len(v), dtype=v.dtype), game.final
    for k in reversed(range(v.shape[1])):
        ok = game.valid[:, k]
        a = later - v[:, k] + 0.95 * after
        adv[:, k] = torch.where(ok, a, 0.0)
        after, later = torch.where(ok, a, after), torch.where(ok, v[:, k], later)
    return adv[game.valid], (adv + v)[game.valid]


def test_table():
    for path in (KUHN, LEDUC):
        rounds, games = 24, 1000
        l, w = learner(path, f"one:1,kind:table,old:1,passes:2,double:1,games:{games},every:5,avg:0.9,rate:0.003333")
        g = l.game

        def play(w, n, draws, masks):                                       # t45_learn.py's way to draw its games
            logp, v = l.table(w)
            ends = g.reach(g.plan(logp.double().exp())).cumsum(0)
            leaf = torch.searchsorted(ends, torch.rand(n, dtype=torch.float64, generator=draws) * ends[-1], right=True).clamp_max(g.L - 1)
            i = g.infosets[torch.cat([leaf, leaf + g.L])]
            return l.batch(leaf, None, torch.cat([logp, logp[:1]])[i], torch.cat([v, v[:1]])[i])
        l.play = play
        last, average, _, _ = l.train(w, rounds, lambda t: (0.1, 0.05), lambda t: 0.003333 * (1 - 0.9 * (t - 1) / (rounds - 1)), avg_from=6)
        game, keep, end = L.Game(path), torch.zeros(g.NI, dtype=torch.bool), {}
        keep[0] = True
        _, o = N.options(f"x=kind:table,games:{games},double:1,share:0.05,every:5,avg:0.9,avg_from:6")
        usual, L.advantages = L.advantages, advantages64
        try:
            N.learn(game, [1], rounds, o, collections.defaultdict(lambda: game.legal.double()), keep, end=end)
        finally:
            L.advantages = usual
        a, b = (torch.cat([p.flatten() for p in end[k]]) for k in ("weights", "avg"))
        say(f"table as topic 55's, {g.name}", o["rate"] == 0.003333 and far(last, a) < 1e-9 and far(average, b) < 1e-9 and far(last, w) > 0.01, f"{rounds} rounds, {rounds * 32} steps: logits and values off by at most {far(last, a):.0e}, the averaged ones by {far(average, b):.0e}; "
            f"the run moved them by up to {far(last, w):.2f}")
    l, w = learner(KUHN, K.settings("table", "045"))
    g, rounds = l.game, 800
    _, average, _, _ = l.train(w, rounds, lambda t: (0.045, 0.05), lambda t: l.o["rate"] * (1 - 0.9 * (t - 1) / (rounds - 1)), avg_from=200)
    q = l.policies(average)[0]
    error, value = g.nash_conv(q), (g.reach(g.plan(q)) * g.value).sum().item()
    say("the table learns Kuhn poker", error < 0.01 and abs(value + 1 / 36) < 0.003, f"averaged, after 800 rounds with the topic's settings: error {error:.4f} of the range (uniform play {T.uniform_play(g)[0]:.3f}); player 1 gets {value:.4f}, exact play {-1 / 36:.4f}")


def test_files():
    K.TESTS.mkdir(parents=True, exist_ok=True)
    for wear in K.WEARS:
        stem, text = str(K.TESTS / f"files-{wear}"), K.settings(wear, "100") + ",games:300"
        X.run(stem, LEDUC, "1,2", 300, text)
        d, o, state = policies(stem), X.options(text), torch.load(stem + ".pt")
        sets = ("own", "unseen") if wear == "64" else ("own",)
        want = {(s, who, seed, t) for s in sets for seed in (1, 2) for who in ("last", "avg") for t in (100, 200, 300) if who == "last" or t >= 200}
        good = [set(d) == want, all(len(q) == (1 if wear in ("one", "table") else 64) for q in d.values()), o["alpha"] == 0.1 and o["old"] == 1]
        for seed in (1, 2):
            l = learner(LEDUC, text, seed)[0]
            for who, k in (("last", "last"), ("avg", "average")):
                good.append(torch.equal(l.under(state[seed][k], l.own if wear == "64" else l.unseen), d["own", who, seed, 300]))
                if wear == "64":
                    good.append(torch.equal(l.under(state[seed][k], l.unseen), d["unseen", who, seed, 300]) and torch.equal(l.unseen, learner(LEDUC, K.settings("new", "100"), 1)[0].unseen))
        rows = table_of(stem + ".csv")
        s = [r for r in rows if r["what"] == "spread"]
        good.append(len(s) == 600 and all(float(r["second"]) == 0.1 for r in s))
        say(f"files, {wear}", all(good), f"{len(d)} kept policies of 2 seeds, {sum(good)} of {len(good)} checks; the pull's strength is 0.1 in every round, the spread {min(float(r['value']) for r in s):.2f} to {max(float(r['value']) for r in s):.2f}")


if __name__ == "__main__":
    begun = time.time()
    for part in sys.argv[1:] or ["sure", "play", "stored", "many", "pull", "table", "files"]:
        globals()["test_" + part]()
    print(f"{sum(RESULTS)} of {len(RESULTS)} hold, {time.time() - begun:.0f} s")
    print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(RESULTS))
