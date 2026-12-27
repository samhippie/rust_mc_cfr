"""Follow-up F23 of batch 13: tests (C:/Users/Sam/.venvs/t29-torch). Started by b13_f23_runs.py, one section at a time. Prints no error of a player

    python b13_f23_tests.py settings     both kinds, on the look's bet and on the eight, against a list written by hand and against the stored A's; the new trainer against the old one, line by line
    python b13_f23_tests.py zero         with no extra rounds, both kinds up to pass 100 on 2-2-3: the stored A bit for bit
    python b13_f23_tests.py step         two extra steps in double precision against a slow second calculation, decision by decision
    python b13_f23_tests.py given        ten passes of own, ten and A: the same uniform numbers draw the games; what the extra rounds are given (games, aims, held play, spread, rate, number of steps); with rate 0 they change nothing at all
    python b13_f23_tests.py middle       a pass kept and saved in the middle of a short run changes nothing at the end (own 5 of 10; ten 15 of 20, between two of its extra rounds as 995 is)
    python b13_f23_tests.py after NAME ...      what finished parts hold, T-2_2_3-own and -ten in look or T-BET-KIND in parts; and how far the extra rounds moved the play
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/b13-f23/bin"
sys.path.insert(0, BIN)
import b13_f23_learn as B                                                   # the pinned copies, from here on

C, K, F, T, R, G, N, L, V, torch = B.C, B.C.K, B.C.F, B.T, B.R, B.G, B.N, B.L, B.V, B.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (B, C, K, F, T, R, G, N, L, V))
FAILED, PLACES, REAL, SEEDS = [], 5_300, 4_820, [1, 2]
KEPT, SAVED = [0, 100, 200, 280, 290, 300, 400, 500, 600, 700, 800, 900, 960, 980, 995, 1000], [300, 995, 1000]
BETS = ["1-1-1", "1-2-4", "2-2-2", "2-1-2", "1-2-2", "1-3-3", "2-3-4", "1-1-2"]


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == 1]
    return kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])


class Stop(Exception):
    pass


class Until(dict):
    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Stop


def upto(job, last, learn=None):
    keep, seen = {}, Until(last)
    try:
        (learn or B.learn)(job, keep, {}, seen, {}, {})
    except Stop:
        return keep, seen
    raise AssertionError("it didn't stop")


def settings():
    bad = []
    for bet in ["2-2-3", *BETS]:
        a = meta(C.stored(bet))
        for kind in ("own", "ten"):
            j = C.job(kind, bet)
            if j != {"lambda": 0.0, "lambda_value": 0.0, "seeds": [1, 2], "passes": 1000, "keep": KEPT, "save": SAVED, "extra": {"kind": kind, "rounds": 4}, "game": f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/part2/games/T_{bet.replace('-', '_')}.json",
                     "exact": f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/part2/exact/T_{bet.replace('-', '_')}.pt", "variant": "net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1,rate:0.003,clip:0,brake:4"}:
                bad.append(f"{bet} {kind}")
            if (a["variant"], a["settings"], a["lambda"], a["lambda_value"], a["file"], a["passes"]) != (j["variant"], N.options(j["variant"])[1], 0.0, 0.0, j["game"], 1000) or [["net", 1, t] for t in KEPT if t != 995] != [x for x in a["index"] if x[:2] == ["net", 1]]:
                bad.append(f"{bet} {kind} against the stored A")
    say("settings", not bad and K.bets() == BETS and (C.KINDS, C.HOLD, C.EACH, L.VALUE) == ({"own": 1, "ten": 10}, 0.1, 125, 0.5), "own after each pass, ten after every tenth, four rounds, minibatches of 125 games, KL 0.1 / spread, value weight 0.5; pass 995 kept and saved beside topic 89's; all else is the stored A's, "
        "on 2-2-3 and on the eight bets" + "".join(f"; NOT {x}" for x in bad))
    old, new = (open(f"{BIN}/{x}.py", encoding="utf-8").read().splitlines() for x in ("t45_learn", "b13_f23_trainer"))
    extra, i = [], 0
    for line in new:
        if i < len(old) and line == old[i]:
            i += 1
        elif i < len(old) and line == old[i].replace("saved=None):", "saved=None, more=None):"):
            i += 1
            extra.append("argument")
        else:
            extra.append(line)
    say("trainer", i == len(old) and len(extra) == 3 and extra[0].startswith("Batch 13's follow-up F23") and extra[1] == "argument" and extra[2].startswith("        if more is not None: more("), "b13_f23_trainer.py is t45_learn.py with one line of description, one argument and one call more, nothing else")


def zero():
    a, stored = meta(C.STORED), V.policies(str(C.STORED))
    kept, x = visits(C.STORED, a)
    good = []
    for kind in ("own", "ten"):
        keep, seen = upto(C.job(kind, rounds=0), 100)
        good += [torch.equal(keep[t][r], stored["net", s, t]) for t in (0, 100) for r, s in enumerate(SEEDS)] + [torch.equal(seen[100], x[kept.index(100)]), B.LAST["more"].steps == 0]
    say("no extra rounds", all(good), f"own and ten with 0 rounds up to pass 100 of 1,000: policies and visits of seeds 1 and 2 {'bit for bit' if all(good) else 'NOT'} the stored A's")


def step():
    game = L.Game(str(K.game(C.LOOK)))
    draw = torch.Generator().manual_seed(2323)
    model = L.Network(game, SEEDS).double()
    inputs = model.x = game.inputs.double()
    everything = list(model.parameters())
    with torch.no_grad():
        for p in everything:
            p.add_(0.3 * torch.randn(p.shape, dtype=torch.float64, generator=draw))
    held = torch.log_softmax(torch.where(game.legal, torch.randn(2, PLACES, 3, dtype=torch.float64, generator=draw), L.MASKED), 2)
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    chances = game.reach(game.plan(even))
    drawn = [N.Drawn(game, torch.multinomial(chances, 250, replacement=True, generator=draw)) for _ in SEEDS]
    aims = [torch.randn(len(d.place), dtype=torch.float64, generator=draw) for d in drawn]
    orders, spread, rate = [torch.randperm(250, generator=draw) for _ in SEEDS], torch.tensor([0.31, 0.47], dtype=torch.float64), 0.002
    before = [p.detach().clone() for p in everything]
    more = B.More(game, SEEDS, "own", 4)
    for batch in B.dealt([d.place for d in drawn], [d.game for d in drawn], aims, torch.arange(250) * 2 // 250, orders, 2, PLACES):
        more.step(batch, held, C.HOLD / spread, rate, model, inputs, everything)
    off, moved, decisions = 0.0, 0.0, 0
    legal = game.legal.tolist()
    for r in range(2):
        w = [p[r].clone() for p in before]
        m, v = [torch.zeros_like(x) for x in w], [torch.zeros_like(x) for x in w]
        for number in (1, 2):
            mine = set(orders[r][125 * (number - 1):125 * number].tolist())
            rows = [(p, a) for p, g, a in zip(drawn[r].place.tolist(), drawn[r].game.tolist(), aims[r].tolist()) if g in mine]
            decisions += len(rows)
            w = [x.detach().requires_grad_() for x in w]
            total = 0.0
            for p, aim in rows:                                             # one decision after the other
                h = inputs[p]
                for k in range(3):
                    h = h @ w[k] + w[3 + k][0]
                    if k < 2:
                        h = 0.5 * h * (1 + torch.erf(h / math.sqrt(2)))
                can = [a for a in range(3) if legal[p][a]]
                whole = sum(torch.exp(h[a]) for a in can)
                play = {a: torch.exp(h[a]) / whole for a in can}
                total = total + 0.5 * ((h[3] - aim) ** 2 - aim ** 2) + 0.1 / spread[r].item() * sum(q * (torch.log(q) - held[r, p, a]) for a, q in play.items())
            g = torch.autograd.grad(total / len(rows), w)
            length = math.sqrt(sum((x ** 2).sum().item() for x in g))
            g = [x * min(1.0, 1 / (length + 1e-6)) for x in g]
            m, v = [0.9 * a + 0.1 * x for a, x in zip(m, g)], [0.999 * a + 0.001 * x * x for a, x in zip(v, g)]
            w = [x - rate * (a / (1 - 0.9 ** number)) / (torch.sqrt(b / (1 - 0.999 ** number)) + 1e-8) for x, a, b in zip(w, m, v)]
        off = max(off, *((x - p[r]).abs().max().item() for x, p in zip(w, everything)), *((x - y[r]).abs().max().item() for x, y in zip(m, more.memory[0])))
        moved = max(moved, *((p[r] - b[r]).abs().max().item() for p, b in zip(everything, before)))
    say("two extra steps", off < 1e-10 and moved > 1e-3 and decisions > 2_000, f"both seeds, {decisions} decisions one by one in double precision: weights and memory off by at most {off:.0e}, while the steps moved them by up to {moved:.1e}")


def given():
    rand, touched, once, over = torch.rand, N.touched, T.once, B.More.rounds_over
    seen = {}

    def run(name, learn=None, rate=None):
        x = seen[name] = dict(uniform=[], first=None, asked=[], over=[])

        def rand_(*a, **k):
            y = rand(*a, **k)
            if k.get("generator") is not None:
                x["uniform"].append(y.clone())
            return y

        def first(g, played, *rest):
            x["first"] = x["first"] or [p[0].place.clone() for p in played]
            return touched(g, played, *rest)

        def asks(g, values):
            x["asked"].append((g, values.clone()))
            return once(g, values)

        def over_(self, t, old, spread, rate_, model, inputs, everything):
            x["over"].append(dict(t=t, past=self.past, spread=spread.clone(), rate=rate_, before=[p.detach().clone() for p in everything], held=self.play(model, inputs).clone()))
            over(self, t, old, spread, rate_ if rate is None else rate, model, inputs, everything)
            x["over"][-1]["steps"] = self.steps
        torch.rand, N.touched, G.touched, T.once, B.More.rounds_over = rand_, first, first, asks, over_
        try:
            job = K.job(C.LOOK, "A") if name == "A" else C.job(name.split()[0])
            x["keep"], x["seen"] = upto(job | dict(keep=[0, 10], save=[10]), 10, learn)
        finally:
            torch.rand, N.touched, G.touched, T.once, B.More.rounds_over = rand, touched, touched, once, over
    run("A", T.learn)
    for kind in ("own", "ten"):
        run(kind)
        run(f"{kind} still", rate=0.0)
    a = seen["A"]
    same = all(len(seen[k]["uniform"]) == 20 and all(torch.equal(x, y) for x, y in zip(seen[k]["uniform"], a["uniform"])) and all(torch.equal(x, y) for x, y in zip(seen[k]["first"], a["first"])) for k in seen)
    say("the games' draws", same, "ten passes: own, ten and A see the same uniform numbers in every pass, and pass 1 has the same games in all three")
    still = all(torch.equal(seen[f"{k} still"]["keep"][10], a["keep"][10]) and torch.equal(seen[f"{k} still"]["seen"][10], a["seen"][10]) and not torch.equal(seen[k]["keep"][10], a["keep"][10]) for k in ("own", "ten"))
    say("nothing else touched", still, "with the extra steps' rate at 0, ten passes with all extra rounds are A's bit for bit (so its memory, draws and lessons stay as they are); with their rate they aren't")
    off, good, lessons = 0.0, True, {}
    for kind, each in (("own", 1), ("ten", 10)):
        x = seen[kind]
        good = good and [o["t"] for o in x["over"]] == list(range(each, 11, each)) and x["over"][-1]["steps"] == 640 and all(abs(o["rate"] - 0.003 * (1 - 0.9 * (o["t"] - 1) / 999)) < 1e-12 for o in x["over"])
        last = x["over"][-1]
        good = good and len(last["past"]) == each
        lessons[kind] = 0
        for j, pass_ in enumerate(last["past"]):
            for r in range(2):
                g, values = x["asked"][4 * (10 - each + j) + 2 * r]         # two calls for each of two runs in every pass
                y, final, aims = values.double().tolist(), g.final.tolist(), []
                for i, own in enumerate(torch.where(g.valid, g.infosets, -1).tolist()):
                    own = [p for p in own if p >= 0]
                    aims += [y[p] for p in own[1:]] + [final[i]]
                place, number, aim = pass_[r]
                good = good and place.tolist() == g.place.tolist() and torch.equal(number, g.game) and len(aims) == len(place)
                off = max(off, (aim.double() - torch.tensor(aims, dtype=torch.float64)).abs().max().item())
                lessons[kind] += len(aims) / 2
        for r in range(2):
            h = L.Game(str(K.game(C.LOOK))) if r == 0 else h
            z = h.inputs
            for k in range(3):
                z = z @ last["before"][k][r] + last["before"][3 + k][r]
                z = torch.nn.functional.gelu(z) if k < 2 else z
            off = max(off, (torch.log_softmax(torch.where(h.legal, z[:, :3], L.MASKED), 1).exp() - last["held"][r].exp()).abs().max().item())
    say("what they are given", good and off < 1e-6, f"at pass 10: own has that pass's games ({lessons['own']:.0f} lessons a seed), ten those of passes 1 to 10 ({lessons['ten']:.0f}); aims are the next own guess of the game's own pass or the result, held play is the one just before, "
        f"off by at most {off:.0e}; the pass's rate; 640 steps in ten passes with both")


def middle():
    good, off, text = [], 0.0, []
    for kind, passes, mid, extra in (("own", 10, 5, 320), ("ten", 20, 15, 640)):
        ends = []
        for marks in ([passes], [mid, passes]):
            job = C.job(kind) | dict(passes=passes, keep=[0, *marks], save=marks)
            job["variant"] = job["variant"].replace("avg_from:200", "avg_from:2")      # so that there are averaged weights
            keep, avg, seen, last, saved = {}, {}, {}, {}, {}
            game, _, o, rows, _ = B.learn(job, keep, avg, seen, last, saved)
            more, x = B.LAST["more"], saved[passes]
            good += [o["avg_from"] == 2, list(keep) == [0, *marks], list(avg) == marks, list(seen) == [0, *marks], list(saved) == marks]
            ends.append(([keep[0], keep[passes], avg[passes], seen[passes], *last["weights"], *last["avg"], *(y for k in ("weights", "avg", "m", "v") for y in x[k]), *x["extra"]["m"], *x["extra"]["v"], *more.first], (rows, more.rows, x["steps"], x["extra"]["steps"])))
        same = len(ends[0][0]) == len(ends[1][0]) and all(torch.equal(x, y) for x, y in zip(ends[0][0], ends[1][0])) and ends[0][1] == ends[1][1]
        x = saved[mid]                                                      # of the run with the middle pass
        good += [same, x["steps"] == 32 * mid, x["extra"]["steps"] == extra, len(x["extra"]["m"]) == len(x["m"]), not torch.equal(keep[mid], keep[passes]), not torch.equal(avg[mid], avg[passes])]
        for key, play in (("weights", keep[mid]), ("avg", avg[mid])):
            off = max(off, (torch.log_softmax(torch.where(game.legal, network(x[key], game.inputs), L.MASKED), 2).double().exp() - play).abs().max().item())
        text.append(f"{kind}, {passes} passes with and without {mid}: {len(ends[0][0])} tensors and all readings {'the same' if same else 'NOT the same'}, {x['steps']} and {x['extra']['steps']} steps at {mid}")
    say("a middle pass", all(good) and off < 1e-6, "play, averaged play, visits, weights, both memories bit for bit as without it. " + "; ".join(text) + f"; its weights, latest and averaged, give the play kept then, off by at most {off:.0e}")


def network(weights, x):
    for k in range(3):
        x = torch.matmul(x, weights[k]) + weights[3 + k]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return x[..., :-1]


def after(*names):
    bad, off, apart, alike, text, steps = {}, 0.0, 0.0, True, [], {}
    index = [["net", s, t] for t in KEPT for s in SEEDS] + [["avg", s, t] for t in KEPT if t >= 200 for s in SEEDS]
    file, usual = None, N.touched
    for name in names:
        _, bets, kind = name.split("-", 2)
        bet, each, no = bets.replace("_", "-"), {"own": 1, "ten": 10}[kind], []
        stem = str(C.stem(kind, bet)).replace("\\", "/")
        if file != str(K.game(bet)).replace("\\", "/"):                     # A's stored play in this bet and the games of its first pass, drawn again
            file, a = str(K.game(bet)).replace("\\", "/"), meta(C.stored(bet))
            game, theirs, places = L.Game(file), V.policies(str(C.stored(bet))), []

            def catch(g, played, *rest):
                places.append([p[0].place.clone() for p in played])
                return usual(g, played, *rest)
            N.touched = catch
            try:
                upto(K.job(bet, "A") | dict(keep=[0, 1]), 1, T.learn)
            finally:
                N.touched = usual
        m, w, plays = meta(stem), torch.load(f"{stem}.pt"), V.policies(stem)
        if any(m[k] != a[k] for k in ("variant", "settings", "lambda", "lambda_value", "passes", "game", "file", "infosets", "actions")) or m["file"] != file or m["index"] != index or m["extra"] != {"kind": kind, "rounds": 4, "steps": 64_000}:
            no.append("settings or index")
        steps[kind] = steps.get(kind, set()) | {m["extra"]["steps"]}
        if os.path.getsize(f"{stem}.f64") != 8 * len(index) * PLACES * 3 or os.path.getsize(f"{stem}-seen.i64") != 8 * len(KEPT) * 2 * PLACES:
            no.append("size")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for q in w["at"].values() for x in [*q["weights"], *q["avg"], *q["m"], *q["v"], *q["extra"]["m"], *q["extra"]["v"]]] + list(plays.values())
        rows = [x.split(",") for x in open(f"{stem}.csv").read().splitlines()]
        cells = [(x, c, int(r[4])) for r in rows[1:] for x, c in zip(r[3:], rows[0][3:])]
        far = [[float(z) for z in x.split(",")] for x in open(f"{stem}-extra.csv").read().splitlines()[1:]]
        if not all(torch.isfinite(x).all() for x in tensors) or not all(math.isfinite(float(x)) if x else c == "average" and t < 200 for x, c, t in cells) or len(rows) != 1 + 2 * 151 or not all(math.isfinite(z) for x in far for z in x):
            no.append("not finite")
        if [(x[0], x[1], x[2]) for x in far] != [(t, s, 64 * t) for t in range(each, 1001, each) for s in SEEDS]:
            no.append("extra rounds")
        if {t: (q["steps"], q["extra"]["steps"]) for t, q in w["at"].items()} != {300: (9_600, 19_200), 995: (31_840, 63_680 if kind == "own" else 63_360), 1000: (32_000, 64_000)}:
            no.append("steps")
        _, seen = visits(stem, m)
        first = game.before == game.A * game.NI
        for seat in (0, 1):
            begins = seen[:, :, first & (game.player == seat)].sum(2)
            if not torch.equal(begins, 2000 * torch.tensor(KEPT)[:, None].expand_as(begins)):
                no.append("games a pass")
        for t, q in w["at"].items():
            for who, key in (("net", "weights"), ("avg", "avg")):
                x = torch.log_softmax(torch.where(game.legal, network(q[key], game.inputs), L.MASKED), 2).double().exp()
                off = max(off, *((x[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate(SEEDS)))
        if any((p[~game.legal] != 0).any() or (p.sum(1) - 1).abs().max() > 1e-5 or not (p[REAL:, 1] == 1).all() for p in plays.values()):
            no.append("policies or empty moves")
        apart = max(apart, *((plays["net", s, 0] - theirs["net", s, 0]).abs().max().item() for s in SEEDS))
        alike = alike and all(torch.equal(w["first"][r], places[0][r]) for r in range(2))
        if no:
            bad[name] = no
        for what, some in (("all 1,000 passes", far), ("the last 100", [x for x in far if x[0] > 900])):
            mean = [sum(x[k] for x in some) / len(some) for k in (3, 4, 5, 6)]
            text.append(f"     {name}, {what}: KL from before to after one time of extra rounds {mean[0]:.2e} at real choices, {mean[1]:.2e} at all visited places; the ordinary rounds of the pass before it {mean[2]:.2e} and {mean[3]:.2e}")
    say("parts", not bad, f"{len(names) - len(bad)} of {len(names)} have the stored A's settings, both lambdas, game file, the kept passes with 995 and sizes, finite numbers everywhere (both memories and the readings included), 2,000 games a pass for both seats, 32 ordinary steps a pass, chance exactly 1 at the empty moves"
        + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))
    say("extra steps", all(x == {64_000} for x in steps.values()), ", ".join(f"{k} {'/'.join(f'{y:,}' for y in sorted(x))}" for k, x in steps.items()) + " in each part, 64 a pass on average; at passes 300, 995 and 1,000 as many as they should be" + ("" if not bad else ", but see above"))
    say("pass 1", alike and apart == 0, f"the same games in {', '.join(steps)} and A, both seeds; play at pass 0 off the stored A's by {apart:.0e}")
    say("saved weights", off < 1e-6, f"those of passes 300, 995 and 1,000, latest and averaged, give the policies kept then, off by at most {off:.0e}")
    print("\n".join(text))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, zero=zero, step=step, given=given, middle=middle, after=after)[what](*rest)
    sys.exit(bool(FAILED))
