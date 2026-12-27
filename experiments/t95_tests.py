"""Topic 95: tests (C:/Users/Sam/.venvs/t29-torch). Started by t95_runs.py under its lock. Prints no gain, no KL and no error of a player

    python t95_tests.py settings         every phase's settings beside topic 89's stored arm A, differing only as planned
    python t95_tests.py training         on 2-2-3, all from one player: against topic 84's trainer uncut (a), twelve side by side against two (b), one run's rate changed (c), steps and games a minibatch (d), the state read back (e), the counts against slow ones (f), the long check's three rates
    python t95_tests.py sixteen          2-2-3's calm branches with 16 runs against those with 12 that were there first (look/branches-look1)
    python t95_tests.py after BET ...    what finished files hold: players and branches, and the long check where it is there
"""

import itertools
import json
import math
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t95/bin"
sys.path.insert(0, BIN)
import t95_learn as T                                                       # the pinned copies, from here on

C, G, N, L, V, torch = T.C, T.G, T.N, T.L, T.V, T.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (T, C, G, N, L, V))
FAILED, T89 = [], "F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/"
MULTIPLES, RUNS = (1, 2, 4, 8, 16, 32), [(k, s) for k in (1, 2, 4, 8, 16, 32) for s in (1, 2)]
OF = {k: RUNS + ([(64, 1), (64, 2), (128, 1), (128, 2)] if k == "calm" else []) for k in ("base", "wide", "calm", "few")}      # (multiple, seed) of a setting's branches, in order
PLAN = {"base": dict(rate=0.001, clip=0.2, brake=0.0), "wide": dict(rate=0.00025, clip=0.2, brake=0.0, width=256), "calm": dict(rate=0.001, clip=0.2, brake=0.0, games=8000), "few": dict(rate=0.001, clip=0.2, brake=0.0, games=500, batches=4)}      # what differs from topic 89's A


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


class Stop(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies' and the saved state: ends the training there"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Stop


def same(a, b):
    """Two nested things, bit for bit"""
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b)) if isinstance(a, (list, tuple)) else a == b


def settings():
    a, bad = json.load(open(f"{T89}part2/look/T-2_2_3-A.json")), []
    base = a["settings"] | dict(batches=16)                                 # the new key: it was fixed at 16
    say("arm A", (a["lambda"], a["lambda_value"], a["passes"]) == (0.0, 0.0, 1000) and all(json.load(open(f"{T89}parts2/T-{b}-A.json"))["settings"] == a["settings"] for b in ("1_1_1", "2_3_4")), "topic 89's stored one has lambda 0 for credit and aim and 1,000 passes; its settings: " + ", ".join(f"{k} {v}" for k, v in a["settings"].items()))
    for name, differs in PLAN.items():
        o = G.options(C.VARIANTS[name])[1]
        text = {k: o[k] for k in o if o[k] != base.get(k)}
        ok = text == {k: v for k, v in differs.items() if v != base[k]} and set(o) == set(base)
        for bet, phase in itertools.product((C.LOOK, *C.BETS), ("players", "branches", "long")):
            if phase == "players" and name in ("calm", "few") or phase == "long" and name != "base":
                continue
            j = C.job(phase, bet, name, 0.001)
            seeds, passes = ([1] if phase == "long" else [1, 2]), dict(players=300, branches=320, long=1000)[phase]
            folder = f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t95/{'look/' if bet == '2-2-3' else ''}"
            ok = ok and (phase != "branches" or j["groups"] == [[[1, 2, 4, 8, 16, 32], 1536 if name == "calm" else 768]] + ([[[64, 128], 2560]] if name == "calm" else []))
            want = (C.VARIANTS[name], 0.0, seeds, passes, f"{folder}games/T_{bet.replace('-', '_')}.json", None if phase == "players" else f"{folder}players/T-{bet.replace('-', '_')}-{'wide' if name == 'wide' else 'base'}.pt")
            ok = ok and (j["variant"], j["lambda"], j["seeds"], j["passes"], j["game"], j.get("state"), j["pad"]) == (*want, None if phase == "players" else 1536 if name == "calm" else 768)
        bad += [] if ok else [name]
        say(f"settings {name}", ok, f"players, branches and long check, 2-2-3 and the four bets; differs from A in " + ", ".join(f"{k} {v} ({base.get(k)})" for k, v in text.items()))
    rate = [[C.usual(n, t) for t in (1, 301, 1000)] for n in ("base", "wide")]
    say("rates", all(abs(x - y) < 1e-15 for x, y in zip(rate[0] + rate[1], (0.001, 0.001 * (1 - 0.9 * 300 / 999), 0.0001, 0.00025, 0.00025 * (1 - 0.9 * 300 / 999), 0.000025))) and C.MULTIPLES == {k: [r[0] for r in OF[k][::2]] for k in PLAN}, f"in passes 1, 301, 1,000: base {', '.join(f'{x:.3e}' for x in rate[0])}, wide {', '.join(f'{x:.3e}' for x in rate[1])}; multiples 1 to 32, calm 1 to 128")
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M, G.M) == (0.95, 0.5, 16, 16, 16), "in the pinned files lambda is 0.95 before the job sets it, value weight 0.5, 16 minibatches unless `batches` says otherwise")


def slow(path, new, early, old, start):
    """gain, gain_300, KL first, KL last from the game file in plain Python, end by end"""
    g = json.load(open(path))
    A, legal = g["actions"], g["legal"]

    def whole(p):
        p = p.double().tolist()
        return [[x / sum(row) for x in row] for row in p]
    new, early, old, start = map(whole, (new, early, old, start))
    gain, far, come = [], [], {}
    for c, v, own in zip(g["chance"], g["value"], g["own"]):
        def way(p, seat):
            x = 1.0
            for s in own[seat]:
                x *= p[s // A][s % A]
            return x
        n, o, b = [[way(p, seat) for seat in (0, 1)] for p in (new, old, start)]
        gain.append(c * v * (n[0] * o[1] - o[0] * n[1]) / 2)                # seat 1 gets -v
        far.append(c * v * (n[0] * b[1] - b[0] * n[1]) / 2)
        for s in own[0] + own[1]:
            come.setdefault(s // A, []).append(c * o[0] * o[1])
    come = {i: math.fsum(x) for i, x in come.items() if len(legal[i]) > 1}
    all_ = math.fsum(come.values())
    return [math.fsum(gain), math.fsum(far)] + [math.fsum(w * sum(p[i][a] * math.log(p[i][a] / old[i][a]) for a in legal[i]) for i, w in come.items()) / all_ for p in (early, new)]


def training():
    job, two = C.job("players", C.LOOK, "base"), [(1, 1), (1, 2)]
    # (a) topic 84's trainer uncut, all 1,000 passes in its schedule, up to pass 320
    game, keep, seen, saved = L.Game(job["game"]), {}, Until(320), {}
    policies, mixed = V.read_exact(f"{T89}part2/exact/T_2_2_3.pt", "T_2_2_3")
    more = game.legal[len(mixed):]
    policies, mixed = {t: torch.cat([p, more.double()]) for t, p in policies.items()}, torch.cat([mixed, torch.zeros(len(more), dtype=torch.bool)])
    L.LAMBDA = 0.0
    try:
        N.learn(game, [1, 2], 1000, N.options(job["variant"])[1], policies, mixed, keep, {}, keep_at=[0, 300, 320], kept_seen=seen, save_at=[300, 320], saved=saved)
    except Stop:
        pass
    _, _, mine, _, state = T.player(job)
    names = ("weights", "avg", "m", "v", "steps")
    first = all(same(saved[300][k], state[k]) for k in names) and same(keep[0], mine[0]) and same(keep[300], mine[300]) and same(seen[300], state["visited"]) and same(state["old"], state["reference"]) and state["steps"] == 9_600
    there = {}
    jb = C.job("branches", C.LOOK, "base")
    _, _, _, plays, _, _ = T.branch(jb | dict(pad=None), two, falling=True, state=state, save_at=[320], saved=there)
    then = all(same(saved[320][k], there[320][k]) for k in names) and same(keep[320], plays[:, -1]) and same(keep[300], plays[:, 0]) and same(seen[320], there[320]["visited"]) and there[320]["steps"] == 10_240 and not same(keep[320], keep[300])
    say("(a) the uncut run", first and then, f"2-2-3, seeds 1 and 2: 300 passes of a schedule of 1,000 {'bit for bit' if first else 'NOT'} topic 84's trainer at pass 300, and the branch at 1x with the falling rate {'bit for bit' if then else 'NOT'} its pass 320: play, latest and averaged weights, both memories, steps, visits")
    # (e)
    path = f"{C.text(C.HOME)}/tests/state.pt"
    torch.save(state, path)
    back = torch.load(path)
    say("(e) the state read back", same(state, back) and set(back) == {"weights", "avg", "m", "v", "steps", "t", "draws", "old", "values", "reference", "visited", "seeds"}, f"every one of its {len(back)} fields bit for bit, the two generators' states included")
    # (b) and (c)
    game, _, runs, plays, firsts, rows = T.branch(jb, state=back)
    intact = same(state, back)
    apart = {}
    for k in MULTIPLES:
        x = T.branch(jb, [(k, 1), (k, 2)], state=back)
        i = RUNS.index((k, 1))
        apart[k] = max((plays[i:i + 2] - x[3]).abs().max().item(), (firsts[i:i + 2] - x[4]).abs().max().item())
    say("(b) twelve side by side", max(apart.values()) == 0 and [(r["multiple"], r["seed"]) for r in runs] == RUNS and intact, "largest difference from two side by side in any play of passes 301 to 320: " + ", ".join(f"{k}x {x:g}" for k, x in apart.items()))
    _, _, _, x, y, _ = T.branch(jb | dict(passes=301, pad=None), state=back)
    off, moved = max((x[:, 1] - plays[:, 1]).abs().max().item(), (y[:, 0] - firsts[:, 0]).abs().max().item()), (plays[:, 1] - plays[:, 0]).abs().max().item()
    say("the filling weighs nothing", off < 1e-4, f"pass 301, the last with the same games for certain, twelve runs with and without the fixed length: play differs by at most {off:.0e}, while the pass moved it by up to {moved:.1f}")
    other = [*RUNS]
    other[4] = 3, 1
    x = T.branch(jb, other, state=back)
    rest = [i for i in range(12) if i != 4]
    off = (x[3][rest] - plays[rest]).abs().max().item()
    say("(c) runs don't touch each other", off == 0 and not same(x[3][4], plays[4]) and all(same(plays[r, 0], plays[r % 2, 0]) for r in range(12)) and not same(plays[0, 0], plays[1, 0]),
        f"seed 1's 4x changed to 3x: it changes, the other eleven {'stay bit for bit' if off == 0 else f'stay within {off:.0e}'}; at pass 300 all runs of a seed are the same")
    # (d)
    touched, ok, text = G.touched, True, []
    for name, games, steps, size in (("base", 2000, 32, 125), ("calm", 8000, 32, 500), ("few", 500, 8, 125)):
        sizes, count = [], [0]

        def count_(g, played, orders, part, real, many, pad):
            for r, order in enumerate(orders):
                of = torch.empty_like(order); of[order] = part
                sizes.extend(torch.bincount(of).tolist())
                assert sorted(order.tolist()) == list(range(games)) == sorted(set(played[r][0].game.tolist()))
            for batch in touched(g, played, orders, part, real, many, pad):
                count[0] += 1
                yield batch
        G.touched, there = count_, {}
        try:
            _, _, _, _, _, x = T.branch(C.job("branches", C.LOOK, name) | dict(passes=302), two, state=back, save_at=[302], saved=there)
        finally:
            G.touched = touched
        s = there[302]
        begins = (s["visited"] - state["visited"])[:, (game.before == game.A * game.NI) & (game.player == 0)].sum(1).tolist()
        ok = ok and set(sizes) == {size} and count[0] == 2 * steps and s["steps"] == 9_600 + 2 * steps == x[-1][4] and begins == [2 * games] * 2
        text.append(f"{name} {count[0] // 2} steps a pass, {'/'.join(map(str, sorted(set(sizes))))} games a minibatch, {begins[0] // 2:,} games a pass")
    say("(d) steps and minibatches", ok, "counted in two passes: " + "; ".join(text))
    # (f)
    worst, n = 0.0, 0
    for r, t in ((0, 301), (3, 320), (6, 307), (11, 301), (11, 320)):
        k, s = RUNS[r]
        got = next(x[5:9] for x in rows if (x[0], x[1], x[3]) == (s, k, t))
        want = slow(job["game"], plays[r, t - 300], firsts[r, t - 301], plays[r, t - 301], plays[r, 0])
        worst, n = max(worst, *(abs(a - b) / abs(b) for a, b in zip(got, want))), n + 1
    say("(f) gain and KL", worst < 1e-7, f"{n} passes of four runs against plain Python over all 28,925 ends of 2-2-3: gain, gain from 300, KL after the first and the last step off by at most {worst:.0e} of themselves")
    # the long check
    rate = C.usual("base", 301)
    _, _, size, keep_, avg = T.long(C.job("long", C.LOOK, "base", 2 * rate) | dict(passes=320), state=back, keep_at=[320])
    _, _, _, there, _, _ = T.branch(jb, [(1, 1), (4, 1)], falling=True, state=back)
    off = max((keep_[320][0] - there[0, -1]).abs().max().item(), (keep_[320][1] - there[0, -1]).abs().max().item(), (keep_[320][2] - there[1, -1]).abs().max().item())
    say("the long check's rates", off == 0 and size == {"half": 1.0, "own": 1.0, "twice": 4.0} and list(avg) == [320], f"with a border at twice the usual rate, half and own are the falling 1x of seed 1 up to pass 320 and twice the falling 4x, off by {off:g}")


def sixteen():
    read = lambda folder, e, runs, t: torch.frombuffer(bytearray(open(f"{C.text(C.HOME)}/look/{folder}/T-2_2_3-calm{e}", "rb").read()), dtype=torch.float64).view(runs, t, -1, 3)      # noqa: E731
    ok = [torch.equal(read("branches", e, 16, t)[:12], read("branches-look1", e, 12, t)) for e, t in ((".f64", 21), ("-first.f64", 20))]
    new, old = ([x.split(",") for x in open(f"{C.text(C.HOME)}/look/{f}/T-2_2_3-calm.csv").read().splitlines()] for f in ("branches", "branches-look1"))
    ok.append([x for x in new if x[3] not in ("64", "128")] == old and len(new) == 1 + 16 * 21)
    m = json.load(open(f"{C.text(C.HOME)}/look/branches/T-2_2_3-calm.json"))
    pads = sorted({r["pad"] for r in m["runs"]})
    say("sixteen runs", all(ok) and [r["pad"] for r in m["runs"][:12]] == [1536] * 12 and all(x <= y for x, y in zip(m["longest"], pads)), f"Calm on 2-2-3: the twelve runs at 1x to 32x are {'bit for bit' if all(ok) else 'NOT'} those of the first look, plays after every pass and every first step and every number of the .csv; longest minibatch {' and '.join(map(str, m['longest']))} places, filled up to {' and '.join(map(str, pads))} (up to 32x, and 64x and 128x)")


def after(*bets):
    bad, off, n = {}, 0.0, 0
    for bet in bets:
        game, base = L.Game(C.text(C.game(bet))), None
        real, free = game.legal.sum(1) > 1, ~game.legal
        whole = lambda x: bool(torch.isfinite(x).all() and (x[..., free] == 0).all() and (x.sum(-1) - 1).abs().max() < 1e-5 and (x[..., ~real, 1] == 1).all())      # noqa: E731, B023
        numbers = lambda stem: [[float(z) if z.replace(".", "").replace("-", "").replace("e", "").replace("+", "").isdigit() else z for z in x.split(",")] for x in open(f"{stem}.csv").read().splitlines()]      # noqa: E731
        for name in C.PLAYERS:
            stem, no = C.text(C.stem("players", bet, name)), []
            m, plays, s = json.load(open(f"{stem}.json")), V.policies(stem), torch.load(f"{stem}.pt")
            base = base or {}
            base[name] = plays
            if m["index"] != [["net", s_, t] for t in (0, 100, 200, 300) for s_ in (1, 2)] + [["avg", s_, t] for t in (200, 300) for s_ in (1, 2)] or m["settings"] != G.options(C.VARIANTS[name])[1] or (m["passes"], m["schedule"], m["lambda"], m["game"]) != (300, 1000, 0.0, C.file(bet)):
                no.append("settings or index")
            if not all(map(whole, plays.values())) or not all(torch.isfinite(x).all() for k in ("weights", "avg", "m", "v") for x in s[k]) or not all(isinstance(x[-1], float) and math.isfinite(x[-1]) and isinstance(x[-2], float) for x in numbers(stem)[1:]) or len(numbers(stem)) != 13:
                no.append("numbers")
            if s["steps"] != 9_600 or s["t"] != 300 or not all(torch.equal(s["old"][r].double().exp(), plays["net", r + 1, 300]) for r in (0, 1)) or s["visited"][:, (game.before == game.A * game.NI) & (game.player == 0)].sum(1).tolist() != [600_000] * 2:
                no.append("state")
            n += 1
            bad |= {f"{bet} player {name}": no} if no else {}
        for name in C.VARIANTS:
            stem, no = C.text(C.stem("branches", bet, name)), []
            m, rows, runs = json.load(open(f"{stem}.json")), numbers(stem), OF[name]
            R = len(runs)
            read = lambda e, shape: torch.frombuffer(bytearray(open(stem + e, "rb").read()), dtype=torch.float64).view(shape)      # noqa: E731, B023
            x, y = read(".f64", (R, 21, game.NI, 3)), read("-first.f64", (R, 20, game.NI, 3))
            usual = (0.00025 if name == "wide" else 0.001) * (1 - 0.9 * 300 / 999)
            if m["settings"] != G.options(C.VARIANTS[name])[1] or (m["lambda"], m["schedule"], m["start"], m["passes"], m["first_passes"], m["shape"], m["shape_first"]) != (0.0, 1000, 300, list(range(300, 321)), list(range(301, 321)), list(x.shape), list(y.shape)) or abs(m["usual"] / usual - 1) > 1e-12 \
                    or (m["steps_a_pass"], m["games_a_minibatch"]) != {"calm": (32, 500), "few": (8, 125)}.get(name, (32, 125)) or [(r["multiple"], r["seed"]) for r in m["runs"]] != runs or "longest" in m and max(m["longest"]) > max(r["pad"] for r in m["runs"]) or any(abs(r["rate"] / (usual * r["multiple"]) - 1) > 1e-12 for r in m["runs"]):
                no.append("settings")
            if not (whole(x) and whole(y)) or len(rows) != 1 + R * 21 or not all(isinstance(z, float) and math.isfinite(z) for r in rows[1:] for z in r[2:7] + r[11:] + (r[7:11] if r[5] > 300 else [])) or [(r[2], r[3], r[5], r[6]) for r in rows[1:]] != [(s_, k, t, 9_600 + m["steps_a_pass"] * (t - 300)) for t in range(300, 321) for k, s_ in runs]:
                no.append("numbers")
            theirs = base[C.PLAYER_OF[name]]
            if not all(torch.equal(x[r, 0], theirs["net", runs[r][1], 300]) for r in range(R)) or any(torch.equal(x[r, t], x[r, t + 1]) or torch.equal(x[r, t], y[r, t]) for r in range(R) for t in range(20)):
                no.append("start")
            off = max(off, *(abs(game.nash_conv(x[r, 20] / x[r, 20].sum(1, keepdim=True)) - rows[1 + R * 20 + r][11]) for r in range(R)))
            n += 1
            bad |= {f"{bet} branches {name}": no} if no else {}
        for name in C.LONGS:
            stem, no = C.text(C.stem("long", bet, name)), []
            if not os.path.exists(f"{stem}.csv"):
                continue
            m, plays = json.load(open(f"{stem}.json")), V.policies(stem)
            if m["index"] != [[w, 1, t] for w in ("net", "avg") for t in (300, 960, 980, 1000)] or m["settings"] != G.options(C.VARIANTS["base"])[1] or not all(map(whole, plays.values())) or not all(torch.equal(plays[w, 1, 300], base["base"][w, 1, 300]) for w in ("net", "avg")) or len(numbers(stem)) != 9 \
                    or m["passes"] != 1000 or abs(m["times"] / {"half": m["border"] / 2 / C.usual("base", 301), "own": 1, "twice": 2 * m["border"] / C.usual("base", 301)}[name] - 1) > 1e-12:
                no.append("something")
            n += 1
            bad |= {f"{bet} long {name}": no} if no else {}
    say("files", not bad and off < 1e-12, f"{n - len(bad)} of {n} have the planned settings, rates, shapes and order of runs, finite numbers and plays that add up to 1 everywhere, chance exactly 1 at the empty moves, the player's play at pass 300 as every branch's start, and change with every step; errors in the .csv are those of the kept plays"
        + "".join(f"; {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, training=training, sixteen=sixteen, after=after)[what](*rest)
    sys.exit(bool(FAILED))
