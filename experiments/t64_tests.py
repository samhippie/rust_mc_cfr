"""Topic 64: tests of the trainer and the scoring (C:/Users/Sam/.venvs/t29-torch). Started by t64_runs.py tests, one section at a time under the lock. Prints no result of a player

    python t64_tests.py settings            every arm's settings against the plan's, one by one
    python t64_tests.py off PLAYER          the trainer with its addition off against topic 55's pinned one, bit for bit: 100 passes of the arm on the thick game 1-2, policies, averages and readings
    python t64_tests.py touch KIND PLAYER   only what was drawn against the old way, both in double precision: the thick game after 20 passes with 50,000 and with 2,000 games a pass, the thin one after 6
    python t64_tests.py scores              on the large game: this topic's scoring, the trainer's own readings and a best answer worked out from the game file in plain Python give the same error
"""

import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
import t64_core as C

FAILED = []


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def settings():
    import t64_learn as T
    N, L = T.N, T.L
    for kind, player, pull in [(k, p, a) for k in C.KINDS for p in C.PLAYERS for a in C.PULLS] + [("thin", C.SLOW, a) for a in C.PULLS]:
        o = N.options(C.variant(kind, player, pull))[1]
        want = dict(kind=dict(slow="table").get(player, player), rate=dict(net=0.001, table=0.003333, slow=0.001)[player], end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=dict(thick=50_000, thin=2_000)[kind], scale="each", norm=1.0, clip=0.2, ref="own", decay=0.99,
                    window=50, double=0, alpha=pull, every=100, share=0.05, alpha_end=pull, share_end=0.05, fall=0, avg=0.99, avg_from=200, last_copy=0, width=64, odd=0.0, touch=int(kind == "thin"))
        say(f"settings {kind} {player} {pull}", o == want, f"rate {o['rate']} to a tenth, pull {o['alpha']}, share {o['share']}, {o['games']:,} games, touch {o['touch']}")
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "lambda 0.95, value weight 0.5, 16 minibatches; two rounds, copy every 100th pass, first copy even play")


def off(player):
    """Two processes: this one with t64/bin, the other with t55/bin through topic 55's own module"""
    import t64_learn as T
    path, exact = str(C.json_of("thick", "1-2")), f"{C.exact_of('thick', '1-2')}.pt"
    folder = C.HOME / "off"
    folder.mkdir(exist_ok=True)
    text = C.variant("thick", player, 0.1).replace("avg_from:200", "avg_from:40")
    old, new = str(folder / f"{player}-old"), str(folder / f"{player}-new")
    p = subprocess.run([sys.executable, "-B", str(C.ROOT / "experiments/t55_learn.py"), "train", old, path, exact, "1,2", "100", text], capture_output=True, text=True, creationflags=C.IDLE)
    assert p.returncode == 0, p.stderr[-1500:]
    T.train(new, path, exact, "1,2", 100, text)
    x, y = T.V.policies(new), T.V.policies(old)
    a, b = ([line.rsplit(",", 1)[0] for line in open(f + ".csv")] for f in (new, old))
    same = list(x) == list(y) and all(T.torch.equal(x[k], y[k]) for k in y)
    say(f"off, {player}", same and a == b and len(y) == 4, f"{len(y)} kept policies {'the same' if same else 'NOT the same'} and {len(a) - 1} readings {'the same' if a == b else 'NOT the same'} as topic 55's trainer, bit for bit, visits counted beside")
    seen, games = T.visits(new)
    game = T.L.Game(path)
    first = [i for i in range(game.NI) if game.before[i] == game.NI * game.A]
    per = {q: sum(int(seen[1, 100][i]) for i in first if game.player[i] == q) for q in (0, 1)}
    say(f"visits, {player}", per == {0: 100 * games, 1: 100 * games}, f"both players' first places were visited {per[0]:,} and {per[1]:,} times in 100 passes of {games:,} games")


def touch(kind, player):
    import t64_learn as T
    N, L, torch = T.N, T.L, T.torch
    path = str(C.json_of(kind, "1-2"))
    policies, mixed = T.V.read_exact(f"{C.exact_of(kind, '1-2')}.pt", T.H.name_of(path))
    for games, passes in ((50_000, 20), (2_000, 20)) if kind == "thick" else ((2_000, 6),):
        end, seen = {}, {}
        for how in (0, 1):
            o = N.options(C.variant(kind, player, 0.045, touch=False).replace(f"games:{C.KINDS[kind][2]}", f"games:{games}") + f",double:1,every:5,touch:{how}")[1]
            game, end[how], seen[how] = L.Game(path), {}, {}
            N.learn(game, [1, 2], passes, o, policies, mixed, end=end[how], keep_at=[passes], kept_seen=seen[how])
        first = [p.detach() for p in (L.Table if player == "table" else L.Network)(L.Game(path), [1, 2]).double().parameters()]
        flat = lambda w: torch.cat([x.flatten() for x in w])                # noqa: E731
        a, b, s = flat(end[0]["weights"]), flat(end[1]["weights"]), flat(first)
        moved = (a - s).norm().item()
        off = (a - b).norm().item() / moved
        worst = ((a - b).abs().max() / (a - s).abs().max()).item()
        counts = torch.equal(seen[0][passes], seen[1][passes])
        say(f"only what was drawn, {kind}, {player}, {games:,} games", a.dtype == torch.float64 and 0 < off < 1e-9 and worst < 1e-9 and counts or off == 0 and moved > 0 and counts,
            f"after {passes} passes the weights differ by {off:.1e} of their change (largest single one {worst:.1e} of the largest change); visits by place {'the same' if counts else 'NOT the same'}")


def scores():
    """On 100 passes of a table in the thin game, and on made-up policies"""
    import t64_learn as T
    torch, V = T.torch, T.V
    path, exact = str(C.json_of("thin", "2-4")), f"{C.exact_of('thin', '2-4')}.pt"
    folder = C.HOME / "scoring"
    folder.mkdir(exist_ok=True)
    stem = str(folder / "short")
    T.part(stem, path, exact, "1,2", 100, C.variant("thin", "table", 0.045).replace("avg_from:200", "avg_from:40"), stem + "-scores.csv")
    rows = [dict(zip(T.COLUMNS.split(","), line.split(","))) for line in open(stem + "-scores.csv").read().splitlines()[1:]]
    head, *lines = (line.strip().split(",") for line in open(stem + ".csv"))
    read = {(r["seed"], r["t"]): r for r in (dict(zip(head, x)) for x in lines)}
    own = all(read[r["seed"], r["t"]][dict(net="level", avg="average")[r["who"]]] == r["error"] for r in rows)
    say("scores against readings", own and len(rows) == 4, f"{len(rows)} errors on the thin game are the trainer's own NashConv, letter by letter")
    # by hand, from the file alone; the policies are read as plain bytes
    g = json.load(open(path))
    A, NI = g["actions"], len(g["player"])
    kept, best = V.policies(stem), V.read_exact(exact, T.H.name_of(path))[0][1000]
    draw = torch.Generator().manual_seed(4)
    legal = torch.zeros(NI, A, dtype=torch.bool)
    for i, k in enumerate(g["legal"]):
        legal[i, k] = True
    made = torch.where(legal, torch.rand(NI, A, dtype=torch.float64, generator=draw) ** 3, 0.0)
    game = T.L.Game(path)
    seen, _ = T.visits(stem)
    off = [abs(by_hand(g, made / made.sum(1, keepdim=True)) - game.nash_conv(made / made.sum(1, keepdim=True)))]
    r = next(r for r in rows if (r["who"], r["seed"]) == ("net", "2"))
    p, n = kept["net", 2, 100].clone(), seen[2, 100]
    off.append(abs(by_hand(g, p) - float(r["error"])))
    for column, k, limit in (("exact_unseen", "unseen", 1), ("exact_under10", "under10", 10)):
        q, count = p.clone(), 0
        for i in range(NI):
            if n[i] < limit:
                q[i], count = best[i], count + 1
        off += [abs(by_hand(g, q) - float(r[column])), abs(count - int(r[k]))]
    say("scores by hand", max(off) < 1e-12, f"a made-up policy, a kept one, and the kept one with exact play at the places never seen or seen under ten times: a best answer from the game file in plain Python is off by at most {max(off):.0e}")
    say("a table where it never was", all(float(r["unseen_even"]) == 0 for r in rows if r["who"] == "net"), "it plays evenly there")


def by_hand(g, policy):
    """NashConv over the range from the file: the best answer goes backwards through a player's places, by the number of his moves before them"""
    A, x, total = g["actions"], [row.tolist() for row in policy], 0.0
    before = g["before"]
    depth = {-1: -1}
    for i in range(len(before)):
        way, j = 0, before[i]
        while j >= 0:
            way, j = way + 1, before[j // A]
        depth[i] = way
    for p, sign in ((0, 1), (1, -1)):
        worth = [[0.0] * A for _ in before]
        for c, v, own in zip(g["chance"], g["value"], g["own"]):
            for z in own[1 - p]:
                c *= x[z // A][z % A]
            z = own[p][-1]
            worth[z // A][z % A] += sign * c * v
        for i in sorted((i for i in range(len(before)) if g["player"][i] == p), key=lambda i: depth[i], reverse=True):
            top = max(worth[i][a] for a in g["legal"][i])
            if before[i] < 0:
                total += top
            else:
                worth[before[i] // A][before[i] % A] += top
    return total / 2


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, off=off, touch=touch, scores=scores)[what](*rest)
    sys.exit(bool(FAILED))
