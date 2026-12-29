"""Topic T2 of the theory branch: th02_games.py on things with a known answer. Rules run only on built games, old games and trees of the look half.

    python experiments/th02_tests.py [NAME]   a line for each test, ends with an error at the first that fails. About half a minute, so through th_slot.py
"""
import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import th02_games as W
import th02_read as Q
import th02_run as R
import th02_tell as F
import th_games as G
import th_pool as P

TREE = f"{F.HOME}/test.tree"


def right(what, ok, numbers=""):
    print(f"{'right' if ok else 'WRONG'}  {what}" + (f": {numbers}" if numbers else ""), flush=True)
    if not ok:
        sys.exit(1)


def lab(game, rule, est, batch, nodes, seeds):
    """The end of the runs of the lab's program, a row a seed. game: one of the lab's names or a Game"""
    if isinstance(game, G.Game):
        game.save(TREE)
        game = f"file:{TREE}"
    text = G.lab("run", "--games", game, "--algos", rule, "--est", est, "--batch", batch, "--touches", int(nodes), "--first", int(nodes), "--points", 1, "--seeds", seeds, "--jobs", 1)
    d = pd.read_csv(io.StringIO(text), comment="#").groupby("seed").last()
    return d.assign(T=d.steps / 2)


def guard():
    refused = 0
    for i in ("duel-006", "duel-007", "leduc-L01"):              # look, test, larger
        try:
            P.check_open([i])
        except SystemExit:
            refused += 1
    right("OPEN.md is there, nothing is refused" if P.OPEN.exists() else "closed trees are refused, open ones aren't", refused == (0 if P.OPEN.exists() else 2))


def floor():
    """Two moves and a draw that the mover doesn't see: the good move is ahead by 1 in three cases of four and behind by 1 in the fourth. By hand: W goes down
    by 1 with chance 3/4, up with 1/4 and stops at 0, so it is k with chance 2/3 (1/3)^k, on average 1/2. kappa = 2 * 1/2 * 1/2, and CFR+ loses 2/3 sqrt(1/2 / T)"""
    after = lambda v: G.Decision(1, "idle", {"a": G.End(v), "b": G.End(v + 1)})          # the other player needs a choice: b gives payoffs away
    hide = lambda good, bad: G.Decision(0, "I", {"good": after(good), "bad": after(bad)})
    game = G.Game.from_tree(G.Chance([(0.75, hide(1.0, 0.0)), (0.25, hide(0.0, 1.0))]), "one decision")
    kappa, r = W.floor_price(game, G.solve(game, inner=True).sigma), lab(game, "plus", "es/predict", 1, 3e6, "938101-938116")
    x = r.nash_conv * r["T"] ** 0.5 / (2 / 3 * 0.5 ** 0.5)
    right("floor: kappa by hand is 1/2", abs(kappa.sum() - 0.5) < 2e-3, f"{kappa.sum():.4f}")
    right("floor: sampled CFR+ loses 2/3 sqrt(kappa / T)", abs(x.mean() - 1) < 0.03, f"{x.mean():.3f} +- {x.std() / 4:.3f} times that")


def dealt(game, sigma, T, repeats, rng):
    """Plain traversals dealt one by one, sharing nothing with th02_games: (nodes that one traversal of each player visits, what best answers win over sigma that
    trust T of them, `repeats` numbers, and for each player what every traversal reported for each of its sequences)"""
    first, kind, value = np.cumsum(game.nodes["edges"].astype(int)) - game.nodes["edges"], game.nodes["kind"], game.nodes["value"]
    visited, won, reports = 0, np.zeros(repeats), [np.zeros((repeats * T, side.n)) for side in game.side]

    def walk(h, p, last, out):
        """What the ends below node h pay goes to p's last choice before them"""
        nonlocal visited
        visited += 1
        e = first[h] + np.arange(game.nodes["edges"][h])
        if kind[h] == 0:
            out[last] += value[h] if p == 0 else -value[h]
        elif kind[h] == 2 + p:
            for f in e:
                walk(game.child[f], p, game.step[f], out)
        else:
            walk(game.child[e[rng.choice(len(e), p=game.prob[e] if kind[h] == 1 else sigma[1 - p][game.step[e]])]], p, last, out)
    x = game.plans(sigma)
    for p, side in enumerate(game.side):
        for k in range(repeats):
            for t in range(k * T, k * T + T):
                walk(0, p, 0, reports[p][t])
            g = reports[p][k * T:k * T + T].mean(0)
            won[k] += side.values(g)[0][0] - x[p] @ g
    return visited / (repeats * T), won, reports


def kuhn():
    """Every number that the forecast rests on, by brute force. Player 1's perfect play has one freedom a from 0 to 1/3: it bets the jack with a and the king
    with 3 a, and calls with the queen with a + 1/3"""
    game, T = G.Game.lab("kuhn"), 60
    s = G.solve(game, inner=True)
    plan = lambda a: np.array([1, 1 - a, a, 1, 0, 1 - 3 * a, 3 * a, 1 - a, 0, 2 / 3 - a, a + 1 / 3, 0, 1 - 3 * a])
    right("kuhn: the solution by hand, a = 1/6", abs(s.value + 1 / 18) < 1e-12 and s.free == [1, 0] and abs(s.x[0] - plan(1 / 6)).max() < 1e-9, f"value {s.value:.6f}")
    sigma = W.beyond(game, s.sigma)
    nodes, won, reports = dealt(game, sigma, T, 400, np.random.default_rng(938_100))
    pull, free = W.pulls(game, sigma, "es", T, 2000, np.random.default_rng(1))
    error = won.std() / len(won) ** 0.5
    right("kuhn: nodes that a pair of traversals visits", abs(W.visits(game, sigma) / nodes - 1) < 0.01, f"{W.visits(game, sigma):.3f}, counted {nodes:.3f}")
    right("kuhn: the luck's pull", abs(pull - won.mean()) < 3 * error, f"{pull:.4f}, dealt one by one {won.mean():.4f} +- {error:.4f}")
    g, truth = W.sampled(game, sigma, "es", T, 2000, np.random.default_rng(1))[0]
    ends = np.maximum(*((plan(a) - plan(1 / 6)) @ (g - truth[:, None]) for a in (0, 1 / 3))).mean()
    right("kuhn: its free part is what the better end of player 1's freedom wins", abs(free / ends - 1) < 1e-6, f"{free:.5f}, {ends:.5f}")
    reach, square, gap = W.moves_part(game, sigma, "es")
    mine, found = [m for m in zip(reach, square, gap) if m[2] > 0.02], []
    for p, side in enumerate(game.side):
        u = side.values(reports[p].T, sigma[p])[0]                # a row a sequence, a column a traversal
        for k in range(side.m):
            c = np.arange(side.start[k], side.start[k] + side.count[k])
            best = c[np.argmax(sigma[p][c])]
            found += [(s.x[p][side.parent[k]], ((u[best] - u[a]) ** 2).mean(), (u[best] - u[a]).mean()) for a in c if a != best]
    found = np.array([f for f in found if f[2] > 0.02])
    off = [np.abs(found[:, j] / np.array(mine)[:, j] - 1).max() for j in (1, 2)]
    right("kuhn: mean square and gap of the worse moves", len(found) == len(mine) and max(off) < 0.1, f"{len(mine)} moves, off by at most {off[0]:.1%} and {off[1]:.1%}")


def rewritings():
    """Noise on the payoffs first: with exact ties rounding alone leads two runs apart"""
    solved, passes, size, blind = 0.0, 0.0, 0.0, 0.0
    for i, seed in (("signal-048", 938_110), ("leduc-011", 938_111), ("duel-031", 938_112), ("goofspiel-042", 938_113), ("liars-dice-027", 938_114)):
        game, first = G.Game.lab(P.noisy(i, 0.02, seed)), None
        s = G.solve(game, inner=True)
        for way, (new, sigma) in W.ways(game, s.sigma, F.lot(i)).items():
            errors = []
            G.run(new, G.RULES["plus"], 60, lambda t, state: errors.append(state.errors()[0]) and None)
            first = first or errors
            passes, solved = max(passes, *(abs(a / b - 1) for a, b in zip(errors, first))), max(solved, new.nash_conv(new.plans(sigma)) / new.range)
            if way.split()[0] in ("presents", "luck", "bets"):
                size = max(size, abs(W.rivals(new, sigma)[0] / W.rivals(game, s.sigma)[0] / float(way.split()[1]) - 1))
            if way == "presents 30":
                a, b = (lab(g, "cfr", "es", 1, 2e5, "938120-938123").nash_conv for g in (game, new))
                blind = max(blind, abs(a / b - 1).max())
    right("rewritings: the old solution solves them", solved < 1e-13, f"{solved:.0e} of the range")
    right("rewritings: CFR+ with full passes makes the same errors, pass by pass", passes < 1e-6, f"apart by at most {passes:.0e} in 60 passes, a tree of each family")
    right("rewritings: the noise is as large as it says", size < 1e-6, f"off by {size:.0e}")
    right("rewritings: plain sampling can't see presents", blind < 1e-6, f"30 times the noise, same seeds, errors apart by {blind:.0e}")


def old_games():
    """Five of critique 5's 377 games, with one solution, so that nothing depends on which one was taken: its forecast (noise + cost) and its runs. Its solutions
    are ends of long runs, exact to 1e-4 to 1e-7. There a move that is exactly as good as the best has a small cost, here none"""
    d, out = pd.read_csv("F:/claude-hdd-scratch/theory/draft-C/both.csv"), []
    for r in d[(d.tenth == 7) & (d.noise > 0.2 * d.cost) & d.nodes.between(100, 1500)].sample(frac=1, random_state=5).itertuples():
        game, T = G.Game.lab(r.game), int(r.T)
        s = G.solve(game, inner=True)
        if s.free != [0, 0]:
            continue
        reach, square, gap = W.moves_part(game, s.sigma, "es")
        price = reach @ (0.58 / T * square / gap * (1 - np.exp(-0.64 * (T * gap ** 2 / square) ** 0.95)))
        pull, run = W.pulls(game, s.sigma, "es", T, 400, np.random.default_rng(3), (True, True))[0], lab(r.game, "cfr", "es", 1, 1e7, "938130-938137")
        out.append((r.game, (pull + price) / (r.noise + r.cost), run.nash_conv.mean() / r.mean))
        if len(out) == 5:
            break
    x = np.array([o[1:] for o in out])
    right("old games: critique 5's forecast", abs(x[:, 0] - 1).max() < 0.15, ", ".join(f"{g} {a:.2f}" for g, a, _ in out))
    right("old games: errors of its runs (5 seeds), with 8 seeds of our own", abs(np.log(x[:, 1]).mean()) < np.log(1.5), ", ".join(f"{v:.2f}" for v in x[:, 1]))


def rehearsal():
    """The whole chain with few nodes: trees of the look half play the test's part, two of them the larger trees'"""
    table, play = P.table(), Path(F.HOME) / "rehearsal"
    settle, mix, large = ["duel-001", "duel-026", "leduc-045", "leduc-064"], ["duel-010", "signal-038", "goofspiel-037"], ["signal-093", "liars-dice-045"]
    table.loc[large, "half"] = "large"
    play.mkdir()
    F.HOME, F.OUT, F.PIECES, F.NODES["test"], P.table = str(play), play, 2, dict.fromkeys("ABCD", 3e4), lambda: table
    F.chosen = lambda half: dict(A=mix, other=mix, B=settle + mix + large, C=settle, D=settle + mix + large)
    for k in (0, 1, None):
        F.main("test", k)
    for what in ("0 2", "1 2", "0 2", "collect"):                # the third time nothing is left to do
        R.main("test", *what.split())
    told, found, d = pd.read_csv(play / "th02-told-test.csv.gz"), pd.read_csv(play / "th02-found-test.csv.gz"), Q.data("test")
    lines = [answer for _, answer, _ in Q.all_lines(d)]
    Q.show(d, "test")
    want = sum(len(told[told.part == part]) * R.SEEDS["test"][part] * (1 + R.LOOKS[part]) for part in "BCD")
    right("rehearsal: every run is there, every line has an answer", len(found[found.part != "A"]) == want and d.l0.notna().all() and set(lines) <= {"yes", "no", "undecided"}, f"{len(found)} rows, {len(lines)} lines")
    shutil.rmtree(play)


if __name__ == "__main__":
    for test in (guard, floor, kuhn, rewritings, old_games, rehearsal):
        if test.__name__ in (sys.argv[1:] or test.__name__):
            test()
    Path(TREE).unlink(missing_ok=True)
