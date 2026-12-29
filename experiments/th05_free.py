"""Topic T5: where does an exact solution leave a player free, what does a run put there, and what does it cost?

The plan and its lines: topics/theory/batch-01/T5.md. The lines are read by th05_read.py. Tests on known answers: th05_tests.py.

    python th05_free.py tell HALF        forecasts from the exact solutions alone: results/th05-told-HALF.csv.gz. No rule runs, so any half will do
    python th05_free.py play HALF        the runs and what their answers win: results/th05-play-HALF.csv.gz and th05-sums-HALF.csv.gz, plans in HOME.
                                         Refused for `test` and `large` before the opening. Goes on where it was stopped

Both go through th_slot.py. HALF: look, test or large. Trees in which nobody is free have one solution, nothing to choose, and are left out.

FIVE PLAYERS WHO ERR. even: plays all moves alike. beginner: the average play of plain CFR's first ten passes. slips: plays the solution of
th_pool.load, but at each decision in one case of ten an even move. guesser: thinks that everybody plays evenly, and plays best against that. ahead:
plays best against the guesser. (At ties the last two play evenly.)
POINTS. What a plan wins from one of them above the game's value, both seats together, as a share of all that can be won from that player (best reply
less value). `win` in the tables is this share, a point is 0.01 of it. Empty where less than 1e-6 of the payoff range can be won. The reader counts a
player only where it is at least 1%: answers after 1,000 passes are off by 1e-4 of the range at times, which would be a point of less.
WASTE of a plan: how much more a plan could win from the same player that does at least as well against EVERY opponent (`repair`). Whether there
is such a plan doesn't depend on the player who errs, how much it wins does. It is 0 exactly for plans that no other plan dominates.
THE PARTNER. In the first quarter of a run each player meets, in a share of 2%, an evenly playing partner in place of the other one.
THE SECOND RUN. Player p's first answer x is there. The other player now also has to pay what they would get against x (`over`), and the same rule runs
again, as long as before, with the partner in its first quarter. Player p's answer to that game does at least as well as x against every opponent, up to the
run's error. Each player who is free needs one.

COLUMNS of th05-play: tree, arm, error (NashConv over the payoff range), win_even ... win_ahead, waste (against the beginner), back (the most that any
opponent wins more from a second answer than from the first one, both seats, over the payoff range). Arms:
    CFR+ 1000, CFR+ 10000, half 1000, half 10000, DCFR 10000     after so many passes. CFR+ and DCFR answer with the average of the second half
                                                                 of the run, half prediction with its last strategy
    ... partner           the same with the partner              CFR+ 10000 last      CFR+'s last strategy
    UC, RSHALF            the lab's program, to an error of 1e-12 of the range, or 10,000 passes
    corner, inside, pick  linear programs: any solution, the one with the largest support, the best one against even play
    CFR+ 1000 again       after the second runs. The same for half 10000. "again alone": second runs without the partner
    CFR+ 1000 program     `repair` in place of the second runs, best against even play
    CFR+ told 30          the end foretold from the state after 30 passes (th_slow.py), CFR+ now 30: the play at that pass. The end itself is
                          CFR+ 10000 last. The same for half and for 10. Without the wins from guesser and ahead
    can be won            no plan: all that can be won from each player, as a share of the payoff range, in place of the wins
COLUMNS of th05-sums, CFR+ without partner: tree, pass, error (of the last strategy), sums (of the players who are free, all places together, over
    the range) and account: the most that sum of R.(x - z) is over solutions z, x the play and R the regret sums. The account of reading 3b
"""

import contextlib
import copy
import dataclasses
import re
import subprocess
import sys
import warnings
import zlib
from pathlib import Path

import th_games as G
import th_pool as P
import th_slow as S
import numpy as np
import pandas as pd
import scipy.sparse as sp

HOME = Path("F:/claude-hdd-scratch/theory/T05")
SOURCE = Path(__file__).with_name("th05_run.rs")
SOLVER = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t75/bin/t75_solve.exe"               # examples/t75_solve.rs, as topic 75 built it. Only started
IDLE = 0x40

HALF = dataclasses.replace(G.RULES["pdcfr+"], theta=0.5)
RULES = {"CFR+": G.RULES["plus"], "half": HALF, "DCFR": G.RULES["dcfr"]}
SHARE, PART = 0.02, 4                                            # the partner's share, in the first 1/PART of a run
EARLY, SUMS = (10, 30), (1000, 3000, 10_000, 30_000)
JOBS = [("CFR+", False, 30_000), ("half", False, 10_000), ("DCFR", False, 10_000)] + \
       [(rule, True, passes) for rule in ("CFR+", "half") for passes in (1000, 10_000)]
LAB = {"UC": P.RULES["UC"], "RSHALF": P.RULES["RSHALF"]}
AGAIN = {"CFR+ 1000 again": ("CFR+", 1000, SHARE), "CFR+ 1000 again alone": ("CFR+", 1000, 0.0), "half 10000 again": ("half", 10_000, SHARE)}


# ------------------------------------------------------------------------------------------------ programs over plans


def best(game, s, p, c, sign=1):
    """The solution x of player p with the most c.x (sign=-1: the least). s = G.solve(game, inner=True), which knows the set of solutions"""
    H, M = G._optimal(game, p, s.used)
    n, N = game.side[p].n, H.shape[1]
    low, high = np.r_[np.zeros(n), np.full(N - n, -np.inf)], np.r_[np.where(s.used[p], np.inf, 0.0), np.full(N - n, np.inf)]
    cost = np.r_[-sign * c / (abs(c).max() or 1.0), np.zeros(N - n)]
    return G._program(cost, -M, np.zeros(M.shape[0]), H, np.eye(1, H.shape[0])[0], low, high).x[:n]


def repair(game, p, x, c, slack=1e-9):
    """Of all plans that do at least as well as x against EVERY plan of the other player, the one with the most c.x. x needn't be a solution.
    slack: so much less, as a share of the largest payoff times chance, still counts as well, or rounding would leave no plan at all"""
    own, foe, unit = game.side[p], game.side[1 - p], G._unit(game)
    n, k, M = own.n, 1 + foe.m, (game.AT if p == 0 else -game.A) / unit
    # The least of (z - x)My over all plans y is the most of w[0] with F'w <= M(z - x)
    r = G._program(np.r_[-c / unit, np.zeros(k)], sp.hstack([-M, foe.flow().T]).tocsr(), -(M @ x),
                   sp.hstack([own.flow(), sp.csr_matrix((1 + own.m, k))]).tocsr(), np.eye(1, 1 + own.m)[0],
                   np.r_[np.zeros(n), -slack, np.full(k - 1, -np.inf)], np.full(n + k, np.inf))
    return r.x[:n]


def over(game, p, x):
    """The game of a second run: the other player also pays what they would get against x, so player p wins what a plan does better than x, and x itself 0"""
    c, new, zero = game.gradient(1 - p, x), copy.copy(game), np.zeros(game.side[1 - p].n, int)
    new.A = game.A + (sp.csr_matrix((c, (zero, np.arange(len(c)))), game.A.shape) if p == 0 else
                      sp.csr_matrix((-c, (np.arange(len(c)), zero)), game.A.shape))
    new.AT = new.A.T.tocsr()
    return new


class Erring:
    """What plans win from the players who err: see POINTS and WASTE at the top. foes: {name: pair of plans}"""

    def __init__(self, game, s, foes):
        self.game, self.free, self.value = game, s.free, (s.value, -s.value)
        self.pay = {k: [game.gradient(p, y[1 - p]) for p in (0, 1)] for k, y in foes.items()}
        self.can = {k: sum(game.side[p].values(c[p])[0][0] - self.value[p] for p in (0, 1)) for k, c in self.pay.items()}
        self.can = {k: v if v > 1e-6 * game.range else np.nan for k, v in self.can.items()}

    def win(self, x):
        return {k: float(sum(c[p] @ x[p] - self.value[p] for p in (0, 1)) / self.can[k]) for k, c in self.pay.items()}

    def waste(self, x, foe):
        c = self.pay[foe]
        return float(sum(c[p] @ (repair(self.game, p, x[p], c[p]) - x[p]) for p in (0, 1) if self.free[p]) / self.can[foe])


def slips(game, s, often=0.1):
    return game.plans([(1 - often) * a + often * b for a, b in zip(s.sigma, game.uniform())])


def reply(game, y):
    """Both players' best plans against the pair of plans y, at ties evenly"""
    out = []
    for p, side in enumerate(game.side):
        u, v = side.values(game.gradient(p, y[1 - p]))
        good = np.r_[1.0, u[1:] >= np.repeat(v, side.count) - 1e-9 * game.size]
        out.append(side.plan(good / np.r_[1.0, np.repeat(np.add.reduceat(good, side.start), side.count)]))
    return out


def all_who_err(game, s, state):
    """The five. state: after ten passes of plain CFR"""
    even = game.plans(game.uniform())
    guesser = reply(game, even)
    return dict(even=even, beginner=average(game, state), slips=slips(game, s), guesser=guesser, ahead=reply(game, guesser))


# ------------------------------------------------------------------------------------------------ runs


def run(games, jobs, name="one", partner=None):
    """[{pass: (R, m, X)} for each job], as th_games.State has them. jobs: (number of the game, Rule, share, until, fall, passes to look at), see
    th05_run.rs. partner: a pair of plans for each game, even play if not given"""
    P.check_open([g.name for g in games])
    HOME.mkdir(parents=True, exist_ok=True)
    exe, files = HOME / "run.exe", [HOME / f"{name}.{k}" for k in ("games", "jobs", "out")]
    if not exe.exists() or exe.stat().st_mtime < SOURCE.stat().st_mtime:
        subprocess.run(["rustc", "+1.100.1", "--edition", "2021", "-C", "opt-level=3", "-C", "target-cpu=native", SOURCE, "-o", exe], check=True)
    with open(files[0], "wb") as f:
        put = lambda *all: [f.write(np.asarray(a, "<f8" if np.asarray(a).dtype.kind == "f" else "<i8").tobytes()) for a in all]
        put([len(games)])
        for i, game in enumerate(games):
            for side, q in zip(game.side, partner[i] if partner else game.plans(game.uniform())):
                put([side.m, side.n], side.parent, side.count, np.asarray(q, float))
            A = game.A.tocoo()
            put([A.nnz], A.row, A.col, A.data)
    dash = lambda v: "-" if v is None else repr(float(v))
    files[1].write_text("\n".join(f"{g} {dash(r.alpha)} {dash(r.beta)} {float(r.gamma)} {int(r.floor)} {float(r.theta)} | "
                                  f"{float(share)!r} {float(until)} {float(fall)} | {' '.join(map(str, at))}" for g, r, share, until, fall, at in jobs))
    subprocess.run([str(exe), *map(str, files)], check=True, creationflags=IDLE)
    out, k, data = [], 0, np.fromfile(files[2], "<f8")
    for g, *_, at in jobs:
        out.append({t: ([], [], []) for t in at})
        for t in at:
            for side in games[g].side:
                for pair in out[-1][t]:
                    pair.append(data[k:k + side.n].copy())
                    k += side.n
    assert k == len(data)
    for f in files:
        f.unlink()
    return out


def last(game, rule, state, t):
    """The plans of the pass after pass t"""
    return game.plans([side.share(np.maximum(rule.discounted(R, t) + rule.theta * m, 0.0)) for side, R, m in zip(game.side, *state[:2])])


def average(game, state, before=None):
    """The average plans up to a state, of the passes after `before` if that is given"""
    return game.plans(game.strategies(state[2] if before is None else [np.maximum(b - a, 0.0) for a, b in zip(before[2], state[2])]))


def answers(games, rule, passes=10_000, stop=1e-12):
    """The answers of a rule of the lab's program, as plans: the best of average, restart point and last strategy, when its error first is `stop` or less"""
    P.check_open([g.name for g in games])
    HOME.mkdir(parents=True, exist_ok=True)
    files, work = [HOME / f"answer-{i}.f64" for i in range(len(games))], HOME / "answers.txt"
    work.write_text("\n".join(f"{tree_file(game)}\t{rule}\t{passes}\t{stop}\t{f}" for game, f in zip(games, files)))
    subprocess.run([SOLVER, "solve", str(work)], check=True, capture_output=True, creationflags=IDLE)
    out = []
    for game, f in zip(games, files):                            # its order: information sets by their number in the tree, action by action
        raw, count = np.fromfile(f, "<f8"), np.zeros(sum(side.m for side in game.side), int)
        for side in game.side:
            count[side.number] = side.count
        first = np.cumsum(count) - count
        out.append(game.plans([np.r_[1.0, raw[G.ranges(first[side.number], side.count)]] for side in game.side]))
        f.unlink()
    return out


def tree_file(game):
    """Where G.Game.lab keeps the tree of a game that it built"""
    return G.TREES / Path(G.LAB).stem / f"{re.sub(r'[^0-9A-Za-z.=-]+', '_', game.name)[:80]}-{zlib.crc32(game.name.encode()):08x}.tree"


def told(game, s, rule, state, t):
    """The end of a run foretold from its state after pass t: the solution with the most H.x - sum of rho |x| (th_slow.py). A player who isn't free
    has only one. Where the tool gives up, the same program with a long clock, and None if that fails, too. H keeps the prediction, theta times the last
    regrets. What holds a player are the sums alone (topic T1). On 24 look trees both ways were right equally often, 21 times from pass 10, 23 from 30"""
    x = []
    for p, side in enumerate(game.side):
        if not s.free[p]:
            x.append(s.x[p])
            continue
        H = rule.discounted(state[0][p], t) + rule.theta * state[1][p]
        rho, tool = S.length(side, np.maximum(H, 0.0)), S.Slide(game, p)
        for end in (lambda: tool.end(H, rho, s), lambda: tool.at(H, rho, 1e6)):
            with contextlib.suppress(Exception), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = end()
                if abs(r.worth - (s.value, -s.value)[p]) < 1e-6 * game.size:           # it has to be a solution
                    x.append(r.x)
                    break
        else:
            return None
    return x


# ------------------------------------------------------------------------------------------------ the two commands


def trees_of(half):
    """The trees of a half in which somebody is free, a row of the pool's table each, the smallest first"""
    d = P.table().query("half == @half")
    return d[(d.free_all0 > 0) | (d.free_all1 > 0)].sort_values(["nodes", "id"])


def tell(half):
    """Without a run: how much the choice among solutions decides, whether a solution can waste anything, and what the pick of a linear program wins"""
    rows = []
    for tree in trees_of(half).index:
        game, s = P.load(tree)
        w = Erring(game, s, dict(even=game.plans(game.uniform()), slips=slips(game, s)))
        most, least = ([best(game, s, p, w.pay["even"][p], sign) if s.free[p] else s.x[p] for p in (0, 1)] for sign in (1, -1))
        pick = w.win(most)
        rows.append(dict(tree=tree, can_even=w.can["even"] / game.range, can_slips=w.can["slips"] / game.range, pick_even=pick["even"],
                         worst_even=w.win(least)["even"], pick_slips=pick["slips"], inside_even=w.win(s.x)["even"], inside_waste=w.waste(s.x, "even")))
    save(f"th05-told-{half}", rows)


def play(half, chunk=20):
    d = trees_of(half)
    P.check_open(d.index)
    first, second = (P.Lines(HOME / f"{name}-{half}.jsonl") for name in ("play", "again"))
    for step, done in ((measure, first), (measure_again, second)):
        left = [t for t in d.index if t not in done]
        for part in range(0, len(left), chunk):
            step(half, left[part:part + chunk], done)
            print(f"{step.__name__}: {min(part + chunk, len(left))} of {len(left)} trees", flush=True)
    both = {t: {a: first[t]["arms"].get(a, {}) | second[t].get(a, {}) for a in first[t]["arms"] | second[t]} for t in d.index}
    save(f"th05-play-{half}", [dict(tree=t, arm=a, **row) for t in d.index for a, row in both[t].items()])
    save(f"th05-sums-{half}", [dict(tree=t, **row) for t in d.index for row in first[t]["sums"]])


def measure(half, trees, done):
    """All runs of a few trees, and what their answers win"""
    data = [P.load(t) for t in trees]
    games = [game for game, _ in data]
    plain = {"CFR+": sorted({*EARLY, *SUMS, 500, 5000}), "half": [*EARLY, 1000, 10_000], "DCFR": [5000, 10_000]}
    jobs = [(i, RULES[n], SHARE * on, t // PART * on, 0, [t // 2, t] if on else plain[n]) for i in range(len(trees)) for n, on, t in JOBS]
    out = run(games, jobs + [(i, G.RULES["cfr"], 0, 0, 0, [10]) for i in range(len(trees))], f"play-{half}")
    lab, plays, lines = {k: answers(games, rule) for k, rule in LAB.items()}, {}, {}
    for i, (tree, (game, s)) in enumerate(zip(trees, data)):
        r = {(n, on, t if on else 0): out[i * len(JOBS) + j] for j, (n, on, t) in enumerate(JOBS)}
        w = Erring(game, s, dict(even=game.plans(game.uniform()), beginner=average(game, out[len(jobs) + i][10]), slips=slips(game, s)))
        arms = {}
        for n, t, on in [(n, t, on) for n in ("CFR+", "half") for t in (1000, 10_000) for on in (False, True)] + [("DCFR", 10_000, False)]:
            state = r[n, on, t if on else 0]
            arms[f"{n} {t}{' partner' * on}"] = last(game, HALF, state[t], t) if n == "half" else average(game, state[t], state[t // 2])
        plus = r["CFR+", False, 0]
        arms |= {"CFR+ 10000 last": last(game, RULES["CFR+"], plus[10_000], 10_000), **{k: v[i] for k, v in lab.items()}, "corner": G.solve(game).x,
                 "inside": s.x, "pick": [best(game, s, p, w.pay["even"][p]) if s.free[p] else s.x[p] for p in (0, 1)]}
        real = len(arms)
        for n in ("CFR+", "half"):
            for t in EARLY:
                state = r[n, False, 0][t]
                arms |= {f"{n} told {t}": told(game, s, RULES[n], state, t), f"{n} now {t}": last(game, RULES[n], state, t)}
        rows, sums = {}, []
        for k, (arm, x) in enumerate(arms.items()):
            rows[arm] = {}
            if x is not None:                                    # None: no forecast, which counts as a miss
                rows[arm] = dict(error=game.nash_conv(x) / game.range, **{f"win_{foe}": v for foe, v in w.win(x).items()})
            if k < real:
                rows[arm]["waste"] = w.waste(x, "beginner")
                plays |= {f"{tree}|{arm}|{p}": x[p] for p in (0, 1)}
        for t in SUMS:
            R, x, free = plus[t][0], last(game, RULES["CFR+"], plus[t], t), [p for p in (0, 1) if s.free[p]]
            sums.append({"pass": t, "error": game.nash_conv(x) / game.range, "sums": float(sum(R[p].sum() for p in free) / game.range),
                         "account": float(sum(R[p] @ (x[p] - best(game, s, p, R[p], -1)) for p in free) / game.range)})
        lines[tree] = dict(arms=rows, sums=sums)
    keep(f"plays-{half}-{trees[0]}", plays, lines, done)


def measure_again(half, trees, done):
    """The second runs of a few trees, and what all plans win from the last two of the five players"""
    plays, data = {}, [P.load(t) for t in trees]
    for f in HOME.glob(f"plays-{half}-*.npz"):
        with np.load(f) as z:
            plays |= {k: z[k] for k in z.files if k.split("|")[0] in trees}
    games, jobs, who = [], [], []
    for i, (tree, (game, s)) in enumerate(zip(trees, data)):
        for arm, (rule, t, share) in AGAIN.items():
            for p in (0, 1):
                if s.free[p]:
                    games.append(over(game, p, plays[f"{tree}|{rule} {t}|{p}"]))
                    jobs.append((len(games) - 1, RULES[rule], share, t // PART if share else 0, 0, [t // 2, t]))
                    who.append((i, arm, p))
    new, lines = {}, {}
    for w, g, (_, rule, *_, at), state in zip(who, games, jobs, run(games, jobs, f"again-{half}")):
        new[w] = (last(g, rule, state[at[1]], at[1]) if rule is HALF else average(g, state[at[1]], state[at[0]]))[w[2]]
    begin = run([game for game, _ in data], [(i, G.RULES["cfr"], 0, 0, 0, [10]) for i in range(len(data))], f"again-{half}")
    for i, (tree, (game, s)) in enumerate(zip(trees, data)):
        w = Erring(game, s, all_who_err(game, s, begin[i][10]))
        old = {a: [plays[f"{tree}|{a}|{p}"] for p in (0, 1)] for a in dict.fromkeys(k.split("|")[1] for k in plays if k.split("|")[0] == tree)}
        rows = {a: {f"win_{foe}": v for foe, v in w.win(x).items() if foe in ("guesser", "ahead")} for a, x in old.items()}
        rows["can be won"] = {f"win_{foe}": float(v / game.range) for foe, v in w.can.items()}
        for arm, x in [("CFR+ 1000 program", None)] + [(a, [new.get((i, a, p)) for p in (0, 1)]) for a in AGAIN]:
            x0 = old[" ".join(arm.split()[:2])]
            x = [x0[p] if not s.free[p] else repair(game, p, x0[p], w.pay["even"][p]) if x is None else x[p] for p in (0, 1)]
            back = sum(game.side[1 - p].values(game.gradient(1 - p, x[p]) - game.gradient(1 - p, x0[p]))[0][0] for p in (0, 1))
            rows[arm] = dict(error=game.nash_conv(x) / game.range, **{f"win_{foe}": v for foe, v in w.win(x).items()}, waste=w.waste(x, "beginner"),
                             back=float(back / game.range))
        lines[tree] = rows
    keep(f"again-{half}-{trees[0]}", {f"{trees[i]}|{arm}|{p}": x for (i, arm, p), x in new.items()}, lines, done)


def keep(name, plays, lines, done):
    """First the plans, for the second runs and for whoever counts again, then the lines that say a tree is done"""
    np.savez_compressed(HOME / f"{name}.npz", **plays)
    for tree, line in lines.items():
        done.add(tree, line)


def save(name, rows):
    pd.DataFrame(rows).to_csv(P.RESULTS / f"{name}.csv.gz", index=False, lineterminator="\n", float_format="%.12g",
                              compression=dict(method="gzip", mtime=0))
    print(f"results/{name}.csv.gz: {len(rows)} rows")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("tell", "play") or sys.argv[2] not in ("look", "test", "large"):
        sys.exit(__doc__)
    {"tell": tell, "play": play}[sys.argv[1]](sys.argv[2])
