"""Topic 46, stage 1: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Started by t46_stage1.py, which says what they are for

    python t46_learn.py train ROWS.csv POLICIES.csv.gz GAME.json     part A: topic 45's `net`, seeds 1 to 4, with the policies after every 100th pass
    python t46_learn.py fit GUESSES.csv.gz GAME.json                 part C: networks fitted to exact play with a fifth of the infosets left out
    python t46_learn.py check POLICIES.csv.gz GAME ...               the scoring of part A on policies stored by the analysis session (script's own rare places)
    python t46_learn.py holes OUT.csv FOLDER GAME ...                part A: levels with something put in at the rare places
    python t46_learn.py guesses OUT.csv FOLDER GAME ...              part C: distances and levels of the guesses
    python t46_learn.py test                                         small tests

`train`, `fit`, `holes` and `guesses` print no result. Probabilities are written with 17 digits, so files can be read back exactly.
"""

import csv
import gzip
import math
import os
import random
import statistics
import sys
import time

sys.dont_write_bytecode = True
import torch
import t45_learn as N                                                       # sets idle priority and one thread; part A trains with it

L = N.L
SEEDS, PASSES, KEPT, BATCH = [1, 2, 3, 4], 1000, range(100, 1001, 100), 50_000
FOLDS, STEPS, EARLY, RATE = 5, 1500, 500, 1e-3
GAMES = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t45/games/"


def name_of(path):
    return os.path.basename(path)[:-5]


def load(name):
    return L.Game(f"{GAMES}{name}.json")


def writer(path):
    return gzip.open(path, "wt", newline="", compresslevel=5) if path.endswith(".gz") else open(path, "w", newline="")


def digits(p):
    return ",".join(f"{x:.17g}" for x in p)


# ---------------------------------------------------------------- part A


def visits(game, policy):
    """Expected visits of every infoset in a pass if both players play `policy`"""
    return BATCH * torch.zeros(game.NI, dtype=torch.float64).index_add_(0, game.d_infoset, game.reach(game.plan(policy))[game.d_leaf])


def train(rows_out, policies_out, path):
    base, game, name = L.Game(path), L.Game(path), name_of(path)
    marks = [t for t in range(1, PASSES + 1) if t % 7 == 0 or t % 100 == 0]
    label, o = N.options("net=")
    _, _, _, exact = N.run(base, alpha=o["alpha"], every=o["every"], passes=PASSES, keep=set(marks))
    mixed = N.mixed_infosets(base, exact[PASSES])
    start, keep = time.process_time(), {}
    rows, _ = N.learn(game, SEEDS, PASSES, o, exact, mixed, keep)
    sec = (time.process_time() - start) / len(SEEDS)
    with writer(policies_out + ".tmp.gz") as f:
        f.write("game,variant,seed,t,infoset,player," + ",".join(f"p{a}" for a in range(base.A)) + ",visits\n")
        for variant, seed, of in [("exact", 0, lambda t: exact[t])] + [(label, s, lambda t, r=r: keep[t][r]) for r, s in enumerate(SEEDS)]:
            for t in KEPT:
                p = of(t); v = visits(base, p)
                for i in range(base.NI):
                    f.write(f"{name},{variant},{seed},{t},{i},{int(base.player[i])},{digits(p[i].tolist())},{v[i].item():.17g}\n")
    os.replace(policies_out + ".tmp.gz", policies_out)
    with writer(rows_out + ".tmp") as f:                                    # as t45_learn.py writes them; last, so that it marks a finished part
        f.write(N.COLUMNS + "\n")
        for r in rows:
            f.write(f"{name},{label},{PASSES}," + ",".join("" if x is None else f"{x:.6g}" for x in r) + f",{sec:.2f}\n")
    os.replace(rows_out + ".tmp", rows_out)


def read_policies(path, wanted=("exact", "net")):
    """{(game, variant, seed, pass): (policy, visits)}"""
    found = {}
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            if r["variant"] in wanted:
                found.setdefault((r["game"].split("_")[-1], r["variant"], int(r["seed"]), int(r["t"])), []).append((int(r["infoset"]), [float(r.get(c) or 0) for c in ("p0", "p1", "p2")], float(r["visits"])))
    out = {}
    for k, x in found.items():
        x.sort()
        assert [i for i, _, _ in x] == list(range(len(x))), k
        out[k] = torch.tensor([p for _, p, _ in x], dtype=torch.float64), torch.tensor([v for _, _, v in x], dtype=torch.float64)
    return out


def splice(game, run, exact, rare, at):
    """run: pass -> (policy, visits) of one run. Its policy after pass `at` as it is, and with exact play, its own old answers or random play at the places
    `rare` (true or false by infoset): {what: level}, and how many places there are, have an older answer, are visited at `at`, were never visited"""
    p = run[at][0][:, :game.A]
    put = lambda x: torch.where(rare[:, None], x, p)
    old, late, now, never = p.clone(), 0, 0, 0
    for i in rare.nonzero()[:, 0].tolist():
        last = next((t for t in sorted(run, reverse=True) if t <= at and run[t][1][i] >= 1), None)
        if last is None: never += 1
        elif last == at: now += 1
        else: old[i] = run[last][0][i, :game.A]; late += 1
    uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
    levels = dict(as_is=p, exact=put(exact[at][0][:, :game.A]), old=old, random=put(uniform))
    return {k: game.nash_conv(x) for k, x in levels.items()}, (int(rare.sum()), late, now, never)


def rare_places(runs, passes=(800, 900, 1000)):
    """Amendment 3: the median over runs and passes of the visits is under 1"""
    all_ = torch.stack([run[t][1] for run in runs for t in passes])
    return torch.tensor([statistics.median(x) < 1 for x in all_.T.tolist()])


def holes(out, folder, *games):
    with writer(out) as f:
        f.write("game,rare,seed,at,as_is,exact,old,random,places,older,visited_then,never\n")
        for g in games:
            game, d = load(f"signal_seed_{g}"), read_policies(f"{folder}/signal_seed_{g}-policies.csv.gz")
            runs = {s: {t: d[g, "net", s, t] for t in KEPT} for s in SEEDS}; exact = {t: d[g, "exact", 0, t] for t in KEPT}
            of_game = rare_places(list(runs.values()))
            for s, run in runs.items():
                for kind, rare, at in [("game", of_game, t) for t in (800, 900, 1000)] + [("run", run[1000][1] < 1, 1000)]:
                    x, n = splice(game, run, exact, rare, at)
                    f.write(f"{g},{kind},{s},{at}," + ",".join(f"{x[k]:.12g}" for k in ("as_is", "exact", "old", "random")) + "," + ",".join(map(str, n)) + "\n")


def check(path, *games):
    """The script's own definition of rare on the analysis session's file"""
    d = read_policies(path)
    for g in games:
        game = load(f"signal_seed_{g}"); runs = {s: {t: d[g, "net", s, t] for t in KEPT} for s in SEEDS}; exact = {t: d[g, "exact", 0, t] for t in KEPT}
        off = max(((visits(game, p[:, :game.A]) - v).abs() / v.clamp_min(1)).max().item() for run in runs.values() for p, v in run.values())
        for s, run in runs.items():
            x, n = splice(game, run, exact, run[1000][1] < 1, 1000)
            print(f"check {g} {s} " + " ".join(f"{x[k]:.10g}" for k in ("as_is", "exact", "old", "random")) + " " + " ".join(map(str, n)))
        print(f"visits {g} {off:.3g}")


# ---------------------------------------------------------------- part C


def folds(name, NI):
    """Amendment 8: every infoset's fold; the infosets are dealt at random into five parts, by the game's name"""
    order = list(range(NI)); random.Random(f"topic 46, part C, {name}").shuffle(order)
    out = [0] * NI
    for k, i in enumerate(order): out[i] = k % FOLDS
    return torch.tensor(out)


def fit(game, target, taught, seeds, steps=STEPS, early=EARLY):
    """taught: nets x infosets, 1 where the target is shown; seeds: each net's start. The nets' policies after `early` and after all steps"""
    net = L.Network(game, seeds); adam = torch.optim.Adam(net.parameters(), lr=RATE); out = {}
    w = (taught.float() / taught.sum(1, keepdim=True).float())[:, :, None] * target.float()
    for s in range(1, steps + 1):
        for g in adam.param_groups: g["lr"] = RATE * (1 - 0.9 * (s - 1) / (steps - 1))
        logp = torch.log_softmax(torch.where(game.legal, net()[0], L.MASKED), 2)
        loss = -(w * torch.where(game.legal, logp, 0.0)).sum()
        adam.zero_grad(); loss.backward(); adam.step()
        if s in (early, steps):
            with torch.no_grad(): out[s] = torch.softmax(torch.where(game.legal, net()[0].double(), -math.inf), 2)
    return out


def fit_game(out, path):
    game, name = L.Game(path), name_of(path)
    exact = N.run(game, passes=PASSES, keep={PASSES})[3][PASSES]
    fold = folds(name, game.NI); nets = [(k, s) for k in range(FOLDS) for s in SEEDS]
    x = fit(game, exact, torch.stack([fold != k for k, _ in nets]), [s for _, s in nets])
    with writer(out + ".tmp.gz") as f:
        f.write("game,steps,fold,seed,infoset,left_out," + ",".join(f"p{a}" for a in range(game.A)) + "\n")
        for i in range(game.NI): f.write(f"{name},0,{int(fold[i])},0,{i},,{digits(exact[i].tolist())}\n")      # exact play; `fold`: the one that leaves the place out
        for s, p in x.items():
            for r, (k, seed) in enumerate(nets):
                for i in range(game.NI): f.write(f"{name},{s},{k},{seed},{i},{int(fold[i] == k)},{digits(p[r, i].tolist())}\n")
    os.replace(out + ".tmp.gz", out)


def one_answer(p, legal, taught):
    """Amendment 10: for each action its mean over the taught places where it is legal; at every place the illegal ones at 0 and the rest scaled to 1"""
    use = (legal & taught[:, None]).double()
    mean = (p * use).sum(0) / use.sum(0).clamp_min(1)
    x = torch.where(legal, mean, 0.0); total = x.sum(1, keepdim=True)
    return torch.where(total > 0, x / total.clamp_min(1e-300), legal.double() / legal.sum(1, keepdim=True))


def same_kind(p, legal, player, taught):
    """The harder rival: the mean over the taught places of the same player with the same legal actions; without any, the one answer for all. And where that was"""
    alike = ((player[:, None] == player) & (legal[:, None] == legal).all(2) & taught).double()
    n = alike.sum(1, keepdim=True)
    return torch.where(n > 0, alike @ p / n.clamp_min(1), one_answer(p, legal, taught)), n[:, 0] == 0


def guesses(out, folder, *games):
    with writer(out) as f:
        f.write("game,who,steps,fold,seed,distance,level,places,without_alike\n")
        for g in games:
            game, exact, nets, fold = load(f"signal_seed_{g}"), {}, {}, {}
            with gzip.open(f"{folder}/signal_seed_{g}-guesses.csv.gz", "rt") as h:
                for r in csv.DictReader(h):
                    p = [float(r[f"p{a}"]) for a in range(game.A)]; i = int(r["infoset"])
                    if r["steps"] == "0": exact[i] = p; fold[i] = int(r["fold"])
                    else: nets.setdefault((int(r["steps"]), int(r["fold"]), int(r["seed"])), {})[i] = p
            whole = lambda d: torch.tensor([d[i] for i in range(game.NI)], dtype=torch.float64)
            e, fold, choice = whole(exact), whole(fold), game.legal.sum(1) > 1
            assert len(nets) == 2 * FOLDS * len(SEEDS)
            def row(who, steps, k, seed, x, where, lone=0):                 # x at the places `where`, exact play elsewhere
                far = ((x - e).abs().sum(1) / 2)[where & choice]
                f.write(f"{g},{who},{steps},{k},{seed},{far.mean().item():.12g},{game.nash_conv(torch.where(where[:, None], x, e)):.12g},{len(far)},{lone}\n")
            row("exact", 0, -1, 0, e, choice)
            for k in range(FOLDS):
                left = fold == k; rival, alone = same_kind(e, game.legal, game.player, ~left)
                row("average", 0, k, 0, one_answer(e, game.legal, ~left), left)
                row("same kind", 0, k, 0, rival, left, int((alone & left).sum()))
                row("random", 0, k, 0, game.legal.double() / game.legal.sum(1, keepdim=True), left)
                for s in SEEDS:
                    for n in (EARLY, STEPS):
                        x = whole(nets[n, k, s])
                        row("network", n, k, s, x, left); row("network at taught places", n, k, s, x, ~left)


# ---------------------------------------------------------------- tests


def test():
    import subprocess, types
    from t45_tests import DUEL, SHARP, reference_run, train as short
    results = []
    def say(name, ok, text): results.append(bool(ok)); print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    # keeping changes nothing: against the committed trainer
    text = subprocess.run(["git", "show", "dac8d8f:experiments/t45_learn.py"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), capture_output=True, check=True).stdout.decode()
    old = types.ModuleType("committed"); old.__file__ = N.__file__; exec(compile(text, "committed t45_learn", "exec"), old.__dict__)
    exact, mixed = reference_run(SHARP, 14, 5); same = []
    for v in ("", "kind:own", "kind:table", "ref:mean", "ref:weights,window:3"):
        v = ",".join(filter(None, [v, "every:5"])); a, b = (short(m, SHARP, v, 14, exact, mixed) for m in (old, N)); same.append(a[0] == b[0] and torch.equal(a[1], b[1]))
    _, o = N.options("x="); sharp = L.Game(f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t29/games/{SHARP}.json"); exact, mixed = reference_run(SHARP, 200); keep = {}
    a, b = N.learn(sharp, [1, 2], 200, o, exact, mixed), N.learn(sharp, [1, 2], 200, o, exact, mixed, keep)
    say("keeping", all(same) and a[0] == b[0] and list(keep) == [100, 200] and torch.equal(keep[200], b[1]) and not torch.equal(keep[100], keep[200]) and all(sharp.nash_conv(keep[t][r]) == next(x[2] for x in b[0] if x[0] == s and x[1] == t) for t in keep for r, s in enumerate([1, 2])),
        f"{sum(same)} of {len(same)} settings as the committed trainer, bit for bit; 200 passes with and without keeping the same; the kept policies have the levels of passes 100 and 200")
    # visits by hand: play the game's leaves
    v = visits(sharp, keep[200][0]); flat = keep[200][0].flatten().tolist(); mine = [0.0] * sharp.NI
    for leaf in range(sharp.L):
        r = float(sharp.chance[leaf]); seen = [s for p in (0, 1) for s in sharp.slots[leaf + p * sharp.L].tolist() if s < sharp.A * sharp.NI]
        for s in seen: r *= flat[s]
        for s in seen: mine[s // sharp.A] += BATCH * r
    say("visits", max(abs(a - b) for a, b in zip(mine, v.tolist())) < 1e-7, f"as leaf by leaf; the first player's first decisions add up to {v[(sharp.before == sharp.A * sharp.NI) & (sharp.player == 0)].sum().item():.1f}")
    # rare places: the median of 12 is the mean of the middle two
    made = [{t: (None, torch.tensor([x, 5.0, y])) for t, x, y in zip((800, 900, 1000), a, b)} for a, b in (((0, 0, 0), (0, 0, 0)), ((0, 0, 0.9), (0, 0, 0.9)), ((1.2, 9, 9), (1.0, 9, 9)), ((9, 9, 9), (9, 9, 9)))]
    say("rare places", rare_places(made).tolist() == [False, False, True], "medians (0.9+1.2)/2 = 1.05, 5 and (0.9+1.0)/2 = 0.95: only the last is rare")
    # splice: passes 100 to 300 of a made-up run on the game: each kind of place gets what it should
    n = sharp.NI; pol = {t: torch.where(sharp.legal, torch.rand(n, sharp.A, dtype=torch.float64, generator=torch.Generator().manual_seed(t)), 0.0) for t in (100, 200, 300)}; pol = {t: x / x.sum(1, keepdim=True) for t, x in pol.items()}
    seen = {t: torch.zeros(n, dtype=torch.float64) for t in pol}; seen[100][0] = 1; seen[100][1] = seen[200][1] = 7; seen[300][2] = 1; seen[100][2] = 4; seen[200][3] = 0.99; seen[200][5] = 3
    rare = torch.zeros(n, dtype=torch.bool); rare[:5] = True; e = {t: (keep[200][1], None) for t in pol}
    x, count = splice(sharp, {t: (pol[t], seen[t]) for t in pol}, e, rare, 300)
    want = pol[300].clone(); want[0] = pol[100][0]; want[1] = pol[200][1]; there = pol[300].clone(); there[:5] = keep[200][1][:5]; any_ = pol[300].clone(); any_[:5] = (sharp.legal.double() / sharp.legal.sum(1, keepdim=True))[:5]
    say("splicing", count == (5, 2, 1, 2) and x["old"] == sharp.nash_conv(want) and x["exact"] == sharp.nash_conv(there) and x["random"] == sharp.nash_conv(any_) and x["as_is"] == sharp.nash_conv(pol[300]) and len(set(x.values())) == 4,
        "older answers of the last pass with a visit at 2 places; 1 visited now and 2 never visited stay; the other places don't move")
    # the averages by hand, with illegal actions
    p = torch.tensor([[.2, .8, 0], [0, .6, .4], [.5, .3, .2], [.9, .1, 0], [.7, 0, .3], [.1, .9, 0], [0, 1, 0]], dtype=torch.float64); legal = torch.tensor([[1, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 0], [0, 1, 0]]).bool()
    taught = torch.tensor([1, 1, 1, 0, 0, 1, 0]).bool(); player = torch.tensor([0, 1, 0, 0, 1, 1, 0])
    a0, a1, a2 = (.2 + .5 + .1) / 3, (.8 + .6 + .3 + .9) / 4, (.4 + .2) / 2
    x, (y, alone) = one_answer(p, legal, taught), same_kind(p, legal, player, taught)
    near = lambda a, b: max(abs(s - t) for s, t in zip(a.tolist(), b)) < 1e-15
    say("averages", near(x[3], (a0 / (a0 + a1), a1 / (a0 + a1), 0)) and near(x[4], (a0 / (a0 + a2), 0, a2 / (a0 + a2))) and near(x[6], (0, 1, 0)) and near(y[3], (.2, .8, 0)) and near(y[4], x[4].tolist()) and alone.tolist() == [False, False, False, False, True, False, True],
        "one answer for all, and same player with the same legal actions, on seven made-up places by hand; without such a place the one answer for all")
    changed = p.clone(); changed[[3, 4, 6]] = 0.123
    say("averages see only taught places", torch.equal(one_answer(changed, legal, taught), x) and torch.equal(same_kind(changed, legal, player, taught)[0], y), "other numbers at the left-out places change nothing")
    # folds
    f = folds("signal_seed_10", 257)
    say("folds", sorted(torch.bincount(f).tolist()) == [51, 51, 51, 52, 52] and torch.equal(f, folds("signal_seed_10", 257)) and not torch.equal(f, folds("signal_seed_11", 257)), f"257 places dealt into {torch.bincount(f).tolist()}, the same again, another deal for another name")
    # the fit sees only the taught places, and the nets don't touch each other
    e = N.run(sharp, passes=100, keep={100})[3][100]; f = folds(SHARP, n); taught = torch.stack([f != 0, f != 0, f != 1]); go = lambda target, t=taught, s=(1, 2, 1): fit(sharp, target, t, list(s), 60, 20)
    a = go(e); wrong = e.clone(); wrong[f == 0] = wrong[f == 0].flip(1) * 0.37; b = go(wrong)
    say("left-out places don't enter the loss", all(torch.equal(a[s][:2], b[s][:2]) for s in a) and not torch.equal(a[60][2], b[60][2]), "other targets there: the two nets that leave them out are the same bit for bit after 20 and 60 steps, the net that is taught them isn't")
    c = go(e, taught[:1], (1,)); off = max((a[s][0] - c[s][0]).abs().max().item() for s in a)
    say("nets side by side", off < 1e-4, f"one net alone is off by at most {off:.1e}")
    start, ref = L.Network(sharp, [1, 2]), L.Network(sharp, SEEDS)
    say("starts", all(torch.equal(x[:2], y[:2]) for x, y in zip(ref.parameters(), start.parameters())), "a net's start depends on its seed alone")
    print(f"{sum(results)} of {len(results)} hold"); print(f"cpu {time.process_time():.1f}")
    sys.exit(not all(results))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(train=train, fit=fit_game, check=check, holes=holes, guesses=guesses, test=test)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
