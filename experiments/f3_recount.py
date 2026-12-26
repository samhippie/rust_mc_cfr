"""F3: everything that is judged or told, counted a second time from the stored policies (C:/Users/Sam/.venvs/cfr-lab), with topic 61's second reading of the games (t61_recount.Game) and own code for the rest

    python experiments/f3_recount.py test      before any result: f3_score.py's parts on topic 61's stored arm a (the same players as F3's targets), where the answer is known
    python experiments/f3_recount.py starts    amendment 16: best of three starts, best of two, the variance split, against results/f3-starts.csv and f3-starts.json
    python experiments/f3_recount.py           shares, kinds of fault, dropped moves and verdicts against results/f3-scores.csv and f3-verdicts.json

What a move is worth is counted here by playing: the player follows its policy everywhere but takes that move for sure at this one place, against the same place with every other move; no code of dropped_moves.py.
"""

import csv
import json
import sys

sys.dont_write_bytecode = True
import f3_core as F
import numpy as np
import t61_recount as R

C = F.C


def cant_lose(g):
    """End by end: every end after `call` at the place comes right after it, and none loses"""
    good, seen = np.zeros(g.n, bool), np.zeros(g.n, bool)
    bad = np.zeros(g.n, bool)
    for own, value in zip(g.path, g.value):
        for p in (0, 1):
            for k, z in enumerate(own[p]):
                if z % g.A == 1:
                    i = z // g.A
                    seen[i] = True
                    bad[i] |= k + 1 < len(own[p]) or value * (1 - 2 * p) < 0
    good[seen & ~bad & g.legal[:, 0]] = True
    return good


def dropped(g, q, games=49_880):
    """(places, the better move there, places with such a lead at all)"""
    x = g.plan(q)
    visits = np.zeros(g.n)
    gain, there = np.zeros((g.n, g.A)), np.zeros((g.n, g.A))
    for own, chance, value in zip(g.path, g.chance, g.value):
        for p in (0, 1):
            other = chance * (x[own[1 - p][-1]] if own[1 - p] else 1.0)
            whole = x[own[p][-1]] if own[p] else 1.0
            after = 1.0
            for z in reversed(own[p]):
                i, a = divmod(z, g.A)
                gain[i, a] += other * after * value * (1 - 2 * p)
                there[i, a] += other * after
                after *= q[i, a]
                visits[i] += games * other * whole
    worth = np.where(g.legal & (there > 1e-12), gain / np.where(there > 1e-12, there, 1), -np.inf)
    best = worth.argmax(1)
    second = np.where(np.arange(g.A) == best[:, None], -np.inf, worth).max(1)
    lead = np.isfinite(second) & (worth.max(1) >= second + 0.1) & (visits >= 10)                      # payoffs from -1 to 1: a range of 2
    return lead & (q[np.arange(g.n), best] < 1e-3), best, lead


def rows(game, seed_of, target, foes):
    """target: policy; foes: (arm, pass) -> policy. Own list of what f3-scores.csv has"""
    safe, (gone, best, lead) = cant_lose(game), dropped(game, target)
    kind = target.copy()
    call, more = target[safe, 1], target[safe, 2]                            # not 1 - fold: beside a fold of nearly 1 the network's single precision leaves no digits in that
    kind[safe] = np.stack([0 * call, call / (call + more), more / (call + more)], 1)
    error, out = game.error(target), {}
    for key, p in ({("perfect", ""): game.answer(target)} | foes).items():
        back = np.where(gone[:, None], target, p)
        out[key] = [error, game.wins(p, target), game.wins(p, kind), game.wins(back, target), int(gone.sum()), float(p[gone, best[gone]].mean()) if gone.any() else None]
    return out, int(lead.sum())


def test():
    import f3_score as S
    ok = []
    with C.turn(40):
        for seed in C.draws()[:3]:
            path = C.json_of(seed, home=F.T61)
            g, h = S.Game(str(path)), R.Game(path)
            q = R.policies(F.T61 / f"parts/{seed}-a", h)[1, 1000]
            mine, theirs = dropped(h, q), S.dropped(g, q, 49_880)
            answer = S.answer(g, q)
            safe = S.cant_lose(g)
            ok += [abs(S.wins(g, q, q)) < 1e-14, abs(S.wins(g, answer, q) - h.error(q)) < 1e-12, abs(g.error(q) - h.error(q)) < 1e-12, abs(S.wins(g, answer, q) - h.wins(answer, q)) < 1e-12,
                   (safe == cant_lose(h)).all() and safe.any(), (mine[0] == theirs[0]).all() and (mine[2] == theirs[1]).all() and (mine[1][mine[2]] == theirs[2][mine[2]]).all(),
                   np.abs((k := S.without_folds(q, safe))[safe].sum(1) - 1).max() < 1e-12 and not k[safe, 0].any() and (k[~safe] == q[~safe]).all() and h.error(k) < h.error(q)]
            print(f"  {seed}: {'ok' if all(ok[-7:]) else 'FAIL'}; a player wins 0 against itself, a perfect answer the NashConv; {safe.sum()} places where a hand can't lose and the dropped moves the same in both scripts")
    print(f"{sum(ok)} of {len(ok)}")
    sys.exit(not all(ok))


def count():
    stored = {(int(r["game"]), int(r["target"]), r["arm"], r["pass"]): r for r in csv.DictReader(open(C.RESULTS / "f3-scores.csv"))}
    said = json.loads((C.RESULTS / "f3-verdicts.json").read_text())
    far, n, share, leads = 0.0, 0, {}, []

    def one(seed):
        nonlocal far, n
        game = R.Game(C.json_of(seed, home=F.T61))
        targets = R.policies(F.TARGETS / f"{seed}", game)
        foes = {arm: R.policies(F.PARTS / f"{seed}-{arm}", game, "foe") for arm in F.ARMS}
        for s in F.SEEDS:
            out, lead = rows(game, s, targets[s, 1000], {(arm, t): d[s, t] for arm, d in foes.items() for t in F.KEPT})
            leads.append(lead)
            for (arm, t), x in out.items():
                r = stored.pop((seed, s, arm, str(t)))
                far = max(far, *(abs(float(r[c]) - v) for c, v in zip(("best", "wins", "no_folds", "put_back"), x)))
                assert int(r["dropped"]) == x[4] and (not r["move"] or abs(float(r["move"]) - x[5]) < 1e-5), (seed, s, arm, t)
                n += 1
                if t == 200:
                    share.setdefault(arm, {}).setdefault(seed, []).append(x[1] / x[0])

    C.in_turns(C.draws(), one, 12)
    assert not stored
    mean = {a: np.array([np.mean(v) for v in d.values()]) for a, d in share.items()}
    normal = lambda x: (x.mean(), x.mean() - 1.645 * x.std(ddof=1) / len(x) ** 0.5, x.mean() + 1.645 * x.std(ddof=1) / len(x) ** 0.5)                 # noqa: E731
    assert far < 1e-9, far
    print(f"{n} rows, off by at most {far:.0e}; places with a lead a target {np.mean(leads):.1f}, stored {said['targets']['lead']:.1f}")
    for name, x in ({a: mean[a] for a in F.ARMS} | {"R2": mean["copy+odd"] - mean["copy"], "R3": mean["fresh"] - mean["copy"]}).items():
        old = said[name]["x"] if name in said else said["share"][name]
        a = normal(x)
        print(f"  {'ok  ' if abs(a[0] - old[0]) < 1e-9 else 'FAIL'} {name}: {a[0]:.4f} ({a[1]:.2f} to {a[2]:.2f} from the normal curve; stored {old[0]:.4f}, {old[1]:.2f} to {old[2]:.2f})")


def starts():
    """The best of two and of three by hand, target by target, and the variance split from sums of squares over all 60 numbers"""
    stored = {(int(r["game"]), int(r["target"]), int(r["attacker"]), int(r["pass"])): r for r in csv.DictReader(open(C.RESULTS / "f3-starts.csv"))}
    said, far, n, x = json.loads((C.RESULTS / "f3-starts.json").read_text()), 0.0, len(stored), {}

    def one(seed):
        nonlocal far
        game = R.Game(C.json_of(seed, home=F.T61))
        targets = R.policies(F.TARGETS / f"{seed}", game)
        for k, stem in enumerate([F.PARTS / f"{seed}-fresh", *(F.STARTS / f"{seed}-{p}" for p in F.PAIRS)], 1):
            for (s, t), p in R.policies(stem, game, "foe").items():
                best, w, r = game.error(targets[s, 1000]), game.wins(p, targets[s, 1000]), stored.pop((seed, s, k, t))
                far = max(far, abs(best - float(r["best"])), abs(w - float(r["wins"])))
                if t == 200:
                    x[seed, s, k] = w / best

    C.in_turns(C.draws(), one, 3)
    assert not stored and len(x) == 60 and far < 1e-9, far
    games, target = C.draws(), {(g, s): sorted(x[g, s, k] for k in (1, 2, 3)) for g in C.draws() for s in F.SEEDS}
    three = [sum(target[g, s][2] for s in F.SEEDS) / 2 for g in games]
    two = [sum((2 * target[g, s][2] + target[g, s][1]) / 3 for s in F.SEEDS) / 2 for g in games]             # of the three pairs, two have the best one and one the second
    mean = [sum(sum(target[g, s]) for s in F.SEEDS) / 6 for g in games]
    for name, v in (("best", three), ("two", two), ("mean", mean), ("lead", [a - b for a, b in zip(three, mean)])):
        m, e = sum(v) / 10, 1.645 * np.std(v, ddof=1) / 10 ** 0.5
        print(f"  {'ok  ' if abs(m - said[name][0]) < 1e-9 else 'FAIL'} {name}: {m:.4f} ({m - e:.2f} to {m + e:.2f} from the normal curve; stored {said[name][0]:.4f}, {said[name][1]:.2f} to {said[name][2]:.2f})")
    all_, tm, gm = sum(x.values()) / 60, {k: sum(v) / 3 for k, v in target.items()}, dict(zip(games, mean))
    within = sum((v - tm[g, s]) ** 2 for (g, s, _), v in x.items()) / 40
    between = 3 * sum((v - gm[g]) ** 2 for (g, _), v in tm.items()) / 10
    over = 6 * sum((v - all_) ** 2 for v in gm.values()) / 9
    mine = dict(game=(over - between) / 6, target_in_game=(between - within) / 3, start=within)
    print(f"  {'ok  ' if all(abs(mine[k] - v) < 1e-9 for k, v in said['variance'].items()) else 'FAIL'} variance: " + ", ".join(f"{k} {v:.4f}" for k, v in mine.items()))
    low = [[g, s] for (g, s), v in target.items() if v[2] < 1 / 3]
    print(f"  {'ok  ' if low == [r[:2] for r in said['under_a_third']] else 'FAIL'} all three under a third: {low}; {n} rows within {far:.0e}")


if __name__ == "__main__":
    C.settle()
    meter = C.Meter("recount")
    {"test": test, "starts": starts}.get(sys.argv[1] if sys.argv[1:] else "", count)()
