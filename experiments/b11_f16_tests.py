"""Follow-up F16 of batch 11: what must hold before a run counts            (C:/Users/Sam/.venvs/cfr-lab)

    python b11_f16_tests.py            all four, on the first fresh game of each family, network P-1 -> HOME/tests, and HOME/tests/tested.json if all hold

  1 again    topic 81's stored `taught` value through this pipeline gives topic 81's stored players again, bit for bit
  2 error    with an error of 0 the same once more. With 0.1: its size, and who sees the same one. That it is drawn as in t81_own.py: t81_own's own errors on its six used networks, put in place by this code, give the plan's table (0.1's row)
  3 hand     the one-handed value's picture of a state doesn't change by a bit if the other seat's hand does, the two-handed one's does; the value that comes out is one number a place
  4 teach    the teaching with two hands gives topic 81's stored value again: four runs side by side as there, bit for bit; two side by side, as `onehand` is taught, how far off
No player's score is printed. (Test 2's ratios are the plan's, on used networks with exact worths.)
"""

import json
import sys

sys.dont_write_bytecode = True
import b11_f16_run as F
from b11_f16_run import C, K, R

import numpy as np

HOME, OK = F.HOME / "tests", []
FIRST = {f: K.fresh(f)[0] for f in K.FAMILIES}


def say(name, good, text=""):
    OK.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' if text else ''}{text}", flush=True)


def plays(home, game, worths="taught"):
    return (home / "plays" / (R.name(game, "P", 1, worths) + ".f64")).read_bytes(), json.loads((home / "plays" / (R.name(game, "P", 1, worths) + ".json")).read_text())


def scored(home, game, end):
    """t81_run.score with the worths `end` -> the plays as they lie on the disk"""
    usual, R.told = R.told, lambda *a: end
    try:
        (home / "scores" / (R.name(game, "P", 1, "taught") + ".csv")).unlink(missing_ok=True)
        R.score(home, game, F.ARMS, "P", 1, "taught")
    finally:
        R.told = usual
    return plays(home, game)


def again(family, game):
    x, y = scored(HOME, game, F.told(F.HOME, game, "P", 1, "taught")), plays(F.OLD, game)
    a, b = (np.frombuffer(z[0]) for z in (x, y))
    say(f"1 again, {family}", x == y, f"{len(x[1]['index'])} players, {len(x[0])} bytes, largest difference {np.abs(a - b).max():.0e}")


def turns_of(g):
    n = np.zeros((2, g.D, g.states), int)
    for p, k, e, z, t in F.at_ends(g):
        n[p, k, z] = 1
    return n


def error(family, game):
    g, V = R.case(game, F.ARMS).g, F.taught(game, "P", 1)
    x = scored(HOME / "zero", game, F.ByTurn(F.with_errors(g, V, 0.0, [1116, 99, 1])))
    say(f"2 an error of 0, {family}", x == plays(F.OLD, game), "every player as topic 81 stored it, bit for bit")
    F.off(HOME, game)
    ends, rng = turns_of(g), np.random.default_rng(1)
    one, two = F.told(HOME, game, "P", 1, "taught-off"), F.told(HOME, game, "P", 2, "taught-off")
    d = one.tables - V
    sizes = np.array([d[p, k][ends[p, k] > 0].std() for p in (0, 1) for k in range(g.D) if ends[p, k].sum() > 100])
    used = d[ends > 0]
    say(f"2 size of the error, {family}", abs(used.std() - F.SD) < 4 * F.SD / np.sqrt(2 * len(used)) and abs(used.mean()) < 4 * F.SD / np.sqrt(len(used)), f"standard deviation {used.std():.4f}, mean {used.mean():+.4f} over {len(used)} states at the ends of turns; {sizes.min():.3f} to {sizes.max():.3f} turn by turn")
    same = True
    for p, k, e, z, _ in F.at_ends(g):
        for _ in range(3):                                                  # any endings in any order, as if another solve asked
            i = rng.permutation(len(e))[:max(1, len(e) // 2)]
            same &= bool((one(g, p, k, e[i]) == one.tables[p, k][z[i]]).all())
    over = all((one(g, p, k, e) == g.v[e])[~np.isin(e, live)].all() for p, k, live, _, _ in F.at_ends(g) for e in [np.flatnonzero(g.L[p] > k)])
    many = ends.sum((0, 1))
    a, b = d[0], d[1]
    both = (ends[0] > 0) & (ends[1] > 0)
    text = f"of {g.states} states {np.sum(many == 0)} end no turn, {np.sum(many == 1)} one, {np.sum(many > 1)} more than one"
    if both.any():
        text += f"; {both.sum()} end a turn of each seat, whose errors correlate by {np.corrcoef(a[both], b[both])[0, 1]:+.2f}"
    say(f"2 who sees which error, {family}", same and over and (F.told(HOME, game, "P", 1, "taught-off").tables == one.tables).all() and abs(np.corrcoef(d[ends > 0], (two.tables - F.taught(game, "P", 2))[ends > 0])[0, 1]) < 0.1,
        f"in a turn each state has one error, whichever solve, place or ending asks; none where the game is over; the other network has its own. {text}")


def as_there():
    """t81_own.told's errors, state by state, in F.ByTurn"""
    import t81_own as O                                                     # goes to claude-scratch, where the draft's modules lie; only reads there
    for kind, text, want in (("dice", ":33221", (0.77, 0.40)), ("signal", "=30801:", (0.64, 0.33)), ("goofspiel", ":11055", (0.93, 1.09))):
        got, fits = [], True
        for i, (s, _, B) in enumerate(O.T.runs(kind)):
            if text not in s.name:
                if got:
                    break
                continue
            g, rng = K.Game(K.file(s.name)), np.random.default_rng([81, i])
            T = g.exact_states(B)
            tables = np.tile(T, (2, g.D, 1))
            mine = {(p, k): (e, z) for p, k, e, z, _ in F.at_ends(g)}
            for p in (0, 1):
                for k in range(s.D):
                    if not (s.L[p] > k).any():
                        continue
                    live, key, mean, *_ = O.pairs(s, B, p, k)
                    noise = 0.1 * rng.standard_normal(len(mean))
                    e, z = mine.get((p, k), (np.zeros(0, int),) * 2)
                    pairs = np.unique(np.column_stack([key[e], z]), axis=0)
                    fits &= bool((np.flatnonzero(live) == e).all()) and len(pairs) == len(np.unique(key[e])) == len(np.unique(z)) and (not len(e) or np.abs(mean[key[e]] - T[z]).max() < 1e-9)
                    tables[p, k, z] = T[z] + noise[key[e]]
            got.append(g.perfect(g.solved(B, F.ByTurn(tables))[0]) / g.perfect(B))
        say(f"2 drawn as in t81_own, {kind}", fits and len(got) == 2 and max(abs(a - b) for a, b in zip(got, want)) < 0.015, f"its states are ours, one to one, in every turn: {fits}; exact worths with its errors of 0.1 give {got[0]:.3f} and {got[1]:.3f}, the plan's table {want[0]} and {want[1]}")


def hand(family, game):
    g, rng = R.case(game, F.ARMS).g, np.random.default_rng(2)
    h, (a, b, p) = F.hidden(g), g.keys.T
    usual, sign, place = F.views(g)
    # the other seat's hand changed in every state: its place's hand columns swapped for those of another place, or for any noughts and ones
    other, own, W = (b, a, g.X.shape[1]) if g.at_once else (b // g.A, a, g.X.shape[1])
    plain, changed, seen = g.pictures(), 0, True
    for way in range(6):
        for seat in (0, 1) if g.at_once else (0,):
            mine, theirs = (own, other) if seat == 0 else (other, own)
            hands = g.X[rng.integers(g.n, size=g.states)][:, h] if way < 3 else rng.integers(0, 2, (g.states, len(h))).astype(float)
            pair = np.vstack([g.X[mine], g.X[theirs]])                      # a table of places made for this: row z is the seat's own, row states + z the other's, with a changed hand
            pair[g.states:, h] = hands
            fake = type("Fake", (), dict(X=pair, keys=None, A=g.A, at_once=g.at_once, family=g.family))
            i, j = np.arange(g.states), np.arange(g.states) + g.states
            fake.keys = np.column_stack([i, j, p] if g.at_once and seat == 0 else [j, i, p] if g.at_once else [i, j * g.A + b % g.A, p])
            x = F.views(fake)[0][slice(None) if not g.at_once else slice(0, g.states) if seat == 0 else slice(g.states, None)]
            y = usual[slice(None) if not g.at_once else slice(0, g.states) if seat == 0 else slice(g.states, None)]
            seen &= x.tobytes() == y.tobytes()
            two = K.Game.pictures(fake)
            changed += int((two != plain).any(1).sum())
    n = g.states * 6 * (2 if g.at_once else 1)
    # real states that differ only by the other's hand
    first = np.full(g.n, -1)
    first[place[::-1]] = np.arange(len(place))[::-1]
    alike = bool((usual[first[place]] == usual).all())
    theirs = np.unique(np.column_stack([place, g.X[np.r_[b, a] if g.at_once else b // g.A][:, h]]), axis=0)
    many = np.bincount(theirs[:, 0].astype(int), minlength=g.n)
    late = np.zeros(g.n, bool)
    late[place] = True
    say(f"3 the other's hand, {family}", seen and alike and changed > 0.5 * n and (late == (g.depth > 0)).all() and len(np.unique(usual, axis=0)) == late.sum(),
        f"the picture stays the same to the last bit in all {n} changes ({changed} of them change the two-handed picture); all states of a place look alike to its seat, {many[late].min()} to {many[late].max()} hands of the other a place; {late.sum()} places, every one after a seat's first, none looks like another")
    # through the network and into the solve: a short teaching
    raw = HOME / "values" / R.name(game, None, None, "short-states")
    F.lesson(game, F.ARMS, [("P-1", ("P", 1), "games", R.RATE, 1)], raw, 1, passes=4)
    V, off = F.by_place(g, K.kept(raw)[0]["P-1"])
    still, asked = True, 0
    for q in (0, 1):
        half = np.where(np.isnan(V), np.nan, np.where(g.who == q, V, 0.0))
        for s in (0, 1):
            for k in range(g.D):
                e = np.flatnonzero(g.L[s] > k)
                if not len(e):
                    continue
                j = k + 1 if s == q else g.f[s][e, k] + 1
                slot, foe = g.S[q, e, np.minimum(j, g.D)], g.S[1 - q, e, np.minimum(g.f[s][e, k] + 1 if s == q else k + 1, g.D)]
                on = (slot < g.N) & (foe < g.N)
                got = g.end(s, k, e, ("seats", half))[on]
                at = slot[on] // g.A
                still &= bool((got == (1 - 2 * q) * V[at] / 2).all()) and not np.isnan(got).any()
                asked += on.sum()
    say(f"3 into the solve, {family}", still, f"what a seat's side adds at a turn's end is its place's one number, to the last bit ({asked} looks); before that, the network's own answers for a place's states differ by {off:.0e} at most (rounding), so the first is taken")


def teach(family, game):
    arms = R.arms(game)
    old, about = K.kept(F.OLD / "values" / R.name(game, None, None, "taught"))
    out = HOME / "values" / R.name(game, None, None, "two-hands")
    F.lesson(game, arms, [(f"{a}-{r}", (a, r), "games", R.RATE, 10 * k + r) for k, a in enumerate(arms) for r in K.SEEDS], out, 2)
    new, h = K.kept(out)
    off = max(np.abs(new[k] - old[k]).max() for k in old)
    same = C.Path(f"{out}.f64").read_bytes() == (F.OLD / "values" / (R.name(game, None, None, "taught") + ".f64")).read_bytes()
    say(f"4 taught again, {family}", same and list(new) == list(old) and h["runs"] == about["runs"], f"four runs side by side as there: {'bit for bit' if same else 'NOT the same'}, off by {off:.0e} at most; {h['seconds']:.1f} s")
    two = out.with_name(out.name + "-by-two")
    F.lesson(game, F.ARMS, [(f"P-{r}", ("P", r), "games", R.RATE, r) for r in K.SEEDS], two, 2)
    c, (new, h) = R.case(game, F.ARMS), K.kept(two)
    v = {r: c.g.state_visits(c.nets["P", r]) for r in K.SEEDS}
    rms = [float(np.sqrt(np.average((new[f"P-{r}"] - old[f"P-{r}"]) ** 2, weights=v[r]))) for r in K.SEEDS]
    wrong = [[float(np.sqrt(np.average((x[f"P-{r}"] - c.exact(("P", r))[0]) ** 2, weights=v[r]))) for x in (old, new)] for r in K.SEEDS]
    say(f"4 two side by side, {family}", max(abs(a - b) for a, b in wrong) < 0.01, f"off from the stored value by {rms[0]:.1e} and {rms[1]:.1e} by visits; error against the exact worths " + ", ".join(f"{b:.4f} (stored {a:.4f})" for a, b in wrong) + f"; {h['seconds']:.1f} s")


if __name__ == "__main__":
    F.begin("tests")
    names = ("b11_f16_run.py", "b11_f16_value.py")
    for f, game in FIRST.items():
        for test in (again, error, hand, teach):
            with C.lock(40):
                test(f, game)
    with C.lock(40):
        as_there()
    C.write(HOME / "tested.json", json.dumps(dict(go=all(OK), tests=len(OK), sha={n: C.sha(C.Path(F.__file__).with_name(n)) for n in names}), indent=1))
    print(f"{sum(OK)} of {len(OK)} hold; {C.spent() + C.JOB.seconds() - C.JOB.noted:.0f} core-seconds of {C.MOST:.0f}")
    sys.exit(not all(OK))
