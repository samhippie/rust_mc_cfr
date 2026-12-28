"""Topic 102, part 2: the runs            (C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe; words, formula and the join of the halves: t102_dial_core.py)

    python t102_dial_run.py run          needs HOME/GO-t102. First p = 0 on all 32 runs, held against topic 81's stored numbers (it stops if they aren't repeated), then the players
    python t102_dial_run.py check        files whole and in order; topic 81's S and J in their places; solves that didn't settle. No gains, no best answers of new players
    python t102_dial_run.py status       what is there, what is missing, core-seconds. Computes nothing
A game takes a few seconds and is written in one step, so all can be stopped at any time (HOME/STOP, too) and started again.

RUNS. Topic 72's 8 four-sided dice games and 8 Goofspiels, the arm with the bot's pull (0.045 in training; "P", as topic 81 calls it), averaged weights. The player's network N: seed 1 or 2 at pass 1,000. Pictures and foes: the OTHER seed at pass 1,000 (F1000)
and at pass 200 (F200; averaging begins there, so this is the network itself). A solve knows the picture, not the foe. So the same file serves both foes: against F1000 its own picture is the true one and F200 the wrong one, against F200 the other way round.
Every solve: topic 81's pull of 0.01 and stopping rule, exact worths.

FILES. HOME/plays/GAME-P-SEED.f64 (policies x places x moves, float64, moves that aren't legal 0) with .json, written last:
  game (path of the game's file), arm, seed, shape (places, moves)
  index     N  F1000  F200  S0  S50-F1000  S75-F1000  S50-F200  S75-F200  J-N  J-F1000  J-F200         S: the solve, with p in percent and the picture; J: the jump
  settled   {solve: [worst gap of its turns' games, most passes, every one settled, how many didn't settle, how many there are]}; settled: a gap under 1e-6 within 6,000 passes
  solves    {solve: [[seat, number of the decision, places, gap, passes], ...]}, each turn's game
HOME/zero/GAME: p = 0 alone, both seeds, and how far it lies from the stored numbers.
"""

import sys
import time

sys.dont_write_bytecode = True
import t102_dial_core as D
from t102_dial_core import C, K
import t72_core as T72

import numpy as np

ARM, PS, AGES, SEEDS = "P", (50, 75), (1000, 200), (1, 2)
KINDS = {"dice": "D4", "goofspiel": "G"}
INDEX = ["N", "F1000", "F200", "S0", "S50-F1000", "S75-F1000", "S50-F200", "S75-F200", "J-N", "J-F1000", "J-F200"]
PRICE = {"dice": 3.0, "goofspiel": 1.0}                                     # core-seconds a run, all its solves
STORED = "C:/Users/Sam/repos/claude-scratch/research_topics_11/candidates/d-scripts/d-turn.csv"
GO = D.HOME / "GO-t102"


def games(kind=None):
    out = [g for k in KINDS.values() for _, _, g in T72.chosen(k) if kind in (None, k)]
    assert len(out) == (8 if kind else 16) and not set(out) & C.HELD
    return out


def networks(game, g):
    """{(seed, pass): averaged play} of topic 72's part"""
    d = K.stored(C.DATA / "t72/parts" / f"{C.file_of(game)}-net", g)
    return {(r, a): d["avg", r, a] for r in SEEDS for a in AGES}


def players(g, N, foe, zero=None):
    """{name: play}, {solve: its turns' games}. `foe`: {pass: the other seed's network}; `zero`: S0, if it is there already"""
    x, solves = {"N": N, "J-N": g.jump_at(N, N)}, {}
    x["S0"], solves["S0"] = zero or g.dial(N, N, 0)
    for a in AGES:
        x[f"F{a}"], x[f"J-F{a}"] = foe[a], g.jump_at(N, foe[a])
        for p in PS:
            x[f"S{p}-F{a}"], solves[f"S{p}-F{a}"] = g.dial(N, foe[a], p / 100)
    return {k: x[k] for k in INDEX}, {k: solves[k] for k in INDEX if k in solves}


def settled(notes):
    bad = sum(not n[3] < K.STOP for n in notes)
    return [max(n[3] for n in notes), max(n[4] for n in notes), bad == 0, bad, len(notes)]


def save(stem, x, solves, **head):
    K.keep(stem, x, **head, settled={k: settled(v) for k, v in solves.items()}, solves=solves)


# ---------------------------------------------------------------- p = 0 against what is stored


def stored_numbers():
    """{(game, seed): (S's best answer over N's, S's win from N, S's gain on the other seed at pass 1,000)} of topic 81's draft, pull 0.01, deduction, opt-out"""
    return {(r["game"], int(r["seed"])): (float(r["perfect"]) / float(r["base"]), float(r["wins"]), float(r["other"])) for r in C.rows_of(STORED) if r["way"] == "solve 0.01 luck opt-out" and r["kind"] in KINDS}


def off(g, N, S, other, stored):
    """How far p = 0 lies from the stored numbers: the ratio in logs, the two wins in points a game"""
    return [float(abs(x)) for x in (np.log(g.perfect(S) / g.perfect(N) / stored[0]), g.win(S, N) - stored[1], g.win(S, other) - g.win(N, other) - stored[2])]


LIMITS = (0.03, 1e-3, 1e-3)                                                  # the lines of t81_tests.py numbers: the draft's solver is another one, and a gap of 1e-6 allows both a little


def zero(home, game):
    """p = 0 of both seeds -> True if it repeats what is stored"""
    out = home / "zero" / C.file_of(game)
    if not there(out):
        g = D.Game(K.file(game))
        nets, x, solves, far = networks(game, g), {}, {}, {}
        for r in SEEDS:
            x[f"S0-{r}"], solves[f"S0-{r}"] = g.dial(nets[r, 1000], nets[r, 1000], 0)
            far[str(r)] = off(g, nets[r, 1000], x[f"S0-{r}"], nets[3 - r, 1000], stored_numbers()[g.name, r])
            print(f"  p = 0, {C.file_of(game)[:30]} seed {r}: off the stored numbers by {far[str(r)][0]:.1e} (ratio, in logs), {far[str(r)][1]:.0e} and {far[str(r)][2]:.0e} (wins, points a game)", flush=True)
        save(out, x, solves, game=K.file(game).as_posix(), off=far)
    return all(a < b for v in K.kept(out)[1]["off"].values() for a, b in zip(v, LIMITS))


# ---------------------------------------------------------------- the stages


def stem(home, game, seed):
    return home / "plays" / f"{C.file_of(game)}-{ARM}-{seed}"


def there(path):
    return C.Path(f"{path}.json").exists()


def piece(home, game):
    """The players of both seeds of a game"""
    g, z = D.Game(K.file(game)), home / "zero" / C.file_of(game)
    nets, zeros = networks(game, g), K.kept(z) if there(z) else None
    for r in SEEDS:
        if not there(stem(home, game, r)):
            x, solves = players(g, nets[r, 1000], {a: nets[3 - r, a] for a in AGES}, zeros and (zeros[0][f"S0-{r}"], zeros[1]["solves"][f"S0-{r}"]))
            save(stem(home, game, r), x, solves, game=K.file(game).as_posix(), arm=ARM, seed=r, family=g.family, name=game, pull=K.PULL, bar=K.BAR)


def run():
    if not GO.exists():
        sys.exit(f"the coordinator hasn't said go: {GO} isn't there")
    turn, bad = C.Turn(), []
    for game in games():
        turn.piece(PRICE[K.family_of(game)])
        bad += [] if zero(D.HOME, game) else [game]
    turn.end()
    if bad:
        sys.exit("STOP: p = 0 doesn't repeat topic 81's numbers on " + ", ".join(bad))
    print("p = 0 repeats topic 81's numbers on all 16 games", flush=True)
    C.turns([x for x in games() if not all(there(stem(D.HOME, x, r)) for r in SEEDS)], lambda x: piece(D.HOME, x), lambda x: 2 * PRICE[K.family_of(x)])
    status()


def status():
    print(f"GO-t102 {'is there' if GO.exists() else 'is not there'}")
    for family, kind in KINDS.items():
        done = sum(there(stem(D.HOME, g, r)) for g in games(kind) for r in SEEDS)
        print(f"  {family}: p = 0 of {sum(there(D.HOME / 'zero' / C.file_of(g)) for g in games(kind))} of 8 games, players of {done} of 16 runs; about {(16 - done) * PRICE[family]:.0f} core-seconds to come")
    print(f"  {C.spent():.0f} core-seconds of {C.MOST:.0f} spent, tests and all")


def check(home=None, which=None):
    """-> True if every file is as it should be. Solves that didn't settle are printed; they are no fault"""
    home, fine, solves = home or D.HOME, True, {}
    for game in which or games():
        g = D.Game(K.file(game))
        nets = networks(game, g)
        for r in SEEDS:
            at = stem(home, game, r)
            if not there(at):
                print(f"  missing: {at.name}")
                fine = False
                continue
            x, j = K.kept(at)
            faults = [] if (list(x), j["shape"], j["game"], j["arm"], j["seed"]) == (INDEX, [g.n, g.A], K.file(game).as_posix(), ARM, r) else ["the header"]
            faults += [f"{k} is no play" for k, v in x.items() if not (np.isfinite(v).all() and (v >= 0).all() and (v[~g.ok] == 0).all() and np.abs(v.sum(1) - 1).max() < 1e-6)]
            N = x["N"]
            if not ((N == nets[r, 1000]).all() and all((x[f"F{a}"] == nets[3 - r, a]).all() for a in AGES)):
                faults.append("not topic 72's networks")
            if not (x["J-N"] == g.jump(N, g.worths(N))).all():
                faults.append("J-N isn't topic 81's J")
            if (far := np.abs(x["S0"] - g.solved(N)[0]).max()) > 1e-12:
                faults.append(f"S0 is off topic 81's S by {far:.0e}")
            if j["settled"] != {k: settled(v) for k, v in j["solves"].items()} or list(j["settled"]) != [k for k in INDEX if k[0] == "S"]:
                faults.append("the notes on settling")
            print(f"  {at.name}: {'; '.join(faults) or 'fine'}", flush=True)
            fine &= not faults
            for k, v in j["settled"].items():
                solves.setdefault((g.family, k), []).append(v)
    for (family, k), v in solves.items():
        print(f"  {family}, {k}: {sum(z[3] for z in v)} of {sum(z[4] for z in v)} turns' games didn't settle, in {sum(not z[2] for z in v)} of {len(v)} runs; worst gap {max(z[0] for z in v):.0e}")
    return fine


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("run", "check", "status"):
        sys.exit(__doc__)
    if what == "status":
        sys.exit(status())
    D.begin(what)
    if what == "run":
        run()
    else:
        with C.lock(40):
            good = check()
        print("every file is fine" if good else "FAULTS, see above")
        sys.exit(not good)
    print(f"{time.strftime('%H:%M:%S')} {C.spent() + C.JOB.seconds() - C.JOB.noted:.0f} core-seconds of {C.MOST:.0f}")
