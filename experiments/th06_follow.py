"""Topic 6, follow-up run: does a look after 100 passes hold in games in which one move can cost 10 to 100 times the pot by the rules of the game?
Lines and forecasts: topics/theory/batch-01/T6.md, "Follow-up".

    python experiments/th06_follow.py try       the trial seeds 936,050 to 936,099 (don't count) -> printed
    python experiments/th06_follow.py run       the run itself, seeds from 936,100 on -> printed, results/th06-follow.csv
    python experiments/th06_follow.py read      the lines from that table WITHOUT twins and trial games -> printed

`read` WAS WRITTEN AFTER THE RUN (29 December 2026). The plan leaves out a tree that was there before, and trial games don't count. `draw` only finds trees that are the same
byte for byte. Pokers whose cards are merely named differently came through: one game was counted twice, and four of the 60 equal trial games. The answers are those of `read`.

Through th_slot.py. The pot is 2, one chip from each player.

POKER     signal:seed=S, the lab's generator of small pokers, as it is but for the bets: in each round 20, 60 or 200 chips (10, 30 or 100 times the pot). In half of
          the games with two rounds one of them (by lot) keeps a bet of the pot, 2 chips.
BIDDING   Each player sees a number of its own, 1 to R (R = 3 to 5, uneven chances). In turn they claim "our two numbers add up to at least g", each claim higher and
          for more chips than the one before: 3 to 5 claims, the first for 2 chips, the last for 20, 60 or 200, equal factors in between. The answer to a claim is to
          give in (lose what the claim before was for, or 1), to doubt (the claim's chips go to who is right) or to claim more. If both pass at the start, the
          higher number wins 1.

DRAWN     seeds in order, in each family until 30 games WITHOUT a rotation are there (poker: at most 80 seeds from 936,100 on, bidding: at most 220 from 936,180 on). Left
          out: over 5,000 or under 100 nodes, a player without a choice, a tree that was there before, a solution that isn't exact (NashConv above 1e-12 of the range) or
          that came with a warning. Of the games with a rotation the first ten of each family are run, too.
LOOK      after 100 passes: is the last strategy's error at most 1e-10 of the payoff range? Yes says "no rotation".
FORECAST  where the look says no: take all moves in play after pass 100, at places that the player's own play gets to, that lose against the other's strategy now. n = their
          regret sums, added up, over what they lose in this pass, added up, each weighted with its share of play. Forecast: done from pass 100 + n on.
          (Chosen on 40 late runs of the pool, the recount's test B and the trial seeds, from four versions: within a factor of 3 in 34 of them.)
"""
import sys
sys.dont_write_bytecode = True
import io
import time
import warnings
import numpy as np
import pandas as pd
import th_games as G
import th_pool as P
from th_games import Chance, Decision, End
from th06_lead import OUT
from th06_sort import RESULTS, SOLVED, band, verdict

CHIPS, PASSES = (20, 60, 200), 10_000
RULES = {"CFR+": "plus", "DCFR": "dcfr"}


def rounds(seed):
    """How many betting rounds the generator gives this seed, seen from a small version: with one round a second bet size changes nothing"""
    a, b = (G.Game.lab(f"signal:seed={seed}:ranks=2:suits=2:cap=1:bets=1-{k}").range for k in (1, 9))
    return 1 if a == b else 2


def poker(seed):
    rng = np.random.default_rng(seed)
    bets = [int(b) for b in rng.choice(CHIPS, 2)]
    small, which = rng.integers(2), rng.integers(2)
    if small and rounds(seed) == 2:
        bets[which] = 2
    return G.Game.lab(f"signal:seed={seed}:bets={bets[0]}-{bets[1]}")


def bidding(seed):
    rng = np.random.default_rng(seed)
    R, K = int(rng.integers(3, 6)), int(rng.integers(3, 6))
    stake = np.geomspace(2, rng.choice(CHIPS), K).round(2).tolist()
    goal = np.sort(rng.choice(np.arange(2, 2 * R + 1), K, replace=False)).tolist()
    chance = [w / w.sum() for w in rng.uniform(0.5, 1.5, (2, R))]

    def turn(p, a, b, last, said):
        sign, moves = 1 - 2 * p, {}
        if last < 0:
            moves["pass"] = End(float(np.sign(a - b))) if said else turn(1 - p, a, b, last, "p")
        else:
            moves["give in"] = End(-sign * (stake[last - 1] if last else 1.0))
            moves["doubt"] = End(sign * stake[last] * (-1 if a + b >= goal[last] else 1))
        for k in range(last + 1, K):
            moves[f"claim {k}"] = turn(1 - p, a, b, k, said + str(k))
        return Decision(p, ((a, b)[p], said), moves)

    deals = [(chance[0][a - 1] * chance[1][b - 1], turn(0, a, b, -1, "")) for a in range(1, R + 1) for b in range(1, R + 1)]
    return G.Game.from_tree(Chance(deals), f"bidding:seed={seed}")


def draw(family, first, wanted, limit):
    """Games in the order of their seeds until `wanted` of them have no rotation: (seed, game, solution, traits), and why others were left out"""
    out, why, seen = [], {}, set()
    for seed in range(first, first + limit):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            game = family(seed)
            key = game.nodes.tobytes() + game.child.tobytes() + game.prob.tobytes()
            reason = ("size" if not 100 <= len(game.nodes) <= 5000 else "no choice" if any((side.count > 1).sum() == 0 for side in game.side)
                      else "twin" if key in seen else "")
            seen.add(key)
            if not reason:
                s = G.solve(game, inner=True)
                t = G.traits(game, s)
                reason = "solution" if s.nash_conv > 1e-12 * game.range or said else ""
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        out.append((seed, game, s, t))
        if sum(o[3]["couplings"] == 0 for o in out) == wanted:
            break
    return out, why


def outlook(game, rule):
    """n: see FORECAST"""
    run = G.run(game, G.RULES[rule], 100)
    y = run.current()
    x, credit, loss = game.plans(y), 0.0, 0.0
    for p, side in enumerate(game.side):
        r = side.regrets(game.gradient(p, x[1 - p]), y[p])
        lose = (run.R[p] > 0) & (x[p] > 0) & (r < -1e-13 * game.range)
        lose[0] = False
        credit, loss = credit + float(x[p][lose] @ run.R[p][lose]), loss - float(x[p][lose] @ r[lose])
    return credit / loss if loss else 0.0


def play(family, seed, game, s, t):
    at_play = game.end_chance * s.x[0][game.end_seq[0]] * s.x[1][game.end_seq[1]] > 0
    row = dict(family=family, seed=seed, name=game.name, nodes=len(game.nodes), rotations=t["couplings"], range=game.range,
               about=float(np.abs(game.end_value[at_play]).max()), value=s.value, mixes=sum(t["support"]) - sum(t["reached"]), least_loss=t["least_loss"])
    path = OUT / "follow.tree"
    game.save(path)
    for name, rule in RULES.items():
        text = G.lab("run", "--games", f"file:{path.as_posix()}", "--algos", rule, "--est", "full", "--steps", PASSES, "--points", P.POINTS, "--jobs", 1)
        d = pd.read_csv(io.StringIO(text), comment="#")
        ok, steps = d.nash_conv_last.values <= SOLVED * game.range, d.steps.values
        bad = np.flatnonzero(~ok)
        row[f"{name} look"] = bool(ok[steps == 100][0])
        row[f"{name} from"] = float(steps[0]) if not bad.size else np.inf if bad[-1] == len(ok) - 1 else float(steps[bad[-1] + 1])
        if not row[f"{name} look"]:
            row[f"{name} forecast"] = 100 + outlook(game, rule)
    return row


def tell(d):
    say = lambda k, n: f"{k} of {n} = {100 * k / max(n, 1):.0f}% (98% band {100 * band(k, n)[0]:.0f} to {100 * band(k, n)[1]:.0f})"
    none, some = d[d.rotations == 0], d[d.rotations > 0]
    for number, name, line in (("F1", "DCFR", 0.9), ("F2", "CFR+", 0.8)):
        k = int(none[f"{name} look"].sum())
        print(f"{number}  no rotation, the look with {name} is right in {say(k, len(none))}; line: at least {100 * line:.0f}% -> {verdict([(k, len(none), line, True)])}")
        for f, g in none.groupby("family"):
            print(f"      {f}: {int(g[f'{name} look'].sum())} of {len(g)}; done from pass (middle, largest) {g[f'{name} from'].median():.0f}, {g[f'{name} from'].max():.0f}; "
                  f"by 10,000 {int((g[f'{name} from'] <= PASSES).sum())}")
    late = pd.concat([none.loc[~none[f"{q} look"]].reindex(columns=[f"{q} forecast", f"{q} from"]).set_axis(["forecast", "from"], axis=1).assign(rule=q) for q in RULES])
    ratio = late.forecast / late["from"]                         # 0 where a run isn't done by pass 10,000: counts as missed
    hit = (ratio >= 1 / 3) & (ratio <= 3)
    k = int(hit.sum())
    print(f"F3  {len(late)} runs weren't done at pass 100. The pass from which they were is forecast within a factor of 3 in {say(k, len(late)) if len(late) else 'none'}; "
          f"line: at least 70%, from 8 runs on -> {verdict([(k, len(late), 0.7, True)]) if len(late) >= 8 else 'UNDECIDED'}")
    if len(late):
        print(f"      forecast over truth: middle {ratio.median():.2f}, from {ratio.min():.2f} to {ratio.max():.2f}; twice the forecast was enough in {int((2 * ratio >= 1).sum())}. "
              "By rule: " + ", ".join(f"{q} {int(g.sum())} of {len(g)}" for q, g in hit.groupby(late.rule)))
    print(f"Beside: {len(some)} games with a rotation. Done by pass 10,000: " + ", ".join(f"{q} {int((some[f'{q} from'] <= PASSES).sum())}" for q in RULES)
          + ". The look says 'none': " + ", ".join(f"{q} {int(some[f'{q} look'].sum())}" for q in RULES))
    print("Half the payoff range over the largest payoff that perfect play gets to, no rotation, middle: "
          + ", ".join(f"{f} {(g.range / 2 / g.about).median():.0f}" for f, g in none.groupby("family")))


def same(a, b):
    """Two games that differ in the cards' names at most: the same ends (payoff, chance) in order of size and the same errors in 12 passes of CFR+, up to rounding"""
    return a[0].shape == b[0].shape and np.allclose(a[0], b[0], atol=1e-7) and np.allclose(a[1], b[1], atol=1e-7)


def marks(game):
    run, errors = G.State(game, G.RULES["plus"]), []
    for _ in range(12):
        run.step()
        errors += [e / game.range for e in run.errors()]
    return np.array(sorted(zip(np.round(game.end_value, 6).tolist(), np.round(game.end_chance, 9).tolist()))), np.array(errors)


def read():
    d = pd.read_csv(RESULTS / "th06-follow.csv")
    # the trials: `try`'s seeds, and before that program was there 936,050 to 936,061 with the first two bet sizes drawn and both kept
    names = [poker(s).name for s in range(936_050, 936_062)]
    for s in range(936_050, 936_062):
        rng = np.random.default_rng(s)
        names.append(f"signal:seed={s}:bets={int(rng.choice(CHIPS))}-{int(rng.choice(CHIPS))}")
    trial = [marks(g) for g in map(G.Game.lab, dict.fromkeys(names)) if len(g.nodes) <= 5000] + [marks(bidding(s)) for s in range(936_075, 936_100)]
    seen, out = [], []
    for k, r in d.iterrows():
        m = marks(G.Game.lab(r["name"]) if r.family == "poker" else bidding(int(r.seed)))
        why = "a trial game" if any(same(m, t) for t in trial) else "there before" if any(same(m, t) for t in seen) else ""
        seen.append(m)
        if why:
            out.append(k)
            print(f"left out: {r['name']}, {why}")
    tell(d.drop(index=out))


def main(draws, wanted, extra, keep):
    rows = []
    for name, family, first, limit in draws:
        begun = time.process_time()
        games, why = draw(family, first, wanted, limit)
        none, some = ([g for g in games if (g[3]["couplings"] > 0) == turns] for turns in (False, True))
        print(f"{name}: {len(games) + sum(why.values())} seeds drawn from {first} on, {len(none)} games without a rotation, {len(some)} with, left out {why}; "
              f"{time.process_time() - begun:.1f} s")
        rows += [play(name, *g) for g in none + some[:extra]]
        sys.stdout.flush()
    d = pd.DataFrame(rows)
    print(d.drop(columns=["value"]).to_string(float_format=lambda v: f"{v:.3g}"))
    tell(d)
    if keep:
        d.to_csv(RESULTS / "th06-follow.csv", index=False, float_format="%.6g", lineterminator="\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["try"]:
        main([("poker", poker, 936_050, 25), ("bidding", bidding, 936_075, 25)], 6, 2, False)
    elif sys.argv[1:] == ["run"]:
        main([("poker", poker, 936_100, 80), ("bidding", bidding, 936_180, 220)], 30, 10, True)
    elif sys.argv[1:] == ["read"]:
        read()
    else:
        sys.exit(__doc__)
