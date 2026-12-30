"""Topic T51 of the theory branch: draws the games, writes the forecasts, runs the arms. Plan: topics/theory/side-1/T51.md in the docs repository. HALF is trial or test.

    python experiments/th51_run.py names HALF            results/th51-games-HALF.csv: the games, by lot
    python experiments/th51_run.py tell HALF K N         every N-th game from the K-th on: solution, best draws, forecasts. What is done is skipped
    python experiments/th51_run.py told HALF             results/th51-told-HALF.csv from these
    python experiments/th51_run.py run HALF K N          the sampled runs. Stops and goes on
    python experiments/th51_run.py found HALF            results/th51-found-HALF.csv.gz: a row for each run and look at it

ARMS, all on one and the same game, run by the lab's program without a change:
    dealt   draws as chance deals them
    best    at every draw the chances that the forecast for the plain call likes best (10% of each draw stay as dealt)
    first   the same, but only for the opening deal (natural games; in built ones there is no other draw)
    based   as best, with the forecast for a baseline that holds the solution's values. For the recommended call only
    rough   as based, but worked out from a rough strategy: the average of 5 full passes of half prediction. For the recommended call, natural games
    raw     at every draw p x (standard deviation of the payoffs below under even play). Needs no solution
Everything goes to F:/claude-hdd-scratch/theory/T51/: told-HALF-*.jsonl, draws/HALF-ID.npz (the chances), runs-HALF-*.jsonl
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import th51_games as D
import th_games as G
import th_pool as P

HOME, OUT = Path("F:/claude-hdd-scratch/theory/T51"), Path(__file__).resolve().parents[1] / "results"
G.TREES = HOME / "trees"
SEED = dict(trial=1_019_000, test=1_010_000)                     # lab seeds in names: + 1 to + 399. Generator streams: + 400 on
SAMPLING = dict(trial=1_019_700, test=1_015_000)
MANY = dict(trial=dict(signal=3, duel=3, leduc=3, dice=2, goofspiel=1), test=dict(signal=10, duel=10, leduc=8, dice=6, goofspiel=4))
DIALS, COPIES = (0.0, 0.75, 1.5, 2.25), dict(trial=1, test=3)
NODES = 3_000_000
CALLS = {"plain": ("cfr", "es", "1"), "today": ("dcfr:2:0.5:1", "es+even:opp/predict", "1000/hold:10")}
ARMS = {"plain": ("dealt", "best", "first", "raw"), "today": ("dealt", "based", "rough", "raw")}
SEEDS = dict(dealt=32, best=32, based=32, first=16, rough=16, raw=16)
BASES = dict(leduc=["leduc:cap=1", "leduc:rounds=1", "leduc:suits=3:cap=1", "leduc:ranks=4:cap=1", "leduc:cap=1:bets=1-3", "leduc:rounds=1:ranks=5", "leduc:cap=1:table=S", "leduc:rounds=1:table=S"],
             dice=[f"liars-dice:{d}:wild={w}" for d in ("sides=2:dice=1-1", "sides=3:dice=1-1", "sides=2:dice=1-2") for w in (0, 1)],
             goofspiel=[f"goofspiel:3:order=random{i}{p}" for i in ("", ":info=winners") for p in ("", ":payoff=points")])


def names(half):
    """Games by lot. In a family with fixed rules each base comes once, so every game is a draw of its own"""
    rng, number, rows, seen = np.random.default_rng(SEED[half] + 400), SEED[half], [], set(P.table().tree)
    for file in {f for v in P.LISTS.values() for f in v}:
        d = pd.read_csv(OUT / file, comment="#")
        seen |= set(d.tree) if "tree" in d else set()

    def seed():
        nonlocal number
        number += 1
        return number

    def change():
        return rng.choice([f"skew:{rng.choice([0.5, 1, 2])}:{seed()}", f"noise:{rng.choice([0.03, 0.1, 0.3])}:{seed()}", f"mistake:{rng.choice([15, 30, 100])}:{rng.choice([0.25, 0.5, 1])}:{seed()}",
                           f"drop:{rng.choice([0.25, 0.5])}:{seed()}", f"dup:1:{rng.choice([0.25, 0.5])}:{seed()}"])

    for family, many in MANY[half].items():
        left, k, tries = list(rng.permutation(BASES.get(family, []))), 0, -1
        while k < many:
            tries += 1
            now = left[tries % len(left)] if left else None      # a base that was refused comes again after the others
            base = f"{family}:seed={seed()}" if now is None else now.replace("S", str(seed()))
            name = base + "".join("+" + change() for _ in range(rng.choice([0, 0, 0, 1] if family in ("signal", "duel") else [1, 1, 2])))
            why, row = "", {}
            try:
                g = G.Game.lab(name)
                tree = P.tree_id(HOME / "trees" / Path(G.LAB).stem / next(f.name for f in (HOME / "trees" / Path(G.LAB).stem).glob("*") if f.name.endswith(f"-{D.G.zlib.crc32(name.encode()):08x}.tree")))
                row = dict(nodes=len(g.nodes), sequences=max(s.n for s in g.side), tree=tree["tree"])
                wide = g.nodes["edges"][g.nodes["kind"] == 1]
                why = ("size" if not 60 <= len(g.nodes) <= 6000 or row["sequences"] > 400 else "no choice" if not all(tree["choice"]) else "no draw" if not (wide > 1).any() else "used" if row["tree"] in seen else "")
                if not why:
                    s = G.solve(g, inner=True)
                    told = D.Slope(g, s.sigma, np.random.default_rng(number), 200, 0).at(D.W.edges(g, D.W.beyond(g, s.sigma)), NODES)[0] / g.range
                    why = "solution" if s.nash_conv > 1e-12 * g.range else "nothing to learn" if told < 1e-5 else ""
            except (RuntimeError, ValueError) as e:
                why = str(e).strip().splitlines()[0][-80:]
            print(f"{name}: {why or 'taken'}", flush=True)
            if not why:
                seen.add(row["tree"])
                rows.append(dict(id=f"{family}-{k}", family=family, name=name, **row))
                k += 1
                if left:
                    left.remove(now)
    for see in ("nobody", "one", "both"):
        for dial in DIALS:
            for c in range(COPIES[half]):
                rows.append(dict(id=f"{see}-{dial}-{c}", family=see, name=f"built:{see}:{dial}:{SEED[half] + 500 + len(rows)}"))
    pd.DataFrame(rows).to_csv(OUT / f"th51-games-{half}.csv", index=False, lineterminator="\n")


def load(name):
    if name.startswith("built:"):
        _, see, dial, seed = name.split(":")
        return D.built(see, float(dial), np.random.default_rng(int(seed)))[0]
    return G.Game.lab(name)


def forecast(r, half):
    """(forecasts and traits of one game, the chances of each arm)"""
    begun, g = time.time(), load(r.name)
    s = G.solve(g, inner=True)
    rng = lambda k: np.random.default_rng([SEED[half] + 450, r.Index, k])
    plain, based = D.Slope(g, s.sigma, rng(0), 600, 25), D.Slope(g, s.sigma, rng(1), 600, 25, base=True)
    p, natural = plain.chance, not r.name.startswith("built:")
    first = D.best(plain, NODES, "first", 3)[0]
    q = dict(dealt=p, best=D.best(plain, NODES, start=first)[0], based=D.best(based, NODES, start=first)[0], raw=np.where(g.mover == 1, D.raw(g), p))
    if natural:
        q["first"] = first
        half_way = G.run(g, G.Rule(alpha=2.3, floor=True, theta=0.5, gamma=5), 5).average()
        q["rough"] = np.where(g.mover == 1, D.best(D.Slope(g, half_way, rng(4), 600, 0, base=True), NODES)[0], p)
        out_rough = g.nash_conv(g.plans(half_way)) / g.range
    out = dict(id=r.id, nodes=len(g.nodes), range=g.range, open=int(plain.open[0] > 0) + int(plain.open[1] > 0), bound=D.bound(plain, p, NODES)[0],
               bound_based=D.bound(based, p, NODES)[0], mixes=int(sum((side.sums((v > 0) & (np.arange(side.n) > 0)) > 1).sum() for side, v in zip(g.side, s.x))))
    if natural:
        out["rough error"] = out_rough                           # the next two are worked out only, never run: the opponent's moves drawn otherwise, too, and draws of its own for each player
        plain.lps = 0
        moves = D.best(plain, NODES, "moves", 4, start=q["best"])[0]
        own = [D.best(plain, NODES, rounds=4, who=w, start=q["best"])[0] for w in ((True, False), (False, True))]
        same = plain.at(q["best"], NODES)[0]                     # error over the best common draws'
        out["moves"], out["own"] = plain.at(moves, NODES)[0] / same, sum(plain.at(v, NODES, w)[0] for v, w in zip(own, ((True, False), (False, True)))) / same
    final = {"plain": D.Slope(g, s.sigma, rng(2), 1500, 100), "today": D.Slope(g, s.sigma, rng(3), 1500, 100, base=True)}      # fresh luck, so that the best arm isn't flattered
    for call, slope in final.items():
        for arm in ARMS[call]:
            if arm in q:
                out[f"{call} {arm}"] = slope.at(q[arm], NODES)[0] / g.range
    luck = g.mover == 1
    out["weight"], out["seconds"] = float((g.prob[luck] / q["best"][luck]).max()), time.time() - begun
    return out, {k: v[luck] for k, v in q.items()}


def main(what, half, k=0, n=1):
    games = pd.read_csv(OUT / f"th51-games-{half}.csv") if what != "names" else None
    mine = lambda kind: P.Lines(HOME / f"{kind}-{half}-{k}of{n}.jsonl")
    all_of = lambda kind: {a: b for f in sorted(HOME.glob(f"{kind}-{half}-*.jsonl")) for a, b in P.Lines(f).items()}
    HOME.joinpath("draws").mkdir(parents=True, exist_ok=True)
    if what == "names":
        names(half)
    elif what == "tell":
        done, file = all_of("told"), mine("told")
        for r in list(games.itertuples())[int(k)::int(n)]:
            if r.id not in done:
                out, q = forecast(r, half)
                np.savez(HOME / "draws" / f"{half}-{r.id}.npz", **q)
                file.add(r.id, out)
                print(r.id, f"{out['seconds']:.1f} s", flush=True)
    elif what == "told":
        done = all_of("told")
        pd.DataFrame([done[i] for i in games.id]).to_csv(OUT / f"th51-told-{half}.csv", index=False, lineterminator="\n", float_format="%.6g")
    elif what == "run":
        pd.read_csv(OUT / f"th51-told-{half}.csv")               # no forecast, no run
        done, file, path = all_of("runs"), mine("runs"), HOME / f"now-{half}-{k}.tree"
        for r in list(games.itertuples())[int(k)::int(n)]:
            if r.id in done:
                continue
            g, rows, luck = load(r.name), [], None
            luck, draws = g.mover == 1, np.load(HOME / "draws" / f"{half}-{r.id}.npz")
            for call, (rule, est, batch) in CALLS.items():
                for arm in ARMS[call]:
                    if arm in draws:
                        q = np.zeros(len(g.child))
                        q[luck] = draws[arm]
                        D.dealt(g, q).save(path)
                        first = SAMPLING[half] + 1
                        text = G.lab("run", "--games", f"file:{path}", "--algos", rule, "--est", est, "--batch", batch, "--touches", NODES, "--first", NODES // 10, "--points", 1, "--seeds",
                                     f"{first}-{first + SEEDS[arm] - 1}", "--jobs", 1)
                        rows += [[call, arm, int(x.seed), int(x.touches), x.nash_conv, x.seconds] for x in pd.read_csv(io.StringIO(text), comment="#").itertuples()]
            file.add(r.id, rows)
            print(r.id, f"{sum(x[5] for x in rows if x[3] > NODES / 2):.1f} s of sampling", flush=True)
        path.unlink(missing_ok=True)
    elif what == "found":
        done = all_of("runs")
        pd.DataFrame([[i, *x] for i in games.id for x in done[i]], columns=["id", "call", "arm", "seed", "nodes", "error", "seconds"]).to_csv(OUT / f"th51-found-{half}.csv.gz", index=False, lineterminator="\n",
                                                                                                                                            compression=dict(method="gzip", mtime=0))


if __name__ == "__main__":
    main(*sys.argv[1:])
