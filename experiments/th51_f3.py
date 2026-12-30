"""Follow-up F3 of topic T51: does drawing by chance x spread of payoffs (`raw`) help when one player knows the stake? Plan and result: topics/theory/side-1/F3.md in the docs repository.
Specification: topics/theory/side-1/review-batch.md, section 5. Tests: th51_f3_tests.py. HALF is trial or test.

    python experiments/th51_f3.py names HALF         results/th51-f3-games-HALF.csv: base games, chances, stakes, rotations. No rule runs here
    python experiments/th51_f3.py run HALF K N       every N-th game from the K-th on, both arms. What is done is skipped, so it may be stopped
    python experiments/th51_f3.py found HALF         results/th51-f3-found-HALF.csv: a row for each run and look
    python experiments/th51_f3.py read HALF          the lines, then tables
    python experiments/th51_f3.py after              seen afterwards, written after the test was read: who carries the line, were the stakes typical, games without a rotation
    python experiments/th51_f3.py chance             how often the line says what, by the trial's games

Player 1 of the texts is player 0 of the code. Raw output: F:/claude-hdd-scratch/theory/T51/f3-runs-HALF-*.jsonl
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import th51_games as D
import th51_read as E
import th51_run as R
import th_games as G
import th_pool as P
from th50_games import rank

HOME, OUT = R.HOME, R.OUT                                        # importing th51_run has set G.TREES to T51's own folder
SEED, STEP, LAST = dict(trial=1_019_500, test=1_016_000), dict(trial=12, test=24), dict(trial=1_019_579, test=1_016_899)
SAMPLING = dict(trial=1_019_580, test=1_016_900)
EACH, SEEDS, CARDS, WIDTH = dict(trial=4, test=8), 16, 8, 1.5
SHAPES = [(3, 1, 2), (3, 2, 1), (3, 2, 2), (4, 1, 1), (4, 1, 2), (4, 2, 1), (5, 1, 1), (5, 2, 1)]                     # ranks, raises, suits: all one-round Leduc of 60 to 600 nodes
ARMS = ("dealt", "raw")


def stakes(seed):
    """(chances, stakes) of the eight cards, drawn as in th51_games.built: log-normal, 0.7 and 1.5 wide, the mean stake is 1"""
    rng = np.random.default_rng([seed, 3])
    p = np.exp(0.7 * rng.normal(size=CARDS))
    p /= p.sum()
    s = np.exp(WIDTH * rng.normal(size=CARDS))
    return p, s / (p @ s)


def staked(base, p, s, name="staked"):
    """Chance deals card c with p[c], player 0 sees it, player 1 doesn't, then the base game is played for s[c] times its payoffs"""
    n, m = len(base.nodes), len(base.owner)
    kind, info = base.nodes["kind"], base.nodes["info"].astype(int)
    number, nodes, owner = {}, [np.array([(1, len(p), G.NONE, 0.0)], G.NODE)], []
    for c, worth in enumerate(s):
        part = base.nodes.copy()
        part["value"] *= worth
        for h in np.flatnonzero(kind >= 2):
            key = (c if kind[h] == 2 else -1, info[h])           # player 0 has a set of its own for each card, player 1 one for all
            if key not in number:
                number[key] = len(number)
                owner.append(kind[h] - 2)
            part["info"][h] = number[key]
        nodes.append(part)
    first = 1 + n * np.arange(len(p))
    return G.Game(np.concatenate(nodes), np.concatenate([first, *(f + base.child for f in first)]), np.concatenate([p, *[base.prob] * len(p)]), np.array(owner, "u1"), None, name)


def base_name(family, k, seed):
    if family != "leduc":
        return f"{family}:seed={seed}"
    ranks, cap, suits = SHAPES[k % len(SHAPES)]
    shape = f"leduc:rounds=1:ranks={ranks}:cap={cap}:suits={suits}"
    return f"{shape}:table={seed}" if np.random.default_rng([seed, 4]).random() < 0.5 else f"{shape}+skew:1:{seed}"


def names(half):
    """Game j starts with seed SEED + j. If its base is refused, STEP is added until one is taken. Refused by T51's rules, but at most 600 nodes"""
    rows, seen = [], set(P.table().tree)
    for file in {f for v in P.LISTS.values() for f in v} | {f.name for f in OUT.glob("th51-games-*.csv")}:
        d = pd.read_csv(OUT / file, comment="#")
        seen |= set(d.tree.dropna()) if "tree" in d else set()
    for j in range(3 * EACH[half]):
        family, seed, refused = ("signal", "duel", "leduc")[j // EACH[half]], SEED[half] + j, []
        while True:
            if seed > LAST[half]:
                sys.exit(f"{family}: no seed left")
            name = base_name(family, j, seed)
            g = G.Game.lab(name)
            path = HOME / "f3.tree"
            tree = P.tree_id(g.save(path))
            wide = g.nodes["edges"][g.nodes["kind"] == 1]
            why = "size" if not 60 <= len(g.nodes) <= 600 else "no choice" if not all(tree["choice"]) else "no draw" if not (wide > 1).any() else "used" if tree["tree"] in seen else ""
            if not why:
                s = G.solve(g, inner=True)
                told = D.Slope(g, s.sigma, np.random.default_rng(seed), 200, 0).at(D.W.edges(g, D.W.beyond(g, s.sigma)), R.NODES)[0] / g.range
                why = "solution" if s.nash_conv > 1e-12 * g.range else "nothing to learn" if told < 1e-5 else ""
            if not why:
                break
            refused.append(f"{seed}:{why}")
            seed += STEP[half]
        seen.add(tree["tree"])
        p, worth = stakes(seed)
        full = staked(g, p, worth)
        copied = G.solve(full)
        rows.append(dict(id=f"{family}-{j % EACH[half]}", family=family, name=name, seed=seed, nodes=len(g.nodes), tree=tree["tree"], rotations=rank(g, s.used), staked_rotations=rank(full, spread(g, full, s.used)),
                         staked_nodes=len(full.nodes), value_gap=abs(copied.value - s.value) / full.range, uneven=float(np.sqrt(p @ worth ** 2)), top=float((p * worth).max()), refused=" ".join(refused),
                         chances=" ".join(f"{v:.4f}" for v in p), stakes=" ".join(f"{v:.4f}" for v in worth)))
        print(rows[-1]["id"], name, len(g.nodes), "nodes, rotations", rows[-1]["rotations"], rows[-1]["staked_rotations"], "refused:", rows[-1]["refused"] or "none", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"th51-f3-games-{half}.csv", index=False, lineterminator="\n", float_format="%.6g")


def spread(base, full, pair):
    """A pair by sequence of the base game, repeated for every card. For strategies and for yes or no"""
    out = [np.empty(side.n, np.asarray(v).dtype) for side, v in zip(full.side, pair)]
    n, e = len(base.nodes), len(base.child)
    for p in (0, 1):
        out[p][0] = pair[p][0]
        mine = np.flatnonzero(base.mover == 2 + p)
        for c in range((len(full.nodes) - 1) // n):
            out[p][full.step[len(full.child) - e * ((len(full.nodes) - 1) // n - c) + mine]] = pair[p][base.step[mine]]
    return out


def arms(half, r):
    """{arm: game}: dealt and raw, the rule of T51 at every draw, the later ones too, a tenth of each left as dealt"""
    g = staked(G.Game.lab(r.name), *stakes(int(r.seed)))
    return dict(dealt=g, raw=D.dealt(g, np.where(g.mover == 1, D.raw(g), g.prob)))


def run(half, k, n):
    file = P.Lines(HOME / f"f3-runs-{half}-{k}of{n}.jsonl")
    done = {a for f in HOME.glob(f"f3-runs-{half}-*.jsonl") for a in P.Lines(f)}
    rule, est, batch = R.CALLS["today"]
    path = HOME / f"f3-now-{half}-{k}.tree"
    for r in list(pd.read_csv(OUT / f"th51-f3-games-{half}.csv").itertuples())[int(k)::int(n)]:
        if r.id in done:
            continue
        rows, begun = [], time.time()
        for arm, g in arms(half, r).items():
            g.save(path)
            text = G.lab("run", "--games", f"file:{path}", "--algos", rule, "--est", est, "--batch", batch, "--touches", R.NODES, "--first", R.NODES // 10, "--points", 1, "--seeds",
                         f"{SAMPLING[half]}-{SAMPLING[half] + SEEDS - 1}", "--jobs", 1)
            rows += [[arm, int(x.seed), int(x.touches), x.nash_conv, x.seconds] for x in pd.read_csv(io.StringIO(text), comment="#").itertuples()]
        file.add(r.id, rows)
        print(r.id, f"{time.time() - begun:.1f} s", flush=True)
    path.unlink(missing_ok=True)


def found(half):
    done = {a: b for f in HOME.glob(f"f3-runs-{half}-*.jsonl") for a, b in P.Lines(f).items()}
    ids = pd.read_csv(OUT / f"th51-f3-games-{half}.csv").id
    pd.DataFrame([[i, *x] for i in ids for x in done[i]], columns=["id", "arm", "seed", "nodes", "error", "seconds"]).to_csv(OUT / f"th51-f3-found-{half}.csv", index=False, lineterminator="\n", float_format="%.8g")


def table(half):
    """A row for each game: logarithm of the gain and its noise at both lengths, how fast the error falls"""
    games = pd.read_csv(OUT / f"th51-f3-games-{half}.csv").set_index("id")
    d = pd.read_csv(OUT / f"th51-f3-found-{half}.csv")
    d = d.assign(long=d.nodes > R.NODES / 2, log=np.log(d.error))
    c = d.groupby(["id", "arm", "long"]).log.agg(["mean", "var", "size"])
    for i in games.index:
        for long, name in ((False, "early"), (True, "gain")):
            a, b = c.loc[i, "dealt", long], c.loc[i, "raw", long]
            games.loc[i, [name, name + "_noise"]] = a["mean"] - b["mean"], np.sqrt(a["var"] / a["size"] + b["var"] / b["size"])
        games.loc[i, "falls"] = np.exp(c.loc[i, "dealt", False]["mean"] - c.loc[i, "dealt", True]["mean"])
        games.loc[i, "error"] = np.exp(c.loc[i, "dealt", True]["mean"])
    t = d[d.long].groupby(["id", "arm"]).seconds.median().unstack()
    return games.assign(time=t.raw / t.dealt, runs=d[d.long].groupby("id").size())


def answer(gain):
    b = E.mean_band(gain)
    return b, "YES" if b[0] >= 1.25 and b[1] > 1.1 else "NO" if b[2] < 1.25 else "UNDECIDED"


def read(half):
    d = table(half)
    b, word = answer(d.gain)
    worse = d.gain < -np.log(1.2)
    print(f"LINE. {len(d)} games, {int(d.runs.sum())} runs, today's call, 3 million nodes: `raw` gains {E.show(b)}: {word}")
    print(f"      Worse by over 1.2 times: {int(worse.sum())} of {len(d)} ({', '.join(d.index[worse]) or 'none'}): {'TRY BOTH' if worse.sum() > 5 else 'the advice needs no such change'}")
    rot = d.rotations > 0
    print("Apart: " + "; ".join(f"{n} {k.sum()} games, 300,000 nodes {E.show(E.mean_band(d.early[k]))}, 3 million {E.show(E.mean_band(d.gain[k]))}" for n, k in (("with a rotation", rot), ("without", ~rot)) if k.sum() > 1))
    print("All at 300,000 nodes: " + E.show(E.mean_band(d.early)) + "; median at 3 million " + E.show(E.median_band(np.exp(d.gain))))
    print("By family: " + "; ".join(f"{f} {E.show(E.mean_band(v.gain))}" for f, v in d.groupby("family", sort=False)))
    print(f"Seconds of raw over dealt {np.exp(np.log(d.time).mean()):.2f}; noise of one game's gain, median {np.exp(d.gain_noise.median()):.2f}; beyond two noises better {(d.gain > 2 * d.gain_noise).sum()}, worse {(d.gain < -2 * d.gain_noise).sum()}")
    law = np.log(d.uneven)                                       # the root mean square of the stakes: T51's gain for a card that nobody sees
    print("Found gain over the root mean square of the stakes: " + "; ".join(f"{n} {E.show(E.mean_band((d.gain - law)[k]))}, rank correlation {d.gain[k].corr(law[k], method='spearman'):.2f}"
                                                                             for n, k in (("with a rotation", rot), ("without", ~rot)) if k.sum() > 1))
    print("  id        nodes rotations  falls   error  uneven  300,000        3 million (times or over the noise)")
    for i, r in d.iterrows():
        print(f"  {i:9} {r.nodes:5} {r.rotations:5} {r.falls:10.1f} {r.error:8.1e} {r.uneven:6.2f}  {np.exp(r.early):.2f} (x{np.exp(r.early_noise):.2f})   {np.exp(r.gain):.2f} (x{np.exp(r.gain_noise):.2f})")


def chance():
    """2,000 made-up tests of 24 games, eight a family, drawn with replacement from the trial's, the noise of the runs added once more. Then the same with a true gain of 1 and the trial's spread"""
    d, rng = table("trial"), np.random.default_rng(1_019_599)
    for name, shift in (("as in the trial", 0.0), ("no gain on average, the trial's spread", d.gain.mean())):
        out = []
        for _ in range(2000):
            i = np.concatenate([rng.choice(np.flatnonzero(d.family == f), 8) for f in ("signal", "duel", "leduc")])
            v = d.gain.to_numpy()[i] - shift + d.gain_noise.to_numpy()[i] * rng.normal(size=24)
            out.append([*(answer(v)[1] == w for w in ("YES", "NO", "UNDECIDED")), (v < -np.log(1.2)).sum() > 5])
        print(f"{name}: yes {np.mean(out, 0)[0]:.0%}, no {np.mean(out, 0)[1]:.0%}, undecided {np.mean(out, 0)[2]:.0%}; more than 5 games worse {np.mean(out, 0)[3]:.0%}")


def after():
    """No line"""
    d, line = table("test"), lambda v: f"{E.show(E.mean_band(v))}, {answer(v)[1]}"
    print("Without one family: " + "; ".join(f"{f} {line(d.gain[d.family != f])}" for f in d.family.unique()))
    print("Without the largest gain: " + line(d.gain.drop(d.gain.idxmax())) + "; without the three largest: " + line(d.gain.drop(d.gain.nlargest(3).index)))
    luck = np.random.default_rng(1_019_598)
    typical = []
    for _ in range(20_000):                                      # the recipe of `stakes`, with one stream for all
        p = np.exp(0.7 * luck.normal(size=CARDS))
        s = np.exp(WIDTH * luck.normal(size=CARDS))
        p /= p.sum()
        typical.append(np.log(np.sqrt(p @ s ** 2) / (p @ s)))
    typical, trial = np.array(typical), table("trial")
    groups = typical[:len(typical) // 24 * 24].reshape(-1, 24).mean(1)
    print(f"Root mean square of the stakes, geometric mean: test {np.exp(np.log(d.uneven).mean()):.2f}, trial {np.exp(np.log(trial.uneven).mean()):.2f}, 20,000 draws by the recipe {np.exp(typical.mean()):.2f}; "
          f"share of made-up sets of 24 above the test's {(groups > np.log(d.uneven).mean()).mean():.0%}, of 12 below the trial's {(typical[:19992].reshape(-1, 12).mean(1) < np.log(trial.uneven).mean()).mean():.0%}")
    fit = E.linregress(np.log(d.uneven), d.gain)
    half = E.student.ppf(0.975, len(d) - 2) * fit.stderr
    print(f"Found gain by that number, all 24: power {fit.slope:.2f} ({fit.slope - half:.2f} to {fit.slope + half:.2f}); at the typical number {np.exp(fit.intercept + fit.slope * typical.mean()):.2f}")
    for name, k in (("with a rotation", d.rotations > 0), ("without", d.rotations == 0)):
        e = d[k]
        print(f"{name}: beyond two noises better {list(e.index[e.gain > 2 * e.gain_noise])}, worse {list(e.index[e.gain < -2 * e.gain_noise])}; error falls {e.falls.min():.0f} to {e.falls.max():.0f} times; "
              f"spread of the gain's logarithm {e.gain.std():.2f}, median noise {e.gain_noise.median():.2f}")
    both = pd.concat([d, trial])
    print("Test and trial together, without a rotation: " + E.show(E.mean_band(both.gain[both.rotations == 0])) + f" ({(both.rotations == 0).sum()} games), with one " + E.show(E.mean_band(both.gain[both.rotations > 0]))
          + f" ({(both.rotations > 0).sum()}); over the root mean square with one " + E.show(E.mean_band((both.gain - np.log(both.uneven))[both.rotations > 0])))


if __name__ == "__main__":
    dict(after=after, names=names, run=run, found=found, read=read, chance=chance)[sys.argv[1]](*sys.argv[2:])
