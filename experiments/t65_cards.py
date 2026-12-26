"""Topic 65, step 1: the reading on small networks whose fault is known. Stored games and policies only (topics 55, 61 and 53)

    python experiments/t65_cards.py look       how many inputs vary and which files are there. No reading
    python experiments/t65_cards.py price      seconds for scoring and reading a few runs. Prints no loss
    python experiments/t65_cards.py main       all runs and draws -> results/t65-runs.csv, t65-draws.csv
    python experiments/t65_cards.py table      -> results/t65-table.csv, t65-tables.md
    python experiments/t65_cards.py critic     comparison with the critic's numbers (claude-scratch/research_topics_8/critic-scripts)

RUNS. Topic 61's arms a, s, x, x20 and topic 55's a, d, e (ten games each, two seeds: 140), averaged weights, pass 1,000; topic 53's 60 games (pull 0.1, no share, two seeds) apart from them,
and apart again the 12 games that a sign chose for its part 3.
FAULT. Hidden error over 0.02: what perfect answers of both seats win, less what they win if they may only use moves the player gives 0.1% or more; payoffs of range 2.
CASES. Legal moves under 0.001% at places that play reaches, each with its place's visits as weight. Gain: the exact worth of the move, the player's own policy afterwards, less the worth of the place under that policy.
PAIRS. 27,500 a draw, cases by weight, normal noise so that one pair's gain spreads by 1.15 in all. Inputs: those of the game that vary (27 in topics 55 and 61, arm s without its two extra ones), the move (one-hot),
log10 of its chance (not under 10^-20), the worth of the place, and random numbers up to 39, new for every pair.
SPLIT. By place (a coin for each place, new for each draw; PLACE draws) and by pair (PAIR draws). Products in single precision.
LEFT OUT and counted: runs with fewer than 20 cases, draws with fewer than 1,000 pairs in a half, and so runs without any draw.
"""

import json
import os
import re
import sys
import time

import t65_core as C                                                        # sets one thread before numpy comes

import numpy as np
import pandas as pd

import dropped_moves
import t65_reading as R

K, SPREAD, FAULT, FEW, HALF = 27_500, 1.15, 0.02, 20, 1000
PLACE, PAIR = 4, 1
SETS = {"t55": ("a", "d", "e"), "t61": ("a", "s", "x", "x20"), "t53": ("net",)}
FAMILY = {"t55": "55 and 61", "t61": "55 and 61", "t53": "53"}
CRITIC = "C:/Users/Sam/repos/claude-scratch/research_topics_8/critic-scripts/"
RUNS, DRAWS, TABLE = C.RESULTS / "t65-runs.csv", C.RESULTS / "t65-draws.csv", C.RESULTS / "t65-table.csv"


class Cards(dropped_moves.Game):
    """The lab's scorer, and with it the inputs and perfect answers that may not use every move"""

    def __init__(s, path):
        super().__init__(path)
        text = open(path).read()
        s.x = np.array(json.JSONDecoder().raw_decode(text, text.index('"inputs": ') + 10)[0], float)
        assert len(s.x) == s.n
        s.up, depth = np.array(s.before), np.zeros(s.n, int)
        for i in reversed(s.order):                                         # the shallowest first
            depth[i] = depth[s.up[i] // s.A] + 1 if s.up[i] >= 0 else 0
        s.floors = [[np.flatnonzero((depth == d) & (s.player == p)) for d in range(depth.max(), -1, -1)] for p in (0, 1)]

    def winnings(s, q, allowed):
        """What perfect answers of both seats get against q in all, payoffs of range 2, only with the moves `allowed`. With all moves: twice the NashConv over the range"""
        _, r = s.plans(q)
        total = 0.0
        for p in (0, 1):
            x, e = (1 - 2 * p) * s.value * 2 / s.range * s.chance * r[1 - p], s.last[p]
            v = np.bincount(e[e >= 0], x[e >= 0], s.none)
            total += x[e < 0].sum()
            for L in s.floors[p]:
                b, up = np.where(allowed[L], v.reshape(s.n, s.A)[L], -np.inf).max(1), s.up[L]
                total += b[up < 0].sum()
                np.add.at(v, up[up >= 0], b[up >= 0])
        return float(total)

    def errors(s, q):
        """(whole error, hidden error), payoffs of range 2"""
        whole = s.winnings(q, s.mask)
        return whole, whole - s.winnings(q, s.mask & (q >= 1e-3))

    def cases(s, q):
        """One line for each forced move: place, move, weight, gain, worth of the place, chance of the move"""
        Q, n = s.worth(q), s.visits(q, 1)
        V = np.where(s.mask, q * np.nan_to_num(Q), 0).sum(1)
        I, a = np.nonzero(s.mask & (q < 1e-5) & (n > 0)[:, None] & np.isfinite(Q))
        return I, a, n[I] / max(n[I].sum(), 1e-300), Q[I, a] - V[I], V[I], q[I, a]


def filled(g):
    """How many random numbers make 39 of this game's inputs, and the inputs that vary"""
    x = g.x[:, g.x.std(0) > 0]
    fill = R.INPUTS - x.shape[1] - g.A - 2
    if fill < 0:
        raise SystemExit(f"{x.shape[1]} inputs vary and {g.A} moves: more than {R.INPUTS} columns, the plan doesn't say what then")
    return fill, x


def draw(rng, cases, x, fill, A, split, k=K, spread=SPREAD):
    """k pairs: inputs, gain, mask of the second half"""
    I, a, w, gain, V, q = cases
    noise = np.sqrt(max(0.0, spread ** 2 - w @ (gain - w @ gain) ** 2))
    t = rng.choice(len(I), k, p=w)
    X = np.column_stack([x[I[t]], np.eye(A)[a[t]], np.log10(np.maximum(q[t], 1e-20)), V[t], rng.standard_normal((k, fill))])
    second = (rng.random(len(x)) < 0.5)[I[t]] if split == "place" else rng.random(k) < 0.5
    return X, gain[t] + noise * rng.standard_normal(k), second


def games(top):
    return sorted((C.DATA / top / "games").glob("*.json"))


def policies(top, path, arm, g):
    """{seed: averaged weights' policy at pass 1,000}"""
    stem = C.DATA / top / "parts" / (f"{path.stem}-{arm}" if top == "t53" else f"{path.stem.split('_')[2]}-{arm}")
    if not os.path.exists(f"{stem}.json"):
        return {}
    j = json.loads(open(f"{stem}.json").read())
    q = np.fromfile(f"{stem}.f64").reshape(-1, g.n, g.A)
    assert len(q) == len(j["index"])
    return {i[-2]: q[k] for k, i in enumerate(j["index"]) if i[-3] == "avg" and i[-1] == 1000}


def todo():
    """(topic, game's file, its number, arms with stored policies)"""
    out = []
    for top, arms in SETS.items():
        for k, path in enumerate(games(top)):
            have = [a for a in arms if (C.DATA / top / "parts" / (f"{path.stem}-{a}.json" if top == "t53" else f"{path.stem.split('_')[2]}-{a}.json")).exists()]
            if have:
                out.append((top, path, k, have))
    return out


def one_run(top, number, arm, seed, g, q, place=PLACE, pair=PAIR):
    """The run's line and its draws' lines"""
    whole, hidden = g.errors(q)
    c = g.cases(q)
    w, gain = c[2], c[3]
    row = dict(top=top, arm=arm, seed=seed, error=whole, hidden=hidden, open=whole - hidden, fault=bool(hidden > FAULT), cases=len(w), places=len(set(c[0])),
               loss=-float(w @ gain) if len(w) else np.nan, good=float(w[gain > 0.05].sum()), left_out="" if len(w) >= FEW else f"under {FEW} forced moves", dropped_draws=0)
    draws = []
    if len(w) >= FEW:
        fill, x = filled(g)
        for how, times in (("place", place), ("pair", pair)):
            for d in range(times):
                rng = np.random.default_rng([65, int(top[1:]), number, SETS[top].index(arm), seed, int(how == "pair"), d])
                X, y, second = draw(rng, c, x, fill, g.A, how)
                if min(second.sum(), (~second).sum()) < HALF:
                    row["dropped_draws"] += 1
                    continue
                m, each, rows = R.reading(X, y, np.ones(len(y)), second, True, np.float32)
                draws.append(dict(top=top, arm=arm, seed=seed, split=how, draw=d, first=int((~second).sum()), second=int(second.sum()), loss_second=each[0], loss_first=each[1], loss=m, tenths=len(rows[0]) + len(rows[1])))
        if not draws:
            row["left_out"] = f"under {HALF} pairs in a half"
    return row, draws


# ---------------------------------------------------------------- the steps


def look():
    print("inputs that vary, moves, random numbers to fill up: how many games")
    seen = {}
    with C.turn(C.T65, 60):
        for top, path, _, arms in todo():
            g = Cards(path)
            x = g.x[:, g.x.std(0) > 0].shape[1]
            family = f"{top} {path.stem.split('_')[0]} {'/'.join(arms)}"
            seen[family, x, g.A, R.INPUTS - x - g.A - 2] = seen.get((family, x, g.A, R.INPUTS - x - g.A - 2), 0) + 1
    for k, n in sorted(seen.items()):
        print("  ", *k, "|", n)


def price():
    everything = todo()
    for top in SETS:
        mine = [t for t in everything if t[0] == top]
        for _, path, number, arms in (mine[0], mine[-1]):
            with C.turn(C.T65, 20):
                t = C.cpu()
                g = Cards(path)
                P = policies(top, path, arms[0], g)
                a = C.cpu()
                row, draws = one_run(top, number, arms[0], 1, g, P[1], 1, 1)
                print(f"  {path.stem}: reading the files {a - t:.2f}, scoring and {len(draws)} readings {C.cpu() - a:.2f} core-seconds, {row['cases'] >= FEW and 'enough' or 'too few'} cases", flush=True)


def main():
    """One file a game in T65/parts, written when the game is done, so it can be ended at any time and started again"""
    if RUNS.exists():
        raise SystemExit(f"{RUNS} is there already")
    parts = C.T65 / "parts"
    parts.mkdir(exist_ok=True)
    everything = todo()
    left = [t for t in everything if not (parts / f"{t[0]}-{t[2]}.json").exists()]
    while left:
        with C.turn(C.T65, 60):
            begun = time.time()
            while left and time.time() - begun < 35:
                top, path, number, arms = left.pop(0)
                g, extra, runs, draws = Cards(path), dict(family=FAMILY[top], game=path.stem), [], []
                for arm in arms:
                    for seed, q in policies(top, path, arm, g).items():
                        row, d = one_run(top, number, arm, seed, g, q)
                        runs.append(extra | row)
                        draws += [extra | x for x in d]
                out = parts / f"{top}-{number}.json"
                out.with_suffix(".part").write_text(json.dumps(dict(runs=runs, draws=draws), default=float))
                out.with_suffix(".part").replace(out)
    made = [json.loads((parts / f"{t[0]}-{t[2]}.json").read_text()) for t in everything]
    runs, draws = [r for m in made for r in m["runs"]], [r for m in made for r in m["draws"]]
    pd.DataFrame(runs).to_csv(RUNS, index=False)
    pd.DataFrame(draws).to_csv(DRAWS, index=False)
    print(len(runs), "runs,", len(draws), "draws")


def tables(runs, draws):
    """One frame of all tables, the reading's sides for the split by place and by pair, and what each range says in the end"""
    d = draws.merge(runs[["top", "game", "arm", "seed", "fault"]], on=["top", "game", "arm", "seed"])
    d["run"] = d.top + " " + d.game + " " + d.arm + " " + d.seed.astype(str)
    out = []
    for family in runs.family.unique():
        for split in ("place", "pair"):
            out += [dict(family=family, split=split) | r for r in R.table(d[(d.family == family) & (d.split == split)].to_dict("records"))]
    t = pd.DataFrame(out)
    at = lambda s: t[(t.family == "55 and 61") & (t.split == s)].side.tolist()                                        # noqa: E731
    says = [R.both(a, b) for a, b in zip(at("place"), at("pair"))]
    t["says"] = [says[i % 3] if f == "55 and 61" and s == "place" else "" for i, (f, s) in enumerate(zip(t.family, t.split))]
    return t


def table():
    runs, draws = pd.read_csv(RUNS, keep_default_na=False, na_values=["nan"]), pd.read_csv(DRAWS)
    for c in ("loss", "good"):
        runs[c] = pd.to_numeric(runs[c], errors="coerce")
    drawn = {re.sub("[^a-z0-9.]+", "_", g) for g in pd.read_csv(C.RESULTS / "t53-games.csv").game}
    for d in (runs, draws):                                                 # topic 53 trained on 12 more games that a sign had chosen
        d.loc[(d.top == "t53") & ~d.game.isin(drawn), "family"] = "53, its 12 chosen games"
    t = tables(runs, draws)
    t.to_csv(TABLE, index=False)
    lines = ["# Topic 65, step 1: what the best tenth's loss says about a small network", "", f"{K:,} pairs a draw, {PLACE} draws a run split by place and {PAIR} split by pair, each draw sorted by itself. Fault: hidden error over {FAULT}.", ""]
    for (family, split), x in t.groupby(["family", "split"], sort=False):
        lines += [f"## Topic(s) {family}, split by {split}", "", f"| The best tenth loses | With the fault (of {x.of_with.iloc[0]}) | Without (of {x.of_without.iloc[0]}) | Share with | Share without | Odds | Side |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.range} | {r.runs_with:.2f} | {r.runs_without:.2f} | {r.share_with:.1%} | {r.share_without:.1%} | {r.odds:.2f} | {r.side} |" for r in x.itertuples()] + [""]
    lines += ["## What each range says (amendment 8)", ""] + [f"- {r.range}: **{r.says}**" for r in t[t.says != ""].itertuples()] + ["", "## Runs", "", "| Topics | Arm | Runs | With the fault | Left out: under 20 forced moves | under 1,000 pairs in a half | Single draws dropped |", "|---|---|---|---|---|---|---|"]
    for (family, top, arm), x in runs.groupby(["family", "top", "arm"], sort=False):
        lines.append(f"| {top[1:]} | {arm} | {len(x)} | {x.fault.sum()} | {x.left_out.str.contains('moves').sum()} | {x.left_out.str.contains('pairs').sum()} | {x.dropped_draws.sum()} |")
    (C.RESULTS / "t65-tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def critic():
    mine = pd.read_csv(RUNS)
    a = pd.read_csv(CRITIC + "k1_both.csv")
    a = a[a.which == "avg"].assign(game=lambda x: x.game.str[3:].astype(int))
    m = mine[mine.top != "t53"].assign(game=lambda x: x.game.str.split("_").str[2].astype(int)).merge(a, on=["top", "arm", "game", "seed"], suffixes=("", "_c"))
    b = pd.read_csv(CRITIC + "k1_t53.csv")
    n = mine[mine.top == "t53"].merge(b, on=["game", "seed"], suffixes=("", "_c"))
    for name, x in (("topics 55 and 61", m), ("topic 53", n)):
        print(f"{name}: {len(x)} runs of both; largest difference: error {(x.error - x.err).abs().max():.1e}, hidden error {(x.hidden - x.hidden_c).abs().max():.1e}, mean loss {(x.loss - x.loss_c).abs().max():.1e}, "
              f"share of good moves {(x.good - x.good_c).abs().max():.1e}, another number of cases in {(x.cases != x.cases_c).sum()}; the fault in {x.fault.sum()} by mine, {(x.hidden_c > FAULT).sum()} by the critic's")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("look", "price", "main", "table", "critic"):
        sys.exit(__doc__)
    with C.job(C.T65, f"cards {what}"):
        if what in ("look", "price", "main"):
            globals()[what]()
        else:
            with C.turn(C.T65, 20):
                globals()[what]()
