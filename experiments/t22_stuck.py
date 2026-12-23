"""Topic 22's exact finish on the 29 games on which topic 17 found UCF stuck

    python experiments/t22_stuck.py run      -> results/t22-stuck.csv.gz
    python experiments/t22_stuck.py short    -> results/t22-stuck-short.csv.gz: what the sets lack that hold no equilibrium strategy
    python experiments/t22_stuck.py table    -> results/t22-stuck.md

UCF on topic 17's copies 2, 3 and 4 (every payoff times its own 1 + 1e-13 u, t21_half.copy), read at 5,000 and 50,000 iterations with topic
22's readers (t22_runs.ucf_states). From each reading: the loop (`best`, at most ten rounds), the two one-sided solves (each player held to
its set, the opponent free), the nearest point, all scored in the full game. The linear program on the whole game gives the value. Every run is
compared with topic 17's stored one at the checkpoints both have. Exact: NashConv at or below 1e-12 of the range; a game counts if two of its
three copies do.
"""

import pickle
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

import t21_half
import t27_noise
import t34_runs
import t22_solve as T
import t22_runs as S
from t34_runs import RESULTS, room, training

T.BELOW_NORMAL = 0x40                                                      # idle: the training on this machine comes first
HOME = t34_runs.HOME.parent / "t22" / "stuck"
t21_half.LAB = str(t34_runs.HOME.parent / "t35" / "bin" / "lab-2982ba6+t35.exe")
COPIES, AT, EXACT, STRICT, ROUNDS = (2, 3, 4), (5000, 50_000), 1e-12, 1e-13, 10
LONGER = 1000
LONG = "C:/Users/Sam/repos/claude-scratch/research_topics_2/17-check-long.csv"   # the analysis session's runs to 500,000


def games():
    c = pd.read_csv(RESULTS / "t17-classes.csv")
    c = c[c["UCF stuck"]].sort_values("nodes", ascending=False)
    far = pd.read_csv(LONG).sort_values("steps").groupby("game")["level"].last()
    return c.assign(level_500k=c.game.map(far))[["game", "family", "nodes", "seqs", "level_500k"]]


def side_gap(G, p, mask, value):
    """How much player p loses (over the range) when only p is held to `mask`, and the plan that does it: one side of T.holds"""
    m = [np.ones(sd.n, bool) for sd in G.side]
    m[p] = mask
    weights, kept, _ = T.restricted_lp(G, m)
    x = T.complete(G, m, weights, kept, T.first_fill(G), "first")[p]
    return (value if p == 0 else -value) + G.side[1 - p].values(G.gradient(1 - p, x))[0][0] / G.range, x


def least_outside(G, p, on, value):
    """An equilibrium plan of player p with the least weight outside `on`, by linprog. Its tolerances are as large as some of the gaps, so it only
    proposes actions; `short` tests them"""
    a, b = G.side[p], G.side[1 - p]
    M = (G.A.T if p == 0 else -G.A).tocsr()                                # rows: the opponent's sequences; what they cost the opponent against p's plan
    big = np.abs(M.data).max()
    E = sp.coo_matrix((np.r_[1.0, np.ones(a.n - 1), -np.ones(a.m)], (np.r_[0, 1 + a.seq_inf[1:], 1 + np.arange(a.m)], np.r_[0, np.arange(1, a.n), a.parent])), shape=(a.m + 1, a.n))
    F = sp.coo_matrix((np.r_[1.0, np.ones(b.n - 1), -np.ones(b.m)], (np.r_[0, np.arange(1, b.n), b.parent], np.r_[0, 1 + b.seq_inf[1:], 1 + np.arange(b.m)])), shape=(b.n, b.m + 1))
    worth = (value if p == 0 else -value) * G.range / big                  # what the game is worth to p
    # w: p's guarantee at the root and at the opponent's infosets; F w <= M x, w[0] at least the game's value
    r = linprog(np.r_[(~on).astype(float), np.zeros(b.m + 1)], A_ub=sp.hstack([-M / big, F]).tocsr(), b_ub=np.zeros(b.n),
                A_eq=sp.hstack([E, sp.csr_matrix((a.m + 1, b.m + 1))]).tocsr(), b_eq=np.r_[1.0, np.zeros(a.m)],
                bounds=[(0, None)] * a.n + [(worth - 1e-10, None)] + [(None, None)] * b.m, method="highs", options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    return r.x[:a.n] if r.status == 0 else None


def short(G, p, on, value, state, longer):
    """What player p's set lacks: outside actions (parent inside) that, added with what they need below them, let the set hold an equilibrium
    strategy (loss at most EXACT), none of which can be left out again. Another choice of actions could be smaller. `longer`: the same reading of
    UCF with the mean of its last LONGER iterates"""
    a = G.side[p]
    x = least_outside(G, p, on, value)
    everything = [np.ones(sd.n, bool) for sd in G.side]

    def closed(mask):
        m = list(everything)
        m[p] = mask
        return T.close(G, m)[p]

    source = "least"
    cand = closed(on | (x > 1e-9)) if x is not None else on
    if side_gap(G, p, cand, value)[0] > EXACT:
        source = "full"
        cand = closed(cand | (side_gap(G, p, everything[p], value)[1] > 0))
    assert side_gap(G, p, cand, value)[0] <= EXACT

    def below(s):
        d = np.zeros(a.n, bool)
        d[s] = True
        for _, _, s0, s1, _, _ in a.levels:
            d[s0:s1] |= d[a.seq_parent[s0:s1]]
        return d

    tops = lambda m: np.flatnonzero(m & ~on & on[a.seq_parent])  # noqa: E731
    tried = len(tops(cand))
    weight = state["avg100"][p]
    for s in sorted(tops(cand), key=lambda s: x[s] if x is not None else 0.0):
        less = cand & ~below(s)
        if np.logical_or.reduceat(less[1:], a.start - 1)[a.seq_inf[s]] and side_gap(G, p, less, value)[0] <= EXACT:
            cand = less
    left = tops(cand)
    gap, y = side_gap(G, p, cand, value)
    local, mine = a.behaviour(y, a.uniform()), a.behaviour(weight, a.uniform())
    far = longer["avg100"][p]
    played = {n: T.close(G, [w > t if q == p else everything[q] for q in (0, 1)], prefer=state["sigma"])[p] for n, w, t in (("1e9", weight, 1e-9), ("any", weight, 0.0), ("any_longer", far, 0.0))}
    return dict(source=source, tried=tried, missing=len(left), never=int((weight[left] == 0).sum()), gap_repaired=gap, ucf_weight_max=float(weight[left].max()), ucf_share_max=float(mine[left].max()),
                own_reach_max=float(weight[a.seq_parent[left]].max()), needs_weight_max=float(y[left].max()), needs_share_max=float(local[left].max()), never_longer=int((far[left] == 0).sum()), ucf_share_longer=float(a.behaviour(far, a.uniform())[left].max()),
                set_any=int(played["any"].sum()), set_any_longer=int(played["any_longer"].sum()), **{f"gap_{n}": side_gap(G, p, m, value)[0] for n, m in played.items()})


def finish(G, s, value):
    """The three methods from one reading of UCF"""
    on = S.start_set(G, s, "avg100", 1e-6)
    _, _, rec = T.loop(G, on, "best", fill=s["sigma"], how="run", max_rounds=ROUNDS)
    nc = np.array([r["nc"] for r in rec])
    gaps, pair, _ = T.holds(G, on, value)
    near = S.start_set(G, s, "last", 1e-6)
    x, moved, _ = T.nearest(G, near, s["last"])
    y, _, _ = T.nearest(G, on, s["last"])
    first = lambda cut: int(np.flatnonzero(nc <= cut)[0]) if (nc <= cut).any() else -1  # noqa: E731
    row = dict(set_seqs=int(on[0].sum() + on[1].sum()), set_last=int(near[0].sum() + near[1].sum()), loop_round=first(EXACT), loop_round_strict=first(STRICT), loop_solves=len(nc), loop_first=nc[0], loop_end=nc[-1],
               gap_p1=gaps[0], gap_p2=gaps[1], one_sided=pair, nearest=float(G.nash_conv(x)), nearest_moved=moved, nearest_same_set=float(G.nash_conv(y)))
    return row


def readings(game, k, at, tag, window=100):
    """The game of one copy, UCF's states at `at` (`avg100` is the mean of the last `window` iterates) and its checkpoints"""
    tree, d = HOME / f"{S.safe(game)}__{k}{tag}.tree", HOME / f"tmp-{S.safe(game)}__{k}{tag}"
    span = t21_half.copy(game, k, tree)
    G = T.Game(game, tree)
    assert abs(G.range / span - 1) < 1e-12
    states, c = S.ucf_states(G, f"file:{tree}", 1.0, at, d, window)
    tree.unlink()
    for f in d.glob("*"):
        f.unlink()
    d.rmdir()
    return G, states, c


def one(job):
    game, k = job
    part = HOME / f"{S.safe(game)}__{k}.pkl"
    if part.exists():
        return pickle.loads(part.read_bytes())
    start = time.time()
    G, states, c = readings(game, k, list(AT), "")
    old = pd.concat(pd.read_csv(RESULTS / f"t17-{f}.csv.gz") for f in ("confirm", "extra"))
    old = old[(old.game == game) & (old.seed == k) & (old.rule == "UCF")].drop_duplicates("steps").set_index("steps")
    new = c.drop_duplicates("steps").set_index("steps")
    both = new.index.intersection(old.index)
    same = (new.loc[both, ["nash_conv", "nash_conv_last"]] == old.loc[both, ["nash_conv", "nash_conv_last"]]).all(axis=1)
    plans, _, rec = T.loop(G, T.full_set(G), max_rounds=0)
    value = rec[0]["value"]
    weak = S.weak_actions(G, plans)
    base = dict(game=game, copy=k, sequences=G.sequences(), checkpoints=len(both), same=int(same.sum()), has_5000=bool((both >= 5000).any() and (both[both >= 5000].min() < 5006)), has_50000=bool((both >= 50_000).any()),
                full_nc=rec[0]["nc"], value=value, full_s=rec[0]["wall_s"], weak_p1=weak[0], weak_p2=weak[3], off_p1=weak[1], off_p2=weak[4], played_p1=weak[2], played_p2=weak[5])
    rows = [{**base, "at": t, "ucf": min(s["nc_answer"], s["nc_run"]), "ucf_last": s["nc_run"], **finish(G, s, value)} for t, s in states.items()]
    out = (rows, [], time.time() - start)
    part.with_suffix(".tmp").write_bytes(pickle.dumps(out))
    part.with_suffix(".tmp").replace(part)
    return out


def short_one(job):
    game, k, at = job
    start = time.time()
    _, longer, _ = readings(game, k, at, "l", LONGER)
    G, states, _ = readings(game, k, at, "s")
    value = T.loop(G, T.full_set(G), max_rounds=0)[2][0]["value"]
    rows = []
    for t in at:
        on = S.start_set(G, states[t], "avg100", 1e-6)
        for p in (0, 1):
            gap = side_gap(G, p, on[p], value)[0]
            if gap > EXACT:
                rows.append(dict(game=game, copy=k, at=t, player=p + 1, gap=gap, sequences=G.side[p].n, set=int(on[p].sum()), **short(G, p, on[p], value, states[t], longer[t])))
    return [], rows, time.time() - start


def pooled(fn, jobs):
    """fn over jobs, as many at a time as the training leaves room for; in the order of `jobs`"""
    HOME.mkdir(parents=True, exist_ok=True)
    while (now := training()) and now > 24.7:
        time.sleep(45)
    start, todo, running, got = time.time(), list(enumerate(jobs)), {}, {}
    with ProcessPoolExecutor(8, initializer=t27_noise.idle) as pool:
        while todo or running:
            while todo and len(running) < room():
                i, job = todo.pop(0)
                running[pool.submit(fn, job)] = i
            for f in wait(running, return_when=FIRST_COMPLETED)[0]:
                got[running.pop(f)] = f.result()
    print(f"{len(got)} copies, {sum(x[2] for x in got.values()) / 3600:.2f} core-hours, {time.time() - start:.0f} s here, training at {training() or 0:.1f} s", flush=True)
    return [got[i] for i in range(len(jobs))]


def run():
    got = pooled(one, [(g, k) for g in games().game for k in COPIES])
    pd.DataFrame([r for x in got for r in x[0]]).to_csv(RESULTS / "t22-stuck.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def lacking():
    d = pd.read_csv(RESULTS / "t22-stuck.csv.gz")
    d = d[d[["gap_p1", "gap_p2"]].max(axis=1) > EXACT]
    got = pooled(short_one, [(g, k, list(x["at"])) for (g, k), x in d.groupby(["game", "copy"], sort=False)])
    pd.DataFrame([r for x in got for r in x[1]]).to_csv(RESULTS / "t22-stuck-short.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def table():
    d, s, g = pd.read_csv(RESULTS / "t22-stuck.csv.gz"), pd.read_csv(RESULTS / "t22-stuck-short.csv.gz"), games().set_index("game")
    d["far"], d["family"] = d.game.map(g.level_500k) > -11, d.game.map(g.family)
    still = s.assign(bad=s.gap_any_longer > EXACT).groupby(["game", "copy", "at"]).bad.any()
    key = pd.MultiIndex.from_frame(d[["game", "copy", "at"]])
    methods = {"Loop, 5 rounds": d.loop_round.between(0, 5), "Loop, 10 rounds": d.loop_round >= 0, "First solve": d.loop_round == 0, "One-sided": d.one_sided <= EXACT,
               f"One-sided, {LONGER} iterates": ~still.reindex(key).fillna(False).astype(bool).to_numpy(), "Nearest point": d.nearest <= EXACT, "Nearest, loop's set": d.nearest_same_set <= EXACT, "UCF itself": d.ucf <= EXACT}
    for name, ok in methods.items():
        d[name] = np.asarray(ok)
    names = list(methods)
    out = ["# Topic 22's exact finish on topic 17's 29 stuck games", "", "Built by `experiments/t22_stuck.py table` from `t22-stuck.csv.gz` and `t22-stuck-short.csv.gz`.", "",
           f"Checks: {int((d.same == d.checkpoints).sum())} of {len(d)} readings come from runs equal to topic 17's at every shared checkpoint ({d.checkpoints.min()} or more a run). The full linear program's NashConv is at most {d.full_nc.max():.1e} of the range; "
           f"one solve takes {d.full_s.median():.2f} s in the median and {d.full_s.max():.1f} at most. The counts at 1e-13 are {'the same' if ((d.loop_round == d.loop_round_strict).all() and ((d.one_sided <= STRICT) == (d.one_sided <= EXACT)).all() and ((d.nearest <= STRICT) == (d.nearest <= EXACT)).all()) else 'different'}.", "",
           "## Games solved (two of three copies at or below 1e-12 of the range)", "", "| Iterations | Games | n | " + " | ".join(names) + " |", "|---" * (len(names) + 3) + "|"]
    groups = [("All", d.family != ""), ("Unsolved at 500,000", d.far), ("Solved by 500,000", ~d.far)] + [(f, d.family == f) for f in ("duel", "leduc", "signal")]
    for at in AT:
        for label, mask in groups:
            n = d[(d["at"] == at) & mask].groupby("game")[names].sum() >= 2
            out.append(f"| {at:,} | {label} | {len(n)} | " + " | ".join(str(int(v)) for v in n.sum()) + " |")
        x = d[d["at"] == at]
        out.append(f"| {at:,} | *Single copies* | {len(x)} | " + " | ".join(str(int(v)) for v in x[names].sum()) + " |")
    w = d.pivot(index=["game", "copy"], columns="at", values="One-sided")
    a, b = w[AT[0]], w[AT[1]]
    out += ["", f"Both sets hold an equilibrium strategy at 5,000 and at 50,000: {int((a & b).sum())} copies; only at 50,000: {int((~a & b).sum())}; only at 5,000: {int((a & ~b).sum())}; at neither: {int((~a & ~b).sum())}.", "",
            "## What the short sets lack", "", "A side is one player's set in one reading. *Loss*: what the player loses when held to the set, over the range. *Missing*: outside actions that repair it, none of which can be left out.", "",
            f"| Iterations | Short sides | One missing | Two to five | More | None played in 100 iterates | None played in {LONGER} | Set of all played in {LONGER} holds | Median loss | Largest | UCF's NashConv over the loss, median |", "|---" * 11 + "|"]
    s = s.merge(d[["game", "copy", "at", "ucf"]], on=["game", "copy", "at"])
    for at, x in s.groupby("at"):
        out.append(f"| {at:,} | {len(x)} | {(x.missing == 1).sum()} | {x.missing.between(2, 5).sum()} | {(x.missing > 5).sum()} | {(x.never == x.missing).sum()} | {(x.never_longer == x.missing).sum()} | {(x.gap_any_longer <= EXACT).sum()} | "
                   f"{x.gap.median():.1e} | {x.gap.max():.1e} | {(x.ucf / x.gap).median():.0f} |")
    out += ["", "| Game | Iterations | Copies short | Player | Missing | Loss | UCF's NashConv | Own reach there | Probability it needs | Probability in the last 1000 iterates |", "|---" * 10 + "|"]
    span = lambda v, f: f.format(v.min()) if f.format(v.min()) == f.format(v.max()) else f"{f.format(v.min())} to {f.format(v.max())}"  # noqa: E731
    for (game, at, p), x in s.groupby(["game", "at", "player"], sort=False):
        out.append(f"| `{game}` | {at:,} | {len(x)} | {p} | {span(x.missing, '{}')} | {span(x.gap, '{:.0e}')} | {span(x.ucf, '{:.0e}')} | {span(x.own_reach_max, '{:.2g}')} | {span(x.needs_share_max, '{:.0e}')} | {span(x.ucf_share_longer, '{:.0e}')} |")
    f = d[d["at"] == AT[0]].assign(p1=lambda x: x.weak_p1 > 0, p2=lambda x: x.weak_p2 > 0).groupby("game")[["p1", "p2", "One-sided"]].sum() >= 2
    out += ["", "## Unplayed actions with a gap of zero in the full program's solution", "", "| Games | n | Both players | One | Neither |", "|---|---|---|---|---|"]
    for label, x in (("One-sided solves exact at 5,000", f[f["One-sided"]]), ("Not exact", f[~f["One-sided"]])):
        out.append(f"| {label} | {len(x)} | {(x.p1 & x.p2).sum()} | {(x.p1 ^ x.p2).sum()} | {(~x.p1 & ~x.p2).sum()} |")
    (RESULTS / "t22-stuck.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    todo = {"run": run, "short": lacking, "table": table}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if todo is None:
        sys.exit(__doc__)
    todo()
