"""Topic 36: UCF on a stuck game that is left alone, on other numbers in its rules, and with one thing taken away

    python experiments/t36_runs.py sturdy GAME...    UCF on 20 unchanged copies (101 to 120), and on 20 changes of the rules' numbers at 1% and
                                                     at 5% (seeds 1 to 20, copy = seed)                        -> results/t36-sturdy.csv.gz
    python experiments/t36_runs.py down GAME...      the chosen removals (80 a game) and `nothing`: UCF on copies 1 to 3, R/sparse on copy 1, plain
                                                     CFR for 5,000 iterations on copy 1; UCF on copies 4 and 5 where one of the three is solved
                                                     by 10,000 and another is stuck                            -> results/t36-down.csv.gz
    python experiments/t36_runs.py cost GAME...      one removal of each kind on copy 1 (`down` uses these runs again): what `down` would cost
    python experiments/t36_runs.py fold GAME...      UCF on copies 1 to 5 of the folded and of the lab's own tree -> results/t36-fold.csv
    python experiments/t36_runs.py fold20 GAME...    the same on copies 101 to 120
    python experiments/t36_runs.py loss              a losing action (`mistake`) in LEDUC: its size, regret sums cut to a share F after the first pass
                                                     (rule `UCF cut F`: /initial:F), and which infosets have it -> results/t36-loss.csv.gz
    python experiments/t36_runs.py tie               SIGNAL's near-tie (NEAR) taken out or made worse, 200,000 iterations -> results/t36-tie.csv.gz,
                                                     and the traits of these games                              -> results/t36-tie-traits.csv
    python experiments/t36_runs.py fix               Leduc without the actions that keep switching: experiments/t36_fix.py runs -> results/t36-fix.csv.gz

A row is one run. `end`: log10 of the better of the answer's and the last iterate's NashConv over the ORIGINAL game's payoff range at the last
checkpoint (`steps`; a run ends early at 1e-12), `tail` the same for the last iterate alone. `to6`, `to9`, `to11`: the first checkpoint at or
below 1e-6, 1e-9, 1e-11; checkpoints are 3% apart. `stuck`: end above -11 at 50,000. `settles` (plain CFR only): tail at most -12 at 5,000. In `loss` all of these are over
the range of the game WITHOUT the losing action, and `end_full`, `to11_full`, `stuck_full` over the whole game's, as in `down`. In `tie` `end` and
`stuck` are at 200,000, and `end50` and `stuck50` at 50,000, as in `down`.

Curves are kept in F:/claude-hdd-scratch/rust_mc_cfr-lab/t36/parts, so a stopped stage goes on where it was. JOBS runs at a time (default 6),
at idle priority. Before each run it looks at the training on this machine: above 25.4 s an iteration no more runs are started.
"""
import functools
import hashlib
import io
import itertools
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import t36_games as G
from t17_runs import LAB, RESULTS, RULES
from t34_runs import LIMIT, room, training

JOBS = int(os.environ.get("JOBS", 6))
STEPS, SETTLE, SOLVED = 50_000, 5_000, -11
GRID = sorted({*np.round(np.geomspace(10, STEPS, int(np.log(STEPS / 10) / np.log(1.03)) + 2)).astype(int).tolist(), 5_000, 10_000})
HOURS = {"sturdy": 1.0, "down": 4.0, "loss": 0.4, "tie": 0.8}                                        # core-hours after which a stage starts nothing more
LEDUC, SIGNAL, MISTAKE = "leduc:cap=1", "signal:seed=1777+skew:2:8787", "leduc:cap=1+mistake:{}:{}:1876"
NEAR = "r of P1 with 0, board 1, after rrc/-"
SEEN, LOCK = dict(at=0.0, now=0.0, spent=0.0), threading.Lock()


def job(game, set_, copy, rule="UCF", n=0, kind="nothing", what="nothing", e=0.0):
    return dict(game=game, set=set_, n=n, kind=kind, what=what, e=e, copy=copy, rule=rule)


def tree(j):
    if j["set"] == "unfolded":
        w = G.walked(j["game"])
        r = G.flat(w.root, w.range, w.labels)
    elif j["kind"] in ("P1 without", "P2 without"):                        # this player has no losing action
        w, p = G.walked(j["game"]), int(j["kind"][1]) - 1
        r = G.flat(G.fold(G.cut(w.root, lambda t, name: t.k == 2 + p and name == "m")), w.range, w.labels)
    elif j["kind"] in ("close gone", "tie worse"):
        w, bad = G.walked(j["game"]), {(i, a) for i, a, _ in close(j["game"])}
        if j["kind"] == "tie worse":
            bad = {(i, a) for i, a in bad if f"{a} of {G.spoken(w.labels[i])}" == NEAR}
            assert len(bad) == 1
            root = worse(w.root, bad, 0.01 * w.range)
        else:
            root = G.cut(w.root, lambda t, name: t.k > 1 and (t.i, name) in bad)
        r = G.flat(G.fold(root), w.range, w.labels)
    else:
        r = G.rules(j["game"], j["e"], j["copy"]) if j["e"] else G.removed(j["game"], j["n"]) if j["n"] else G.base(j["game"])
    return G.nudge(r, j["copy"]) if j["copy"] else r


def worse(t, spots, loss, at=False):
    """The tree with every payoff of player 1 below these actions (infoset, letter) of its own lower by `loss`"""
    if t.k == 0:
        return t.but(v=t.v - loss) if at else t
    return t.but(kids=[worse(x, spots, loss, at or t.k > 1 and (t.i, name) in spots) for x, name in zip(t.kids, t.names)])


@functools.lru_cache(maxsize=2)
def close(game, below=1e-5):
    """[(infoset of the lab's tree, letter, gap)] of the actions no equilibrium plays that lose less than `below` of the range per visit, as
    t36_traits.gaps measures it at `wide`"""
    import t36_traits as T
    b, f, d = G.base(game), G.temp("close"), G.HOME / f"close-{os.getpid()}"
    d.mkdir(exist_ok=True)
    g = T.Tree(b.save(f), d, copied=False)
    on, plans, _ = T.settle(g)
    out = []
    for p in (0, 1):
        a = g.side[p]
        reach, lost = g.reach(p, plans[1 - p])[a.seq_inf[1:]], g.loss(p, plans[1 - p])[1:] / b.range
        for q in np.flatnonzero(~on[p][1:] & on[p][a.seq_parent[1:]] & (reach > 0)):
            k = a.seq_inf[q + 1]
            out.append((int(b.ids[a.ids[k]]), b.acts[a.ids[k]][q + 1 - a.start[k]], float(lost[q] / reach[q])))
    known = T.gaps(g, on, plans, b.range)
    out = sorted((x for x in out if g.tol["same"] < x[2] < below), key=lambda x: x[2])
    assert below != 1e-5 or len(out) == known["under5"] and out[0][2] == known["gap"], known
    f.unlink()
    for x in d.iterdir():
        x.unlink()
    d.rmdir()
    return out


def clear(hours):
    """Whether another run may start"""
    with LOCK:
        if time.time() - SEEN["at"] > 60:
            SEEN.update(at=time.time(), now=training() or 0.0)
        return SEEN["now"] <= LIMIT and SEEN["spent"] < 3600 * hours


def part(j):
    # `what` is left out: it is only n in words
    return G.HOME / "parts" / f"{hashlib.sha256(repr([(k, v) for k, v in j.items() if k != 'what'] + [STEPS]).encode()).hexdigest()[:20]}.csv.gz"


def text(rule):
    """The lab's string for a rule's name"""
    name, _, share = rule.partition(" cut ")
    full = RULES.get(name, name)
    return full.replace("pdcfr+", f"pdcfr+/initial:{share}", 1) if share else full


def one(j, hours):
    p = part(j)
    if not p.exists():
        if not clear(hours):
            return None
        r, f = tree(j), G.temp("run")
        r.save(f)
        span = G.base(j["over"]).range if "over" in j else r.range
        most = j.get("most", STEPS)
        steps, at, stop = (SETTLE, [SETTLE], []) if j["rule"] == "cfr" else (most, GRID + np.round(np.geomspace(STEPS, most, 49)).astype(int).tolist()[1:] if most > STEPS else GRID, ["--stop", repr(1e-12 * span)])
        start = time.time()
        q = subprocess.run([LAB, "run", "--jobs", "1", "--games", f"file:{f}", "--algos", text(j["rule"]), "--est", "full", "--steps", str(steps),
                            "--at", ",".join(map(str, at)), *stop], capture_output=True, text=True, creationflags=G.IDLE)
        seconds = time.time() - start
        f.unlink()
        if q.returncode:
            raise RuntimeError(f"{j}: {q.stderr[-400:]}")
        d = pd.read_csv(io.StringIO(q.stdout), comment="#")
        assert ("/initial:" in d.rule.iloc[0]) == (" cut " in j["rule"]), d.rule.iloc[0]
        d[["steps", "nash_conv", "nash_conv_last"]].assign(range=span, full=r.range, nodes=len(r.nd), sequences=r.sequences(), seconds=seconds).to_csv(f.with_suffix(".gz"), index=False)
        f.with_suffix(".gz").replace(p)
        with LOCK:
            SEEN["spent"] += seconds
    d = pd.read_csv(p).sort_values("steps")
    both, tail = (np.log10(np.maximum(x / d["range"], 1e-16)) for x in (np.minimum(d.nash_conv, d.nash_conv_last), d.nash_conv_last))
    row = dict(j, nodes=d.nodes.iloc[0], sequences=d.sequences.iloc[0], end=both.iloc[-1], tail=tail.iloc[-1], steps=d.steps.iloc[-1])
    row |= {f"to{k}": d.steps[both <= -k].min() for k in (6, 9, 11)}
    if "most" in j:
        row["end50"] = both[d.steps <= STEPS].iloc[-1]
        row["stuck50"] = bool(row["end50"] > SOLVED)
    if "over" in j:
        whole = both + np.log10(d["range"] / d.full)
        row |= dict(full=d.full.iloc[0], end_full=whole.iloc[-1], to11_full=d.steps[whole <= -11].min(), stuck_full=bool(whole.iloc[-1] > SOLVED))
    return row | dict(seconds=d.seconds.iloc[0], stuck=j["rule"] != "cfr" and bool(row["end"] > SOLVED), settles=bool(row["tail"] <= -12) if j["rule"] == "cfr" else None)


def run(what, jobs):
    """The rows of all jobs, or None if it had to stop"""
    (G.HOME / "parts").mkdir(parents=True, exist_ok=True)
    now, hours = training() or 0.0, HOURS.get(what, 1.0)
    if now > 24.7 and not all(part(j).exists() for j in jobs):
        print(f"training at {now:.1f} s an iteration: not started")
        return None
    start = time.time()
    with ThreadPoolExecutor(min(JOBS, room())) as pool:
        rows = list(pool.map(lambda j: one(j, hours), jobs))
    done = [r for r in rows if r]
    d = pd.DataFrame(done)
    print(f"{what}: {len(done)} of {len(jobs)} runs, {time.time() - start:.0f} s, {SEEN['spent'] / 3600:.3f} core-hours new, {d.seconds.sum() / 3600 if done else 0:.3f} in all; "
          f"training at {training() or 0:.1f} s", flush=True)
    if len(done) < len(jobs):
        print(f"STOPPED EARLY: training was at {SEEN['now']:.1f} s an iteration, {SEEN['spent'] / 3600:.2f} core-hours used (limit {hours})")
        return None
    return d


def write(d, name, key=("game", "set", "n", "e", "copy", "rule")):
    """Rows of other games already in the file stay"""
    f = RESULTS / name
    if f.exists():
        d = pd.concat([pd.read_csv(f), d], ignore_index=True).drop_duplicates(list(key), keep="last")
    d.to_csv(f, index=False)


def cured(d):
    return d.to11 <= 10_000


def verdict(d):
    """One set of copies (amendment 2): stuck, cured or between"""
    return "stuck" if d.stuck.mean() > 0.5 else "cured" if cured(d).mean() > 0.5 else "between"


def sturdy(games):
    d = run("sturdy", [job(g, "same", k) for g in games for k in range(101, 121)] + [job(g, "rules", k, e=e) for g in games for e in (0.01, 0.05) for k in range(1, 21)])
    if d is None:
        return 1
    write(d, "t36-sturdy.csv.gz")
    for (g, e), x in d.groupby(["game", "e"], sort=False):
        print(f"{g}  {f'rules changed by {e:.0%}' if e else 'unchanged':22s} stuck {x.stuck.sum():2d} of {len(x)}, solved by 10,000 {cured(x).sum():2d}; "
              f"end: quartiles {' '.join(f'{q:.1f}' for q in x.end.quantile([0.25, 0.5, 0.75]))}; "
              f"median to 1e-6 {x.to6.fillna(np.inf).median():.0f}, to 1e-9 {x.to9.fillna(np.inf).median():.0f}, to 1e-11 {x.to11.fillna(np.inf).median():.0f}; {x.seconds.mean():.1f} s a run")
        if not e:
            seen = Counter(verdict(x.iloc[list(c)]) for c in itertools.combinations(range(len(x)), 3))
            print(f"    three unchanged copies look: {', '.join(f'{k} {v / sum(seen.values()):.1%}' for k, v in seen.most_common())}")
    return 0


def first(g, some):
    """The jobs of `down` before it is known which removals need copies 4 and 5"""
    return [job(g, "down", k, rule, **r) for r in some for k, rule in ((1, "UCF"), (2, "UCF"), (3, "UCF"), (1, "R/sparse"), (1, "cfr"))]


def down(games):
    jobs = [x for g in games for x in first(g, [dict(n=0, kind="nothing", what="nothing"), *G.chosen(g)])]
    d = run("down", jobs)
    if d is None:
        return 1
    u = d[d.rule == "UCF"]
    split = [k for k, x in u.groupby(["game", "n", "kind", "what"], sort=False) if cured(x).any() and x.stuck.any()]
    if split:
        more = run("down", [job(g, "down", k, n=n, kind=kind, what=what) for g, n, kind, what in split for k in (4, 5)])
        if more is None:
            return 1
        d = pd.concat([d, more], ignore_index=True)
    write(d, "t36-down.csv.gz")
    print(f"{len(split)} removals needed copies 4 and 5")
    v = d[d.rule == "UCF"].groupby(["game", "kind", "n"], sort=False)[["stuck", "to11"]].apply(verdict).rename("UCF").reset_index()
    print(v.groupby(["game", "kind"], sort=False).UCF.value_counts().unstack(fill_value=0).to_string())
    return 0


def cost(games):
    """Times one removal of each kind; copies 4 and 5 are counted once for none and once for all"""
    some = {g: list({r["kind"]: r for r in reversed(G.chosen(g))}.values()) for g in games}
    d = run("cost", [x for g in games for x in first(g, some[g]) if x["copy"] == 1])
    if d is None:
        return 1
    for g in games:
        t = d[d.game == g].pivot_table(index="kind", columns="rule", values="seconds")
        t["number"] = pd.Series(Counter(r["kind"] for r in G.chosen(g)))
        least = (t.number * (3 * t.UCF + t["R/sparse"] + t.cfr)).sum() / 3600
        print(f"\n{g}: seconds a run\n{t.round(2).to_string()}\n{t.number.sum()} removals: {least:.2f} core-hours, {least + (t.number * 2 * t.UCF).sum() / 3600:.2f} if all needed copies 4 and 5")
    return 0


def folds(games, copies=range(1, 6)):
    d = run("fold", [job(g, s, k) for g in games for s in ("folded", "unfolded") for k in copies])
    if d is None:
        return 1
    write(d, "t36-fold.csv")
    print(d[["game", "set", "copy", "nodes", "end", "steps", "to6", "to9", "to11", "seconds"]].round(2).to_string(index=False))
    print(d.groupby(["game", "set"], sort=False).agg(runs=("end", "size"), stuck=("stuck", "sum"), by10000=("to11", lambda x: (x <= 10_000).sum()), seconds=("seconds", "mean")).round(2).to_string())
    return 0


def loss(_):
    def jobs(game, rules, copies=range(1, 6), kind="all", over=LEDUC): return [job(game, "loss", k, rule, kind=kind) | dict(over=over) for rule in rules for k in copies]
    size = {m: MISTAKE.format(m, 1) if m else LEDUC for m in (0, 1, 2, 4, 7, 10, 15, 30, 100)}
    todo = [x for g in size.values() for x in jobs(g, ["UCF", "R/sparse", "RSHALF", "no pace"])]
    todo += [x for m in (0, 15, 100) for x in jobs(size[m], [f"{r} cut {f}" for r in ("UCF", "R/sparse") for f in ("0.1", "0.01")])]
    todo += jobs(SIGNAL, ["UCF", "UCF cut 0.1", "UCF cut 0.01"], (1, 2, 3), over=SIGNAL)
    todo += [x for q in (0.25, 0.5, 0.75) for x in jobs(MISTAKE.format(15, q), ["UCF"])]
    todo += [x for kind in ("P1 without", "P2 without") for x in jobs(size[15], ["UCF"], kind=kind)]
    d = run("loss", todo)
    if d is None:
        return 1
    write(d, "t36-loss.csv.gz", ("game", "kind", "copy", "rule"))
    def middle(x): return x.fillna(np.inf).median()
    t = d.groupby(["game", "kind", "rule"], sort=False).agg(runs=("end", "size"), to6=("to6", middle), to9=("to9", middle), to11=("to11", middle), end=("end", "median"), by10000=("to11", lambda x: (x <= 10_000).sum()),
                                                            stuck=("stuck", "sum"), end_full=("end_full", "median"), by10000_full=("to11_full", lambda x: (x <= 10_000).sum()), stuck_full=("stuck_full", "sum"), seconds=("seconds", "mean"))
    print(t.round(2).to_string())
    return 0


def fix(_):
    import t36_fix
    return t36_fix.runs()


def tie(_):
    import t36_traits as T
    n = {r["what"]: r["n"] for r in G.removals(SIGNAL)}
    print("wide gap under 1e-5:", *(f"{a} of {G.spoken(G.walked(SIGNAL).labels[i])}: {gap:.3g}" for i, a, gap in close(SIGNAL)), sep="\n    ")
    five = [("nothing", 0), ("tie gone", n[NEAR]), ("close gone", 0), ("tie worse", 0), ("unused", n["all unused actions"])]
    d = run("tie", [job(SIGNAL, "tie", k, rule, kind=kind, n=m) | dict(most=200_000) for kind, m in five for rule in ("UCF", "R/sparse") for k in range(1, 6)])
    if d is None:
        return 1
    write(d, "t36-tie.csv.gz", ("game", "kind", "copy", "rule"))
    def middle(x): return x.fillna(np.inf).median()
    print(d.groupby(["kind", "rule"], sort=False).agg(sequences=("sequences", "first"), to6=("to6", middle), to9=("to9", middle), to11=("to11", middle), end50=("end50", "median"), stuck50=("stuck50", "sum"),
                                                      end=("end", "median"), stuck=("stuck", "sum"), seconds=("seconds", "mean")).round(2).to_string())
    rows, f = [], G.temp("traits")
    for kind, m in five:
        r = tree(job(SIGNAL, "tie", None, kind=kind, n=m))
        rows.append(dict(kind=kind, **T.traits(r.save(f), G.HOME / "tie", span=r.range)))
        f.unlink()
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "t36-tie-traits.csv", index=False)
    print(t[["kind", "seqs1", "seqs2", "wide_F1", "wide_F2", "wide_F1_unclear", "wide_F2_unclear", "wide_gap", "wide_under6", "wide_under5", "wide_ties", "wide_played1", "wide_played2", "wide_dim1", "wide_dim2", "wide_share", "wide_nc"]].T.to_string())
    return 0


if __name__ == "__main__":
    G.idle()
    stages = {"sturdy": sturdy, "down": down, "cost": cost, "fold": folds, "fold20": lambda games: folds(games, range(101, 121)), "loss": loss, "tie": tie, "fix": fix}
    if sys.argv[1:] not in (["loss"], ["tie"], ["fix"]) and (len(sys.argv) < 3 or sys.argv[1] not in stages):
        sys.exit(__doc__)
    held = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}
    if held & set(sys.argv[2:]) and "--held" not in sys.argv:
        sys.exit("a held-back game: only with --held, after the first report")
    sys.exit(stages[sys.argv[1]]([g for g in sys.argv[2:] if g != "--held"]))
