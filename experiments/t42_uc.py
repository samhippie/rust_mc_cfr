"""Topic 42: UC, which is UCF without the exemption from its cap (pacecap:100 in place of pacecap:100:0.001), against UCF's stored runs

    python experiments/t42_uc.py check    UCF again: 6 of topic 17's runs and one of topic 33's large ones, against the stored rows, bit for bit
    python experiments/t42_uc.py a        UC on the 596 games of topic 17's screen, copy 1, 5,000 iterations         -> results/t42-a.csv.gz
    python experiments/t42_uc.py b        UC on its 127 confirmed games, copies 2 and 3, 50,000 iterations           -> results/t42-b.csv.gz
    python experiments/t42_uc.py c        UC on the 60 games of its `missed`, copies 2 and 3, 50,000                 -> results/t42-c.csv.gz
    python experiments/t42_uc.py cost     UCF again and timed on SOME of the runs of b and c where the rules differ in time, and on SOME of the rest
    python experiments/t42_uc.py large    step 2: UC on topic 33's four large games, copies 11 to 15                 -> results/t42-large.csv.gz
    python experiments/t42_uc.py gather   the runs of `large` that are finished, put together without starting any    -> results/t42-large.csv.gz
    python experiments/t42_uc.py tables   a, b, c and, once it is there, step 2                                      -> results/t42-pairs.csv, t42-tables.md
    python experiments/t42_uc.py list     every stage's jobs, counted; runs nothing

Definitions: research_topics_3/42-does-ucf-need-its-exemption.md in claude-scratch, "Amendments before the runs". The four held-back games are in no list and
no table. Copies, scores and game lists are t17_runs' own. Parts are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t42, so a stopped stage goes on where it was.

THE WORDS. Level: log10 of the better of the answer's and the last iterate's NashConv over the payoff range, not below -13. Solved: a level of -11 or less at
the budget. Checkpoints: the 16 up to 5,000 or 22 up to 50,000 that `lab run` writes (POINTS); a run's row is the first iteration at or past one, for the restart
checks count too. The rules DIFFER at a checkpoint if the iteration or either NashConv there isn't the same number. They are the same rule until the exemption
is used, so a difference shows it was used before. DECIDED: the first checkpoint where either rule's level is -11 or less, the last one if there is none. IN TIME:
they differ at the decided checkpoint.

t42-a, b, c.csv.gz, a row a run and checkpoint, as topic 17's files: game, seed (the copy), rule, steps, nash_conv (the answer), nash_conv_last (the last
iterate), range (of the payoffs), wall (seconds for the run, writing the tree included).

t42-pairs.csv, a row a run: part (a, b, c), game, family, nodes, seed (the copy); differ: 1 if the rules differ anywhere, from: the first checkpoint where they do;
decided; in_time: 1 or 0; ucf, uc: the levels at the budget; ucf_solved, uc_solved: the first checkpoint at -11 or less, empty if none; ucf_cpu, uc_cpu: processor
seconds of the run, empty where UCF wasn't run again; ucf_N, uc_N: the levels at checkpoint N.

t42-large.csv.gz, a row a run and checkpoint: game, copy, `lab run`'s own steps, touches, seconds, nash_conv and nash_conv_last, and range (of the payoffs).
Checkpoints every 250 iterations and `lab run`'s own; a run ends at the first one with a NashConv under 1e-12 in payoff units, which is what solved means there.
"""

import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ["JOBS"] = str(min(10, int(os.environ.get("JOBS", 10))))          # before the imports: t34_runs reads it

import numpy as np
import pandas as pd

import t17_runs as T
import t33_large
import t34_runs
from t34_runs import RESULTS, room, training
from t36_games import idle
from t37_rare import processor

HOME = T.HOME = t34_runs.HOME.parent / "t42"
START, t34_runs.LIMIT = 25.0, 25.6                                          # seconds an iteration of the training: nothing starts above the one, fewer processes above the other
T.RULES["UC"] = T.RULES["UCF"].replace("/pacecap:100:0.001/", "/pacecap:100/")
assert T.RULES["UC"] != T.RULES["UCF"]
HELD = {"signal:seed=4448", "leduc:bets=2-2+noise:0.03:8029", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}
SCREEN = (5000, "1000,5000")                                                # as t17_runs' screen; its LONG for the rest
WHERE = {"a": "screen", "b": "confirm", "c": "missed"}                      # UCF's stored runs
SHORT = [1, 2, 3, 6, 10, 18, 32, 56, 100, 178, 316, 562, 1000, 1778, 3162, 5000]
POINTS = {"a": SHORT, "b": SHORT + [5623, 10_000, 17_783, 20_000, 31_623, 50_000]}
POINTS["c"] = POINTS["b"]
SOME = 20
MATCHES = Path("C:/Users/Sam/repos/pokesim-learner/learn/t1h2-3v3.txt")      # read only: the ML session's matches, a line each when it is over
MOST, SLOW, HOURS = 2, 120, 5                                               # step 2: runs at a time (six made the matches 166 and 182 s instead of 114), a match's seconds above which there is one fewer, core-hours
FAMILIES = ["signal", "duel", "leduc"]
GOING = []                                                                  # the lab processes under way, for t42_beside.py


# ---------------------------------------------------------------- jobs


def allowed(games):
    """The one place where the held-back games go"""
    return [g for g in games if g not in HELD]


def jobs(what, rule="UC"):
    if what == "large":
        return [(g, k, rule) for g in sorted(allowed(t33_large.BIG4), key=lambda g: -t33_large.BIG4[g]) for k in t33_large.COPIES]
    if what == "a":
        names, copies, how = T.games().sort_values("nodes", ascending=False).game, [1], SCREEN
    else:
        names, copies, how = T.confirmed().index if what == "b" else pd.read_csv(RESULTS / "t17-missed.csv.gz").game.unique(), (2, 3), T.LONG
    out = [(g, k, [rule], *how) for g in allowed(names) for k in copies]
    assert len(out) == {"a": 596, "b": 254, "c": 120}[what]
    return out


def stored(what):
    """UCF's runs from topic 17"""
    d = pd.read_csv(RESULTS / f"t17-{WHERE[what]}.csv.gz")
    return d[(d.rule == "UCF") & d.game.isin([j[0] for j in jobs(what)])].reset_index(drop=True)


def timed(args, to=None, **how):
    """subprocess.run as T.one calls it; the run's processor seconds go to the file `to`, or beside T.one's part"""
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=how["creationflags"])
    GOING.append(p)
    said = p.communicate()
    GOING.remove(p)
    (to or HOME / "cpu" / f"{Path(args[args.index('--games') + 1]).stem}.txt").write_text(str(processor(p)))
    return subprocess.CompletedProcess(args, p.returncode, *said)


T.subprocess = SimpleNamespace(run=timed)


def cpu(job):
    f = HOME / "cpu" / f"{T.hashlib.sha256(repr(job).encode()).hexdigest()[:20]}.txt"      # T.one's name for the part
    return float(f.read_text()) if f.exists() else np.nan


def one(job):
    assert job[0].split("+scale:")[0] not in HELD
    return T.one(job) if len(job) == 5 else large(job)


def large(job):
    """A run of topic 33's test as topic 20 ran UCF: a checkpoint every 250 iterations, the end at the first one under 1e-12"""
    game, k, rule = job
    part, steps = HOME / "large" / f"{rule}-{list(t33_large.BIG4).index(game)}-{k}.csv", t33_large.BIG4[game]
    if not part.exists():
        out = part.with_suffix(".tmp")
        out.unlink(missing_ok=True)
        p = timed([T.LAB, "run", "--jobs", "1", "--games", t33_large.scaled(game, k), "--algos", T.RULES[rule], "--est", "full", "--steps", str(steps), "--out", str(out),
                        "--at", ",".join(map(str, range(250, steps + 1, 250))), "--stop", "1e-12"], part.with_suffix(".cpu"), creationflags=0x40)
        if p.returncode:
            raise RuntimeError(f"{job}: {p.stderr[-400:]}")
        out.replace(part)
        print(f"  {rule} {game} {k}: ended at {pd.read_csv(part).steps.max()}, {float(part.with_suffix('.cpu').read_text()):.0f} s", flush=True)
    return pd.read_csv(part).assign(game=game, copy=k)


def stage(what, todo, per=8):
    """In blocks of `per` jobs a process, with a look at the training before each"""
    for d in ("parts", "trees", "cpu", "large"):
        (HOME / d).mkdir(parents=True, exist_ok=True)
    while (now := training()) and now > START:
        print(f"training at {now:.1f} s an iteration: not starting yet", flush=True)
        time.sleep(110)
    start, rows, total = time.time(), [], len(todo)
    while todo:
        n = room()
        block, todo = todo[:per * n], todo[per * n:]
        with ThreadPoolExecutor(n) as pool:
            rows += pool.map(one, block)
        print(f"  {what}: {len(rows)} of {total} done, {time.time() - start:.0f} s, {n} at a time, training at {training() or 0:.1f} s", flush=True)
    return pd.concat(rows, ignore_index=True)


def matches():
    """The seconds each of the ML session's matches took"""
    return [int(x) for x in re.findall(r"(\d+)s\)$", MATCHES.read_text(encoding="utf-8"), re.M)]


def beside(todo):
    """Step 2's stage: at most MOST runs at a time, one fewer after every match above SLOW seconds that ran mostly beside ours. Starts nothing more once none are
    left, once a new training writes its log, or once the runs have taken HOURS; says whether all are done"""
    start, seen, limit, going = time.time(), len(matches()), MOST, {}
    spent = lambda: sum(float(f.read_text()) for f in (HOME / "large").glob("*.cpu")) + sum(time.time() - t for t in going.values())      # noqa: E731
    with ThreadPoolExecutor(MOST) as pool:
        while todo or going:
            for f in [f for f in going if f.done()]:
                del going[f]
                f.result()
            if len(now := matches()) > seen:
                seen, most = len(now), time.time() - now[-1] / 2 >= start
                limit -= most and now[-1] > SLOW
                print(f"  {time.strftime('%H:%M:%S')} match of {now[-1]} s, {'mostly' if most else 'less than half'} beside ours, {len(going)} going, {limit} at most from here", flush=True)
            why = "no runs left beside the matches" if limit <= 0 else "a new training" if any(time.time() - p.stat().st_mtime < 300 for p in t34_runs.LOGS.glob("*/log.jsonl")) else \
                f"over {HOURS} core-hours" if spent() > 3600 * HOURS else ""
            if todo and why:
                print(f"  stopped before {len(todo)} runs: {why}", flush=True)
                return False
            if todo and len(going) < limit:
                going[pool.submit(one, todo.pop(0))] = time.time()
            time.sleep(2)
    return True


def span(game):
    """The payoff range"""
    tree = HOME / "trees" / "range.tree"
    out = T.t21_half.copy(game, 0, tree)
    tree.unlink()
    return out


def gather():
    """The finished runs of step 2"""
    d = pd.concat([one(j) for j in jobs("large") if (HOME / "large" / f"{j[2]}-{list(t33_large.BIG4).index(j[0])}-{j[1]}.csv").exists()], ignore_index=True)
    d["range"] = d.game.map({g: span(g) for g in d.game.unique()})
    save(d[["game", "copy", "steps", "touches", "seconds", "nash_conv", "nash_conv_last", "range"]], "t42-large.csv.gz")
    print(f"large: {d.groupby(['game', 'copy']).ngroups} of {len(jobs('large'))} runs, {sum(float(f.read_text()) for f in (HOME / 'large').glob('UC-*.cpu')) / 3600:.2f} core-hours")


def save(d, name):
    d.to_csv(RESULTS / name, index=False, compression=dict(method="gzip", mtime=0))


# ---------------------------------------------------------------- the check


def check():
    """From topic 17: in each family the confirmed game of middle size among those UCF solves in the copy, and among those it doesn't; copies 2 and 3 in turn"""
    old = pd.concat([stored("b"), stored("c")])
    x, todo = T.at(stored("b"), 50_000).UCF.unstack("seed"), []
    size = T.games().set_index("game")
    for f in FAMILIES:
        for k, solved in ((2, True), (3, False)):
            g = x.index[(size.family.reindex(x.index) == f) & ((x[k] <= T.SOLVED) == solved)]
            g = size.nodes.reindex(g).sort_values(kind="stable").index
            todo.append((g[len(g) // 2], k, ["UCF"], *T.LONG))
    new, bad = stage("check", todo), 0
    new.to_csv(HOME / "check.csv", index=False)                             # read twice, as the stored rows were
    new, key = pd.read_csv(HOME / "check.csv"), ["steps", "nash_conv", "nash_conv_last", "range"]
    for g, k, *_ in todo:
        a, b = (d[(d.game == g) & (d.seed == k)] for d in (new, old))
        same = len(a) == len(b) == 22 and (a[key].values == b[key].values).all()
        bad += not same
        print(f"{'same' if same else 'DIFFERENT'}: {g} copy {k}, {len(a)} checkpoints, level {T.level(b).iloc[-1]:.1f}")
    game = "leduc:ranks=10:independent=1"
    a, b = stage("check, large", [(game, 11, "UCF")]), t33_large.stored()
    b, key = b[(b.game == game) & (b["copy"] == 11)], ["steps", "touches", "nash_conv", "nash_conv_last"]
    same = len(a) == len(b) and (a[key].values == b[key].values).all()
    print(f"{'same' if same else 'DIFFERENT'}: {game} copy 11, {len(a)} checkpoints, ended at {a.steps.max()}; {a.seconds.max():.0f} s, stored {b.seconds.max():.0f} s")
    sys.exit(bool(bad) or not same)


# ---------------------------------------------------------------- pairs


def rows(d, what):
    """A run's checkpoints side by side: the level, and what `differ` compares"""
    d = d.assign(point=d.groupby(["game", "seed"]).cumcount(), level=T.level(d))
    assert (d.groupby(["game", "seed"]).size() == len(POINTS[what])).all()
    d["point"] = np.array(POINTS[what])[d.point]
    assert ((d.steps >= d.point) & (d.steps < d.point + 6)).all()
    return d.set_index(["game", "seed", "point"])[["level", "steps", "nash_conv", "nash_conv_last", "range"]].unstack("point")


def first(yes):
    """The first checkpoint that is true, NaN if none is"""
    return yes.idxmax(axis=1).astype(float).where(yes.any(axis=1))


def pairs(what):
    new, old = rows(pd.read_csv(RESULTS / f"t42-{what}.csv.gz"), what), rows(stored(what), what)
    old = old.reindex(new.index)
    assert len(new) == len(jobs(what)) and (new["range"] == old["range"]).all(axis=None)
    differ = (new["steps"] != old["steps"]) | (new["nash_conv"] != old["nash_conv"]) | (new["nash_conv_last"] != old["nash_conv_last"])
    done = (new["level"] <= T.SOLVED) | (old["level"] <= T.SOLVED)
    decided = first(done).fillna(POINTS[what][-1]).astype(int)
    d = pd.DataFrame({"differ": differ.any(axis=1).astype(int), "from": first(differ), "decided": decided, "in_time": [int(differ.loc[i, p]) for i, p in decided.items()],
                      "ucf": old["level"].iloc[:, -1], "uc": new["level"].iloc[:, -1], "ucf_solved": first(old["level"] <= T.SOLVED), "uc_solved": first(new["level"] <= T.SOLVED)})
    how = SCREEN if what == "a" else T.LONG
    for r in ("UCF", "UC"):
        d[f"{r.lower()}_cpu"] = [cpu((g, int(k), [r], *how)) for g, k in d.index]
    d = d.join(old["level"].add_prefix("ucf_")).join(new["level"].add_prefix("uc_")).reset_index()
    g = T.games().set_index("game")
    d.insert(0, "part", what)
    d.insert(2, "family", g.family.reindex(d.game).values)
    d.insert(3, "nodes", g.nodes.reindex(d.game).values)
    return d


def cost():
    """The jobs of `cost`: UCF on runs of b and c drawn at random, SOME that differ in time and SOME of the rest"""
    d = pd.concat([pairs("b"), pairs("c")])
    return [(g, k, ["UCF"], *T.LONG) for _, x in d.groupby("in_time") for g, k in x.sample(min(SOME, len(x)), random_state=42)[["game", "seed"]].values.tolist()]


# ---------------------------------------------------------------- tables


def grid(head, lines):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, x)) + " |" for x in lines), ""]


def sign(n, m):
    """Two-sided sign test"""
    return min(1.0, 2 * sum(math.comb(n + m, i) for i in range(min(n, m) + 1)) / 2 ** (n + m))


def four(a, b):
    """Solved by both, only by the first, only by the second, by neither, and the sign test"""
    n, m = (a & ~b).sum(), (~a & b).sum()
    return [(a & b).sum(), n, m, (~a & ~b).sum(), f"{sign(n, m):.2g}"]


def spread(x):
    q = x.quantile([.5, .25, .75, 0, 1]).values if len(x) else [np.nan] * 5
    return [len(x), f"{q[0]:+.2f}", f"{q[1]:+.2f} to {q[2]:+.2f}", f"{q[3]:+.2f} to {q[4]:+.2f}", f"{(x < 0).sum()} / {(x > 0).sum()}"]


def by_family(d):
    return [(f, d[d.family == f]) for f in FAMILIES] + [("all", d)]


def section(what, d):
    """One part of step 1"""
    unsolved = lambda x: x[(x.uc > T.SOLVED) & (x.ucf > T.SOLVED)]           # noqa: E731
    differ, in_time, last = d[d.differ == 1], d[d.in_time == 1], POINTS[what][-1]
    out = [f"## {what}: {len(d)} runs, {d.game.nunique()} games, {last:,} iterations", ""]
    if not d.differ.any():
        return out + [f"The exemption is never used here: the rules' runs are the same at every checkpoint. Both solve {(d.uc <= T.SOLVED).sum()} of {len(d)}.", ""]
    out += ["Solved at the budget, and in how many runs the exemption shows.", ""]
    lines = []
    for f, x in by_family(d):
        u, c = (x.ucf <= T.SOLVED).sum(), (x.uc <= T.SOLVED).sum()
        lines.append([f, len(x), f"{u} ({u / len(x):.1%})", f"{c} ({c / len(x):.1%})", f"{c - u:+d}", f"{100 * (c - u) / len(x):+.1f}", x.differ.sum(), x.in_time.sum()])
    out += grid(["Family", "Runs", "UCF solves", "UC solves", "UC - UCF, runs", "Points", "Differ", "Differ in time"], lines)

    out += ["Pairs: the runs where the rules differ.", ""]
    lines = [[f"{name}: {f}", len(y), *four(y.uc <= T.SOLVED, y.ucf <= T.SOLVED)] for name, x in (("in time", in_time), ("anywhere", differ)) for f, y in by_family(x)]
    if what == "b":
        g = d.assign(uc=d.uc <= T.SOLVED, ucf=d.ucf <= T.SOLVED).groupby("game")[["uc", "ucf"]].sum()
        n, m = (g.uc > g.ucf).sum(), (g.uc < g.ucf).sum()
        lines.append(["by game: more copies solved", len(g), "", n, m, "", f"{sign(n, m):.2g}"])
        x = d.pivot(index="game", columns="seed", values=["ucf", "uc"])
        for r in ("ucf", "uc"):
            lines.append([f"control, all games: {r.upper()} copy 2 (as UC) against copy 3 (as UCF)", len(x), *four(x[r][2] <= T.SOLVED, x[r][3] <= T.SOLVED)])
    out += grid(["Runs", "Number", "Both solve", "Only UC", "Only UCF", "Neither", "Sign test p"], lines)

    out += ["Difference in level, UC - UCF, where neither solves (negative: UC is closer).", ""]
    lines = [[f"in time: {f}", *spread(y.uc - y.ucf)] for f, x in by_family(in_time) for y in [unsolved(x)]]
    if what == "b":
        y = x["ucf"][(x["ucf"] > T.SOLVED).all(axis=1)]
        lines.append(["control: UCF copy 2 - copy 3", *spread(y[2] - y[3])])
    out += grid(["Runs", "Number", "Median", "Quartiles", "Range", "Below / above 0"], lines)

    out += ["On the way: solved by a checkpoint, and the median level there.", ""]
    lines = []
    for p in [1000, 5000, 20_000, 50_000]:
        if p <= last:
            u, c = d[f"ucf_{p}"], d[f"uc_{p}"]
            i = d.in_time == 1
            lines.append([f"{p:,}", (u <= T.SOLVED).sum(), (c <= T.SOLVED).sum(), f"{u.median():.2f}", f"{c.median():.2f}", (u[i] <= T.SOLVED).sum(), (c[i] <= T.SOLVED).sum(), f"{u[i].median():.2f}", f"{c[i].median():.2f}"])
    out += grid(["Checkpoint", "All runs: UCF solved", "UC", "UCF level", "UC", "In time: UCF solved", "UC", "UCF level", "UC"], lines)
    y = in_time[(in_time.uc <= T.SOLVED) & (in_time.ucf <= T.SOLVED)]
    place = {p: i for i, p in enumerate(POINTS[what])}
    late = y.uc_solved.map(place) - y.ucf_solved.map(place)
    out += [f"Runs that differ in time and that both solve: {len(y)}. UC gets there {(late < 0).sum()} times at an earlier checkpoint, {(late == 0).sum()} at the same, {(late > 0).sum()} at a later one "
            f"(by {', '.join(f'{int(n)}: {c}' for n, c in late.value_counts().sort_index().items()) or 'none'}).", ""]
    for r in ("ucf", "uc"):
        lost = d[d[f"{r}_solved"].notna() & (d[r] > T.SOLVED)]
        out += [f"{r.upper()}: solved at an earlier checkpoint and not at the budget: {len(lost)}" + "".join(f"; `{g}` {k}" for g, k in lost[["game", "seed"]].values) + ".", ""]

    x = d[(d.uc <= T.SOLVED) != (d.ucf <= T.SOLVED)].sort_values(["family", "game", "seed"])
    out += [f"Solved by one rule only: {len(x)}.", ""]
    out += grid(["Game", "Copy", "Nodes", "UCF", "UC", "Differ from", "UCF solved at", "UC solved at"],
                [[f"`{r.game}`", r.seed, r.nodes, f"{r.ucf:.2f}", f"{r.uc:.2f}", *("" if pd.isna(v) else int(v) for v in (r["from"], r.ucf_solved, r.uc_solved))] for _, r in x.iterrows()])
    return out


def large_pairs():
    """Step 2, a row a run. Solved here is topic 33's measure: a NashConv under 1e-12 in payoff units, where the run ends"""
    new, old = pd.read_csv(RESULTS / "t42-large.csv.gz"), t33_large.stored()
    ends, key, out = {"ucf": t33_large.ends(old), "uc": t33_large.ends(new)}, ["steps", "nash_conv", "nash_conv_last"], []
    for g, k, _ in jobs("large"):
        a, b = (d[(d.game == g) & (d["copy"] == k)].reset_index(drop=True) for d in (new, old))
        if a.empty:                                                          # not run yet
            continue
        n, r = min(len(a), len(b)), a["range"][0]
        points = np.array(sorted({*POINTS["b"][:-6], 5623, 17_783, 31_623, 56_234, *range(250, t33_large.BIG4[g] + 1, 250)}))
        for d in (a, b):
            assert ((d.steps >= points[:len(d)]) & (d.steps < points[:len(d)] + 6)).all()
            assert (d[key[1:]].min(axis=1)[:-1] >= 1e-12).all()              # so the decided checkpoint is the last one both have
        other = (a[key][:n] != b[key][:n]).any(axis=1).values
        assert len(a) == len(b) or other[-1]
        row = dict(game=g, copy=k, differ=other.any(), since=points[other.argmax()] if other.any() else np.nan, in_time=other[-1])
        for name, d in (("ucf", b), ("uc", a)):
            e, level = ends[name].loc[(g, k)], T.level(d.assign(range=r))
            row |= {f"{name}_end": e.end, f"{name}_score": e.score, f"{name}_solved": e.solved, f"{name}_level": level.iloc[-1], f"{name}_near": points[(level <= T.SOLVED).values.argmax()] if (level <= T.SOLVED).any() else np.nan}
        out.append(row)
    return pd.DataFrame(out)


def section_large(d):
    whole = lambda v: "" if pd.isna(v) else f"{int(v):,}"                    # noqa: E731
    ratio = lambda x: f"{np.exp(np.log(x.uc_end.astype(float) / x.ucf_end.astype(float)).mean()):.2f}" if len(x) else ""  # noqa: E731
    left = [f"`{g}` {k}" for g, k, _ in jobs("large") if not ((d.game == g) & (d["copy"] == k)).any()]
    out = ["## Step 2: topic 33's four large games, copies 11 to 15", "", *([f"**Not complete:** {len(d)} of {len(d) + len(left)} runs. Not run: {', '.join(left)}.", ""] if left else []), "Solved: a NashConv under 1e-12 in payoff units at some checkpoint, where the run then ends (topic 33's measure). Score: log10 of the better NashConv at the "
           "end, not below -12. Near: the first checkpoint at 1e-11 of the payoff range or better. Differ from, in time: as above, with this measure of solved.", ""]
    out += grid(["Game", "Copy", "Ended: UCF", "UC", "Solved: UCF", "UC", "Score: UCF", "UC", "Near: UCF", "UC", "Differ from", "In time"],
                [[f"`{r.game}`", r["copy"], whole(r.ucf_end), whole(r.uc_end), *("yes" if x else "no" for x in (r.ucf_solved, r.uc_solved)), f"{r.ucf_score:.1f}", f"{r.uc_score:.1f}", whole(r.ucf_near), whole(r.uc_near),
                  whole(r.since), "yes" if r.in_time else "no"] for _, r in d.iterrows()])
    out += ["Per game. Behind: UC's median score minus UCF's, in orders. Time: iterations to the end, UC over UCF, geometric mean of the pairs.", ""]
    lines = []
    for g, x in [(f"`{g}`", d[d.game == g]) for g in d.game.unique()] + [("all", d)]:
        score = ["", "", ""] if g == "all" else [f"{x.ucf_score.median():.1f}", f"{x.uc_score.median():.1f}", f"{x.uc_score.median() - x.ucf_score.median():+.1f}"]
        lines.append([g, len(x), x.ucf_solved.sum(), x.uc_solved.sum(), x.ucf_near.notna().sum(), x.uc_near.notna().sum(), *score, x.differ.sum(), x.in_time.sum(), ratio(x), ratio(x[x.differ])])
    out += grid(["Game", "Runs", "Solved: UCF", "UC", "Near: UCF", "UC", "Median score: UCF", "UC", "Behind", "Differ", "Differ in time", "Time", "Time, those that differ"], lines)
    out += ["Pairs: the runs where the rules differ.", ""]
    lines = [[f"{name}, {measure}", len(x), *four(a, b)] for name, x in (("in time", d[d.in_time]), ("anywhere", d[d.differ]))
             for measure, a, b in (("solved", x.uc_solved, x.ucf_solved), ("near", x.uc_near.notna(), x.ucf_near.notna()))]
    out += grid(["Runs", "Number", "Both", "Only UC", "Only UCF", "Neither", "Sign test p"], lines)
    x = d[d.differ & d.uc_solved & d.ucf_solved]
    out += [f"Where they differ and both solve ({len(x)}): UC ends earlier {(x.uc_end < x.ucf_end).sum()} times, at the same checkpoint {(x.uc_end == x.ucf_end).sum()}, later {(x.uc_end > x.ucf_end).sum()}; time {ratio(x)}.", ""]
    x = d[(d.uc_solved != d.ucf_solved) | (d.uc_near.notna() != d.ucf_near.notna())]
    out += ["Solved or near by one rule only: " + ("; ".join(f"`{r.game}` {r['copy']}: level UCF {r.ucf_level:.1f}, UC {r.uc_level:.1f}" for _, r in x.iterrows()) or "none") + ".", ""]
    x = d[~d.uc_solved & ~d.ucf_solved]
    out += ["Solved by neither: " + ("; ".join(f"`{r.game}` {r['copy']}: level UCF {r.ucf_level:.1f}, UC {r.uc_level:.1f}" for _, r in x.iterrows()) or "none") + ".", ""]
    return out


def afterwards(parts):
    """Added after seeing the outcome: which runs use the exemption"""
    lines = []
    for w in "ab":
        d = parts[w]
        when = d.ucf_solved.map(lambda v: "never" if pd.isna(v) else "by 1,000" if v <= 1000 else "by 5,000" if v <= 5000 else "later")
        size = pd.qcut(d.nodes, 4, labels=["smallest quarter", "second", "third", "largest quarter"])
        for name, by, order in (("family", d.family, FAMILIES), ("nodes", size, size.cat.categories), ("UCF solves it", when, ["by 1,000", "by 5,000", "later", "never"])):
            for v in order:
                x = d[by == v]
                if len(x):
                    lines.append([w, name, v, f"{x.nodes.median():,.0f}", len(x), x.differ.sum(), f"{x.differ.mean():.0%}"])
    return ["## Seen afterwards: which runs use the exemption", "", "Not planned, and looked at once the outcome was known.", "", *grid(["Part", "By", "", "Nodes, median", "Runs", "Differ", "Share"], lines)]


def tables():
    parts = {w: pairs(w) for w in WHERE}
    d = pd.concat(parts.values())
    names = ["part", "game", "family", "nodes", "seed", "differ", "from", "decided", "in_time", "ucf", "uc", "ucf_solved", "uc_solved", "ucf_cpu", "uc_cpu"]
    levels = [f"{r}_{p}" for r in ("ucf", "uc") for p in POINTS["b"]]
    d[names + levels].astype({"from": "Int64", "ucf_solved": "Int64", "uc_solved": "Int64"}).round(6).to_csv(RESULTS / "t42-pairs.csv", index=False)
    out = ["# Topic 42: UCF against UC, the same rule without the exemption from its cap", "", __doc__.split("THE WORDS. ")[1].split("\n\n")[0].replace("\n", " "), ""]
    for w, x in parts.items():
        out += section(w, x)
    if (RESULTS / "t42-large.csv.gz").exists():
        out += section_large(large_pairs())
    out += afterwards(parts)
    out += ["## Cost", "", "Processor seconds a run, medians and sums. UCF only where `cost` ran it again; `both` is about those runs.", ""]
    lines = []
    for w, x in parts.items():
        for name, y in [(n, x[x.in_time == i]) for n, i in (("differ in time", 1), ("the rest", 0)) if (x.in_time == i).any()]:
            z = y[y.ucf_cpu.notna()]
            lines.append([f"{w}: {name}", len(y), f"{y.uc_cpu.median():.2f}", f"{y.uc_cpu.sum():.0f}", len(z), f"{z.ucf_cpu.sum():.0f}", f"{z.uc_cpu.sum():.0f}",
                          f"{np.exp(np.log(z.uc_cpu / z.ucf_cpu).mean()):.3f}" if len(z) else ""])
    out += grid(["Runs", "Number", "UC, median", "UC, sum", "Both timed", "UCF, sum", "UC, sum", "UC / UCF, geometric mean"], lines)
    x = [float(f.read_text()) for f in sorted((HOME / "large").glob("UC-*.cpu"))]
    out += [f"Step 2: {len(x)} runs of UC, {sum(x) / 3600:.2f} core-hours, the first two of them with six going at once, which slowed them down. UCF's seconds there are from another day and another load, so the iterations above are what to compare.", ""]
    (RESULTS / "t42-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    idle()
    if what == "check":
        check()
    elif what in WHERE:
        todo = jobs(what)
        save(stage(what, todo), f"t42-{what}.csv.gz")
        print(f"{what}: {sum(map(cpu, todo)) / 3600:.2f} core-hours")
    elif what == "cost":
        todo = cost()
        d = stage(what, todo)
        d.to_csv(HOME / "cost.csv", index=False)                            # read twice, as the stored rows were
        d = pd.read_csv(HOME / "cost.csv").merge(pd.concat([stored("b"), stored("c")]).drop_duplicates(), on=["game", "seed", "steps", "nash_conv", "nash_conv_last", "range"], how="left")
        print(f"cost: {len(todo)} runs, {sum(map(cpu, todo)) / 3600:.2f} core-hours; {d.rule_y.isna().sum()} of {len(d)} checkpoints not as stored")
    elif what == "tables":
        tables()
    elif what == "large":
        if not beside(jobs(what)):
            sys.exit("not all done")
        gather()
    elif what == "gather":
        gather()
    elif what == "list":
        for w in [*WHERE, "large"]:
            x = jobs(w)
            print(f"{w}: {len(x)} jobs, first {x[0]}, last {x[-1]}")
        print(*jobs("large"), T.RULES["UCF"], T.RULES["UC"], sep="\n")
    else:
        sys.exit(__doc__)
