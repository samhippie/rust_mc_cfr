"""Topic 44, P10: with sampled learning and little work, does a short memory pay?

    python experiments/t44_sampled.py build     compiles t44_sampled.rs to F:                                          (2 seconds)
    python experiments/t44_sampled.py check     sampled regrets and average weights against exact ones, the scoring against t44_memory.py's    (1 minute)
    python experiments/t44_sampled.py gate      amendment 8, both halves; again until "all done"
    python experiments/t44_sampled.py why       a diagnosis of the gate's failed line; changes nothing about the gate         (2 minutes)
    python experiments/t44_sampled.py run       the four arms on draws 151 to 190, see EXCEPTION; again until "all done"
    python experiments/t44_sampled.py six       six stages, draws 151 to 190: does any draw behave like draw 12? again until "all done"
    python experiments/t44_sampled.py again D.. draws D once more, bit for bit against the parts
    python experiments/t44_sampled.py tables    results/t44-sampled.csv, results/t44-sampled-tables.md

Plan (P10) and amendments 7 and 8: research_topics_3/44-length-and-memory.md in claude-scratch. The game is 44-pilot/chain.py's, twist 1, win or loss; memories and
loss are t44_memory.py's (its committed version f8fb57b is used here). The rule and what a short memory changes in it are described in t44_sampled.rs.

ARMS, all with the average policy. `full`: both players remember everything, one training gives both seats. `counts` and `last2`: that player's partner remembers
everything, a training a seat. `copy`: counts against a copy of itself, one training. Work is a training's nodes visited over the tree's, both players' traversals.
P10: counts at work 10 a training against full at 10. P10b: counts at 5 against full at 10, the same total. Random seed 1 decides, 2 is the control.

GATE. a: full memory, eight stages, draws 151 to 190, work 10 and 30: median NashConv within 10% of the lab's own rule. b: four stages, draws 1 to 12, 10,000 trees'
work, against the average policy of t44_memory.py's 1,000 full passes. Fixed before the first look: with a partner who remembers everything the median loss is
within 1 point of way B's, with a copy within a quarter of way A's, for both seeds.
IT FAILED on one line (2026-12-24): the copy, seed 1, 5.2% against 8.2%. It is draw 12 (5.0 and 8.1% against 21.3%), and it is UNEXPLAINED.
`why` shows that full passes end elsewhere there with other discounts and with starts of 0.001 to 0.03. But starts of up to 1e-9 give medians of 7.8 to 8.5% (6.9 to
8.5% with the sampled rule's discounts) and 11 to 16% on draw 12 (the coordinating session's numbers), so the start doesn't explain the failed line.
EXCEPTION: `run` starts all the same, by Sam's decision of 2026-12-24, passed on by the coordinating session. The gate's result stays "fails".

DRAWS LIKE DRAW 12 (`six`): counts with either partner, sampled work 1,000, seed 1, against 1,000 full passes (t44-partner.csv, ways B and A). A draw is flagged if the
sampled average policy loses more than 1 point and more than a quarter less than the full passes' average policy. Fixed before the runs; beside it the same against
the better of their average and last policy. The verdicts are also given without the flagged draws. Arm `copy` has a third random seed and no line.

`gate` and `run` start nothing new after 45 seconds or 55 core-minutes. One process at a time, this one and what it starts at idle priority; `pace` compares the
seconds an iteration of the ML session's training with and without us.
Bands: 90%, 20,000 resamplings of the draws.
"""

import ctypes
import io
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot")

import numpy as np
import pandas as pd

from chain import SAMPLED, lab, moves, write
from t37_rare import processor

ROOT = Path(__file__).resolve().parent.parent
RESULTS, HOME = ROOT / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t44/sampled")
EXE, PARTS, TREES = HOME / "bin/t44_sampled.exe", HOME / "parts", HOME / "trees"
RUNS = Path("D:/claud-ssd-scratch/randbats9/learn/runs")                    # read only: the ML session's
DRAWS, SEEDS, WORK = range(151, 191), (1, 2), (1.5, 3, 5, 10, 15, 30, 50, 100)
ARMS = {"full": ("all,all", "all,all"), "counts": ("counts,all", "all,counts"), "last2": ("last2,all", "all,last2"), "copy": ("counts,counts", "counts,counts")}
FOUR, SIX = (100, 300, 1000, 3000, 10000), (100, 300, 1000)
EXCEPTION = "The gate FAILED on the copy's line (draw 12 of the four-stage games, unexplained). The arms run all the same, by Sam's decision of 2026-12-24."
MOST, BEGUN = 55 * 60, time.time()
KEYS = ["part", "stages", "draw", "first", "second", "seed", "target"]


def nodes(n):
    size = 1
    for _ in range(n):
        size = 1 + 2 * (1 + 2 * size)
    return 1 + 4 * size


def memory(source=False):
    """t44_memory.py as committed; the file itself may be in work"""
    text = subprocess.run(["git", "show", "f8fb57b:experiments/t44_memory.py"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    return text if source else module(text)


def module(text):
    m = types.ModuleType("t44_memory_f8fb57b")
    m.__file__ = str(ROOT / "experiments/t44_memory.py")
    exec(compile(text, "t44_memory f8fb57b", "exec"), m.__dict__)
    return m


# ---------------------------------------------------------------- runs


def idle():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype, k.SetPriorityClass.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_uint32]
    assert k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in PARTS.glob("*.json"))


def training():
    """The log of the ML session's training if it was written in the last 3 minutes"""
    logs = [p for p in RUNS.glob("*/log.jsonl") if time.time() - p.stat().st_mtime < 180]
    return max(logs, key=lambda p: p.stat().st_mtime) if logs else None


def pace():
    """Its seconds an iteration while a part of ours ran at least 80% of the iteration, and while at most 5%"""
    log = training()
    if log is None:
        return print("no training is running")
    ours = [json.loads(p.read_text()) for p in PARTS.glob("*.json")]
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    behind, groups = log.stat().st_mtime - lines[-1]["secs"], {"with": [], "without": []}
    for x in lines:
        end = behind + x["secs"]
        share = sum(max(0, min(end, o["start"] + o["wall"]) - max(end - x["iter_s"], o["start"])) for o in ours) / x["iter_s"]
        if share >= 0.8 or share <= 0.05:
            groups["with" if share >= 0.8 else "without"].append((x["iter"], round(x["iter_s"], 1)))
    for k, v in groups.items():
        print(f"{log.parent.name}, {k} us: {len(v)} iterations, median {np.median([b for _, b in v]) if v else math.nan:.2f} s;", v[-14:])


def free():
    if spent() > MOST:
        raise SystemExit("55 core-minutes are used up")


def solver(*args, exe=EXE):
    p = subprocess.Popen([str(exe), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=0x40)
    out, err = p.communicate()
    if p.returncode:
        raise RuntimeError(err[-400:])
    return out, processor(p)


def leaves(n, draw):
    path = TREES / f"{n}-{draw}.leaves"
    if not path.exists():
        R, total = moves(draw), np.zeros((1, 2, 2))
        for _ in range(n):
            total = (total[:, None] + R.transpose(2, 3, 0, 1).reshape(1, 4, 2, 2)).reshape(-1, 2, 2)
        np.vectorize(math.erf)(total / (0.85 * math.sqrt(2 * n))).astype("<f8").tofile(path)
    return path


def part(name, make):
    """A finished part isn't made again; its processor time stands beside it"""
    out = PARTS / f"{name}.csv"
    if not out.exists():
        free()
        start = time.time()
        text, cpu = make()
        out.with_suffix(".json").write_text(json.dumps(dict(start=start, wall=time.time() - start, cpu=cpu)))
        out.with_suffix(".tmp").write_text(text)
        out.with_suffix(".tmp").replace(out)


def make_run(draw):
    work = ",".join(map(str, WORK))
    text, cpu = solver("run", leaves(8, draw), 8, "1,2", work, *dict.fromkeys(t for a in ARMS.values() for t in a))
    third, more = solver("run", leaves(8, draw), 8, "3", work, "counts,counts")
    return text + third.split("\n", 1)[1], cpu + more


def make_six(draw):
    return solver("run", leaves(6, draw), 6, "1", ",".join(map(str, SIX)), "counts,all", "all,counts", "counts,counts")


def make_four(draw):
    return solver("run", leaves(4, draw), 4, "1,2", ",".join(map(str, FOUR)), "counts,all", "all,counts", "counts,counts")


def make_gate(draw):
    """The lab's rule and the same here; the tree is deleted at once"""
    text, cpu = solver("run", leaves(8, draw), 8, "1,2", "10,30", "all,all")
    tree, n, start = TREES / f"gate-{draw}.tree", nodes(8), time.process_time()
    write(str(tree), moves(draw), 8)
    theirs = lab([tree.as_posix()], SAMPLED[0], "--est", SAMPLED[1], "--batch", SAMPLED[2], "--seeds", "1-2", "--touches", 30 * n, "--first", 10 * n, "--points", 1)
    tree.unlink()
    mine = pd.read_csv(io.StringIO(text))
    both = mine.merge(theirs[["seed", "touches", "steps", "nash_conv"]].rename(columns={"nash_conv": "lab", "steps": "lab_steps"}), on=["seed", "touches"], how="left")
    return both.to_csv(index=False), cpu + time.process_time() - start + theirs.seconds.max() * 2


def make_full(draws):
    """Way A and B's average policies after 1,000 full passes at four stages"""
    m, start, rows = memory(), time.process_time(), []
    U = [np.concatenate(x) for x in zip(*(m.payoffs(moves(d), 4) for d in draws))]
    for pair in (("counts", "all"), ("all", "counts"), ("counts", "counts")):
        for t, p, average, _ in m.learn(U, pair, every=1000):
            rows += [(d, *pair, p + 1, x) for d, x in zip(draws, average)]
    return pd.DataFrame(rows, columns=["draw", "first", "second", "player", "gain"]).to_csv(index=False), time.process_time() - start


def together(jobs):
    done = []
    for name, make in jobs:
        done.append((PARTS / f"{name}.csv").exists() or time.time() - BEGUN < 45)
        if done[-1]:
            part(name, make)
    print(f"{sum(done)} of {len(done)} parts there, {spent() / 60:.1f} core-minutes so far, {time.time() - BEGUN:.0f} s" + (": all done" if all(done) else ""), flush=True)
    return all(done)


# ---------------------------------------------------------------- reading


def uniform(n, draws):
    m = memory()
    s = [np.full((1, 4 ** k, 2, 2), 0.5) for k in range(n)]
    return {d: sum(m.gain(m.payoffs(moves(d), n), p, s)[0][0] for p in (0, 1)) for d in draws}


def read(kind, n):
    out = []
    for f in sorted(PARTS.glob(f"{kind}-[0-9]*.csv")):
        out.append(pd.read_csv(f).assign(part=kind, stages=n, draw=int(f.stem.split("-")[1])))
    t = pd.concat(out, ignore_index=True)
    return t.assign(uniform=t.draw.map(uniform(n, sorted(t.draw.unique()))))


def loss(t, arm):
    """[draw, seed and work]: share of uniform play's NashConv; each seat's gain from the training that made its policy"""
    seats = []
    for p, pair in enumerate(ARMS[arm], 1):
        x = t[t["first"] + "," + t.second == pair].set_index(["draw", "seed", "target"])
        seats.append(x[f"average{p}"] / x.uniform)
    return (seats[0] + seats[1]).unstack(["seed", "target"]).sort_index()


def band(a, b, of):
    """of(a) / of(b) and its 90% band from drawing the games again"""
    a, b = np.asarray(a), np.asarray(b)
    i = np.random.default_rng(44).integers(len(a), size=(20000, len(a)))
    low, high = np.quantile(of(a[i]) / of(b[i]), (0.05, 0.95))
    return of(a[None])[0] / of(b[None])[0], low, high


MIDDLE = {"medians": lambda x: np.median(x, 1), "geometric means": lambda x: np.exp(np.log(x).mean(1))}


def gate():
    """Both halves; True if they hold"""
    held = True
    t = read("gate", 8)
    t["mine"] = t.average1 + t.average2
    print(f"a. {t.draw.nunique()} draws, full memory, 8 stages: largest difference to the lab's NashConv {(t.mine - t.lab).abs().max():.1e}, the same number of traversals: {(t.steps == t.lab_steps).all()}")
    for (seed, work), x in t.groupby(["seed", "target"]):
        ratio = x.mine.median() / x.lab.median()
        held &= abs(ratio - 1) <= 0.1 and len(x) == len(DRAWS)
        print(f"   seed {seed}, work {work:g}: medians {x.mine.median():.5f} and the lab's {x.lab.median():.5f}, ratio {ratio:.6f}")
    t, full = read("four", 4), pd.read_csv(PARTS / "full-passes.csv")
    for arm, way in (("counts", "B"), ("copy", "A")):
        x = 100 * loss(t, arm)
        seat = [full[(full["first"] + "," + full.second == pair) & (full.player == p)].set_index("draw").gain for p, pair in enumerate(ARMS[arm], 1)]
        goal = 100 * (seat[0] + seat[1]) / pd.Series(uniform(4, x.index))
        print(f"b. counts, 4 stages, draws 1 to 12, partner: {'everything' if way == 'B' else 'a copy'}. Full passes (way {way}): median {goal.median():.2f}%, per draw {goal.round(2).tolist()}")
        for seed in SEEDS:
            print(f"   seed {seed}: median by work", {w: round(float(x[seed][w].median()), 2) for w in FOUR}, "median distance to full passes a draw", {w: round(float((x[seed][w] - goal).abs().median()), 2) for w in FOUR})
            end = x[seed][FOUR[-1]]
            print("      at the end, per draw", end.round(2).tolist())
            held &= abs(end.median() - goal.median()) <= (1 if way == "B" else goal.median() / 4)
    print("GATE", "holds" if held else "FAILS")
    return bool(held)


def why():
    """Full passes against a copy with the sampled rule's own discounts from 40 slightly different starts, and this solver with 5,000 traversals a hold and batch"""
    text, draws = memory(True), range(1, 13)
    for a, b in (("t ** 1.5 / (t ** 1.5 + 1), (t / (t + 1)) ** 2", "t ** 2 / (t ** 2 + 1), t / (t + 1)"), ("r * 0.5)", "r * (t ** 0.5 / (t ** 0.5 + 1)))"),
                 ("    wide = [[x[:, m] for x, m in zip(policy[p], maps[p])] for p in (0, 1)]\n    for t", """    g, size = np.random.default_rng(5), np.repeat([0.001, 0.03], batch // 2)[:, None, None, None]
    regret = [[x + size * g.normal(size=x.shape) for x in y] for y in regret]
    policy = [[matched(x) for x in y] for y in regret]
    wide = [[x[:, m] for x, m in zip(policy[p], maps[p])] for p in (0, 1)]\n    for t""")):
        assert text.count(a) == 1
        text = text.replace(a, b)
    m, big, whole = module(text), HOME / "bin/t44_big.exe", uniform(4, draws)
    U = [np.concatenate(x) for x in zip(*(m.payoffs(moves(d), 4) for _ in range(40) for d in draws))]
    ends = {p: a for t, p, a, _ in m.learn(U, ("counts", "counts"), every=1000)}
    full = 100 * (ends[0] + ends[1]).reshape(40, 12) / np.array([whole[d] for d in draws])
    source = (ROOT / "experiments/t44_sampled.rs").read_text(encoding="utf-8").replace("BATCH: u64 = 1000;", "BATCH: u64 = 5000;").replace("HOLD: u64 = 10;", "HOLD: u64 = 5000;")
    (TREES / "t44_big.rs").write_text(source, encoding="utf-8")
    subprocess.run(["rustc", "-O", "--edition", "2024", str(TREES / "t44_big.rs"), "-o", str(big)], cwd=ROOT, check=True)
    for d in draws:
        nearly, rule = (pd.read_csv(io.StringIO(solver("run", leaves(4, d), 4, seeds, work, "counts,counts", exe=exe)[0])).eval("100 * (average1 + average2)") / whole[d]
                        for exe, seeds, work in ((big, "1,2", 1000 * 2 * 5000 * 10 / nodes(4)), (EXE, ",".join(map(str, range(1, 21))), 3000)))
        x = full[:, d - 1]
        print(f"draw {d}: full passes {x.min():.1f} to {x.max():.1f}%; nearly full passes here {nearly.round(1).tolist()}; the rule itself, work 3,000, 20 seeds: {rule.min():.1f} to {rule.max():.1f}, median {rule.median():.1f}", flush=True)


# ---------------------------------------------------------------- checks


def expand(x, maps):
    return np.concatenate([np.asarray(s)[0][m].ravel() for s, m in zip(x, maps)])


def check():
    m, r = memory(), np.random.default_rng(1)
    print("Unbiased: fixed random policies, the mean a traversal adds against exact full-pass numbers. Largest difference over all entries, 3 seeds")
    for n, draw, pair in ((3, 1, ("counts", "all")), (4, 2, ("counts", "last2")), (4, 3, ("all", "counts"))):
        maps, U = [m.states(x, n) for x in pair], m.payoffs(moves(draw), n)
        policy = [[r.dirichlet((1, 1), (1, x.max() + 1, 2)) for x in maps[p]] for p in (0, 1)]
        wide = [[x[:, i] for x, i in zip(policy[p], maps[p])] for p in (0, 1)]
        regrets, weights = [], []
        for p in (0, 1):
            G, own, v = m.gather(maps[p]), m.reaches(wide[p], p), m.ends(U[p], m.reaches(wide[1 - p], 1 - p)[-1])
            exact, add = [], []
            for k in reversed(range(n)):
                q = m.pull(v, p)
                v = (q * wide[p][k]).sum(-1)
                exact.insert(0, (G[k] @ (q - v[..., None]).reshape(1, -1, 4)).reshape(1, -1, 2, 2))
                # chance's 1/4 for each of the other's two types; player 2's node is there once for each hidden action of player 1's
                add.insert(0, (G[k] @ own[k])[..., None] * policy[p][k] * (1 + p) / 2)
            regrets.append(expand(exact, maps[p]))
            weights.append(expand(add, maps[p]))
        exact, frozen, out = np.concatenate(regrets + weights), TREES / "frozen.f64", TREES / "probe.f64"
        np.concatenate([expand(policy[p], maps[p]) for p in (0, 1)]).astype("<f8").tofile(frozen)
        half, line = len(exact) // 2, []
        for size in (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
            off = []
            for seed in (1, 2, 3):
                solver("probe", leaves(n, draw), n, seed, size, ",".join(pair), frozen, out)
                off.append(np.abs(np.fromfile(out, "<f8") - exact))
            line.append(f"{size:.0e}: {max(x[:half].max() for x in off):.1e} and {max(x[half:].max() for x in off):.1e}")
        print(f"  {n} stages, {pair}: exact regrets up to {np.abs(exact[:half]).max():.3f}, average weights up to {exact[half:].max():.3f}; off by", "; ".join(line))
    worst = 0
    for n, draw, pair in ((4, 1, "counts,last2"), (8, 1, "counts,all"), (8, 2, "all,last2")):
        out, U = TREES / "policy.f64", m.payoffs(moves(draw), n)
        solver("policy", leaves(n, draw), n, 1, 3, pair, out)
        x = np.fromfile(out, "<f8").reshape(2, -1, 2, 2)
        at = [(4 ** k - 1) // 3 for k in range(n + 1)]
        theirs = [m.gain(U, p, [x[p, at[k]:at[k + 1]][None] for k in range(n)])[0][0] for p in (0, 1)]
        run = pd.read_csv(io.StringIO(solver("run", leaves(n, draw), n, 1, 3, pair)[0])).iloc[0]
        again = [float(v) for v in solver("score", leaves(n, draw), n, out)[0].split(",")]
        maps = [m.states(name, n) for name in pair.split(",")]
        same = all(np.array_equal(x[p, at[k]:at[k + 1]], x[p, at[k]:at[k + 1]][[np.flatnonzero(maps[p][k] == s)[0] for s in maps[p][k]]]) for p in (0, 1) for k in range(n))
        print(f"Scoring, {n} stages, {pair}: gains {theirs[0]:.6f} and {theirs[1]:.6f}, histories with one memory state share a policy: {same}")
        worst = max(worst, *(abs(a - b) for a, b in zip(theirs, again)), abs(theirs[0] - run.average1), abs(theirs[1] - run.average2))
    print(f"  largest difference between t44_memory.py's gain and the solver's: {worst:.1e}")


def again(draws):
    for d in draws:
        text, cpu = make_run(d)
        print(f"draw {d}: {text.count(chr(10)) - 1} rows, bit for bit the same: {text == (PARTS / f'run-{d}.csv').read_text()}, {cpu:.0f} s of processor time", flush=True)
        with open(HOME / "cost.txt", "a") as f:
            f.write(f"{cpu:.1f} again {d}\n")


# ---------------------------------------------------------------- tables


def like_twelve():
    """Six stages: per partner and draw the sampled loss by work, full passes' (average policy; better of average and last), and whether the draw is flagged"""
    t, full, out = read("six", 6), pd.read_csv(RESULTS / "t44-partner.csv"), {}
    full = full[(full.twist == 1) & full.draw.isin(DRAWS)]
    whole = full[full.memory == "uniform"].groupby("draw").avg.sum()
    assert np.allclose(whole, t.groupby("draw").uniform.first(), atol=1e-12)
    for arm, partner in (("counts", "all"), ("copy", "copy")):
        x = full[(full.memory == "counts") & (full.partner == partner) & (full.steps == 1000)]
        assert len(x) == 2 * len(DRAWS)
        y = (100 * loss(t, arm)[1]).rename(columns=lambda w: f"work {w}")
        y["average"], y["better"] = (100 * v.groupby(x.draw).sum() / whole for v in (x.avg, x[["avg", "last"]].min(axis=1)))
        for goal in ("average", "better"):
            below = y[goal] - y[f"work {SIX[-1]}"]
            y[f"flag {goal}"] = (below > 1) & (below > y[goal] / 4)
        out[partner] = y
    return out


def tables():
    runs = read("run", 8)
    keep = KEYS + ["steps", "touches", "average1", "average2", "last1", "last2", "lab", "uniform"]
    pd.concat([runs, read("gate", 8), read("four", 4), read("six", 6)])[keep].sort_values(KEYS).to_csv(RESULTS / "t44-sampled.csv", index=False)
    x = {a: 100 * loss(runs, a) for a in ARMS}
    out = ["# Topic 44, P10: sampled learning with little memory", "", "Made by `python experiments/t44_sampled.py tables`; the words are explained in that script. "
           f"Eight stages, draws {runs.draw.min()} to {runs.draw.max()} ({runs.draw.nunique()}), twist 1, win or loss. Losses in % of uniform play's NashConv, average policy.", "",
           f"**{EXCEPTION}**", ""]
    row = lambda *c: out.append("| " + " | ".join(str(v) for v in c) + " |")
    show = lambda v: f"**{v[0]:.3f}** ({v[1]:.3f} to {v[2]:.3f})"

    def compare(a, wa, b, wb, seed, without=()):
        p, q = (v.drop(list(without)) for v in (x[a][seed][wa], x[b][seed][wb]))
        r = {k: band(p, q, f) for k, f in MIDDLE.items()}
        v = r["medians"]
        said = ("lower" if v[0] < 1 else "higher") + (", narrow" if v[1] < 1 < v[2] else "")
        return f"{p.median():.2f}", f"{q.median():.2f}", show(v), show(r["geometric means"]), f"{(p < q).sum()} of {len(p)}", said

    out += ["## Verdicts", ""]
    row("", "Random seed", "Counts, median", "Full, median", "Ratio of medians (90% band)", "Ratio of geometric means (90% band)", "Draws where counts lose less", "Counts are")
    row(*["---"] * 8)
    for name, w in (("**P10**, work 10 a training against 10", 10), ("**P10b**, work 5 a training against 10", 5)):
        for seed in SEEDS:
            row(name, f"{seed}" + (" (control)" if seed == 2 else ""), *compare("counts", w, "full", 10, seed))
    six = like_twelve()
    drawn = {k: [d for d in DRAWS if any(six[p][f"flag {g}"][d] for p in k[0] for g in k[1])] for k in ((("all",), ("average",)), (("all", "copy"), ("average",)), (("all", "copy"), ("average", "better")))}
    for (partners, goals), left in drawn.items():
        out += ["", f"Without the draws flagged at six stages (partner: {' or '.join(partners)}; against full passes' {' or '.join(goals)} policy): {', '.join(map(str, left)) or 'none'}", ""]
        if left:
            row("", "Random seed", "Counts, median", "Full, median", "Ratio of medians", "Ratio of geometric means", "Draws where counts lose less", "Counts are"); row(*["---"] * 8)
            for name, w in (("P10", 10), ("P10b", 5)):
                for seed in SEEDS:
                    row(name, seed, *compare("counts", w, "full", 10, seed, left))
    for title, of, pairs in (("## Median loss by work a training", 1, [(w, w) for w in WORK]), ("## Median loss by total work", 2, [(1.5, 3), (5, 10), (15, 30), (50, 100)])):
        out += ["", title, ""] + ([] if of == 1 else ["Counts and the last two need two trainings, so each has half of the total. Full and copy need one.", ""])
        row("Arm", "Random seed", *(f"{w:g}" for _, w in pairs)); row(*["---"] * (2 + len(pairs)))
        for a in ARMS:
            for seed in SEEDS + ((3,) if a == "copy" else ()):
                row(a, seed, *(f"{x[a][seed][h if a in ('counts', 'last2') else w].median():.2f}" for h, w in pairs))
        for a in ("counts", "last2", "copy"):
            out += ["", f"{a} over full: ratio of medians, ratio of geometric means (90% bands), draws where it loses less", ""]
            row("Random seed", *(f"{w:g}" for _, w in pairs)); row(*["---"] * (1 + len(pairs)))
            for seed in SEEDS:
                cells = [compare(a, h if a != "copy" else w, "full", w, seed) for h, w in pairs]
                row(seed, *(f"{c[2]}, {c[3]}, {c[4].split()[0]}" for c in cells))
    out += ["", "## Per draw, random seed 1", ""]
    cols = [("full", 10), ("counts", 10), ("counts", 5), ("last2", 10), ("copy", 10), ("full", 100), ("counts", 100), ("last2", 100), ("copy", 100)]
    row("Draw", *(f"{a} {w}" for a, w in cols)); row(*["---"] * (1 + len(cols)))
    for d in x["full"].index:
        row(d, *(f"{x[a][1][w][d]:.2f}" for a, w in cols))
    for partner, y in six.items():
        out += ["", f"## Draws like draw 12: six stages, counts, partner: {'everything' if partner == 'all' else 'a copy'}", ""]
        w = [f"work {v}" for v in SIX]
        row("Median", *w, "Full passes, average", "Full passes, better of average and last"); row(*["---"] * (3 + len(w)))
        row("", *(f"{y[c].median():.2f}" for c in w + ["average", "better"]))
        out += ["", f"Flagged against the average: {y['flag average'].sum()} of {len(y)}; against the better: {y['flag better'].sum()}. The mirror image (more than 1 point and more than a quarter "
                f"*above* the average): {((y[w[-1]] - y.average > 1) & (y[w[-1]] - y.average > y.average / 4)).sum()}.", ""]
        row("Draw", *w, "Full passes, average", "better", "Flagged"); row(*["---"] * (4 + len(w)))
        for d, v in y.iterrows():
            row(d, *(f"{v[c]:.2f}" for c in w + ["average", "better"]), " and ".join(g for g in ("average", "better") if v[f"flag {g}"]))
    (RESULTS / "t44-sampled-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def main(what, *more):
    idle()
    for d in (PARTS, TREES, EXE.parent):
        d.mkdir(parents=True, exist_ok=True)
    if what == "build":
        subprocess.run(["rustc", "-O", "--edition", "2024", "experiments/t44_sampled.rs", "-o", str(EXE)], cwd=ROOT, check=True)
    elif what == "check":
        free()
        check()
    elif what == "gate":
        jobs = [("full-passes", lambda: make_full(range(1, 13)))] + [(f"four-{d}", lambda d=d: make_four(d)) for d in range(1, 13)]
        if together(jobs + [(f"gate-{d}", lambda d=d: make_gate(d)) for d in DRAWS]):
            (HOME / "gate.txt").write_text("holds" if gate() else "fails")
    elif what == "run":
        if (HOME / "gate.txt").read_text() != "holds":
            print(EXCEPTION)
        together([(f"run-{d}", lambda d=d: make_run(d)) for d in DRAWS])
    elif what == "six":
        together([(f"six-{d}", lambda d=d: make_six(d)) for d in DRAWS])
    elif what == "why":
        free()
        why()
    elif what == "again":
        free()
        again(map(int, more))
    elif what == "pace":
        pace()
    elif what == "tables":
        tables()


if __name__ == "__main__":
    main(*sys.argv[1:])
